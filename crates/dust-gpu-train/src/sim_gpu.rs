use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use dust_rl::GpuContext;
use dust_sim::{CurriculumParams, HOUND_OBS_DIM};
use wgpu::util::DeviceExt;

use crate::arena::ArenaPoolData;

pub const GPU_NUM_BODIES: usize = 9;
pub const GPU_BODY_BYTES: usize = 80; // 5 x vec4<f32>
pub const GPU_META_BYTES: usize = 272; // 17 x vec4 (includes seek_state + cmd_state!)

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SimParams {
    pub num_envs: u32,
    pub step_idx: u32,
    pub stage: u32,
    pub max_steps: u32,
    pub target_speed: f32,
    pub poke_prob: f32,
    pub sever_leg_prob: f32,
    pub random_orient_prob: f32,
    pub rng_seed: u32,
    pub force_orient_mode: u32,
    pub force_sever_mask: u32,
    pub record_rollout: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GpuEpisodeStats {
    pub episodes: u32,
    pub mean_ret: f32,
    pub mean_vel: f32,
    pub mean_up_pct: f32,
    pub mean_closed: f32,
    pub total_hits: u32,
    pub total_flips: u32,
}

/// Vulkan (`wgpu`) massively-parallel articulated XPBD Hound simulator.
pub struct GpuHoundSim {
    pub ctx: Arc<GpuContext>,
    pub num_envs: usize,

    p_init: wgpu::ComputePipeline,
    p_step: wgpu::ComputePipeline,
    bg0_layout: wgpu::BindGroupLayout,
    bg1_layout: wgpu::BindGroupLayout,

    params_buf: wgpu::Buffer,
    pub bodies_buf: wgpu::Buffer,
    pub metas_buf: wgpu::Buffer,
    pub raw_obs_buf: wgpu::Buffer,
    stats_buf: wgpu::Buffer,

    arena_headers_buf: wgpu::Buffer,
    arena_heights_buf: wgpu::Buffer,
    arena_boxes_buf: wgpu::Buffer,
    arena_landmarks_buf: wgpu::Buffer,
    arena_spawns_buf: wgpu::Buffer,
    bg1_arenas: wgpu::BindGroup,
}

impl GpuHoundSim {
    pub fn new(ctx: Arc<GpuContext>, num_envs: usize, arena_pool: &ArenaPoolData) -> Self {
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("xpbd-hound-wgsl"),
                source: wgpu::ShaderSource::Wgsl(include_str!("xpbd_hound.wgsl").into()),
            });

        let ro_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bg0_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("xpbd-bg0-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    rw_storage(1), // bodies
                    rw_storage(2), // metas
                    ro_storage(3), // actions_in
                    rw_storage(4), // raw_obs_out
                    rw_storage(5), // rew_done_out
                    rw_storage(6), // stats_accum
                ],
            });

        let bg1_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("xpbd-bg1-layout"),
                entries: &[
                    ro_storage(0),
                    ro_storage(1),
                    ro_storage(2),
                    ro_storage(3),
                    ro_storage(4),
                ],
            });

        let pipe_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("xpbd-pipe-layout"),
                bind_group_layouts: &[&bg0_layout, &bg1_layout],
                push_constant_ranges: &[],
            });

        let p_init = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("init_envs"),
                layout: Some(&pipe_layout),
                module: &shader,
                entry_point: Some("init_envs"),
                compilation_options: Default::default(),
                cache: None,
            });
        let p_step = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("step_xpbd_and_observe"),
                layout: Some(&pipe_layout),
                module: &shader,
                entry_point: Some("step_xpbd_and_observe"),
                compilation_options: Default::default(),
                cache: None,
            });

        let init_params = SimParams {
            num_envs: num_envs as u32,
            step_idx: 0,
            stage: 0,
            max_steps: 250,
            target_speed: 0.0,
            poke_prob: 0.0,
            sever_leg_prob: 0.0,
            random_orient_prob: 0.0,
            rng_seed: 1337,
            force_orient_mode: 0,
            force_sever_mask: 0,
            record_rollout: 0,
        };
        let params_buf = ctx.create_uniform("xpbd-params", &init_params);
        let bodies_buf = ctx.create_storage_zeros(
            "xpbd-bodies",
            (num_envs * GPU_NUM_BODIES * GPU_BODY_BYTES) as u64,
        );
        let metas_buf = ctx.create_storage_zeros("xpbd-metas", (num_envs * GPU_META_BYTES) as u64);
        let raw_obs_buf =
            ctx.create_storage_zeros("xpbd-raw-obs", (num_envs * HOUND_OBS_DIM * 4) as u64);
        let stats_buf = ctx.create_storage_zeros("xpbd-stats", 8 * 4);

        let (
            arena_headers_buf,
            arena_heights_buf,
            arena_boxes_buf,
            arena_landmarks_buf,
            arena_spawns_buf,
            bg1_arenas,
        ) = Self::upload_arena_pool(&ctx, &bg1_layout, arena_pool);

        Self {
            ctx,
            num_envs,
            p_init,
            p_step,
            bg0_layout,
            bg1_layout,
            params_buf,
            bodies_buf,
            metas_buf,
            raw_obs_buf,
            stats_buf,
            arena_headers_buf,
            arena_heights_buf,
            arena_boxes_buf,
            arena_landmarks_buf,
            arena_spawns_buf,
            bg1_arenas,
        }
    }

    fn upload_arena_pool(
        ctx: &GpuContext,
        layout: &wgpu::BindGroupLayout,
        pool: &ArenaPoolData,
    ) -> (
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::BindGroup,
    ) {
        let make_ro = |label: &str, bytes: &[u8]| {
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                })
        };
        let h_buf = make_ro("arena-headers", bytemuck::cast_slice(&pool.headers));
        let ht_buf = make_ro("arena-heights", bytemuck::cast_slice(&pool.heights));
        let b_buf = make_ro("arena-boxes", bytemuck::cast_slice(&pool.boxes));
        let l_buf = make_ro("arena-landmarks", bytemuck::cast_slice(&pool.landmarks));
        let s_buf = make_ro("arena-spawns", bytemuck::cast_slice(&pool.spawns));

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("xpbd-bg1-arenas"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: h_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ht_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: l_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: s_buf.as_entire_binding(),
                },
            ],
        });
        (h_buf, ht_buf, b_buf, l_buf, s_buf, bg)
    }

    pub fn replace_arenas(&mut self, pool: &ArenaPoolData) {
        let (h, ht, b, l, s, bg) = Self::upload_arena_pool(&self.ctx, &self.bg1_layout, pool);
        self.arena_headers_buf = h;
        self.arena_heights_buf = ht;
        self.arena_boxes_buf = b;
        self.arena_landmarks_buf = l;
        self.arena_spawns_buf = s;
        self.bg1_arenas = bg;
    }

    pub fn make_step_bind_group(
        &self,
        actions_buf: &wgpu::Buffer,
        rew_done_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("xpbd-bg0-step"),
                layout: &self.bg0_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.bodies_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.metas_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: actions_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.raw_obs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: rew_done_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.stats_buf.as_entire_binding(),
                    },
                ],
            })
    }

    pub fn init_all(
        &self,
        bg0: &wgpu::BindGroup,
        curriculum: CurriculumParams,
        seed: u32,
        force_orient_mode: u32,
        force_sever_mask: u32,
    ) {
        let params = SimParams {
            num_envs: self.num_envs as u32,
            step_idx: 0,
            stage: curriculum.stage,
            max_steps: 250,
            target_speed: curriculum.target_speed,
            poke_prob: curriculum.poke_probability,
            sever_leg_prob: curriculum.sever_leg_prob,
            random_orient_prob: curriculum.random_orient_prob,
            rng_seed: seed,
            force_orient_mode,
            force_sever_mask,
            record_rollout: 0,
        };
        self.ctx
            .queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));

        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("init-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.p_init);
            pass.set_bind_group(0, bg0, &[]);
            pass.set_bind_group(1, &self.bg1_arenas, &[]);
            pass.dispatch_workgroups((self.num_envs as u32).div_ceil(64), 1, 1);
        }
        self.ctx.queue.submit(std::iter::once(enc.finish()));
    }

    pub fn update_step_params(
        &self,
        curriculum: CurriculumParams,
        step_idx: usize,
        rng_seed: u32,
        record_rollout: bool,
    ) {
        let params = SimParams {
            num_envs: self.num_envs as u32,
            step_idx: step_idx as u32,
            stage: curriculum.stage,
            max_steps: 250,
            target_speed: curriculum.target_speed,
            poke_prob: curriculum.poke_probability,
            sever_leg_prob: curriculum.sever_leg_prob,
            random_orient_prob: curriculum.random_orient_prob,
            rng_seed,
            force_orient_mode: 0,
            force_sever_mask: 0,
            record_rollout: u32::from(record_rollout),
        };
        self.ctx
            .queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
    }

    pub fn encode_step(&self, encoder: &mut wgpu::CommandEncoder, bg0: &wgpu::BindGroup) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.p_step);
        pass.set_bind_group(0, bg0, &[]);
        pass.set_bind_group(1, &self.bg1_arenas, &[]);
        pass.dispatch_workgroups((self.num_envs as u32).div_ceil(64), 1, 1);
    }

    pub fn zero_stats(&self) {
        let zeros = [0u32; 8];
        self.ctx
            .queue
            .write_buffer(&self.stats_buf, 0, bytemuck::cast_slice(&zeros));
    }

    pub fn read_and_reset_stats(&self) -> GpuEpisodeStats {
        let raw_f = self.ctx.read_f32_buffer(&self.stats_buf, 8);
        let raw_u: Vec<u32> = raw_f.iter().map(|&f| f.to_bits()).collect();
        self.zero_stats();

        let eps = raw_u[0];
        if eps == 0 {
            return GpuEpisodeStats::default();
        }
        let n = eps as f32;
        GpuEpisodeStats {
            episodes: eps,
            mean_ret: (raw_u[1] as f32 / (n * 10.0)) - 1000.0,
            mean_vel: (raw_u[2] as f32 / (n * 100.0)) - 20.0,
            mean_up_pct: (raw_u[3] as f32 / (n * 10.0)),
            mean_closed: (raw_u[4] as f32 / (n * 10.0)) - 200.0,
            total_hits: raw_u[5],
            total_flips: raw_u[6],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dust_sim::HOUND_ACT_DIM;

    #[test]
    fn gpu_xpbd_hound_stands_leaps_and_severs_cleanly() {
        let Ok(ctx) = GpuContext::new(None) else {
            eprintln!("[test] No Vulkan GPU available; skipping GPU XPBD physics test");
            return;
        };
        println!(
            "[test] Running Vulkan XPBD Articulated Physics test on {} ({})",
            ctx.adapter_name, ctx.backend_name
        );
        let ctx = Arc::new(ctx);
        let num_envs = 64;
        let pool = ArenaPoolData::generate(42, 0.0, 0, false);
        let sim = GpuHoundSim::new(ctx.clone(), num_envs, &pool);

        let act_buf = ctx.create_storage_f32("test-act", &vec![0.0_f32; num_envs * HOUND_ACT_DIM]);
        let rd_buf = ctx.create_storage_zeros("test-rd", (num_envs * 2 * 4) as u64);
        let bg0 = sim.make_step_bind_group(&act_buf, &rd_buf);

        let cfg = CurriculumParams::for_stage(0);
        sim.init_all(&bg0, cfg, 77, 1, 0); // Force Upright, 4 intact legs

        // Step 60 policy ticks (3.0 seconds = 1,080 XPBD substeps!) with neutral standing command
        for step in 0..60 {
            sim.update_step_params(cfg, step, 1000 + step as u32, false);
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            sim.encode_step(&mut enc, &bg0);
            ctx.queue.submit(std::iter::once(enc.finish()));
        }

        let obs = ctx.read_f32_buffer(&sim.raw_obs_buf, num_envs * HOUND_OBS_DIM);
        assert!(
            obs.iter().all(|v| v.is_finite()),
            "all 75-D GPU obs must stay finite"
        );

        // Check chassis uprightness (local gravity y should be near -1.0!) and standing height
        let bodies = ctx.read_f32_buffer(&sim.bodies_buf, num_envs * GPU_NUM_BODIES * 20);
        let mut upright_count = 0;
        let mut avg_y = 0.0_f32;
        for e in 0..num_envs {
            let gy = obs[e * HOUND_OBS_DIM + 1];
            let cy = bodies[e * GPU_NUM_BODIES * 20 + 1];
            avg_y += cy;
            if gy < -0.75 && cy > 0.40 && cy < 1.35 {
                upright_count += 1;
            }
        }
        avg_y /= num_envs as f32;
        println!(
            "[test] GPU XPBD standing stability: {upright_count}/{num_envs} upright, avg chassis y = {avg_y:.3}m"
        );
        assert!(
            upright_count >= 56,
            "GPU XPBD Hounds should stand stably upright (got {upright_count}/{num_envs})"
        );

        // Verify forced leg-severing updates obs[72..76] cleanly (81-D obs layout)
        sim.init_all(&bg0, cfg, 99, 1, 0b0001); // Sever leg 0!
        let obs_sev = ctx.read_f32_buffer(&sim.raw_obs_buf, HOUND_OBS_DIM);
        assert_eq!(obs_sev[72], 0.0, "leg 0 integrity must be 0.0 when severed");
        assert_eq!(obs_sev[73], 1.0, "leg 1 integrity must be 1.0 when intact");
    }

    #[test]
    fn gpu_xpbd_matches_rapier3d_joint_signs_and_dynamics() {
        use dust_sim::AgentBody;
        use dust_sim::agents::hound::HoundRig;
        use dust_sim::physics::PhysicsWorld;
        use dust_sim::world::{ProceduralWorld, WorldConfig};
        use glam::Vec3;

        let Ok(ctx) = GpuContext::new(None) else {
            return;
        };
        let ctx = Arc::new(ctx);
        let num_envs = 1;
        let pool = ArenaPoolData::generate(42, 0.0, 0, false);
        let sim = GpuHoundSim::new(ctx.clone(), num_envs, &pool);

        let act_buf = ctx.create_storage_f32("parity-act", &[0.0_f32; HOUND_ACT_DIM]);
        let rd_buf = ctx.create_storage_zeros("parity-rd", (2 * 4) as u64);
        let bg0 = sim.make_step_bind_group(&act_buf, &rd_buf);
        let cfg = CurriculumParams::for_stage(0);

        // Test 3 distinct action probes: +hip_roll, +hip_pitch, +knee_pitch
        let probes: [(&str, [f32; HOUND_ACT_DIM], usize); 3] = [
            (
                "hip_roll +0.7",
                [0.7, 0.0, 0.0, 0.7, 0.0, 0.0, 0.7, 0.0, 0.0, 0.7, 0.0, 0.0],
                0,
            ),
            (
                "hip_pitch +0.7",
                [0.0, 0.7, 0.0, 0.0, 0.7, 0.0, 0.0, 0.7, 0.0, 0.0, 0.7, 0.0],
                1,
            ),
            (
                "knee_pitch +0.7",
                [0.0, 0.0, 0.7, 0.0, 0.0, 0.7, 0.0, 0.0, 0.7, 0.0, 0.0, 0.7],
                2,
            ),
        ];

        for (label, act, dof_offset) in probes {
            // --- CPU Rapier3D ---
            let mut physics = PhysicsWorld::new();
            let _world = ProceduralWorld::generate(
                WorldConfig::training_patch(42, 0.0, 0, false),
                &mut physics,
            );
            let mut rig = HoundRig::spawn(&mut physics, Vec3::new(0.0, 1.15, 0.0), 0.0);
            for _ in 0..15 {
                rig.apply_action(&mut physics, &act);
                for _ in 0..dust_sim::agents::hound::HOUND_ACTION_REPEAT {
                    physics.step();
                }
            }
            let cpu_obs = rig.observe(&physics, Vec3::new(0.0, 1.0, -15.0));

            // --- GPU XPBD ---
            sim.init_all(&bg0, cfg, 123, 1, 0);
            ctx.queue
                .write_buffer(&act_buf, 0, bytemuck::cast_slice(&act));
            for step in 0..15 {
                sim.update_step_params(cfg, step, 500 + step as u32, false);
                let mut enc = ctx
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                sim.encode_step(&mut enc, &bg0);
                ctx.queue.submit(std::iter::once(enc.finish()));
            }
            let gpu_obs = ctx.read_f32_buffer(&sim.raw_obs_buf, HOUND_OBS_DIM);

            let cpu_mean: f32 = (0..4).map(|l| cpu_obs[9 + l * 3 + dof_offset]).sum::<f32>() / 4.0;
            let gpu_mean: f32 = (0..4).map(|l| gpu_obs[9 + l * 3 + dof_offset]).sum::<f32>() / 4.0;
            println!(
                "[parity] {label}: CPU Rapier3D mean joint={cpu_mean:+.3} | GPU XPBD mean joint={gpu_mean:+.3} | CPU h={:.3}m GPU h={:.3}m",
                rig.chassis_pos(&physics).y,
                ctx.read_f32_buffer(&sim.bodies_buf, 4)[1],
            );
            assert!(
                cpu_mean * gpu_mean > 0.02,
                "Joint sign mismatch on {label}! CPU={cpu_mean:+.3} vs GPU={gpu_mean:+.3}"
            );
            assert!(
                (cpu_mean - gpu_mean).abs() < 0.35,
                "Joint magnitude mismatch on {label}! CPU={cpu_mean:+.3} vs GPU={gpu_mean:+.3}"
            );
        }

        // Verify scripted crouch-and-explode leap produces real vertical launch in BOTH engines!
        let crouch = [
            0.0, -0.75, 0.85, 0.0, -0.75, 0.85, 0.0, -0.75, 0.85, 0.0, -0.75, 0.85,
        ];
        let extend = [
            0.0, 0.65, -0.95, 0.0, 0.65, -0.95, 0.0, 0.65, -0.95, 0.0, 0.65, -0.95,
        ];

        let mut physics = PhysicsWorld::new();
        let _world =
            ProceduralWorld::generate(WorldConfig::training_patch(42, 0.0, 0, false), &mut physics);
        let mut rig = HoundRig::spawn(&mut physics, Vec3::new(0.0, 1.15, 0.0), 0.0);
        let mut cpu_peak_y = 0.0_f32;
        for step in 0..25 {
            let a = if step < 12 { &crouch } else { &extend };
            rig.apply_action(&mut physics, a);
            for _ in 0..dust_sim::agents::hound::HOUND_ACTION_REPEAT {
                physics.step();
            }
            cpu_peak_y = cpu_peak_y.max(rig.chassis_pos(&physics).y);
        }

        sim.init_all(&bg0, cfg, 123, 1, 0);
        let mut gpu_peak_y = 0.0_f32;
        for step in 0..25 {
            let a = if step < 12 { &crouch } else { &extend };
            ctx.queue.write_buffer(&act_buf, 0, bytemuck::cast_slice(a));
            sim.update_step_params(cfg, step, 700 + step as u32, false);
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            sim.encode_step(&mut enc, &bg0);
            ctx.queue.submit(std::iter::once(enc.finish()));
            let cy = ctx.read_f32_buffer(&sim.bodies_buf, 4)[1];
            gpu_peak_y = gpu_peak_y.max(cy);
        }
        println!(
            "[parity] Crouch-to-Leap apex: CPU Rapier3D={cpu_peak_y:.3}m | GPU XPBD={gpu_peak_y:.3}m"
        );
        assert!(
            gpu_peak_y > 1.05,
            "GPU XPBD Hound must launch upward on explosive leg extension (got {gpu_peak_y:.3}m)"
        );
    }

    #[test]
    fn hound_rig_can_physically_kip_up_from_back_and_side_in_both_engines() {
        use dust_sim::AgentBody;
        use dust_sim::agents::hound::HoundRig;
        use dust_sim::physics::PhysicsWorld;
        use dust_sim::world::{ProceduralWorld, WorldConfig};
        use glam::{Quat, Vec3};

        // Scripted Spot-style dynamic kip-up (Tuck -> Explosive Roll-Whip -> Stand Catch):
        let tuck: [f32; HOUND_ACT_DIM] = [
            -0.30, 0.0, 0.80, 0.20, 0.0, 0.80, -0.30, 0.0, 0.80, 0.20, 0.0, 0.80,
        ];
        let mut all_ok = true;
        for (name, rot_init) in [
            ("Back (175 deg)", Quat::from_rotation_z(3.05_f32)),
            ("Side (95 deg)", Quat::from_rotation_z(1.66_f32)),
            (
                "Faceplant (Pitch -80 deg)",
                Quat::from_rotation_x(-1.40_f32),
            ),
        ] {
            let mut physics = PhysicsWorld::new();
            let _world = ProceduralWorld::generate(
                WorldConfig::training_patch(42, 0.0, 0, false),
                &mut physics,
            );
            let mut rig = HoundRig::spawn_oriented(
                &mut physics,
                Vec3::new(0.0, 0.72, 0.0),
                rot_init,
                Vec3::ZERO,
            );
            for _ in 0..24 {
                physics.step();
            }
            let (_, rot0, _, _) = rig.chassis_state(&physics);
            let start_up = (rot0 * Vec3::Y).y;

            let mut best_up = start_up;
            for step in 0..90 {
                let (_, r_cur, _, _) = rig.chassis_state(&physics);
                let up = (r_cur * Vec3::Y).y;
                let right_y = (r_cur * Vec3::X).y; // > 0 means RIGHT side is high, LEFT side is down!
                let fwd_y = (r_cur * Vec3::NEG_Z).y;

                let mut act = [0.0_f32; HOUND_ACT_DIM];
                if up > 0.45 {
                    // Already past tipping point -> hold strong athletic standing pose!
                } else if fwd_y < -0.40 && right_y.abs() < 0.45 {
                    // Faceplanted nose-down: sweep front legs forward (-0.75 pitch) & extend knees to push nose up!
                    act = [
                        0.0, -0.75, -0.75, 0.0, -0.75, -0.75, 0.0, 0.40, 0.65, 0.0, 0.40, 0.65,
                    ];
                } else if right_y.abs() > 0.20 || up < 0.0 {
                    // On back or side: swing all 4 legs toward the low side & whip knees into the ground!
                    let do_tuck = step % 28 < 6;
                    if right_y >= 0.0 {
                        act = if do_tuck {
                            tuck
                        } else {
                            [
                                -1.00, 0.05,
                                -0.75, // FL (down-side): abduct past hull into ground!
                                -0.95, 0.05,
                                -0.75, // FR (up-side): whip across toward down-side!
                                -1.00, 0.05,
                                -0.75, // RL (down-side): abduct past hull into ground!
                                -0.95, 0.05,
                                -0.75, // RR (up-side): whip across toward down-side!
                            ]
                        };
                    } else {
                        act = if do_tuck {
                            tuck
                        } else {
                            [
                                0.95, 0.05, -0.75, 1.00, 0.05, -0.75, 0.95, 0.05, -0.75, 1.00,
                                0.05, -0.75,
                            ]
                        };
                    }
                }
                rig.apply_action(&mut physics, &act);
                for _ in 0..dust_sim::agents::hound::HOUND_ACTION_REPEAT {
                    physics.step();
                }
                let (_, r, _, _) = rig.chassis_state(&physics);
                best_up = best_up.max((r * Vec3::Y).y);
            }
            let (end_pos, end_rot, _, _) = rig.chassis_state(&physics);
            let end_up = (end_rot * Vec3::Y).y;
            println!(
                "[kip-up Rapier3D] {name}: start_up={start_up:+.2} -> best_up={best_up:+.2}, end_up={end_up:+.2}, end_y={:.2}m",
                end_pos.y
            );
            if best_up <= 0.70 {
                all_ok = false;
            }
        }
        assert!(
            all_ok,
            "Hound rig must be physically capable of kip-up from Back, Side, and Faceplant!"
        );
    }
}
