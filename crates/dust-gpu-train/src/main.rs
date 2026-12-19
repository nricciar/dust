mod arena;
mod sim_gpu;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use dust_rl::{ActorCritic, GpuContext, GpuPpoTrainer, PolicyCheckpoint, PpoConfig, RunningNorm};
use dust_sim::{CurriculumParams, HOUND_ACT_DIM, HOUND_OBS_DIM, HoundEnv, SpawnOrientation};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rayon::prelude::*;

use crate::arena::ArenaPoolData;
use crate::sim_gpu::GpuHoundSim;

struct GpuTrainArgs {
    num_envs: usize,
    iters: usize,
    steps_per_env: usize,
    hidden_width: usize,
    minibatch_size: usize,
    out_path: PathBuf,
    resume_path: Option<PathBuf>,
    eval_path: Option<PathBuf>,
    start_stage: Option<u32>,
    adapter_filter: Option<String>,
    seed: u64,
    save_every: usize,
}

impl Default for GpuTrainArgs {
    fn default() -> Self {
        Self {
            num_envs: 512,
            iters: 300,
            steps_per_env: 64,
            hidden_width: 256,
            minibatch_size: 2048,
            out_path: PathBuf::from("models/hound_latest.json"),
            resume_path: None,
            eval_path: None,
            start_stage: None,
            adapter_filter: None,
            seed: 42,
            save_every: 20,
        }
    }
}

fn parse_args() -> GpuTrainArgs {
    let mut args = GpuTrainArgs::default();
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--envs" => {
                if let Some(v) = it.next() {
                    args.num_envs = v.parse().expect("invalid --envs");
                }
            }
            "--iters" => {
                if let Some(v) = it.next() {
                    args.iters = v.parse().expect("invalid --iters");
                }
            }
            "--steps-per-env" => {
                if let Some(v) = it.next() {
                    args.steps_per_env = v.parse().expect("invalid --steps-per-env");
                }
            }
            "--hidden" => {
                if let Some(v) = it.next() {
                    args.hidden_width = v.parse().expect("invalid --hidden");
                }
            }
            "--minibatch" => {
                if let Some(v) = it.next() {
                    args.minibatch_size = v.parse().expect("invalid --minibatch");
                }
            }
            "--out" => {
                if let Some(v) = it.next() {
                    args.out_path = PathBuf::from(v);
                }
            }
            "--resume" => {
                if let Some(v) = it.next() {
                    args.resume_path = Some(PathBuf::from(v));
                }
            }
            "--eval" => {
                if let Some(v) = it.next() {
                    args.eval_path = Some(PathBuf::from(v));
                }
            }
            "--stage" => {
                if let Some(v) = it.next() {
                    args.start_stage = Some(v.parse().expect("invalid --stage"));
                }
            }
            "--adapter" => {
                args.adapter_filter = it.next();
            }
            "--save-every" => {
                if let Some(v) = it.next() {
                    args.save_every = v.parse().expect("invalid --save-every");
                }
            }
            "--seed" => {
                if let Some(v) = it.next() {
                    args.seed = v.parse().expect("invalid --seed");
                }
            }
            "-h" | "--help" => {
                println!(
                    "dust-gpu-train — Pure-Rust + Vulkan (wgpu) GPU-Batched XPBD + PPO Trainer\n\
                     Works cross-GPU on AMD Radeon (RADV), NVIDIA RTX 5090 (Vulkan), Intel, Metal.\n\n\
                     Options:\n\
                       --envs <N>            Parallel GPU Hound worlds (default: 512; use 4096-8192 on RTX 5090!)\n\
                       --iters <N>           PPO iterations (default: 300)\n\
                       --steps-per-env <N>   Rollout horizon per env (default: 64)\n\
                       --hidden <N>          Hidden width (default: 256 -> [256, 128])\n\
                       --minibatch <N>       GPU PPO minibatch size (default: 2048)\n\
                       --out <PATH>          Output checkpoint (default: models/hound_latest.json)\n\
                       --resume <PATH>       Resume from existing checkpoint\n\
                       --stage <0|1|2>       Force starting curriculum stage\n\
                       --adapter <SUBSTR>    Select specific GPU adapter by name (e.g. '5090' or 'Radeon')\n\
                       --save-every <N>      Evaluate in real Rapier3D & save every N iters (default: 20)\n\
                       --seed <U64>          Random seed (default: 42)"
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("Unknown argument: {other} (use --help)");
                std::process::exit(1);
            }
        }
    }
    args
}

struct RapierEvalReport {
    vel_4leg: f32,
    catches_4leg: u32,
    vel_3leg: f32,
    flip_success_pct: f32,
    flip_avg_sec: f32,
    flip3_success_pct: f32,
    corner_escape_pct: f32,
    climb_success_pct: f32,
}

/// Sim-to-Sim live transfer evaluator: runs the GPU-trained policy directly inside
/// the REAL `rapier3d` game physics engine (`dust_sim::HoundEnv` + dedicated Rapier3D corner/climb drills)!
fn evaluate_in_rapier3d(ckpt: &PolicyCheckpoint) -> RapierEvalReport {
    use dust_sim::{
        AgentBody, ChunkCoord, HOUND_ACTION_REPEAT, HoundRig, PhysicsWorld, ProceduralWorld,
        StructureKind, WorldConfig,
    };
    use glam::{Quat, Vec3};

    let eval_cfg = CurriculumParams {
        stage: 2,
        terrain_roughness: 0.75,
        structures_per_chunk: 4,
        enable_parkour_landmarks: true,
        target_speed: 0.0,
        poke_probability: 0.0,
        sever_leg_prob: 0.0,
        random_orient_prob: 0.0,
    };

    let run_pursuit = |sever_leg: Option<usize>, seed: u64| -> (f32, u32) {
        let mut env = HoundEnv::new(seed, eval_cfg);
        env.set_fixed_command(1.0);
        let mut obs = env.reset_with_orientation(eval_cfg, SpawnOrientation::Upright, sever_leg);
        let mut vel_sum = 0.0_f32;
        let mut hits = 0u32;
        for _ in 0..220 {
            let act = ckpt.infer(&obs);
            let (next_obs, res) = env.step(&act);
            vel_sum += res.vel_toward;
            hits += res.targets_reached;
            obs = next_obs;
            if res.done {
                break;
            }
        }
        (vel_sum / env.step_count.max(1) as f32, hits)
    };

    let run_flip = |orient: SpawnOrientation, sever_leg: Option<usize>, seed: u64| -> (bool, f32) {
        let mut env = HoundEnv::new(seed, eval_cfg);
        env.set_fixed_command(1.0);
        let mut obs = env.reset_with_orientation(eval_cfg, orient, sever_leg);
        for step in 1..=140 {
            let act = ckpt.infer(&obs);
            let (next_obs, res) = env.step(&act);
            obs = next_obs;
            if res.recovered_flip {
                return (true, step as f32 * 0.05);
            }
        }
        (false, 7.0)
    };

    // Real Rapier3D 3-walled room corner-escape test (Hound starts facing deep into corner!)
    let run_corner = |corner_x: f32| -> bool {
        let mut physics = PhysicsWorld::new();
        let mut world = ProceduralWorld::generate(
            WorldConfig::training_patch(701, 0.0, 0, false),
            &mut physics,
        );
        let c = ChunkCoord { x: 0, z: 0 };
        let col = [0.5, 0.5, 0.5];
        let wh = 1.45;
        world.structures.place_box(
            &mut physics,
            c,
            StructureKind::BuildingWall,
            Vec3::new(0.0, wh, 3.0),
            Quat::IDENTITY,
            Vec3::new(3.2, wh, 0.3),
            col,
            f32::INFINITY,
        );
        world.structures.place_box(
            &mut physics,
            c,
            StructureKind::BuildingWall,
            Vec3::new(-3.0, wh, 0.0),
            Quat::IDENTITY,
            Vec3::new(0.3, wh, 3.2),
            col,
            f32::INFINITY,
        );
        world.structures.place_box(
            &mut physics,
            c,
            StructureKind::BuildingWall,
            Vec3::new(3.0, wh, 0.0),
            Quat::IDENTITY,
            Vec3::new(0.3, wh, 3.2),
            col,
            f32::INFINITY,
        );
        world.structures.place_box(
            &mut physics,
            c,
            StructureKind::BuildingWall,
            Vec3::new(-2.15, wh, -3.0),
            Quat::IDENTITY,
            Vec3::new(1.05, wh, 0.3),
            col,
            f32::INFINITY,
        );
        world.structures.place_box(
            &mut physics,
            c,
            StructureKind::BuildingWall,
            Vec3::new(2.15, wh, -3.0),
            Quat::IDENTITY,
            Vec3::new(1.05, wh, 0.3),
            col,
            f32::INFINITY,
        );
        physics.update_query_pipeline();

        // Face straight into the back corner (+Z, corner_x) while prey waits outside doorway (-Z)
        let dir = Vec3::new(corner_x, 0.0, 1.0).normalize();
        let yaw = (-dir.x).atan2(-dir.z);
        let mut rig = HoundRig::spawn(&mut physics, Vec3::new(corner_x * 1.6, 1.22, 1.6), yaw);
        let target = Vec3::new(0.0, 0.9, -7.5);
        for _ in 0..200 {
            let obs = rig.observe(&physics, target);
            let act = ckpt.infer(&obs);
            rig.apply_action(&mut physics, &act);
            for _ in 0..HOUND_ACTION_REPEAT {
                physics.step();
            }
            rig.advance_timers(0.05);
            let pos = rig.chassis_pos(&physics);
            if pos.z < -3.4 {
                return true; // Escaped the corner and cleared the doorway!
            }
        }
        false
    };

    // Real Rapier3D vertical pedestal jump/climb test (prey strictly on top of a tall pedestal!)
    let run_climb = |ped_h: f32| -> bool {
        let mut physics = PhysicsWorld::new();
        let mut world = ProceduralWorld::generate(
            WorldConfig::training_patch(702, 0.0, 0, false),
            &mut physics,
        );
        let c = ChunkCoord { x: 0, z: 0 };
        world.structures.place_box(
            &mut physics,
            c,
            StructureKind::LedgeStep,
            Vec3::new(0.0, ped_h * 0.5, -5.0),
            Quat::IDENTITY,
            Vec3::new(2.4, ped_h * 0.5, 2.4),
            [0.5, 0.5, 0.5],
            f32::INFINITY,
        );
        physics.update_query_pipeline();

        let mut rig = HoundRig::spawn(&mut physics, Vec3::new(0.0, 1.22, 0.0), 0.0);
        let target = Vec3::new(0.0, ped_h + 0.75, -5.0);
        for _ in 0..160 {
            let obs = rig.observe(&physics, target);
            let act = ckpt.infer(&obs);
            rig.apply_action(&mut physics, &act);
            for _ in 0..HOUND_ACTION_REPEAT {
                physics.step();
            }
            rig.advance_timers(0.05);
            let (pos, rot, _, _) = rig.chassis_state(&physics);
            let up_y = (rot * Vec3::Y).y;
            let dist_xz = Vec3::new(pos.x - target.x, 0.0, pos.z - target.z).length();
            if dist_xz < 2.4 && (pos.y - target.y).abs() < 1.05 && up_y > 0.3 {
                return true;
            }
        }
        false
    };

    let seeds = [9001u64, 9002, 9003, 9004];
    let res4: Vec<(f32, u32)> = seeds.par_iter().map(|&s| run_pursuit(None, s)).collect();
    let res3: Vec<(f32, u32)> = seeds
        .par_iter()
        .enumerate()
        .map(|(i, &s)| run_pursuit(Some(i % 4), s + 100))
        .collect();
    let flip_tests = [
        (SpawnOrientation::DroppedOnBack, 9201u64),
        (SpawnOrientation::DroppedOnBack, 9202u64),
        (SpawnOrientation::DroppedOnSide, 9203u64),
        (SpawnOrientation::DroppedOnSide, 9204u64),
    ];
    let res_flip: Vec<(bool, f32)> = flip_tests
        .par_iter()
        .map(|&(o, s)| run_flip(o, None, s))
        .collect();
    let flip3_tests = [
        (SpawnOrientation::DroppedOnBack, 0usize, 9301u64),
        (SpawnOrientation::DroppedOnSide, 1usize, 9302u64),
        (SpawnOrientation::DroppedOnBack, 2usize, 9303u64),
        (SpawnOrientation::DroppedOnSide, 3usize, 9304u64),
    ];
    let res_flip3: Vec<(bool, f32)> = flip3_tests
        .par_iter()
        .map(|&(o, leg, s)| run_flip(o, Some(leg), s))
        .collect();
    let res_corner: Vec<bool> = [-1.0_f32, 1.0_f32]
        .par_iter()
        .map(|&cx| run_corner(cx))
        .collect();
    let res_climb: Vec<bool> = [0.95_f32, 1.30_f32]
        .par_iter()
        .map(|&h| run_climb(h))
        .collect();

    let vel_4leg = res4.iter().map(|r| r.0).sum::<f32>() / seeds.len() as f32;
    let catches_4leg = res4.iter().map(|r| r.1).sum::<u32>();
    let vel_3leg = res3.iter().map(|r| r.0).sum::<f32>() / seeds.len() as f32;
    let flip_ok = res_flip.iter().filter(|r| r.0).count();
    let flip_success_pct = (flip_ok as f32 / flip_tests.len() as f32) * 100.0;
    let flip_avg_sec = if flip_ok > 0 {
        res_flip.iter().filter(|r| r.0).map(|r| r.1).sum::<f32>() / flip_ok as f32
    } else {
        7.0
    };
    let flip3_ok = res_flip3.iter().filter(|r| r.0).count();
    let flip3_success_pct = (flip3_ok as f32 / flip3_tests.len() as f32) * 100.0;
    let corner_escape_pct =
        (res_corner.iter().filter(|&&ok| ok).count() as f32 / res_corner.len() as f32) * 100.0;
    let climb_success_pct =
        (res_climb.iter().filter(|&&ok| ok).count() as f32 / res_climb.len() as f32) * 100.0;

    RapierEvalReport {
        vel_4leg,
        catches_4leg,
        vel_3leg,
        flip_success_pct,
        flip_avg_sec,
        flip3_success_pct,
        corner_escape_pct,
        climb_success_pct,
    }
}

fn run_diagnostics(path: &PathBuf) {
    use dust_sim::{HOUND_ACTION_REPEAT, PlayerInput, SimWorld, WorldConfig};
    let ckpt = PolicyCheckpoint::load(path).expect("failed to load checkpoint");
    println!(
        "=== DIAGNOSTIC: {} (iter={}, steps={}, stage={}, ret={:.1}) ===",
        path.display(),
        ckpt.iteration,
        ckpt.total_steps,
        ckpt.curriculum_stage,
        ckpt.mean_return
    );
    let stds: Vec<f32> = ckpt.actor_critic.log_std.iter().map(|&l| l.exp()).collect();
    println!("  policy std: {:0.2?}", stds);

    // 1. Flat Stage 0 Rapier3D eval
    let flat_cfg = CurriculumParams::for_stage(0);
    let mut flat_vels = Vec::new();
    for s in [9001u64, 9002, 9003, 9004] {
        let mut env = HoundEnv::new(s, flat_cfg);
        env.set_fixed_command(1.0);
        let mut obs = env.reset_with_orientation(flat_cfg, SpawnOrientation::Upright, None);
        let mut vsum = 0.0_f32;
        for _ in 0..200 {
            let act = ckpt.infer(&obs);
            let (nobs, r) = env.step(&act);
            vsum += r.vel_toward;
            obs = nobs;
            if r.done {
                break;
            }
        }
        flat_vels.push(vsum / env.step_count.max(1) as f32);
    }
    println!(
        "  Rapier3D Stage-0 Flat: avg={:.2} m/s ({:.2?})",
        flat_vels.iter().sum::<f32>() / flat_vels.len() as f32,
        flat_vels
    );

    // 2. Full Stage 2 Rapier3D eval
    let ev = evaluate_in_rapier3d(&ckpt);
    println!(
        "  Rapier3D Stage-2 Full: 4-leg={:.2} m/s (hits={}) | 3-leg={:.2} m/s | flip4={:.0}% ({:.1}s) | flip3={:.0}% | corner={:.0}% | climb={:.0}%",
        ev.vel_4leg,
        ev.catches_4leg,
        ev.vel_3leg,
        ev.flip_success_pct,
        ev.flip_avg_sec,
        ev.flip3_success_pct,
        ev.corner_escape_pct,
        ev.climb_success_pct,
    );

    // 3. Exact dust-client SimWorld playback (10 seconds = 600 ticks, WITH 4 Hz Layer 2 tactics!)
    let tactics_ckpt = PolicyCheckpoint::load("models/hound_tactics.json")
        .ok()
        .filter(|c| {
            c.obs_dim == dust_sim::TACTICS_OBS_DIM && c.act_dim == dust_sim::TACTICS_ACT_DIM
        });
    let mut sim = SimWorld::new(WorldConfig::default());
    let input = PlayerInput::default();
    let mut cached = vec![vec![0.0; HOUND_ACT_DIM]];
    println!(
        "  SimWorld (exact dust-client startup, tactics={}, player at {:?}, hound at (0, _, -4)):",
        if tactics_ckpt.is_some() {
            "RL"
        } else {
            "Heuristic"
        },
        sim.player.position
    );
    let mut last_obs = vec![0.0; HOUND_OBS_DIM];
    let mut min_foot_rel = f32::INFINITY;
    let mut sunken_ticks = 0u32;
    let mut max_pitch_deg = 0.0_f32;
    for tick in 0..600 {
        if tick % 15 == 0 {
            if let Some(ref tc) = tactics_ckpt {
                let tobs = sim.observe_tactics();
                if !tobs.is_empty() {
                    let tacts: Vec<(usize, Vec<f32>)> =
                        tobs.iter().map(|(i, o)| (*i, tc.infer(o))).collect();
                    sim.apply_tactics_actions(&tacts);
                }
            } else {
                sim.apply_heuristic_tactics();
            }
        }
        if tick % HOUND_ACTION_REPEAT == 0 {
            let obs_all = sim.observe_hounds();
            last_obs = obs_all[0].clone();
            cached = obs_all.iter().map(|o| ckpt.infer(o)).collect();
            sim.apply_hound_actions(&cached);
        }
        sim.step(&input);
        let h = &sim.hounds[0];
        let tips = h.foot_tip_positions(&sim.physics);
        let mut tick_min = f32::INFINITY;
        for tip in tips {
            let rel = tip.y - sim.world.sampler.height_at(tip.x, tip.z);
            tick_min = tick_min.min(rel);
        }
        min_foot_rel = min_foot_rel.min(tick_min);
        if tick_min < -0.05 {
            sunken_ticks += 1;
        }
        let (_, rot, _, _) = h.chassis_state(&sim.physics);
        let fwd_y = (rot * glam::Vec3::NEG_Z).y;
        let pitch_deg = fwd_y.clamp(-1.0, 1.0).asin().to_degrees();
        max_pitch_deg = max_pitch_deg.max(pitch_deg);

        if (tick < 60 && tick % 15 == 14) || tick % 60 == 59 {
            let (pos, rot, vel, _) = h.chassis_state(&sim.physics);
            let gy = h.ground_height_under_chassis(&sim.physics);
            let up_y = (rot * glam::Vec3::Y).y;
            let dist = pos.distance(sim.player.position);
            let spd = glam::Vec3::new(vel.x, 0.0, vel.z).length();
            let act_rms = (cached[0].iter().map(|a| a * a).sum::<f32>() / 12.0).sqrt();
            let mode_lbl = sim.brains[0].mode.short_label();
            let cmd_spd = sim.brains[0].current_cmd.desired_speed;
            println!(
                "    t={:>4.2}s [{} cmd={:.2}]: pos=({:+.2},{:+.2},{:+.2}) clr={:.2}m pitch={:+.0}deg up_y={:+.2} spd={:.2}m/s dist={:.2}m act_rms={:.2}",
                (tick + 1) as f32 / 60.0,
                mode_lbl,
                cmd_spd,
                pos.x,
                pos.y,
                pos.z,
                pos.y - gy,
                pitch_deg,
                up_y,
                spd,
                dist,
                act_rms,
            );
        }
    }
    println!(
        "  SimWorld Foot/Pitch Summary: min_foot_vs_terrain={:+.3}m | sunken_ticks(< -5cm)={}/600 | max_nose_up_pitch={:+.1}deg | last_min_ray={:.2}",
        min_foot_rel,
        sunken_ticks,
        max_pitch_deg,
        last_obs[53..60].iter().copied().fold(1.0_f32, f32::min),
    );
}

fn main() {
    let args = parse_args();
    if let Some(ref eval_p) = args.eval_path {
        run_diagnostics(eval_p);
        return;
    }
    let mut main_rng = StdRng::seed_from_u64(args.seed);

    let ctx = Arc::new(
        GpuContext::new(args.adapter_filter.as_deref()).expect("failed to initialize Vulkan GPU"),
    );

    let (ac, obs_norm, mut total_steps, start_iter, mut stage) =
        if let Some(ref resume) = args.resume_path {
            let ckpt = PolicyCheckpoint::load(resume).expect("failed to load resume checkpoint");
            assert_eq!(ckpt.obs_dim, HOUND_OBS_DIM, "obs_dim mismatch");
            assert_eq!(ckpt.act_dim, HOUND_ACT_DIM, "act_dim mismatch");
            println!(
                "[dust-gpu-train] Resumed {} (iter={}, steps={}, stage={}, mean_ret={:.1})",
                resume.display(),
                ckpt.iteration,
                ckpt.total_steps,
                ckpt.curriculum_stage,
                ckpt.mean_return
            );
            let mut ac = ckpt.actor_critic;
            for ls in &mut ac.log_std {
                *ls = ls.clamp(-2.2, -0.30);
            }
            (
                ac,
                ckpt.obs_norm,
                ckpt.total_steps,
                ckpt.iteration,
                args.start_stage.unwrap_or(ckpt.curriculum_stage),
            )
        } else {
            let h2 = (args.hidden_width / 2).max(128);
            let mut ac = ActorCritic::new(
                HOUND_OBS_DIM,
                HOUND_ACT_DIM,
                &[args.hidden_width, h2],
                &mut main_rng,
            );
            for leg in 0..4 {
                ac.log_std[leg * 3] = -1.20; // std ~0.30 on wide +-126 deg hip roll -> stable stride + full kip-up ROM!
                ac.log_std[leg * 3 + 1] = -0.65; // std ~0.52 on +-95 deg hip pitch
                ac.log_std[leg * 3 + 2] = -0.65; // std ~0.52 on +-83 deg knee pitch
            }
            let norm = RunningNorm::new(HOUND_OBS_DIM);
            (ac, norm, 0u64, 0u64, args.start_stage.unwrap_or(0))
        };

    let mut curriculum = CurriculumParams::for_stage(stage);

    let ppo_cfg = PpoConfig {
        learning_rate: 3.5e-4,
        gamma: 0.99,
        gae_lambda: 0.95,
        clip_eps: 0.2,
        value_coef: 0.5,
        entropy_coef: 0.0004, // Low entropy bonus prevents clamped-action std explosion!
        max_grad_norm: 0.5,
        epochs: 4,
        minibatch_size: args.minibatch_size,
        target_kl: None,
        symmetry: None,
    };

    let mut trainer = GpuPpoTrainer::new(
        ctx.clone(),
        &ac,
        &obs_norm,
        args.num_envs,
        args.steps_per_env,
        ppo_cfg,
    );

    let arena_pool = ArenaPoolData::generate(
        args.seed as u32,
        curriculum.terrain_roughness,
        curriculum.structures_per_chunk,
        curriculum.enable_parkour_landmarks,
    );
    let mut gpu_sim = GpuHoundSim::new(ctx.clone(), args.num_envs, &arena_pool);
    let step_bg0 = gpu_sim.make_step_bind_group(&trainer.phys_act_buf, &trainer.buf_rew_done);
    gpu_sim.init_all(&step_bg0, curriculum, args.seed as u32 ^ 0xA5A5, 0, 0);
    gpu_sim.zero_stats();

    println!(
        "[dust-gpu-train] GPU: {} ({}) | envs={} | horizon={} | mb={} | params={} | out={}",
        ctx.adapter_name,
        ctx.backend_name,
        args.num_envs,
        args.steps_per_env,
        trainer.mb_size,
        ac.param_count(),
        args.out_path.display()
    );
    println!(
        "{:>5} | {:>10} | {:>7} | {:>3} | {:>7} | {:>5} | {:>6} | {:>6} | {:>5} | {:>4} | {:>6}",
        "iter", "steps", "sps", "stg", "ep_ret", "up%", "vel", "closed", "hits", "kip", "kl"
    );
    println!("{}", "-".repeat(95));

    let best_path = args.out_path.with_file_name("hound_best.json");
    let mut best_rapier_score = if best_path.exists() {
        PolicyCheckpoint::load(&best_path)
            .ok()
            .filter(|c| c.obs_dim == HOUND_OBS_DIM && c.act_dim == HOUND_ACT_DIM)
            .map(|c| {
                let ev = evaluate_in_rapier3d(&c);
                let s = ev.vel_4leg
                    + 0.75 * ev.vel_3leg
                    + 1.6 * (ev.flip_success_pct / 100.0)
                    + 0.25 * ev.catches_4leg as f32;
                println!(
                    "[dust-gpu-train] Existing best baseline ({}): 4-leg={:.2} m/s (hits={}) | 3-leg={:.2} m/s | flip-up={:.0}% ({:.1}s)",
                    best_path.display(),
                    ev.vel_4leg,
                    ev.catches_4leg,
                    ev.vel_3leg,
                    ev.flip_success_pct,
                    ev.flip_avg_sec
                );
                s
            })
            .unwrap_or(f32::NEG_INFINITY)
    } else {
        f32::NEG_INFINITY
    };
    let mut stage_iters = 0usize;
    let mut last_mean_ret = 0.0_f32;
    let mut last_mean_vel = 0.0_f32;
    let mut last_up_pct = 0.0_f32;
    let mut last_closed = 0.0_f32;
    let mut adaptive_lr_scale = 1.0_f32;

    for iter_offset in 1..=args.iters {
        let iter_num = start_iter + iter_offset as u64;
        stage_iters += 1;
        let t0 = Instant::now();

        // 1. Entire rollout (horizon steps x num_envs) runs 100% on Vulkan GPU (zero CPU readbacks!)
        for step in 0..args.steps_per_env {
            let step_seed = (iter_num as u32)
                .wrapping_mul(2654435761)
                .wrapping_add(step as u32 * 97 + 1);
            gpu_sim.update_step_params(curriculum, step, step_seed, true);

            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rollout-step"),
                });
            trainer.encode_rollout_step(&mut encoder, &gpu_sim.raw_obs_buf, step, step_seed, true);
            gpu_sim.encode_step(&mut encoder, &step_bg0);
            ctx.queue.submit(std::iter::once(encoder.finish()));
        }

        // 2. Full GAE + multi-epoch minibatch PPO update 100% on Vulkan GPU!
        //    Isaac-Gym-style adaptive KL learning-rate controller works identically at 512 or 8192 envs.
        let approx_kl =
            trainer.update_on_gpu(&gpu_sim.raw_obs_buf, adaptive_lr_scale, &mut main_rng);
        if approx_kl > 0.018 {
            adaptive_lr_scale = (adaptive_lr_scale * 0.85).max(0.15);
        } else if approx_kl < 0.006 {
            adaptive_lr_scale = (adaptive_lr_scale * 1.15).min(2.5);
        }

        let batch_steps = (args.num_envs * args.steps_per_env) as u64;
        total_steps += batch_steps;
        let elapsed = t0.elapsed().as_secs_f32().max(1e-4);
        let sps = batch_steps as f32 / elapsed;

        let stats = gpu_sim.read_and_reset_stats();
        if stats.episodes > 0 {
            last_mean_ret = stats.mean_ret;
            last_mean_vel = stats.mean_vel;
            last_up_pct = stats.mean_up_pct;
            last_closed = stats.mean_closed;
        }

        println!(
            "{:>5} | {:>10} | {:>7.0} | {:>3} | {:>7.1} | {:>4.0}% | {:>6.2} | {:>6.2} | {:>5} | {:>4} | {:>6.4}",
            iter_num,
            total_steps,
            sps,
            stage,
            last_mean_ret,
            last_up_pct,
            last_mean_vel,
            last_closed,
            stats.total_hits,
            stats.total_flips,
            approx_kl
        );

        // Smooth 4-stage auto-curriculum (high-speed gallop & turn -> rough parkour -> flip/3-leg -> apex predator!)
        if stage == 0 && ((last_mean_vel >= 2.60 && stage_iters >= 45) || stage_iters >= 130) {
            stage = 1;
            stage_iters = 0;
            curriculum = CurriculumParams::for_stage(stage);
            let pool = ArenaPoolData::generate(
                args.seed as u32 ^ 0x1111,
                curriculum.terrain_roughness,
                curriculum.structures_per_chunk,
                curriculum.enable_parkour_landmarks,
            );
            gpu_sim.replace_arenas(&pool);
            gpu_sim.init_all(&step_bg0, curriculum, (iter_num as u32) ^ 0x3333, 0, 0);
            println!(
                "  >>> Promoted to Stage 1 (rocky terrain + ruined buildings + stepped ledges + moving prey!)"
            );
        } else if stage == 1 && ((last_mean_vel >= 2.10 && stage_iters >= 55) || stage_iters >= 150)
        {
            stage = 2;
            stage_iters = 0;
            curriculum = CurriculumParams::for_stage(stage);
            let pool = ArenaPoolData::generate(
                args.seed as u32 ^ 0x2222,
                curriculum.terrain_roughness,
                curriculum.structures_per_chunk,
                curriculum.enable_parkour_landmarks,
            );
            gpu_sim.replace_arenas(&pool);
            gpu_sim.init_all(&step_bg0, curriculum, (iter_num as u32) ^ 0x5555, 0, 0);
            println!(
                "  >>> Promoted to Stage 2 (+25% random-orientation flip drops + 25% 3-leg battle-damage drills!)"
            );
        } else if stage == 2 && ((last_mean_vel >= 1.60 && stage_iters >= 65) || stage_iters >= 160)
        {
            stage = 3;
            stage_iters = 0;
            curriculum = CurriculumParams::for_stage(stage);
            let pool = ArenaPoolData::generate(
                args.seed as u32 ^ 0x3333,
                curriculum.terrain_roughness,
                curriculum.structures_per_chunk,
                curriculum.enable_parkour_landmarks,
            );
            gpu_sim.replace_arenas(&pool);
            gpu_sim.init_all(&step_bg0, curriculum, (iter_num as u32) ^ 0x7777, 0, 0);
            println!(
                "  >>> Promoted to Stage 3 (full brutal wasteland + agile prey + gunfire + 32% air-drops + 32% 3-leg!)"
            );
        }

        // Periodic download + REAL Rapier3D 4-seed sim-to-sim transfer verification!
        if iter_offset % args.save_every == 0 || iter_offset == args.iters {
            let ckpt = trainer.download_checkpoint(total_steps, iter_num, stage, last_mean_ret);
            let ev = evaluate_in_rapier3d(&ckpt);
            let mean_std = ckpt
                .actor_critic
                .log_std
                .iter()
                .map(|&l| l.exp())
                .sum::<f32>()
                / ckpt.act_dim as f32;
            let score = ev.vel_4leg
                + 1.0 * ev.vel_3leg
                + 1.6 * (ev.flip_success_pct / 100.0)
                + 1.6 * (ev.flip3_success_pct / 100.0)
                + 1.2 * (ev.corner_escape_pct / 100.0)
                + 1.4 * (ev.climb_success_pct / 100.0)
                + 0.25 * ev.catches_4leg as f32;
            let is_best = score > best_rapier_score;
            if is_best {
                best_rapier_score = score;
            }
            println!(
                "  [EVAL Rapier3D Transfer] 4-leg={:.2} m/s (hits={}) | 3-leg={:.2} m/s | flip4={:.0}% ({:.1}s) | flip3={:.0}% | corner={:.0}% | climb={:.0}% | std={:.2}{}",
                ev.vel_4leg,
                ev.catches_4leg,
                ev.vel_3leg,
                ev.flip_success_pct,
                ev.flip_avg_sec,
                ev.flip3_success_pct,
                ev.corner_escape_pct,
                ev.climb_success_pct,
                mean_std,
                if is_best { "  ★ NEW BEST" } else { "" }
            );
            if let Err(e) = ckpt.save_atomic(&args.out_path) {
                eprintln!("[dust-gpu-train] Warning: failed to save latest checkpoint: {e}");
            }
            if is_best {
                let _ = ckpt.save_atomic(&best_path);
            }
        }
    }

    println!(
        "[dust-gpu-train] Vulkan GPU training complete! Latest: {} | Best (Rapier3D-verified): {}",
        args.out_path.display(),
        best_path.display()
    );
}
