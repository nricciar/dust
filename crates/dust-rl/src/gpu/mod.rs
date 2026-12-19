use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use rand::Rng;
use rand::seq::SliceRandom;
use wgpu::util::DeviceExt;

use crate::checkpoint::PolicyCheckpoint;
use crate::nn::{Linear, Mlp};
use crate::norm::RunningNorm;
use crate::ppo::{ActorCritic, PpoConfig};

/// Shared headless Vulkan (`wgpu`) compute context working across AMD, NVIDIA, Intel, and Apple GPUs.
pub struct GpuContext {
    pub adapter_name: String,
    pub backend_name: String,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
}

impl GpuContext {
    pub fn new(adapter_filter: Option<&str>) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
            ..Default::default()
        });

        let adapter = if let Some(substr) = adapter_filter {
            let low = substr.to_lowercase();
            instance
                .enumerate_adapters(wgpu::Backends::all())
                .into_iter()
                .find(|a| a.get_info().name.to_lowercase().contains(&low))
                .ok_or_else(|| format!("no GPU adapter matching '{substr}'"))?
        } else {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
            .ok_or_else(|| "no compatible Vulkan/GPU adapter found".to_string())?
        };

        let info = adapter.get_info();
        let limits = adapter.limits();
        let mut req_limits = wgpu::Limits::default();
        req_limits.max_storage_buffers_per_shader_stage =
            limits.max_storage_buffers_per_shader_stage.min(16);
        req_limits.max_storage_buffer_binding_size = limits
            .max_storage_buffer_binding_size
            .min(512 * 1024 * 1024);
        req_limits.max_buffer_size = limits.max_buffer_size.min(512 * 1024 * 1024);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("dust-gpu-compute"),
                required_features: wgpu::Features::empty(),
                required_limits: req_limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("failed to create wgpu compute device: {e}"))?;

        Ok(Self {
            adapter_name: info.name,
            backend_name: format!("{:?}", info.backend),
            device: Arc::new(device),
            queue: Arc::new(queue),
        })
    }

    pub fn create_storage_f32(&self, label: &str, data: &[f32]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
    }

    pub fn create_storage_zeros(&self, label: &str, len_bytes: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: len_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn create_uniform<T: Pod>(&self, label: &str, val: &T) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(val),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
    }

    /// Synchronously read a storage buffer of `f32`s back to host CPU (used for checkpoints/tests).
    pub fn read_f32_buffer(&self, src: &wgpu::Buffer, count: usize) -> Vec<f32> {
        let size = (count * std::mem::size_of::<f32>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-staging"),
            size: size.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback-enc"),
            });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, size);
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..size);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().expect("buffer map failed");

        let data = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        out
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormParams {
    num_rows: u32,
    dim: u32,
    clip_val: f32,
    update_stats: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LinearParams {
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    act_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SampleParams {
    num_envs: u32,
    obs_dim: u32,
    act_dim: u32,
    step_idx: u32,
    rng_seed: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GaeParams {
    num_envs: u32,
    horizon: u32,
    gamma: f32,
    gae_lambda: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GatherParams {
    mb_size: u32,
    obs_dim: u32,
    act_dim: u32,
    perm_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PpoLossParams {
    mb_size: u32,
    act_dim: u32,
    clip_eps: f32,
    value_coef: f32,
    entropy_coef: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReduceParams {
    len: u32,
    slot_idx: u32,
    max_grad_norm: f32,
    num_slots: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AdamParams {
    len: u32,
    clip_slot: u32,
    lr: f32,
    bc1: f32,
    bc2: f32,
    clamp_min: f32,
    clamp_max: f32,
    do_clamp: u32,
}

struct GpuLinearLayer {
    in_dim: usize,
    out_dim: usize,
    is_hidden: bool,
    w: wgpu::Buffer,
    b: wgpu::Buffer,
    dw: wgpu::Buffer,
    db: wgpu::Buffer,
    mw: wgpu::Buffer,
    vw: wgpu::Buffer,
    mb: wgpu::Buffer,
    vb: wgpu::Buffer,
    /// Forward activation buffer sized for `max(num_envs, mb_size) * out_dim`
    act_buf: wgpu::Buffer,
    /// Backprop gradient wrt layer output `dY` sized for `mb_size * out_dim`
    dy_buf: wgpu::Buffer,
}

impl GpuLinearLayer {
    fn from_cpu(
        ctx: &GpuContext,
        layer: &Linear,
        is_hidden: bool,
        max_batch: usize,
        mb_size: usize,
        tag: &str,
    ) -> Self {
        let w_bytes = (layer.weights.len() * 4) as u64;
        let b_bytes = (layer.bias.len() * 4) as u64;
        Self {
            in_dim: layer.in_dim,
            out_dim: layer.out_dim,
            is_hidden,
            w: ctx.create_storage_f32(&format!("{tag}-w"), &layer.weights),
            b: ctx.create_storage_f32(&format!("{tag}-b"), &layer.bias),
            dw: ctx.create_storage_zeros(&format!("{tag}-dw"), w_bytes),
            db: ctx.create_storage_zeros(&format!("{tag}-db"), b_bytes),
            mw: ctx.create_storage_zeros(&format!("{tag}-mw"), w_bytes),
            vw: ctx.create_storage_zeros(&format!("{tag}-vw"), w_bytes),
            mb: ctx.create_storage_zeros(&format!("{tag}-mb"), b_bytes),
            vb: ctx.create_storage_zeros(&format!("{tag}-vb"), b_bytes),
            act_buf: ctx.create_storage_zeros(
                &format!("{tag}-act"),
                (max_batch * layer.out_dim * 4) as u64,
            ),
            dy_buf: ctx
                .create_storage_zeros(&format!("{tag}-dy"), (mb_size * layer.out_dim * 4) as u64),
        }
    }

    fn download_to_cpu(&self, ctx: &GpuContext) -> Linear {
        Linear {
            in_dim: self.in_dim,
            out_dim: self.out_dim,
            weights: ctx.read_f32_buffer(&self.w, self.in_dim * self.out_dim),
            bias: ctx.read_f32_buffer(&self.b, self.out_dim),
        }
    }
}

struct GpuMlp {
    layers: Vec<GpuLinearLayer>,
    /// Scratch buffer for `dX` into layer 0 (unused by optimizer, needed by backward pass)
    dx_input_scratch: wgpu::Buffer,
}

impl GpuMlp {
    fn from_cpu(ctx: &GpuContext, mlp: &Mlp, max_batch: usize, mb_size: usize, tag: &str) -> Self {
        let num = mlp.layers.len();
        let layers = mlp
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                GpuLinearLayer::from_cpu(
                    ctx,
                    l,
                    i + 1 < num,
                    max_batch,
                    mb_size,
                    &format!("{tag}-l{i}"),
                )
            })
            .collect();
        let in_dim = mlp.in_dim();
        Self {
            layers,
            dx_input_scratch: ctx
                .create_storage_zeros(&format!("{tag}-dx0"), (mb_size * in_dim * 4) as u64),
        }
    }

    fn output_buf(&self) -> &wgpu::Buffer {
        &self.layers.last().unwrap().act_buf
    }

    fn download_to_cpu(&self, ctx: &GpuContext) -> Mlp {
        Mlp {
            layers: self.layers.iter().map(|l| l.download_to_cpu(ctx)).collect(),
        }
    }
}

/// Complete Vulkan (`wgpu`) Compute PPO Trainer:
/// Holds Actor/Critic weights, RunningNorm, RolloutBuffer, and Adam state entirely in VRAM.
pub struct GpuPpoTrainer {
    pub ctx: Arc<GpuContext>,
    pub num_envs: usize,
    pub horizon: usize,
    pub obs_dim: usize,
    pub act_dim: usize,
    pub mb_size: usize,
    pub config: PpoConfig,

    // Compute pipelines
    p_norm_apply: wgpu::ComputePipeline,
    p_norm_commit: wgpu::ComputePipeline,
    p_lin_fwd: wgpu::ComputePipeline,
    p_sample: wgpu::ComputePipeline,
    p_extract_act: wgpu::ComputePipeline,
    p_gae: wgpu::ComputePipeline,
    p_gather_obs: wgpu::ComputePipeline,
    p_gather_scalars: wgpu::ComputePipeline,
    p_norm_adv: wgpu::ComputePipeline,
    p_ppo_grad: wgpu::ComputePipeline,
    p_reduce_ls: wgpu::ComputePipeline,
    p_lin_bdx: wgpu::ComputePipeline,
    p_lin_bdw: wgpu::ComputePipeline,
    p_lin_bdb: wgpu::ComputePipeline,
    p_red_norm: wgpu::ComputePipeline,
    p_clip_scale: wgpu::ComputePipeline,
    p_adam: wgpu::ComputePipeline,

    // RunningNorm buffers
    norm_mean: wgpu::Buffer,
    norm_m2: wgpu::Buffer,
    norm_count: wgpu::Buffer,
    norm_obs_scratch: wgpu::Buffer,

    // Networks & log_std
    actor: GpuMlp,
    critic: GpuMlp,
    log_std: wgpu::Buffer,
    d_log_std: wgpu::Buffer,
    m_log_std: wgpu::Buffer,
    v_log_std: wgpu::Buffer,

    // Rollout buffers in VRAM
    pub buf_obs: wgpu::Buffer,
    pub buf_act: wgpu::Buffer,
    pub buf_lp_val: wgpu::Buffer,
    pub buf_rew_done: wgpu::Buffer, // Written by GPU physics shader: [slot*2 + 0]=rew, [+1]=done
    pub buf_adv: wgpu::Buffer,
    pub buf_ret: wgpu::Buffer,
    pub phys_act_buf: wgpu::Buffer, // [num_envs * act_dim] clamped actions read by physics

    // Minibatch scratch buffers
    perm_buf: wgpu::Buffer,
    mb_obs: wgpu::Buffer,
    mb_act: wgpu::Buffer,
    mb_scalars: wgpu::Buffer,
    ppo_d_val_and_ls: wgpu::Buffer,

    // Separate Actor & Critic grad-norm clip slots
    actor_clip_slots: wgpu::Buffer,
    critic_clip_slots: wgpu::Buffer,
    actor_adam_step: u64,
    critic_adam_step: u64,
}

impl GpuPpoTrainer {
    pub fn new(
        ctx: Arc<GpuContext>,
        ac: &ActorCritic,
        obs_norm: &RunningNorm,
        num_envs: usize,
        horizon: usize,
        config: PpoConfig,
    ) -> Self {
        let obs_dim = ac.obs_dim();
        let act_dim = ac.act_dim();
        let total = num_envs * horizon;
        let mb_size = config.minibatch_size.min(total).max(1);
        let max_batch = num_envs.max(mb_size);

        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("dust-rl-nn-wgsl"),
                source: wgpu::ShaderSource::Wgsl(include_str!("nn.wgsl").into()),
            });

        let make_pipe = |entry: &str| {
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };

        let p_norm_apply = make_pipe("norm_update_and_apply");
        let p_norm_commit = make_pipe("norm_commit_count");
        let p_lin_fwd = make_pipe("linear_forward");
        let p_sample = make_pipe("sample_actions_and_store");
        let p_extract_act = make_pipe("extract_clamped_actions");
        let p_gae = make_pipe("compute_gae");
        let p_gather_obs = make_pipe("gather_mb_obs");
        let p_gather_scalars = make_pipe("gather_mb_scalars_and_act");
        let p_norm_adv = make_pipe("normalize_mb_adv");
        let p_ppo_grad = make_pipe("ppo_loss_grad");
        let p_reduce_ls = make_pipe("reduce_log_std_grad");
        let p_lin_bdx = make_pipe("linear_backward_dx");
        let p_lin_bdw = make_pipe("linear_backward_dw");
        let p_lin_bdb = make_pipe("linear_backward_db");
        let p_red_norm = make_pipe("reduce_grad_norm_sq");
        let p_clip_scale = make_pipe("compute_clip_scale");
        let p_adam = make_pipe("adam_step");

        let mean_f32: Vec<f32> = obs_norm.mean.iter().map(|&v| v as f32).collect();
        let m2_f32: Vec<f32> = obs_norm.m2.iter().map(|&v| v as f32).collect();
        let count_f32 = vec![obs_norm.count as f32, obs_norm.count as f32];

        let norm_mean = ctx.create_storage_f32("norm-mean", &mean_f32);
        let norm_m2 = ctx.create_storage_f32("norm-m2", &m2_f32);
        let norm_count = ctx.create_storage_f32("norm-count", &count_f32);
        let norm_obs_scratch =
            ctx.create_storage_zeros("norm-obs-scratch", (num_envs * obs_dim * 4) as u64);

        let actor = GpuMlp::from_cpu(&ctx, &ac.actor, max_batch, mb_size, "actor");
        let critic = GpuMlp::from_cpu(&ctx, &ac.critic, max_batch, mb_size, "critic");

        let ls_bytes = (act_dim * 4) as u64;
        let log_std = ctx.create_storage_f32("log-std", &ac.log_std);
        let d_log_std = ctx.create_storage_zeros("d-log-std", ls_bytes);
        let m_log_std = ctx.create_storage_zeros("m-log-std", ls_bytes);
        let v_log_std = ctx.create_storage_zeros("v-log-std", ls_bytes);

        let buf_obs = ctx.create_storage_zeros("buf-obs", (total * obs_dim * 4) as u64);
        let buf_act = ctx.create_storage_zeros("buf-act", (total * act_dim * 4) as u64);
        let buf_lp_val = ctx.create_storage_zeros("buf-lp-val", (total * 2 * 4) as u64);
        let buf_rew_done = ctx.create_storage_zeros("buf-rew-done", (total * 2 * 4) as u64);
        let buf_adv = ctx.create_storage_zeros("buf-adv", (total * 4) as u64);
        let buf_ret = ctx.create_storage_zeros("buf-ret", (total * 4) as u64);
        let phys_act_buf = ctx.create_storage_zeros("phys-act", (num_envs * act_dim * 4) as u64);

        let perm_buf = ctx.create_storage_zeros("perm", (total * 4) as u64);
        let mb_obs = ctx.create_storage_zeros("mb-obs", (mb_size * obs_dim * 4) as u64);
        let mb_act = ctx.create_storage_zeros("mb-act", (mb_size * act_dim * 4) as u64);
        let mb_scalars = ctx.create_storage_zeros("mb-scalars", (mb_size * 4 * 4) as u64);
        let ppo_d_val_and_ls =
            ctx.create_storage_zeros("ppo-d-val-ls", (mb_size * (2 + act_dim) * 4) as u64);

        let actor_slots = actor.layers.len() * 2 + 1;
        let critic_slots = critic.layers.len() * 2;
        let actor_clip_slots =
            ctx.create_storage_zeros("actor-clip", ((actor_slots + 1) * 4) as u64);
        let critic_clip_slots =
            ctx.create_storage_zeros("critic-clip", ((critic_slots + 1) * 4) as u64);

        Self {
            ctx,
            num_envs,
            horizon,
            obs_dim,
            act_dim,
            mb_size,
            config,
            p_norm_apply,
            p_norm_commit,
            p_lin_fwd,
            p_sample,
            p_extract_act,
            p_gae,
            p_gather_obs,
            p_gather_scalars,
            p_norm_adv,
            p_ppo_grad,
            p_reduce_ls,
            p_lin_bdx,
            p_lin_bdw,
            p_lin_bdb,
            p_red_norm,
            p_clip_scale,
            p_adam,
            norm_mean,
            norm_m2,
            norm_count,
            norm_obs_scratch,
            actor,
            critic,
            log_std,
            d_log_std,
            m_log_std,
            v_log_std,
            buf_obs,
            buf_act,
            buf_lp_val,
            buf_rew_done,
            buf_adv,
            buf_ret,
            phys_act_buf,
            perm_buf,
            mb_obs,
            mb_act,
            mb_scalars,
            ppo_d_val_and_ls,
            actor_clip_slots,
            critic_clip_slots,
            actor_adam_step: 0,
            critic_adam_step: 0,
        }
    }

    fn encode_normalize(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        raw_obs: &wgpu::Buffer,
        update_stats: bool,
    ) {
        let u = self.ctx.create_uniform(
            "norm-u",
            &NormParams {
                num_rows: self.num_envs as u32,
                dim: self.obs_dim as u32,
                clip_val: 10.0,
                update_stats: u32::from(update_stats),
            },
        );
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("norm-bg"),
                layout: &self.p_norm_apply.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: raw_obs.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.norm_mean.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.norm_m2.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.norm_count.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.norm_obs_scratch.as_entire_binding(),
                    },
                ],
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.p_norm_apply);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(self.obs_dim as u32, 1, 1);
        }
        if update_stats {
            let bg_c = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("norm-commit-bg"),
                    layout: &self.p_norm_commit.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.norm_count.as_entire_binding(),
                        },
                    ],
                });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.p_norm_commit);
            pass.set_bind_group(0, &bg_c, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
    }

    fn encode_mlp_forward(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        mlp: &GpuMlp,
        input_buf: &wgpu::Buffer,
        batch: usize,
    ) {
        let mut cur_x = input_buf;
        for layer in &mlp.layers {
            let u = self.ctx.create_uniform(
                "lin-fwd-u",
                &LinearParams {
                    batch: batch as u32,
                    in_dim: layer.in_dim as u32,
                    out_dim: layer.out_dim as u32,
                    act_mode: u32::from(layer.is_hidden),
                },
            );
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("lin-fwd-bg"),
                    layout: &self.p_lin_fwd.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: cur_x.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: layer.w.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: layer.b.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: layer.act_buf.as_entire_binding(),
                        },
                    ],
                });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.p_lin_fwd);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(
                (layer.out_dim as u32).div_ceil(16),
                (batch as u32).div_ceil(16),
                1,
            );
            cur_x = &layer.act_buf;
        }
    }

    fn encode_mlp_backward(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        mlp: &GpuMlp,
        input_buf: &wgpu::Buffer,
        top_dy_buf: &wgpu::Buffer,
        batch: usize,
    ) {
        let n_layers = mlp.layers.len();
        for idx in (0..n_layers).rev() {
            let layer = &mlp.layers[idx];
            let x_buf = if idx == 0 {
                input_buf
            } else {
                &mlp.layers[idx - 1].act_buf
            };
            let dy_buf = if idx + 1 == n_layers {
                top_dy_buf
            } else {
                &layer.dy_buf
            };

            let u = self.ctx.create_uniform(
                "lin-bwd-u",
                &LinearParams {
                    batch: batch as u32,
                    in_dim: layer.in_dim as u32,
                    out_dim: layer.out_dim as u32,
                    act_mode: u32::from(idx > 0),
                },
            );

            // dW
            let bg_dw = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bdw-bg"),
                    layout: &self.p_lin_bdw.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: x_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: dy_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: layer.dw.as_entire_binding(),
                        },
                    ],
                });
            // db
            let bg_db = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bdb-bg"),
                    layout: &self.p_lin_bdb.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: dy_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: layer.db.as_entire_binding(),
                        },
                    ],
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.p_lin_bdw);
                pass.set_bind_group(0, &bg_dw, &[]);
                pass.dispatch_workgroups(
                    (layer.in_dim as u32).div_ceil(16),
                    (layer.out_dim as u32).div_ceil(16),
                    1,
                );
                pass.set_pipeline(&self.p_lin_bdb);
                pass.set_bind_group(0, &bg_db, &[]);
                pass.dispatch_workgroups((layer.out_dim as u32).div_ceil(64), 1, 1);
            }

            // dX into previous layer (only needed when idx > 0)
            if idx > 0 {
                let dx_dst = &mlp.layers[idx - 1].dy_buf;
                let bg_dx = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("bdx-bg"),
                        layout: &self.p_lin_bdx.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: dy_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: layer.w.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: x_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: dx_dst.as_entire_binding(),
                            },
                        ],
                    });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.p_lin_bdx);
                pass.set_bind_group(0, &bg_dx, &[]);
                pass.dispatch_workgroups(
                    (layer.in_dim as u32).div_ceil(16),
                    (batch as u32).div_ceil(16),
                    1,
                );
            }
        }
        let _ = &mlp.dx_input_scratch;
    }

    /// Encode a single rollout policy step on GPU: normalize obs -> forward Actor & Critic
    /// -> sample Gaussian actions -> store in RolloutBuffer -> write clamped `phys_act_buf`.
    pub fn encode_rollout_step(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        raw_obs_buf: &wgpu::Buffer,
        step_idx: usize,
        rng_seed: u32,
        update_norm: bool,
    ) {
        self.encode_normalize(encoder, raw_obs_buf, update_norm);
        self.encode_mlp_forward(encoder, &self.actor, &self.norm_obs_scratch, self.num_envs);
        self.encode_mlp_forward(encoder, &self.critic, &self.norm_obs_scratch, self.num_envs);

        let u = self.ctx.create_uniform(
            "samp-u",
            &SampleParams {
                num_envs: self.num_envs as u32,
                obs_dim: self.obs_dim as u32,
                act_dim: self.act_dim as u32,
                step_idx: step_idx as u32,
                rng_seed,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        let bg_s = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("samp-bg"),
                layout: &self.p_sample.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.norm_obs_scratch.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.actor.output_buf().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.log_std.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.critic.output_buf().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.buf_obs.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.buf_act.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: self.buf_lp_val.as_entire_binding(),
                    },
                ],
            });
        let bg_e = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("extract-act-bg"),
                layout: &self.p_extract_act.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.buf_act.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.phys_act_buf.as_entire_binding(),
                    },
                ],
            });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.p_sample);
        pass.set_bind_group(0, &bg_s, &[]);
        pass.dispatch_workgroups((self.num_envs as u32).div_ceil(64), 1, 1);

        pass.set_pipeline(&self.p_extract_act);
        pass.set_bind_group(0, &bg_e, &[]);
        pass.dispatch_workgroups(((self.num_envs * self.act_dim) as u32).div_ceil(64), 1, 1);
    }

    fn encode_clip_and_adam(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        is_actor: bool,
        lr: f32,
    ) {
        let (mlp, slots_buf, step_val) = if is_actor {
            self.actor_adam_step += 1;
            (&self.actor, &self.actor_clip_slots, self.actor_adam_step)
        } else {
            self.critic_adam_step += 1;
            (&self.critic, &self.critic_clip_slots, self.critic_adam_step)
        };

        let num_slots = mlp.layers.len() * 2 + usize::from(is_actor);
        let max_gn = self.config.max_grad_norm;

        // 1. Reduce L2 norm squared of every gradient buffer into `slots_buf`
        let mut slot_i = 0u32;
        for layer in &mlp.layers {
            for (grad_buf, len) in [
                (&layer.dw, layer.in_dim * layer.out_dim),
                (&layer.db, layer.out_dim),
            ] {
                let u = self.ctx.create_uniform(
                    "red-u",
                    &ReduceParams {
                        len: len as u32,
                        slot_idx: slot_i,
                        max_grad_norm: max_gn,
                        num_slots: num_slots as u32,
                    },
                );
                let bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("red-bg"),
                        layout: &self.p_red_norm.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: grad_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: slots_buf.as_entire_binding(),
                            },
                        ],
                    });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.p_red_norm);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                slot_i += 1;
            }
        }
        if is_actor {
            let u = self.ctx.create_uniform(
                "red-ls-u",
                &ReduceParams {
                    len: self.act_dim as u32,
                    slot_idx: slot_i,
                    max_grad_norm: max_gn,
                    num_slots: num_slots as u32,
                },
            );
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("red-ls-bg"),
                    layout: &self.p_red_norm.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.d_log_std.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: slots_buf.as_entire_binding(),
                        },
                    ],
                });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.p_red_norm);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        // 2. Finalize clip_scale into slots_buf[num_slots]
        {
            let u = self.ctx.create_uniform(
                "clip-u",
                &ReduceParams {
                    len: 0,
                    slot_idx: 0,
                    max_grad_norm: max_gn,
                    num_slots: num_slots as u32,
                },
            );
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("clip-bg"),
                    layout: &self.p_clip_scale.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: slots_buf.as_entire_binding(),
                        },
                    ],
                });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.p_clip_scale);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        // 3. Apply clipped Adam step to every parameter tensor
        let bc1 = 1.0 - 0.9_f32.powi(step_val as i32);
        let bc2 = 1.0 - 0.999_f32.powi(step_val as i32);

        let mut dispatch_adam = |param: &wgpu::Buffer,
                                 grad: &wgpu::Buffer,
                                 m: &wgpu::Buffer,
                                 v: &wgpu::Buffer,
                                 len: usize,
                                 do_clamp: bool| {
            let u = self.ctx.create_uniform(
                "adam-u",
                &AdamParams {
                    len: len as u32,
                    clip_slot: num_slots as u32,
                    lr,
                    bc1,
                    bc2,
                    clamp_min: -2.2,
                    clamp_max: -0.25,
                    do_clamp: u32::from(do_clamp),
                },
            );
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("adam-bg"),
                    layout: &self.p_adam.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: param.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: grad.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: m.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: v.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: slots_buf.as_entire_binding(),
                        },
                    ],
                });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.p_adam);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((len as u32).div_ceil(64), 1, 1);
        };

        for layer in &mlp.layers {
            dispatch_adam(
                &layer.w,
                &layer.dw,
                &layer.mw,
                &layer.vw,
                layer.in_dim * layer.out_dim,
                false,
            );
            dispatch_adam(
                &layer.b,
                &layer.db,
                &layer.mb,
                &layer.vb,
                layer.out_dim,
                false,
            );
        }
        if is_actor {
            dispatch_adam(
                &self.log_std,
                &self.d_log_std,
                &self.m_log_std,
                &self.v_log_std,
                self.act_dim,
                true,
            );
        }
    }

    /// Run complete GAE + multi-epoch minibatch PPO update 100% on Vulkan GPU.
    /// Returns mean approximate KL of the last minibatch for live telemetry.
    pub fn update_on_gpu(
        &mut self,
        last_raw_obs: &wgpu::Buffer,
        lr_scale: f32,
        rng: &mut impl Rng,
    ) -> f32 {
        let total = self.num_envs * self.horizon;
        let num_mbs = total / self.mb_size;
        let lr = self.config.learning_rate * lr_scale;

        // 1. Bootstrap value of last_raw_obs + GAE on GPU
        {
            let mut encoder =
                self.ctx
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("gae-enc"),
                    });
            self.encode_normalize(&mut encoder, last_raw_obs, false);
            self.encode_mlp_forward(
                &mut encoder,
                &self.critic,
                &self.norm_obs_scratch,
                self.num_envs,
            );

            let u_gae = self.ctx.create_uniform(
                "gae-u",
                &GaeParams {
                    num_envs: self.num_envs as u32,
                    horizon: self.horizon as u32,
                    gamma: self.config.gamma,
                    gae_lambda: self.config.gae_lambda,
                },
            );
            let bg_gae = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gae-bg"),
                    layout: &self.p_gae.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_gae.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.buf_rew_done.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.buf_lp_val.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.critic.output_buf().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.buf_adv.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self.buf_ret.as_entire_binding(),
                        },
                    ],
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.p_gae);
                pass.set_bind_group(0, &bg_gae, &[]);
                pass.dispatch_workgroups((self.num_envs as u32).div_ceil(64), 1, 1);
            }
            self.ctx.queue.submit(std::iter::once(encoder.finish()));
        }

        // 2. Multi-epoch shuffled minibatch PPO updates on GPU
        let mut perm: Vec<u32> = (0..total as u32).collect();
        for _epoch in 0..self.config.epochs {
            perm.shuffle(rng);
            self.ctx
                .queue
                .write_buffer(&self.perm_buf, 0, bytemuck::cast_slice(&perm));

            let mut encoder =
                self.ctx
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("ppo-epoch"),
                    });

            for mb_idx in 0..num_mbs {
                let offset = (mb_idx * self.mb_size) as u32;
                let u_g = self.ctx.create_uniform(
                    "gath-u",
                    &GatherParams {
                        mb_size: self.mb_size as u32,
                        obs_dim: self.obs_dim as u32,
                        act_dim: self.act_dim as u32,
                        perm_offset: offset,
                    },
                );

                let bg_go = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("go-bg"),
                        layout: &self.p_gather_obs.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u_g.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: self.perm_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: self.buf_obs.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: self.mb_obs.as_entire_binding(),
                            },
                        ],
                    });
                let bg_gs = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("gs-bg"),
                        layout: &self.p_gather_scalars.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u_g.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: self.perm_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: self.buf_act.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: self.buf_lp_val.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: self.buf_adv.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: self.buf_ret.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: self.mb_act.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: self.mb_scalars.as_entire_binding(),
                            },
                        ],
                    });
                let bg_na = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("na-bg"),
                        layout: &self.p_norm_adv.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u_g.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: self.mb_scalars.as_entire_binding(),
                            },
                        ],
                    });
                {
                    let mut pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&self.p_gather_obs);
                    pass.set_bind_group(0, &bg_go, &[]);
                    pass.dispatch_workgroups(
                        ((self.mb_size * self.obs_dim) as u32).div_ceil(64),
                        1,
                        1,
                    );

                    pass.set_pipeline(&self.p_gather_scalars);
                    pass.set_bind_group(0, &bg_gs, &[]);
                    pass.dispatch_workgroups((self.mb_size as u32).div_ceil(64), 1, 1);

                    pass.set_pipeline(&self.p_norm_adv);
                    pass.set_bind_group(0, &bg_na, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }

                // Forward Actor & Critic on minibatch
                self.encode_mlp_forward(&mut encoder, &self.actor, &self.mb_obs, self.mb_size);
                self.encode_mlp_forward(&mut encoder, &self.critic, &self.mb_obs, self.mb_size);

                // PPO clipped loss gradients
                let u_ppo = self.ctx.create_uniform(
                    "ppo-u",
                    &PpoLossParams {
                        mb_size: self.mb_size as u32,
                        act_dim: self.act_dim as u32,
                        clip_eps: self.config.clip_eps,
                        value_coef: self.config.value_coef,
                        entropy_coef: self.config.entropy_coef,
                        _pad0: 0.0,
                        _pad1: 0.0,
                        _pad2: 0.0,
                    },
                );
                let actor_top_dy = &self.actor.layers.last().unwrap().dy_buf;
                let bg_ppo = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("ppo-bg"),
                        layout: &self.p_ppo_grad.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u_ppo.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: self.actor.output_buf().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: self.log_std.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: self.critic.output_buf().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: self.mb_act.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: self.mb_scalars.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: actor_top_dy.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: self.ppo_d_val_and_ls.as_entire_binding(),
                            },
                        ],
                    });
                let bg_rls = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("rls-bg"),
                        layout: &self.p_reduce_ls.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u_ppo.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: self.ppo_d_val_and_ls.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: self.d_log_std.as_entire_binding(),
                            },
                        ],
                    });
                {
                    let mut pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&self.p_ppo_grad);
                    pass.set_bind_group(0, &bg_ppo, &[]);
                    pass.dispatch_workgroups((self.mb_size as u32).div_ceil(64), 1, 1);

                    pass.set_pipeline(&self.p_reduce_ls);
                    pass.set_bind_group(0, &bg_rls, &[]);
                    pass.dispatch_workgroups((self.act_dim as u32).div_ceil(64), 1, 1);
                }

                // Backprop Actor (top_dy = actor.last.dy_buf) & Critic (top_dy = ppo_d_val_and_ls[0..mb_size])
                self.encode_mlp_backward(
                    &mut encoder,
                    &self.actor,
                    &self.mb_obs,
                    &self.actor.layers.last().unwrap().dy_buf,
                    self.mb_size,
                );
                self.encode_mlp_backward(
                    &mut encoder,
                    &self.critic,
                    &self.mb_obs,
                    &self.ppo_d_val_and_ls,
                    self.mb_size,
                );

                // Separate clipped Adam updates for Actor and Critic
                self.encode_clip_and_adam(&mut encoder, true, lr);
                self.encode_clip_and_adam(&mut encoder, false, lr * 2.0);
            }

            self.ctx.queue.submit(std::iter::once(encoder.finish()));
        }

        // Tiny readback of last minibatch approx_kl (one slice of mb_size floats)
        let packed = self
            .ctx
            .read_f32_buffer(&self.ppo_d_val_and_ls, self.mb_size * (2 + self.act_dim));
        let kl_start = self.mb_size * (1 + self.act_dim);
        packed[kl_start..kl_start + self.mb_size].iter().sum()
    }

    pub fn download_actor_critic(&self) -> ActorCritic {
        ActorCritic {
            actor: self.actor.download_to_cpu(&self.ctx),
            critic: self.critic.download_to_cpu(&self.ctx),
            log_std: self.ctx.read_f32_buffer(&self.log_std, self.act_dim),
        }
    }

    pub fn download_running_norm(&self) -> RunningNorm {
        let mean = self.ctx.read_f32_buffer(&self.norm_mean, self.obs_dim);
        let m2 = self.ctx.read_f32_buffer(&self.norm_m2, self.obs_dim);
        let cnt = self.ctx.read_f32_buffer(&self.norm_count, 2);
        RunningNorm {
            mean: mean.into_iter().map(|v| v as f64).collect(),
            m2: m2.into_iter().map(|v| v as f64).collect(),
            count: cnt[0] as f64,
            clip: 10.0,
        }
    }

    pub fn download_checkpoint(
        &self,
        total_steps: u64,
        iteration: u64,
        curriculum_stage: u32,
        mean_return: f32,
    ) -> PolicyCheckpoint {
        PolicyCheckpoint {
            version: PolicyCheckpoint::CURRENT_VERSION,
            agent_kind: "hound".to_string(),
            obs_dim: self.obs_dim,
            act_dim: self.act_dim,
            total_steps,
            iteration,
            curriculum_stage,
            mean_return,
            obs_norm: self.download_running_norm(),
            actor_critic: self.download_actor_critic(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::MlpGrads;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn gpu_mlp_forward_and_backward_match_cpu() {
        let Ok(ctx) = GpuContext::new(None) else {
            eprintln!("[test] No Vulkan GPU available; skipping GPU parity test");
            return;
        };
        println!(
            "[test] Running Vulkan GPU PPO parity on {} ({})",
            ctx.adapter_name, ctx.backend_name
        );
        let ctx = Arc::new(ctx);

        let mut rng = StdRng::seed_from_u64(101);
        let obs_dim = 12;
        let act_dim = 4;
        let batch = 32;
        let ac = ActorCritic::new(obs_dim, act_dim, &[24, 16], &mut rng);
        let norm = RunningNorm::new(obs_dim);

        let trainer = GpuPpoTrainer::new(
            ctx.clone(),
            &ac,
            &norm,
            batch,
            4,
            PpoConfig {
                minibatch_size: batch,
                ..Default::default()
            },
        );

        let x_cpu: Vec<f32> = (0..batch * obs_dim)
            .map(|_| rng.gen_range(-1.0..1.0))
            .collect();
        let dy_cpu: Vec<f32> = (0..batch * act_dim)
            .map(|_| rng.gen_range(-0.5..0.5))
            .collect();

        // CPU reference forward & backward
        let mut cpu_y = Vec::with_capacity(batch * act_dim);
        let mut cpu_grads = MlpGrads::zeros_like(&ac.actor);
        for r in 0..batch {
            let x_row = &x_cpu[r * obs_dim..(r + 1) * obs_dim];
            let dy_row = &dy_cpu[r * act_dim..(r + 1) * act_dim];
            let cache = ac.actor.forward_cached(x_row);
            cpu_y.extend_from_slice(cache.activations.last().unwrap());
            ac.actor.backward(&cache, dy_row, &mut cpu_grads);
        }

        // GPU forward & backward
        let x_buf = ctx.create_storage_f32("test-x", &x_cpu);
        let dy_buf = ctx.create_storage_f32("test-dy", &dy_cpu);
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        trainer.encode_mlp_forward(&mut encoder, &trainer.actor, &x_buf, batch);
        trainer.encode_mlp_backward(&mut encoder, &trainer.actor, &x_buf, &dy_buf, batch);
        ctx.queue.submit(std::iter::once(encoder.finish()));

        let gpu_y = ctx.read_f32_buffer(trainer.actor.output_buf(), batch * act_dim);
        for i in 0..cpu_y.len() {
            assert!(
                (cpu_y[i] - gpu_y[i]).abs() < 1e-4,
                "GPU forward mismatch at {i}: cpu={} gpu={}",
                cpu_y[i],
                gpu_y[i]
            );
        }

        for (l_idx, layer) in trainer.actor.layers.iter().enumerate() {
            let gpu_dw = ctx.read_f32_buffer(&layer.dw, layer.in_dim * layer.out_dim);
            let gpu_db = ctx.read_f32_buffer(&layer.db, layer.out_dim);
            for i in 0..gpu_dw.len() {
                assert!(
                    (cpu_grads.weights[l_idx][i] - gpu_dw[i]).abs() < 1e-4,
                    "GPU dW mismatch layer {l_idx} idx {i}: cpu={} gpu={}",
                    cpu_grads.weights[l_idx][i],
                    gpu_dw[i]
                );
            }
            for i in 0..gpu_db.len() {
                assert!(
                    (cpu_grads.biases[l_idx][i] - gpu_db[i]).abs() < 1e-4,
                    "GPU db mismatch layer {l_idx} idx {i}: cpu={} gpu={}",
                    cpu_grads.biases[l_idx][i],
                    gpu_db[i]
                );
            }
        }
    }

    #[test]
    fn gpu_ppo_learns_continuous_tracking() {
        let Ok(ctx) = GpuContext::new(None) else {
            return;
        };
        let ctx = Arc::new(ctx);
        let mut rng = StdRng::seed_from_u64(77);
        let num_envs = 16;
        let horizon = 32;
        let ac = ActorCritic::new(2, 1, &[32, 32], &mut rng);
        let norm = RunningNorm::new(2);
        let mut trainer = GpuPpoTrainer::new(
            ctx.clone(),
            &ac,
            &norm,
            num_envs,
            horizon,
            PpoConfig {
                learning_rate: 3e-3,
                epochs: 4,
                minibatch_size: 64,
                ..Default::default()
            },
        );

        let mut pos: Vec<f32> = (0..num_envs).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let mut vel = vec![0.0_f32; num_envs];
        let raw_obs_buf = ctx.create_storage_zeros("raw-obs", (num_envs * 2 * 4) as u64);

        let mut first_ret = 0.0;
        let mut last_ret = 0.0;

        for iter in 0..30u32 {
            let mut rew_done_cpu = vec![0.0_f32; num_envs * horizon * 2];
            let mut ep_sum = 0.0_f32;
            for step in 0..horizon {
                let mut obs_flat = Vec::with_capacity(num_envs * 2);
                for e in 0..num_envs {
                    obs_flat.push(pos[e]);
                    obs_flat.push(vel[e]);
                }
                ctx.queue
                    .write_buffer(&raw_obs_buf, 0, bytemuck::cast_slice(&obs_flat));
                let mut enc = ctx
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                trainer.encode_rollout_step(
                    &mut enc,
                    &raw_obs_buf,
                    step,
                    iter * 997 + step as u32 + 1,
                    true,
                );
                ctx.queue.submit(std::iter::once(enc.finish()));

                let acts = ctx.read_f32_buffer(&trainer.phys_act_buf, num_envs);
                for e in 0..num_envs {
                    vel[e] = (vel[e] + acts[e] * 0.25) * 0.85;
                    pos[e] += vel[e] * 0.25;
                    let r = -pos[e].abs();
                    ep_sum += r;
                    let done = step + 1 == horizon;
                    let slot = step * num_envs + e;
                    rew_done_cpu[slot * 2] = r;
                    rew_done_cpu[slot * 2 + 1] = if done { 1.0 } else { 0.0 };
                    if done {
                        pos[e] = rng.gen_range(-2.0..2.0);
                        vel[e] = 0.0;
                    }
                }
            }
            ctx.queue.write_buffer(
                &trainer.buf_rew_done,
                0,
                bytemuck::cast_slice(&rew_done_cpu),
            );

            let mut last_obs = Vec::with_capacity(num_envs * 2);
            for e in 0..num_envs {
                last_obs.push(pos[e]);
                last_obs.push(vel[e]);
            }
            ctx.queue
                .write_buffer(&raw_obs_buf, 0, bytemuck::cast_slice(&last_obs));
            let _kl = trainer.update_on_gpu(&raw_obs_buf, 1.0, &mut rng);

            let mean_r = ep_sum / (num_envs * horizon) as f32;
            if iter == 0 {
                first_ret = mean_r;
            }
            last_ret = mean_r;
        }
        assert!(
            last_ret > first_ret + 0.30,
            "Vulkan GPU PPO should improve reward: first={first_ret:.3} last={last_ret:.3}"
        );
    }
}
