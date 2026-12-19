// ============================================================================
// Project DUST — Vulkan (wgpu) Compute Kernels for Batched MLP & PPO Training
// Cross-GPU compatible (AMD RADV, NVIDIA Vulkan, Intel, Apple Metal via wgpu)
// ============================================================================

const HALF_LOG_2PI: f32 = 0.9189385;

// ---- PCG32 PRNG + Box-Muller Gaussian ----
fn pcg_hash(v: u32) -> u32 {
    var state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_uniform(seed: u32) -> f32 {
    return f32(pcg_hash(seed)) * (1.0 / 4294967296.0);
}

fn rand_normal(seed_a: u32, seed_b: u32) -> f32 {
    let u1 = clamp(rand_uniform(seed_a), 1e-6, 0.999999);
    let u2 = rand_uniform(seed_b) * 6.2831853;
    return sqrt(-2.0 * log(u1)) * cos(u2);
}

// ============================================================================
// 1. Online RunningNorm Update (Chan's Parallel Welford Merge) & Normalization
// ============================================================================
struct NormParams {
    num_rows: u32,
    dim: u32,
    clip_val: f32,
    update_stats: u32,
};

@group(0) @binding(0) var<uniform> norm_p: NormParams;
@group(0) @binding(1) var<storage, read> norm_raw: array<f32>;
@group(0) @binding(2) var<storage, read_write> norm_mean: array<f32>;
@group(0) @binding(3) var<storage, read_write> norm_m2: array<f32>;
@group(0) @binding(4) var<storage, read_write> norm_count: array<f32>; // [0] = total count
@group(0) @binding(5) var<storage, read_write> norm_out: array<f32>;

var<workgroup> sh_sum: array<f32, 64>;
var<workgroup> sh_m2: array<f32, 64>;

@compute @workgroup_size(64)
fn norm_update_and_apply(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let feat = wg.x;
    if (feat >= norm_p.dim) {
        return;
    }
    let tid = lid.x;
    let n = norm_p.num_rows;
    let dim = norm_p.dim;

    // Pass 1: Batch mean
    var local_sum = 0.0;
    var r = tid;
    loop {
        if (r >= n) { break; }
        let x = norm_raw[r * dim + feat];
        // Guard NaN/Inf safely
        if (x == x && abs(x) < 1e20) {
            local_sum += x;
        }
        r += 64u;
    }
    sh_sum[tid] = local_sum;
    workgroupBarrier();

    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            sh_sum[tid] += sh_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let nf = max(f32(n), 1.0);
    let b_mean = sh_sum[0] / nf;

    // Pass 2: Batch sum of squared deviations
    var local_sq = 0.0;
    r = tid;
    loop {
        if (r >= n) { break; }
        let x = norm_raw[r * dim + feat];
        if (x == x && abs(x) < 1e20) {
            let d = x - b_mean;
            local_sq += d * d;
        }
        r += 64u;
    }
    sh_m2[tid] = local_sq;
    workgroupBarrier();

    stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            sh_m2[tid] += sh_m2[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u && norm_p.update_stats != 0u) {
        let old_count = norm_count[0];
        let total = old_count + nf;
        let old_mean = norm_mean[feat];
        let delta = b_mean - old_mean;
        norm_mean[feat] = old_mean + delta * (nf / total);
        norm_m2[feat] = norm_m2[feat] + sh_m2[0] + delta * delta * (old_count * nf / total);
        if (feat == 0u) {
            norm_count[1] = total; // Staged next count to avoid race across workgroups
        }
    }
    workgroupBarrier();

    let cur_count = max(norm_count[0] + select(0.0, nf, norm_p.update_stats != 0u), 1.0);
    let mean_v = norm_mean[feat];
    let std_v = sqrt(max(norm_m2[feat] / cur_count, 1e-6));
    let c = norm_p.clip_val;

    r = tid;
    loop {
        if (r >= n) { break; }
        let x = norm_raw[r * dim + feat];
        let safe_x = select(0.0, x, x == x && abs(x) < 1e20);
        norm_out[r * dim + feat] = clamp((safe_x - mean_v) / std_v, -c, c);
        r += 64u;
    }
}

@compute @workgroup_size(1)
fn norm_commit_count() {
    if (norm_p.update_stats != 0u) {
        norm_count[0] = norm_count[1];
    }
}

// ============================================================================
// 2. Batched Linear Forward: Y = act(X @ W^T + b)
// ============================================================================
struct LinearParams {
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    act_mode: u32, // 0 = linear, 1 = tanh
};

@group(0) @binding(0) var<uniform> lin_p: LinearParams;
@group(0) @binding(1) var<storage, read> lin_x: array<f32>;
@group(0) @binding(2) var<storage, read> lin_w: array<f32>;
@group(0) @binding(3) var<storage, read> lin_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> lin_y: array<f32>;

@compute @workgroup_size(16, 16)
fn linear_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let o = gid.x;
    let row = gid.y;
    if (o >= lin_p.out_dim || row >= lin_p.batch) {
        return;
    }
    let in_d = lin_p.in_dim;
    let x_base = row * in_d;
    let w_base = o * in_d;
    var acc = lin_b[o];
    for (var i = 0u; i < in_d; i = i + 1u) {
        acc += lin_x[x_base + i] * lin_w[w_base + i];
    }
    if (lin_p.act_mode == 1u) {
        acc = tanh(acc);
    }
    lin_y[row * lin_p.out_dim + o] = acc;
}

// ============================================================================
// 3. Action Sampling & Rollout Store (Zero CPU Round-Trip!)
// ============================================================================
struct SampleParams {
    num_envs: u32,
    obs_dim: u32,
    act_dim: u32,
    step_idx: u32,
    rng_seed: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> samp_p: SampleParams;
@group(0) @binding(1) var<storage, read> samp_norm_obs: array<f32>;
@group(0) @binding(2) var<storage, read> samp_mean: array<f32>;
@group(0) @binding(3) var<storage, read> samp_log_std: array<f32>;
@group(0) @binding(4) var<storage, read> samp_val: array<f32>;
@group(0) @binding(5) var<storage, read_write> buf_obs: array<f32>;
@group(0) @binding(6) var<storage, read_write> buf_act: array<f32>;
@group(0) @binding(7) var<storage, read_write> buf_lp_val_clamped: array<f32>;
// Note: packed output layout in binding 7 avoided via two passes — see sample_store_obs below!

@compute @workgroup_size(64)
fn sample_actions_and_store(@builtin(global_invocation_id) gid: vec3<u32>) {
    let env = gid.x;
    if (env >= samp_p.num_envs) {
        return;
    }
    let slot = samp_p.step_idx * samp_p.num_envs + env;
    let obs_d = samp_p.obs_dim;
    let act_d = samp_p.act_dim;

    // Copy normalized obs into RolloutBuffer[slot]
    let obs_src = env * obs_d;
    let obs_dst = slot * obs_d;
    for (var i = 0u; i < obs_d; i = i + 1u) {
        buf_obs[obs_dst + i] = samp_norm_obs[obs_src + i];
    }

    // Sample Gaussian actions & compute log_prob
    let act_src = env * act_d;
    let act_dst = slot * act_d;
    var lp = 0.0;
    for (var j = 0u; j < act_d; j = j + 1u) {
        let ls = clamp(samp_log_std[j], -2.2, -0.25);
        let std_v = exp(ls);
        let s_a = samp_p.rng_seed ^ (env * 1664525u + j * 1013904223u + samp_p.step_idx * 2654435761u);
        let s_b = s_a ^ 0x9E3779B9u;
        let eps = rand_normal(s_a, s_b);
        let a = samp_mean[act_src + j] + std_v * eps;
        buf_act[act_dst + j] = a;
        lp += -0.5 * eps * eps - ls - HALF_LOG_2PI;
    }

    // Store [log_prob, value] interleaved at slot*2; clamped actions written in dedicated kernel
    buf_lp_val_clamped[slot * 2u] = lp;
    buf_lp_val_clamped[slot * 2u + 1u] = samp_val[env];
}

// Extract clamped actions for current step into contiguous physics action buffer [num_envs * act_dim]
@group(0) @binding(0) var<uniform> clamp_p: SampleParams;
@group(0) @binding(1) var<storage, read> clamp_buf_act: array<f32>;
@group(0) @binding(2) var<storage, read_write> phys_act_out: array<f32>;

@compute @workgroup_size(64)
fn extract_clamped_actions(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = clamp_p.num_envs * clamp_p.act_dim;
    if (idx >= total) {
        return;
    }
    let env = idx / clamp_p.act_dim;
    let j = idx % clamp_p.act_dim;
    let slot = clamp_p.step_idx * clamp_p.num_envs + env;
    phys_act_out[idx] = clamp(clamp_buf_act[slot * clamp_p.act_dim + j], -1.0, 1.0);
}

// ============================================================================
// 4. Generalized Advantage Estimation (GAE) on GPU
// ============================================================================
struct GaeParams {
    num_envs: u32,
    horizon: u32,
    gamma: f32,
    gae_lambda: f32,
};

@group(0) @binding(0) var<uniform> gae_p: GaeParams;
@group(0) @binding(1) var<storage, read> gae_rew_done: array<f32>; // [slot*2 + 0] = rew, [+1] = done (0 or 1)
@group(0) @binding(2) var<storage, read> gae_lp_val: array<f32>;   // [slot*2 + 0] = lp,  [+1] = val
@group(0) @binding(3) var<storage, read> gae_last_val: array<f32>;
@group(0) @binding(4) var<storage, read_write> gae_adv: array<f32>;
@group(0) @binding(5) var<storage, read_write> gae_ret: array<f32>;

@compute @workgroup_size(64)
fn compute_gae(@builtin(global_invocation_id) gid: vec3<u32>) {
    let env = gid.x;
    if (env >= gae_p.num_envs) {
        return;
    }
    let n = gae_p.num_envs;
    let h = gae_p.horizon;
    var last_gae = 0.0;

    for (var rev = 0u; rev < h; rev = rev + 1u) {
        let step = h - 1u - rev;
        let slot = step * n + env;
        let rew = gae_rew_done[slot * 2u];
        let done = gae_rew_done[slot * 2u + 1u];
        let val = gae_lp_val[slot * 2u + 1u];
        let next_non_term = 1.0 - done;
        var next_val = gae_last_val[env];
        if (step + 1u < h) {
            let next_slot = (step + 1u) * n + env;
            next_val = gae_lp_val[next_slot * 2u + 1u];
        }
        let delta = rew + gae_p.gamma * next_val * next_non_term - val;
        last_gae = delta + gae_p.gamma * gae_p.gae_lambda * next_non_term * last_gae;
        gae_adv[slot] = last_gae;
        gae_ret[slot] = last_gae + val;
    }
}

// ============================================================================
// 5. Gather Shuffled Minibatch & Normalize Advantages
// ============================================================================
struct GatherParams {
    mb_size: u32,
    obs_dim: u32,
    act_dim: u32,
    perm_offset: u32,
};

@group(0) @binding(0) var<uniform> gath_p: GatherParams;
@group(0) @binding(1) var<storage, read> gath_perm: array<u32>;
@group(0) @binding(2) var<storage, read> gath_all_obs: array<f32>;
@group(0) @binding(3) var<storage, read> gath_all_act: array<f32>;
@group(0) @binding(4) var<storage, read> gath_all_lp_val: array<f32>;
@group(0) @binding(5) var<storage, read> gath_all_adv: array<f32>;
@group(0) @binding(6) var<storage, read> gath_all_ret: array<f32>;
@group(0) @binding(7) var<storage, read_write> mb_obs_out: array<f32>;

@compute @workgroup_size(64)
fn gather_mb_obs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = gath_p.mb_size * gath_p.obs_dim;
    if (idx >= total) {
        return;
    }
    let row = idx / gath_p.obs_dim;
    let feat = idx % gath_p.obs_dim;
    let src_slot = gath_perm[gath_p.perm_offset + row];
    mb_obs_out[idx] = gath_all_obs[src_slot * gath_p.obs_dim + feat];
}

// Gather act + scalars [old_lp, ret, adv] into mb_act and mb_scalars [mb_size * 4]
@group(0) @binding(0) var<uniform> gs_p: GatherParams;
@group(0) @binding(1) var<storage, read> gs_perm: array<u32>;
@group(0) @binding(2) var<storage, read> gs_all_act: array<f32>;
@group(0) @binding(3) var<storage, read> gs_all_lp_val: array<f32>;
@group(0) @binding(4) var<storage, read> gs_all_adv: array<f32>;
@group(0) @binding(5) var<storage, read> gs_all_ret: array<f32>;
@group(0) @binding(6) var<storage, read_write> mb_act_out: array<f32>;
@group(0) @binding(7) var<storage, read_write> mb_scalars_out: array<f32>; // [row*4 + 0]=old_lp, [+1]=ret, [+2]=adv, [+3]=norm_adv

@compute @workgroup_size(64)
fn gather_mb_scalars_and_act(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= gs_p.mb_size) {
        return;
    }
    let src = gs_perm[gs_p.perm_offset + row];
    let ad = gs_p.act_dim;
    for (var j = 0u; j < ad; j = j + 1u) {
        mb_act_out[row * ad + j] = gs_all_act[src * ad + j];
    }
    mb_scalars_out[row * 4u + 0u] = gs_all_lp_val[src * 2u];
    mb_scalars_out[row * 4u + 1u] = gs_all_ret[src];
    mb_scalars_out[row * 4u + 2u] = gs_all_adv[src];
    mb_scalars_out[row * 4u + 3u] = gs_all_adv[src];
}

// Normalize minibatch advantages in-place (1 workgroup of 64 threads)
@group(0) @binding(0) var<uniform> adv_p: GatherParams;
@group(0) @binding(1) var<storage, read_write> adv_scalars: array<f32>;

@compute @workgroup_size(64)
fn normalize_mb_adv(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n = adv_p.mb_size;
    var s = 0.0;
    var r = tid;
    loop {
        if (r >= n) { break; }
        s += adv_scalars[r * 4u + 2u];
        r += 64u;
    }
    sh_sum[tid] = s;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { sh_sum[tid] += sh_sum[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let mean_a = sh_sum[0] / max(f32(n), 1.0);

    var sq = 0.0;
    r = tid;
    loop {
        if (r >= n) { break; }
        let d = adv_scalars[r * 4u + 2u] - mean_a;
        sq += d * d;
        r += 64u;
    }
    sh_m2[tid] = sq;
    workgroupBarrier();
    stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { sh_m2[tid] += sh_m2[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let std_a = sqrt(sh_m2[0] / max(f32(n), 1.0)) + 1e-8;

    r = tid;
    loop {
        if (r >= n) { break; }
        adv_scalars[r * 4u + 3u] = (adv_scalars[r * 4u + 2u] - mean_a) / std_a;
        r += 64u;
    }
}

// ============================================================================
// 6. Clipped PPO Surrogate Loss Gradients (d_mean, d_log_std_rows, d_val, kl)
// ============================================================================
struct PpoLossParams {
    mb_size: u32,
    act_dim: u32,
    clip_eps: f32,
    value_coef: f32,
    entropy_coef: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> ppo_p: PpoLossParams;
@group(0) @binding(1) var<storage, read> ppo_mean: array<f32>;
@group(0) @binding(2) var<storage, read> ppo_log_std: array<f32>;
@group(0) @binding(3) var<storage, read> ppo_val: array<f32>;
@group(0) @binding(4) var<storage, read> ppo_act: array<f32>;
@group(0) @binding(5) var<storage, read> ppo_scalars: array<f32>; // [row*4]: old_lp, ret, raw_adv, norm_adv
@group(0) @binding(6) var<storage, read_write> ppo_d_mean: array<f32>;
@group(0) @binding(7) var<storage, read_write> ppo_d_val_and_ls: array<f32>;
// Layout of ppo_d_val_and_ls:
//   [0 .. mb_size)                       = d_val[row]
//   [mb_size .. mb_size*(1 + act_dim))   = d_log_std_rows[row * act_dim + j]
//   [mb_size*(1 + act_dim) .. +mb_size)  = approx_kl[row]

@compute @workgroup_size(64)
fn ppo_loss_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= ppo_p.mb_size) {
        return;
    }
    let ad = ppo_p.act_dim;
    let inv_b = 1.0 / max(f32(ppo_p.mb_size), 1.0);
    let old_lp = ppo_scalars[row * 4u + 0u];
    let ret = ppo_scalars[row * 4u + 1u];
    let adv = ppo_scalars[row * 4u + 3u];
    let val = ppo_val[row];

    var new_lp = 0.0;
    for (var j = 0u; j < ad; j = j + 1u) {
        let ls = clamp(ppo_log_std[j], -2.2, -0.25);
        let std_v = exp(ls);
        let z = (ppo_act[row * ad + j] - ppo_mean[row * ad + j]) / std_v;
        new_lp += -0.5 * z * z - ls - HALF_LOG_2PI;
    }

    let log_ratio = clamp(new_lp - old_lp, -20.0, 20.0);
    let ratio = exp(log_ratio);
    let approx_kl = (ratio - 1.0) - log_ratio;

    let clip_lo = 1.0 - ppo_p.clip_eps;
    let clip_hi = 1.0 + ppo_p.clip_eps;
    let clipped = (ratio < clip_lo && adv < 0.0) || (ratio > clip_hi && adv > 0.0);

    let d_lp = select(-ratio * adv, 0.0, clipped) * inv_b;
    let ent_w = -ppo_p.entropy_coef * inv_b;

    let ls_base = ppo_p.mb_size + row * ad;
    for (var j = 0u; j < ad; j = j + 1u) {
        let raw_ls = ppo_log_std[j];
        let ls = clamp(raw_ls, -2.2, -0.25);
        let inv_var = exp(-2.0 * ls);
        let diff = ppo_act[row * ad + j] - ppo_mean[row * ad + j];
        ppo_d_mean[row * ad + j] = d_lp * diff * inv_var;

        let d_lp_d_ls = diff * diff * inv_var - 1.0;
        let in_bounds = raw_ls > -2.2 && raw_ls < -0.25;
        ppo_d_val_and_ls[ls_base + j] = select(0.0, d_lp * d_lp_d_ls + ent_w, in_bounds);
    }

    ppo_d_val_and_ls[row] = ppo_p.value_coef * (val - ret) * inv_b;
    ppo_d_val_and_ls[ppo_p.mb_size * (1u + ad) + row] = approx_kl * inv_b;
}

// Reduce per-row d_log_std into [act_dim] gradient buffer
@group(0) @binding(0) var<uniform> rls_p: PpoLossParams;
@group(0) @binding(1) var<storage, read> rls_packed: array<f32>;
@group(0) @binding(2) var<storage, read_write> rls_grad_out: array<f32>;

@compute @workgroup_size(64)
fn reduce_log_std_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= rls_p.act_dim) {
        return;
    }
    let ad = rls_p.act_dim;
    var acc = 0.0;
    for (var r = 0u; r < rls_p.mb_size; r = r + 1u) {
        acc += rls_packed[rls_p.mb_size + r * ad + j];
    }
    rls_grad_out[j] = acc;
}

// ============================================================================
// 7. Batched Linear Backpropagation (dX, dW, db)
// ============================================================================
@group(0) @binding(0) var<uniform> bdx_p: LinearParams; // act_mode=1 applies tanh'(in_act) to dX
@group(0) @binding(1) var<storage, read> bdx_dy: array<f32>;
@group(0) @binding(2) var<storage, read> bdx_w: array<f32>;
@group(0) @binding(3) var<storage, read> bdx_in_act: array<f32>;
@group(0) @binding(4) var<storage, read_write> bdx_dx: array<f32>;

@compute @workgroup_size(16, 16)
fn linear_backward_dx(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let row = gid.y;
    if (i >= bdx_p.in_dim || row >= bdx_p.batch) {
        return;
    }
    let out_d = bdx_p.out_dim;
    let in_d = bdx_p.in_dim;
    let dy_base = row * out_d;
    var acc = 0.0;
    for (var o = 0u; o < out_d; o = o + 1u) {
        acc += bdx_dy[dy_base + o] * bdx_w[o * in_d + i];
    }
    if (bdx_p.act_mode == 1u) {
        let a = bdx_in_act[row * in_d + i];
        acc *= (1.0 - a * a);
    }
    bdx_dx[row * in_d + i] = acc;
}

@group(0) @binding(0) var<uniform> bdw_p: LinearParams;
@group(0) @binding(1) var<storage, read> bdw_x: array<f32>;
@group(0) @binding(2) var<storage, read> bdw_dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> bdw_dw: array<f32>;

@compute @workgroup_size(16, 16)
fn linear_backward_dw(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let o = gid.y;
    if (i >= bdw_p.in_dim || o >= bdw_p.out_dim) {
        return;
    }
    let in_d = bdw_p.in_dim;
    let out_d = bdw_p.out_dim;
    var acc = 0.0;
    for (var r = 0u; r < bdw_p.batch; r = r + 1u) {
        acc += bdw_dy[r * out_d + o] * bdw_x[r * in_d + i];
    }
    bdw_dw[o * in_d + i] = acc;
}

@group(0) @binding(0) var<uniform> bdb_p: LinearParams;
@group(0) @binding(1) var<storage, read> bdb_dy: array<f32>;
@group(0) @binding(2) var<storage, read_write> bdb_db: array<f32>;

@compute @workgroup_size(64)
fn linear_backward_db(@builtin(global_invocation_id) gid: vec3<u32>) {
    let o = gid.x;
    if (o >= bdb_p.out_dim) {
        return;
    }
    let out_d = bdb_p.out_dim;
    var acc = 0.0;
    for (var r = 0u; r < bdb_p.batch; r = r + 1u) {
        acc += bdb_dy[r * out_d + o];
    }
    bdb_db[o] = acc;
}

// ============================================================================
// 8. Global Gradient Norm Clipping & Adam Optimizer (Separate Actor / Critic)
// ============================================================================
struct ReduceParams {
    len: u32,
    slot_idx: u32,
    max_grad_norm: f32,
    num_slots: u32,
};

@group(0) @binding(0) var<uniform> red_p: ReduceParams;
@group(0) @binding(1) var<storage, read> red_grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> red_slots: array<f32>;

@compute @workgroup_size(64)
fn reduce_grad_norm_sq(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var s = 0.0;
    var i = tid;
    loop {
        if (i >= red_p.len) { break; }
        let g = red_grad[i];
        s += g * g;
        i += 64u;
    }
    sh_sum[tid] = s;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { sh_sum[tid] += sh_sum[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        red_slots[red_p.slot_idx] = sh_sum[0];
    }
}

@compute @workgroup_size(1)
fn compute_clip_scale() {
    var total_sq = 0.0;
    for (var i = 0u; i < red_p.num_slots; i = i + 1u) {
        total_sq += red_slots[i];
    }
    let norm = sqrt(total_sq);
    var scale = 1.0;
    if (norm > red_p.max_grad_norm && norm > 1e-12) {
        scale = red_p.max_grad_norm / norm;
    }
    // Store clip scale in last slot (index = num_slots)
    red_slots[red_p.num_slots] = scale;
}

struct AdamParams {
    len: u32,
    clip_slot: u32,
    lr: f32,
    bc1: f32,
    bc2: f32,
    clamp_min: f32,
    clamp_max: f32,
    do_clamp: u32,
};

@group(0) @binding(0) var<uniform> adam_p: AdamParams;
@group(0) @binding(1) var<storage, read_write> adam_param: array<f32>;
@group(0) @binding(2) var<storage, read> adam_grad: array<f32>;
@group(0) @binding(3) var<storage, read_write> adam_m: array<f32>;
@group(0) @binding(4) var<storage, read_write> adam_v: array<f32>;
@group(0) @binding(5) var<storage, read> adam_slots: array<f32>;

@compute @workgroup_size(64)
fn adam_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= adam_p.len) {
        return;
    }
    let clip_scale = adam_slots[adam_p.clip_slot];
    let g = adam_grad[i] * clip_scale;
    let m = 0.9 * adam_m[i] + 0.1 * g;
    let v = 0.999 * adam_v[i] + 0.001 * g * g;
    adam_m[i] = m;
    adam_v[i] = v;
    let m_hat = m / adam_p.bc1;
    let v_hat = v / adam_p.bc2;
    var p = adam_param[i] - adam_p.lr * m_hat / (sqrt(v_hat) + 1e-5);
    if (adam_p.do_clamp != 0u) {
        p = clamp(p, adam_p.clamp_min, adam_p.clamp_max);
    }
    adam_param[i] = p;
}
