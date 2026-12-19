// ============================================================================
// Project DUST — Vulkan (wgpu) Batched XPBD Articulated Rigid-Body Physics
// 1 thread per Hound env (N = 512..8192 parallel Hounds on AMD & NVIDIA GPUs!)
// Matches dust-sim's 9-body, 12-DOF Universal-Hip Hound & 75-D Observations 1:1
// ============================================================================

const NUM_BODIES: u32 = 9u;
const HOUND_OBS_DIM: u32 = 85u;
const HOUND_ACT_DIM: u32 = 12u;

const NUM_ARENAS: u32 = 16u;
const GRID_RES: u32 = 49u;
const ARENA_HALF: f32 = 48.0;
const MAX_BOXES: u32 = 64u;
const MAX_LANDMARKS: u32 = 12u;
const MAX_SPAWNS: u32 = 8u;

const LEG_FEMUR_HALF: f32 = 0.28;
const LEG_FEMUR_RADIUS: f32 = 0.072;
const LEG_SHIN_HALF: f32 = 0.33;
const LEG_SHIN_RADIUS: f32 = 0.062;

const HIP_ROLL_LIMIT: f32 = 2.20;
const HIP_PITCH_LIMIT: f32 = 1.65;
const KNEE_PITCH_LIMIT: f32 = 1.45;

const HIP_ROLL_K: f32 = 320.0;
const HIP_ROLL_D: f32 = 12.0;
const HIP_ROLL_MAXF: f32 = 360.0;

const HIP_PITCH_K: f32 = 360.0;
const HIP_PITCH_D: f32 = 12.0;
const HIP_PITCH_MAXF: f32 = 420.0;

const KNEE_K: f32 = 340.0;
const KNEE_D: f32 = 11.0;
const KNEE_MAXF: f32 = 380.0;

const PI: f32 = 3.14159265;
const FRAC_PI_2: f32 = 1.57079633;
const TAU: f32 = 6.28318530;

struct SimParams {
    num_envs: u32,
    step_idx: u32,
    stage: u32,
    max_steps: u32,
    target_speed: f32,
    poke_prob: f32,
    sever_leg_prob: f32,
    random_orient_prob: f32,
    rng_seed: u32,
    force_orient_mode: u32, // 0 = curriculum random, 1 = Upright, 2 = Back, 3 = Side, 4 = Tumble
    force_sever_mask: u32,  // bitmask of forced severed legs (for unit tests / drills)
    record_rollout: u32,    // 1 = write reward/done to buf_rew_done
};

struct Body {
    pos_invm: vec4<f32>,   // xyz = pos, w = inv_mass
    quat: vec4<f32>,       // xyzw unit quaternion
    vel_pad: vec4<f32>,    // xyz = linear vel
    angvel_pad: vec4<f32>, // xyz = angular vel
    inv_i_pad: vec4<f32>,  // xyz = local diagonal inv inertia
};

struct EnvMeta {
    target_pos: vec4<f32>,
    target_vel: vec4<f32>,
    prev_act: array<vec4<f32>, 3>, // 12 floats
    foot_air: vec4<f32>,
    foot_contacts: vec4<f32>,
    prev_foot_contacts: vec4<f32>,
    leg_integrity: vec4<f32>,
    recent_hit: vec4<f32>,     // xyz = local dir, w = aggro_timer
    rand_params: vec4<f32>,    // x = mass_scale, y = friction_scale, z = motor_scale, w = arena_id_f
    scalars_a: vec4<f32>,      // x = step_count, y = fallen_steps, z = prev_up_y, w = gait_phase
    scalars_b: vec4<f32>,      // x = ep_ret, y = ep_vel_sum, z = ep_up_steps, w = ep_dist_closed
    flags: vec4<u32>,          // x = is_recovery, y = was_knocked_down, z = mid_sever_step, w = rng_state
    counts: vec4<u32>,         // x = ep_hits, y = ep_flips, z = leg_severed_mask, w = needs_reset
    seek_state: vec4<f32>,     // x = stuck_level, y = scan_turn_mem, z = prev_front_clear, w = prev_ground_y
};

struct ArenaHeader {
    num_boxes: u32,
    num_landmarks: u32,
    num_spawns: u32,
    arena_kind: u32,
};

struct GpuObb {
    center_valid: vec4<f32>,
    half_extents: vec4<f32>,
    inv_rot: vec4<f32>,
    rot: vec4<f32>,
};

struct GpuLandmark {
    pos_valid: vec4<f32>,
};

struct GpuSpawnScenario {
    spawn_pos_yaw: vec4<f32>,
    target_pos_flags: vec4<f32>,
};

// Keep bindings <= 11 storage buffers (requested limit 16) for universal Vulkan GPU compatibility!
// Bind group 0: Simulation state & PPO I/O
@group(0) @binding(0) var<uniform> sp: SimParams;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> metas: array<EnvMeta>;
@group(0) @binding(3) var<storage, read> actions_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> raw_obs_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> rew_done_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> stats_accum: array<atomic<u32>, 8>;

// Bind group 1: Read-only Procedural Parkour & Corner-Escape Arena Pool (16 arenas)
@group(1) @binding(0) var<storage, read> arena_headers: array<ArenaHeader>;
@group(1) @binding(1) var<storage, read> arena_heights: array<f32>;
@group(1) @binding(2) var<storage, read> arena_boxes: array<GpuObb>;
@group(1) @binding(3) var<storage, read> arena_landmarks: array<GpuLandmark>;
@group(1) @binding(4) var<storage, read> arena_spawns: array<GpuSpawnScenario>;

// ---- Math & Quaternion Helpers ----
fn pcg_next(state: ptr<function, u32>) -> u32 {
    let s = (*state) * 747796405u + 2891336453u;
    *state = s;
    let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rng_f32(state: ptr<function, u32>) -> f32 {
    return f32(pcg_next(state)) * (1.0 / 4294967296.0);
}

fn rng_range(state: ptr<function, u32>, lo: f32, hi: f32) -> f32 {
    return lo + (hi - lo) * rng_f32(state);
}

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

fn quat_conj(q: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.x, -q.y, -q.z, q.w);
}

fn quat_norm(q: vec4<f32>) -> vec4<f32> {
    let l = length(q);
    if (l < 1e-8) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    return q / l;
}

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn quat_rot_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return quat_rot(quat_conj(q), v);
}

fn quat_from_axis_angle(axis: vec3<f32>, angle: f32) -> vec4<f32> {
    let half = angle * 0.5;
    return vec4<f32>(axis * sin(half), cos(half));
}

fn quat_from_euler_yxz(yaw: f32, pitch: f32, roll: f32) -> vec4<f32> {
    let qy = quat_from_axis_angle(vec3<f32>(0.0, 1.0, 0.0), yaw);
    let qx = quat_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), pitch);
    let qz = quat_from_axis_angle(vec3<f32>(0.0, 0.0, 1.0), roll);
    return quat_norm(quat_mul(quat_mul(qy, qx), qz));
}

fn apply_inv_i_world(q: vec4<f32>, inv_i_local: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let lv = quat_rot_inv(q, v);
    return quat_rot(q, lv * inv_i_local);
}

fn leg_offset(leg: u32) -> vec3<f32> {
    switch (leg) {
        case 0u: { return vec3<f32>(-0.46, -0.02, -0.46); }
        case 1u: { return vec3<f32>( 0.46, -0.02, -0.46); }
        case 2u: { return vec3<f32>(-0.46, -0.02,  0.46); }
        default: { return vec3<f32>( 0.46, -0.02,  0.46); }
    }
}

fn leg_roll_neutral(leg: u32) -> f32 {
    if (leg == 0u || leg == 2u) { return -0.14; }
    return 0.14;
}

fn leg_hip_neutral_pitch(leg: u32) -> f32 {
    if (leg < 2u) { return -0.30; }
    return -0.42;
}

fn leg_knee_neutral_pitch(leg: u32) -> f32 {
    if (leg < 2u) { return 0.64; }
    return 0.76;
}

fn leg_hip_f1_rot(leg: u32) -> vec4<f32> {
    let qr = quat_from_axis_angle(vec3<f32>(0.0, 0.0, 1.0), leg_roll_neutral(leg));
    let qd = quat_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), -FRAC_PI_2);
    let qp = quat_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), leg_hip_neutral_pitch(leg));
    return quat_norm(quat_mul(quat_mul(qr, qd), qp));
}

// Extract (ang_y, ang_x, ang_z) from relative quaternion (matches glam EulerRot::YXZ)
fn quat_to_yxz(q_in: vec4<f32>) -> vec3<f32> {
    var q = q_in;
    if (q.w < 0.0) { q = -q; }
    // Rotation matrix columns for YXZ extraction
    let xx = q.x * q.x; let yy = q.y * q.y; let zz = q.z * q.z;
    let xy = q.x * q.y; let xz = q.x * q.z; let yz = q.y * q.z;
    let wx = q.w * q.x; let wy = q.w * q.y; let wz = q.w * q.z;
    let r22 = 1.0 - 2.0 * (xx + yy);
    let r10 = 2.0 * (xy + wz);
    let r11 = 1.0 - 2.0 * (xx + zz);
    let r02 = 2.0 * (xz + wy);
    let r12 = 2.0 * (yz - wx);

    let sp_val = clamp(-r12, -1.0, 1.0);
    let pitch_x = asin(sp_val);
    let yaw_y = atan2(r02, r22);
    let roll_z = atan2(r10, r11);
    return vec3<f32>(yaw_y, pitch_x, roll_z);
}

fn twist_angle_x(q_in: vec4<f32>) -> f32 {
    var q = q_in;
    if (q.w < 0.0) { q = -q; }
    return 2.0 * atan2(q.x, q.w);
}

// ---- Terrain Heightfield & Arena OBB Queries ----
fn sample_terrain_height(arena_id: u32, x: f32, z: f32) -> f32 {
    let base = arena_id * GRID_RES * GRID_RES;
    let u = clamp((x + ARENA_HALF) / (ARENA_HALF * 2.0), 0.0, 0.9999) * f32(GRID_RES - 1u);
    let v = clamp((z + ARENA_HALF) / (ARENA_HALF * 2.0), 0.0, 0.9999) * f32(GRID_RES - 1u);
    let x0 = u32(floor(u));
    let z0 = u32(floor(v));
    let x1 = min(x0 + 1u, GRID_RES - 1u);
    let z1 = min(z0 + 1u, GRID_RES - 1u);
    let fx = u - f32(x0);
    let fz = v - f32(z0);

    let h00 = arena_heights[base + z0 * GRID_RES + x0];
    let h10 = arena_heights[base + z0 * GRID_RES + x1];
    let h01 = arena_heights[base + z1 * GRID_RES + x0];
    let h11 = arena_heights[base + z1 * GRID_RES + x1];
    return mix(mix(h00, h10, fx), mix(h01, h11, fx), fz);
}

fn sample_terrain_normal(arena_id: u32, x: f32, z: f32) -> vec3<f32> {
    let e = 0.5;
    let hx0 = sample_terrain_height(arena_id, x - e, z);
    let hx1 = sample_terrain_height(arena_id, x + e, z);
    let hz0 = sample_terrain_height(arena_id, x, z - e);
    let hz1 = sample_terrain_height(arena_id, x, z + e);
    return normalize(vec3<f32>(hx0 - hx1, 2.0 * e, hz0 - hz1));
}

// Ray-OBB slab intersection; returns hit distance or max_dist if miss
fn ray_obb_hit(ro: vec3<f32>, rd: vec3<f32>, max_d: f32, obb: GpuObb) -> f32 {
    let lo = quat_rot(obb.inv_rot, ro - obb.center_valid.xyz);
    let ld = quat_rot(obb.inv_rot, rd);
    let he = obb.half_extents.xyz;
    var tmin = 0.0;
    var tmax = max_d;

    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        let o = lo[axis];
        let d = ld[axis];
        let h = he[axis];
        if (abs(d) < 1e-6) {
            if (o < -h || o > h) { return max_d; }
        } else {
            let inv_d = 1.0 / d;
            var t1 = (-h - o) * inv_d;
            var t2 = ( h - o) * inv_d;
            if (t1 > t2) { let tmp = t1; t1 = t2; t2 = tmp; }
            tmin = max(tmin, t1);
            tmax = min(tmax, t2);
            if (tmin > tmax) { return max_d; }
        }
    }
    return tmin;
}

// Forward raycast against terrain + arena OBBs (matches dust-sim 14m obstacle raycasts)
fn cast_world_ray(arena_id: u32, ro: vec3<f32>, rd: vec3<f32>, max_d: f32) -> f32 {
    var best = max_d;
    // 1. Arena OBBs (buildings, stepped ledges, rubble boulders)
    let nb = arena_headers[arena_id].num_boxes;
    let box_base = arena_id * MAX_BOXES;
    for (var b = 0u; b < nb; b = b + 1u) {
        let t = ray_obb_hit(ro, rd, best, arena_boxes[box_base + b]);
        if (t < best) { best = t; }
    }
    // 2. Terrain raymarch (14 coarse steps + bisection)
    let steps = 14u;
    let dt = best / f32(steps);
    var prev_t = 0.0;
    for (var s = 1u; s <= steps; s = s + 1u) {
        let t = f32(s) * dt;
        let p = ro + rd * t;
        let th = sample_terrain_height(arena_id, p.x, p.z);
        if (p.y <= th) {
            // Refine intersection
            var lo = prev_t;
            var hi = t;
            for (var k = 0u; k < 4u; k = k + 1u) {
                let mid = 0.5 * (lo + hi);
                let mp = ro + rd * mid;
                if (mp.y <= sample_terrain_height(arena_id, mp.x, mp.z)) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return min(best, hi);
        }
        prev_t = t;
    }
    return best;
}

// Downward ground/structure height query at (x, z) from top_y
fn probe_ground_y(arena_id: u32, x: f32, top_y: f32, z: f32) -> f32 {
    var h = sample_terrain_height(arena_id, x, z);
    let ro = vec3<f32>(x, top_y, z);
    let rd = vec3<f32>(0.0, -1.0, 0.0);
    let nb = arena_headers[arena_id].num_boxes;
    let box_base = arena_id * MAX_BOXES;
    for (var b = 0u; b < nb; b = b + 1u) {
        let obb = arena_boxes[box_base + b];
        // Quick XZ bounding sphere reject
        let dx = x - obb.center_valid.x;
        let dz = z - obb.center_valid.z;
        let max_r = max(obb.half_extents.x, max(obb.half_extents.y, obb.half_extents.z)) * 1.8;
        if (dx * dx + dz * dz > max_r * max_r) { continue; }
        let t = ray_obb_hit(ro, rd, 12.0, obb);
        if (t < 11.99) {
            h = max(h, top_y - t);
        }
    }
    return h;
}

// ---- XPBD Rigid-Body Constraint Solvers (Operating on Local `array<Body, 9>`) ----
fn solve_point_anchor(
    b1: ptr<function, Body>,
    b2: ptr<function, Body>,
    r1_local: vec3<f32>,
    r2_local: vec3<f32>,
) {
    let r1 = quat_rot((*b1).quat, r1_local);
    let r2 = quat_rot((*b2).quat, r2_local);
    let p1 = (*b1).pos_invm.xyz + r1;
    let p2 = (*b2).pos_invm.xyz + r2;
    let dx = p2 - p1;
    let c = length(dx);
    if (c < 1e-6) { return; }
    let n = dx / c;

    let rn1 = cross(r1, n);
    let rn2 = cross(r2, n);
    let irn1 = apply_inv_i_world((*b1).quat, (*b1).inv_i_pad.xyz, rn1);
    let irn2 = apply_inv_i_world((*b2).quat, (*b2).inv_i_pad.xyz, rn2);
    let w1 = (*b1).pos_invm.w + dot(rn1, irn1);
    let w2 = (*b2).pos_invm.w + dot(rn2, irn2);
    let w_sum = w1 + w2;
    if (w_sum < 1e-8) { return; }

    let lam = c / w_sum;
    (*b1).pos_invm = vec4<f32>((*b1).pos_invm.xyz + n * (lam * (*b1).pos_invm.w), (*b1).pos_invm.w);
    (*b2).pos_invm = vec4<f32>((*b2).pos_invm.xyz - n * (lam * (*b2).pos_invm.w), (*b2).pos_invm.w);

    let dq1 = 0.5 * quat_mul(vec4<f32>(irn1 * lam, 0.0), (*b1).quat);
    let dq2 = -0.5 * quat_mul(vec4<f32>(irn2 * lam, 0.0), (*b2).quat);
    (*b1).quat = quat_norm((*b1).quat + dq1);
    (*b2).quat = quat_norm((*b2).quat + dq2);
}

// Rotate b2 by +corr and b1 by -corr around unit world axis to eliminate angle_err
fn solve_ang_axis(
    b1: ptr<function, Body>,
    b2: ptr<function, Body>,
    axis: vec3<f32>,
    angle_err: f32,
) {
    if (abs(angle_err) < 1e-5) { return; }
    let ia1 = apply_inv_i_world((*b1).quat, (*b1).inv_i_pad.xyz, axis);
    let ia2 = apply_inv_i_world((*b2).quat, (*b2).inv_i_pad.xyz, axis);
    let w1 = dot(axis, ia1);
    let w2 = dot(axis, ia2);
    let w_sum = w1 + w2;
    if (w_sum < 1e-8) { return; }
    let lam = angle_err / w_sum;
    let dq1 = -0.5 * quat_mul(vec4<f32>(ia1 * lam, 0.0), (*b1).quat);
    let dq2 =  0.5 * quat_mul(vec4<f32>(ia2 * lam, 0.0), (*b2).quat);
    (*b1).quat = quat_norm((*b1).quat + dq1);
    (*b2).quat = quat_norm((*b2).quat + dq2);
}

// Coupled XPBD compliant angular motor with Rayleigh damping (Müller et al. 2020):
// Runs INSIDE the Gauss-Seidel loop right alongside ground contacts & point anchors so
// foot-ground reaction forces transfer 100% directly into launching & driving the 8.5kg chassis!
fn solve_motor_xpbd(
    b1: ptr<function, Body>,
    b2: ptr<function, Body>,
    axis: vec3<f32>,
    cur_angle: f32,
    prev_angle: f32,
    target_angle: f32,
    stiffness: f32,
    damping: f32,
    max_force: f32,
    h: f32,
    lam_prev: f32,
) -> f32 {
    let ia1 = apply_inv_i_world((*b1).quat, (*b1).inv_i_pad.xyz, axis);
    let ia2 = apply_inv_i_world((*b2).quat, (*b2).inv_i_pad.xyz, axis);
    let w_sum = dot(axis, ia1) + dot(axis, ia2);
    if (w_sum < 1e-8) { return lam_prev; }

    let h2 = h * h;
    let alpha = 1.0 / (max(stiffness, 1e-4) * h2);
    let gamma = damping / (max(stiffness, 1e-4) * h);
    let c_err = target_angle - cur_angle;
    let d_ang = cur_angle - prev_angle;
    let denom = (1.0 + gamma) * w_sum + alpha;
    let dlam = (c_err - alpha * lam_prev - gamma * d_ang) / denom;
    let max_lam = max_force * h2;
    let lam_new = clamp(lam_prev + dlam, -max_lam, max_lam);
    let dl = lam_new - lam_prev;
    if (abs(dl) > 1e-9) {
        let dq1 = -0.5 * quat_mul(vec4<f32>(ia1 * dl, 0.0), (*b1).quat);
        let dq2 =  0.5 * quat_mul(vec4<f32>(ia2 * dl, 0.0), (*b2).quat);
        (*b1).quat = quat_norm((*b1).quat + dq1);
        (*b2).quat = quat_norm((*b2).quat + dq2);
    }
    return lam_new;
}

struct ContactHit {
    pen: f32,
    normal: vec3<f32>,
};

// Check sphere contact at world_p with radius against terrain & all arena OBBs
fn check_world_contact(arena_id: u32, p: vec3<f32>, radius: f32) -> ContactHit {
    var hit = ContactHit(0.0, vec3<f32>(0.0, 1.0, 0.0));

    // 1. Terrain contact
    let th = sample_terrain_height(arena_id, p.x, p.z);
    let t_pen = (th + radius) - p.y;
    if (t_pen > hit.pen) {
        hit.pen = t_pen;
        hit.normal = sample_terrain_normal(arena_id, p.x, p.z);
    }

    // 2. Arena OBB contacts (buildings, stepped ledges, rubble boulders)
    let nb = arena_headers[arena_id].num_boxes;
    let box_base = arena_id * MAX_BOXES;
    for (var b = 0u; b < nb; b = b + 1u) {
        let obb = arena_boxes[box_base + b];
        let diff = p - obb.center_valid.xyz;
        let he = obb.half_extents.xyz;
        let bound = max(he.x, max(he.y, he.z)) * 1.8 + radius;
        if (dot(diff, diff) > bound * bound) { continue; }

        let lp = quat_rot(obb.inv_rot, diff);
        let q = clamp(lp, -he, he);
        let delta = lp - q;
        let dist_sq = dot(delta, delta);
        if (dist_sq < radius * radius) {
            var ln = vec3<f32>(0.0, 1.0, 0.0);
            var pen = 0.0;
            if (dist_sq > 1e-8) {
                let d = sqrt(dist_sq);
                ln = delta / d;
                pen = radius - d;
            } else {
                // Inside box: push out along shallowest axis
                let ox = he.x - abs(lp.x);
                let oy = he.y - abs(lp.y);
                let oz = he.z - abs(lp.z);
                if (oy <= ox && oy <= oz) {
                    ln = vec3<f32>(0.0, select(-1.0, 1.0, lp.y >= 0.0), 0.0);
                    pen = oy + radius;
                } else if (ox <= oz) {
                    ln = vec3<f32>(select(-1.0, 1.0, lp.x >= 0.0), 0.0, 0.0);
                    pen = ox + radius;
                } else {
                    ln = vec3<f32>(0.0, 0.0, select(-1.0, 1.0, lp.z >= 0.0));
                    pen = oz + radius;
                }
            }
            if (pen > hit.pen) {
                hit.pen = pen;
                hit.normal = normalize(quat_rot(obb.rot, ln));
            }
        }
    }
    return hit;
}

// Position-Level XPBD Contact with Split-Impulse Depenetration & Exact Static Coulomb Friction
// (Müller et al. 2020 + Split-Impulse):
// - Pins contacting feet inside the Gauss-Seidel loop so hip/knee motors drive the 10.8kg chassis!
// - Any pre-existing overlap is pushed out via split-impulse (shifts prev_p_body too) so depenetration
//   NEVER injects fake upward slingshot velocity!
fn solve_contact_xpbd(
    b: ptr<function, Body>,
    prev_p_body: ptr<function, vec3<f32>>,
    prev_q_body: vec4<f32>,
    arena_id: u32,
    local_pt: vec3<f32>,
    radius: f32,
    mu: f32,
    lam_n_prev: f32,
    allow_depen: bool,
) -> f32 {
    let r = quat_rot((*b).quat, local_pt);
    let p = (*b).pos_invm.xyz + r;
    let c = check_world_contact(arena_id, p, radius);
    if (c.pen <= 0.0) { return lam_n_prev; }

    let n = c.normal;
    let rn = cross(r, n);
    let irn = apply_inv_i_world((*b).quat, (*b).inv_i_pad.xyz, rn);
    let wn = (*b).pos_invm.w + dot(rn, irn);
    if (wn < 1e-8) { return lam_n_prev; }

    let p_prev = (*prev_p_body) + quat_rot(prev_q_body, local_pt);
    let inward_move = max(0.0, dot(p_prev - p, n));
    let depen = select(0.0, max(0.0, c.pen - inward_move), allow_depen);

    let dlam_n = c.pen / wn;
    let lam_n_new = lam_n_prev + dlam_n;
    (*b).pos_invm = vec4<f32>((*b).pos_invm.xyz + n * (dlam_n * (*b).pos_invm.w), (*b).pos_invm.w);
    let dq_n = 0.5 * quat_mul(vec4<f32>(irn * dlam_n, 0.0), (*b).quat);
    (*b).quat = quat_norm((*b).quat + dq_n);

    // Split-impulse: shift prev_p_body by pure pre-existing depenetration so (pos - prev_pos)/h has zero fake bounce!
    if (depen > 1e-6) {
        let dlam_depen = depen / wn;
        *prev_p_body = (*prev_p_body) + n * (dlam_depen * (*b).pos_invm.w);
    }

    // Position-level Static Coulomb Friction against previous substep material point
    let r_new = quat_rot((*b).quat, local_pt);
    let p_new = (*b).pos_invm.xyz + r_new;
    let p_prev2 = (*prev_p_body) + quat_rot(prev_q_body, local_pt);
    let dp = p_new - p_prev2;
    let dp_t = dp - n * dot(dp, n);
    let t_len = length(dp_t);
    if (t_len > 1e-6) {
        let t_dir = dp_t / t_len;
        let rt = cross(r_new, t_dir);
        let irt = apply_inv_i_world((*b).quat, (*b).inv_i_pad.xyz, rt);
        let wt = (*b).pos_invm.w + dot(rt, irt);
        if (wt > 1e-8) {
            let max_lam_t = mu * lam_n_new;
            let lam_t = min(t_len / wt, max_lam_t);
            (*b).pos_invm = vec4<f32>((*b).pos_invm.xyz - t_dir * (lam_t * (*b).pos_invm.w), (*b).pos_invm.w);
            let dq_t = -0.5 * quat_mul(vec4<f32>(irt * lam_t, 0.0), (*b).quat);
            (*b).quat = quat_norm((*b).quat + dq_t);
        }
    }
    return lam_n_new;
}

// Post-velocity restitution cancellation (zero bounce on landing)
fn cancel_contact_bounce(
    b: ptr<function, Body>,
    arena_id: u32,
    local_pt: vec3<f32>,
    radius: f32,
) {
    let r = quat_rot((*b).quat, local_pt);
    let p = (*b).pos_invm.xyz + r;
    let c = check_world_contact(arena_id, p, radius + 0.004);
    if (c.pen <= 0.0) { return; }
    let n = c.normal;
    let v_pt = (*b).vel_pad.xyz + cross((*b).angvel_pad.xyz, r);
    let vn = dot(v_pt, n);
    if (vn < 0.0) {
        let rn = cross(r, n);
        let irn = apply_inv_i_world((*b).quat, (*b).inv_i_pad.xyz, rn);
        let wn = (*b).pos_invm.w + dot(rn, irn);
        if (wn > 1e-8) {
            let jn = -vn / wn;
            (*b).vel_pad = vec4<f32>((*b).vel_pad.xyz + n * (jn * (*b).pos_invm.w), 0.0);
            (*b).angvel_pad = vec4<f32>((*b).angvel_pad.xyz + irn * jn, 0.0);
        }
    }
}

// ---- Reset & Target Helpers ----
fn pick_target(
    arena_id: u32,
    c_pos: vec3<f32>,
    c_rot: vec4<f32>,
    rng: ptr<function, u32>,
    out_pos: ptr<function, vec3<f32>>,
    out_vel: ptr<function, vec3<f32>>,
) {
    let hdr = arena_headers[arena_id];
    let n_lm = hdr.num_landmarks;
    let lm_prob = select(0.35, 0.85, hdr.arena_kind != 0u);
    if (sp.stage >= 1u && n_lm > 0u && rng_f32(rng) < lm_prob) {
        let start_i = pcg_next(rng) % n_lm;
        for (var k = 0u; k < n_lm; k = k + 1u) {
            let lm = arena_landmarks[arena_id * MAX_LANDMARKS + ((start_i + k) % n_lm)].pos_valid.xyz;
            if (length(lm - c_pos) > 3.5) {
                *out_pos = lm;
                *out_vel = vec3<f32>(0.0);
                return;
            }
        }
    }

    var dir = vec3<f32>(0.0, 0.0, -1.0);
    if (sp.stage == 0u && rng_f32(rng) < 0.50) {
        let fwd = quat_rot(c_rot, vec3<f32>(0.0, 0.0, -1.0));
        let base_yaw = atan2(-fwd.x, -fwd.z);
        let ang = base_yaw + rng_range(rng, -0.60, 0.60);
        dir = vec3<f32>(-sin(ang), 0.0, -cos(ang));
    } else {
        let ang = rng_range(rng, 0.0, TAU);
        dir = vec3<f32>(cos(ang), 0.0, sin(ang));
    }
    let dist = rng_range(rng, 12.0, 22.0);
    let bound = ARENA_HALF - 8.0;
    let tx = clamp(c_pos.x + dir.x * dist, -bound, bound);
    let tz = clamp(c_pos.z + dir.z * dist, -bound, bound);
    let ty = sample_terrain_height(arena_id, tx, tz) + 0.9;
    *out_pos = vec3<f32>(tx, ty, tz);

    if (sp.target_speed > 0.01) {
        let va = rng_range(rng, 0.0, TAU);
        *out_vel = vec3<f32>(cos(va), 0.0, sin(va)) * sp.target_speed;
    } else {
        *out_vel = vec3<f32>(0.0);
    }
}

fn do_reset_env(env: u32) {
    let b_base = env * NUM_BODIES;
    var emeta = metas[env];
    var rng = emeta.flags.w;
    if (rng == 0u) {
        rng = sp.rng_seed ^ (env * 1664525u + 1013904223u);
    }

    let arena_id = env % NUM_ARENAS;
    // Domain Randomization for seamless GPU-XPBD -> CPU-Rapier3D transfer!
    let mass_scale = select(1.0, rng_range(&rng, 0.85, 1.15), sp.stage >= 1u);
    let fric_scale = select(1.0, rng_range(&rng, 0.72, 1.25), sp.stage >= 1u);
    let motor_scale = select(1.0, rng_range(&rng, 0.82, 1.18), sp.stage >= 1u);

    let hdr = arena_headers[arena_id];
    var sx = rng_range(&rng, -9.0, 9.0);
    var sz = rng_range(&rng, -9.0, 9.0);
    var gy = sample_terrain_height(arena_id, sx, sz);
    var yaw = rng_range(&rng, 0.0, TAU);
    var has_paired_target = false;
    var paired_target = vec3<f32>(0.0);

    if (hdr.num_spawns > 0u && (sp.force_orient_mode == 0u || sp.force_orient_mode == 1u)) {
        let sp_idx = pcg_next(&rng) % hdr.num_spawns;
        let sc = arena_spawns[arena_id * MAX_SPAWNS + sp_idx];
        sx = sc.spawn_pos_yaw.x + rng_range(&rng, -0.25, 0.25);
        sz = sc.spawn_pos_yaw.z + rng_range(&rng, -0.25, 0.25);
        gy = sc.spawn_pos_yaw.y;
        yaw = sc.spawn_pos_yaw.w + rng_range(&rng, -0.35, 0.35);
        if (sc.target_pos_flags.w > 0.5) {
            has_paired_target = true;
            paired_target = sc.target_pos_flags.xyz;
        }
    }

    var orient_mode = sp.force_orient_mode;
    if (orient_mode == 0u) {
        if (sp.random_orient_prob > 0.0 && rng_f32(&rng) < sp.random_orient_prob) {
            orient_mode = 2u + (pcg_next(&rng) % 4u); // 2=Back, 3=Side, 4=Tumble, 5=Faceplant
        } else {
            orient_mode = 1u; // Upright
        }
    }

    var spawn_pos = vec3<f32>(sx, gy + 1.22, sz);
    var spawn_rot = quat_from_axis_angle(vec3<f32>(0.0, 1.0, 0.0), yaw);
    var spawn_angvel = vec3<f32>(0.0);
    var is_recovery = 0u;

    if (orient_mode == 2u) {
        // DroppedOnBack
        let roll = PI + rng_range(&rng, -0.40, 0.40);
        let pitch = rng_range(&rng, -0.28, 0.28);
        spawn_pos = vec3<f32>(sx, gy + rng_range(&rng, 0.85, 1.50), sz);
        spawn_rot = quat_from_euler_yxz(yaw, pitch, roll);
        spawn_angvel = vec3<f32>(rng_range(&rng, -1.4, 1.4), rng_range(&rng, -1.4, 1.4), rng_range(&rng, -1.8, 1.8));
        is_recovery = 1u;
    } else if (orient_mode == 3u) {
        // DroppedOnSide
        let side = select(-1.0, 1.0, rng_f32(&rng) < 0.5);
        let roll = side * (FRAC_PI_2 + rng_range(&rng, -0.32, 0.32));
        let pitch = rng_range(&rng, -0.25, 0.25);
        spawn_pos = vec3<f32>(sx, gy + rng_range(&rng, 0.85, 1.40), sz);
        spawn_rot = quat_from_euler_yxz(yaw, pitch, roll);
        spawn_angvel = vec3<f32>(rng_range(&rng, -1.2, 1.2), 0.0, rng_range(&rng, -1.6, 1.6));
        is_recovery = 1u;
    } else if (orient_mode == 4u) {
        // AirDropTumble
        let roll = rng_range(&rng, 0.0, TAU);
        let pitch = rng_range(&rng, -1.1, 1.1);
        spawn_pos = vec3<f32>(sx, gy + rng_range(&rng, 1.7, 3.0), sz);
        spawn_rot = quat_from_euler_yxz(yaw, pitch, roll);
        spawn_angvel = vec3<f32>(rng_range(&rng, -2.8, 2.8), rng_range(&rng, -2.4, 2.4), rng_range(&rng, -3.2, 3.2));
        is_recovery = 1u;
    } else if (orient_mode == 5u) {
        // Faceplant (nose-down pitch crash from gunfire or stumbling off a ledge!)
        let roll = rng_range(&rng, -0.55, 0.55);
        let pitch = rng_range(&rng, -1.45, -0.95);
        spawn_pos = vec3<f32>(sx, gy + rng_range(&rng, 0.75, 1.15), sz);
        spawn_rot = quat_from_euler_yxz(yaw, pitch, roll);
        spawn_angvel = vec3<f32>(rng_range(&rng, -2.0, -0.4), 0.0, rng_range(&rng, -1.2, 1.2));
        is_recovery = 1u;
    }

    // Chassis body (mass ~8.5 kg * mass_scale)
    let m_c = 8.5 * mass_scale;
    let inv_i_c = vec3<f32>(
        3.0 / (m_c * (0.17 * 0.17 + 0.56 * 0.56)),
        3.0 / (m_c * (0.38 * 0.38 + 0.56 * 0.56)),
        3.0 / (m_c * (0.38 * 0.38 + 0.17 * 0.17))
    );
    bodies[b_base + 0u] = Body(
        vec4<f32>(spawn_pos, 1.0 / m_c),
        spawn_rot,
        vec4<f32>(0.0),
        vec4<f32>(spawn_angvel, 0.0),
        vec4<f32>(inv_i_c, 0.0),
    );

    // 4 Femurs (1..4) and 4 Shins (5..8)
    let m_f = 1.25 * mass_scale;
    let i_f_xy = m_f * (LEG_FEMUR_RADIUS * LEG_FEMUR_RADIUS * 0.25 + (2.0 * LEG_FEMUR_HALF) * (2.0 * LEG_FEMUR_HALF) / 12.0);
    let i_f_z = m_f * LEG_FEMUR_RADIUS * LEG_FEMUR_RADIUS * 0.5;
    let inv_i_f = vec3<f32>(1.0 / i_f_xy, 1.0 / i_f_xy, 1.0 / i_f_z);

    let m_s = 1.0 * mass_scale;
    let i_s_xy = m_s * (LEG_SHIN_RADIUS * LEG_SHIN_RADIUS * 0.25 + (2.0 * LEG_SHIN_HALF) * (2.0 * LEG_SHIN_HALF) / 12.0);
    let i_s_z = m_s * LEG_SHIN_RADIUS * LEG_SHIN_RADIUS * 0.5;
    let inv_i_s = vec3<f32>(1.0 / i_s_xy, 1.0 / i_s_xy, 1.0 / i_s_z);

    for (var leg = 0u; leg < 4u; leg = leg + 1u) {
        let hip_world = spawn_pos + quat_rot(spawn_rot, leg_offset(leg));
        let f_rot = quat_norm(quat_mul(spawn_rot, leg_hip_f1_rot(leg)));
        let f_pos = hip_world + quat_rot(f_rot, vec3<f32>(0.0, 0.0, -LEG_FEMUR_HALF));
        bodies[b_base + 1u + leg] = Body(
            vec4<f32>(f_pos, 1.0 / m_f),
            f_rot,
            vec4<f32>(0.0),
            vec4<f32>(spawn_angvel, 0.0),
            vec4<f32>(inv_i_f, 0.0),
        );

        let knee_world = f_pos + quat_rot(f_rot, vec3<f32>(0.0, 0.0, -LEG_FEMUR_HALF));
        let kn_q = quat_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), leg_knee_neutral_pitch(leg));
        let s_rot = quat_norm(quat_mul(f_rot, kn_q));
        let s_pos = knee_world + quat_rot(s_rot, vec3<f32>(0.0, 0.0, -LEG_SHIN_HALF));
        bodies[b_base + 5u + leg] = Body(
            vec4<f32>(s_pos, 1.0 / m_s),
            s_rot,
            vec4<f32>(0.0),
            vec4<f32>(spawn_angvel, 0.0),
            vec4<f32>(inv_i_s, 0.0),
        );
    }

    // Leg severing battle-damage drills
    var sev_mask = sp.force_sever_mask;
    var mid_sever = 99999u;
    if (sev_mask == 0u && sp.sever_leg_prob > 0.0 && rng_f32(&rng) < sp.sever_leg_prob) {
        if (rng_f32(&rng) < 0.60) {
            let l_idx = pcg_next(&rng) % 4u;
            sev_mask = 1u << l_idx;
        } else {
            mid_sever = 25u + (pcg_next(&rng) % 110u);
        }
    }

    var leg_int = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    for (var l = 0u; l < 4u; l = l + 1u) {
        if ((sev_mask & (1u << l)) != 0u) {
            leg_int[l] = 0.0;
        }
    }

    var t_pos = vec3<f32>(0.0);
    var t_vel = vec3<f32>(0.0);
    if (has_paired_target) {
        t_pos = paired_target;
        t_vel = vec3<f32>(0.0);
    } else {
        pick_target(arena_id, spawn_pos, spawn_rot, &rng, &t_pos, &t_vel);
    }

    let init_up = quat_rot(spawn_rot, vec3<f32>(0.0, 1.0, 0.0)).y;
    let init_clr = spawn_pos.y - gy;
    emeta.target_pos = vec4<f32>(t_pos, init_clr);
    emeta.target_vel = vec4<f32>(t_vel, 0.0);
    emeta.prev_act[0] = vec4<f32>(0.0);
    emeta.prev_act[1] = vec4<f32>(0.0);
    emeta.prev_act[2] = vec4<f32>(0.0);
    emeta.foot_air = vec4<f32>(0.0);
    emeta.foot_contacts = vec4<f32>(0.0);
    emeta.prev_foot_contacts = vec4<f32>(0.0);
    emeta.leg_integrity = leg_int;
    emeta.recent_hit = vec4<f32>(0.0);
    emeta.rand_params = vec4<f32>(mass_scale, fric_scale, motor_scale, f32(arena_id));
    emeta.scalars_a = vec4<f32>(0.0, 0.0, init_up, rng_range(&rng, 0.0, TAU));
    emeta.scalars_b = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    emeta.flags = vec4<u32>(is_recovery, is_recovery, mid_sever, rng);
    emeta.counts = vec4<u32>(0u, 0u, sev_mask, 0u);
    emeta.seek_state = vec4<f32>(0.0, 0.0, 1.0, gy);
    metas[env] = emeta;
}

fn write_observation(env: u32, b_arr: ptr<function, array<Body, 9>>, emeta: ptr<function, EnvMeta>) -> vec4<f32> {
    let arena_id = u32((*emeta).rand_params.w);
    let c_pos = (*b_arr)[0].pos_invm.xyz;
    let c_rot = (*b_arr)[0].quat;
    let c_vel = (*b_arr)[0].vel_pad.xyz;
    let c_ang = (*b_arr)[0].angvel_pad.xyz;
    let base = env * HOUND_OBS_DIM;

    // 0..3: local gravity
    let lg = quat_rot_inv(c_rot, vec3<f32>(0.0, -1.0, 0.0));
    raw_obs_out[base + 0u] = lg.x;
    raw_obs_out[base + 1u] = lg.y;
    raw_obs_out[base + 2u] = lg.z;

    // 3..6: local linvel / 8
    let lv = clamp(quat_rot_inv(c_rot, c_vel) / 8.0, vec3<f32>(-3.0), vec3<f32>(3.0));
    raw_obs_out[base + 3u] = lv.x;
    raw_obs_out[base + 4u] = lv.y;
    raw_obs_out[base + 5u] = lv.z;

    // 6..9: local angvel / 6
    let la = clamp(quat_rot_inv(c_rot, c_ang) / 6.0, vec3<f32>(-3.0), vec3<f32>(3.0));
    raw_obs_out[base + 6u] = la.x;
    raw_obs_out[base + 7u] = la.y;
    raw_obs_out[base + 8u] = la.z;

    // 9..21: 12 joint angles, 21..33: 12 joint velocities
    let sev_mask = (*emeta).counts.z;
    for (var leg = 0u; leg < 4u; leg = leg + 1u) {
        let jb = leg * 3u;
        if ((sev_mask & (1u << leg)) != 0u) {
            raw_obs_out[base + 9u + jb + 0u] = 0.0;
            raw_obs_out[base + 9u + jb + 1u] = 0.0;
            raw_obs_out[base + 9u + jb + 2u] = 0.0;
            raw_obs_out[base + 21u + jb + 0u] = 0.0;
            raw_obs_out[base + 21u + jb + 1u] = 0.0;
            raw_obs_out[base + 21u + jb + 2u] = 0.0;
            continue;
        }
        let fb = (*b_arr)[1u + leg];
        let sb = (*b_arr)[5u + leg];
        let f1_hip = quat_norm(quat_mul(c_rot, leg_hip_f1_rot(leg)));
        let rel_hip = quat_mul(quat_conj(f1_hip), fb.quat);
        let yxz = quat_to_yxz(rel_hip);

        let f1_kn = quat_norm(quat_mul(fb.quat, quat_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), leg_knee_neutral_pitch(leg))));
        let rel_kn = quat_mul(quat_conj(f1_kn), sb.quat);
        let kn_ang = twist_angle_x(rel_kn);

        raw_obs_out[base + 9u + jb + 0u] = clamp(yxz.x / HIP_ROLL_LIMIT, -1.5, 1.5);
        raw_obs_out[base + 9u + jb + 1u] = clamp(yxz.y / HIP_PITCH_LIMIT, -1.5, 1.5);
        raw_obs_out[base + 9u + jb + 2u] = clamp(kn_ang / KNEE_PITCH_LIMIT, -1.5, 1.5);

        let rel_hw = fb.angvel_pad.xyz - c_ang;
        raw_obs_out[base + 21u + jb + 0u] = clamp(dot(rel_hw, quat_rot(f1_hip, vec3<f32>(0.0, 1.0, 0.0))) / 10.0, -2.0, 2.0);
        raw_obs_out[base + 21u + jb + 1u] = clamp(dot(rel_hw, quat_rot(f1_hip, vec3<f32>(1.0, 0.0, 0.0))) / 10.0, -2.0, 2.0);
        raw_obs_out[base + 21u + jb + 2u] = clamp(dot(sb.angvel_pad.xyz - fb.angvel_pad.xyz, quat_rot(f1_kn, vec3<f32>(1.0, 0.0, 0.0))) / 10.0, -2.0, 2.0);
    }

    // 33..45: 12 prev actions
    for (var k = 0u; k < 3u; k = k + 1u) {
        let v4 = (*emeta).prev_act[k];
        raw_obs_out[base + 33u + k * 4u + 0u] = v4.x;
        raw_obs_out[base + 33u + k * 4u + 1u] = v4.y;
        raw_obs_out[base + 33u + k * 4u + 2u] = v4.z;
        raw_obs_out[base + 33u + k * 4u + 3u] = v4.w;
    }

    // 45..49: 4 foot contacts
    raw_obs_out[base + 45u] = (*emeta).foot_contacts.x;
    raw_obs_out[base + 46u] = (*emeta).foot_contacts.y;
    raw_obs_out[base + 47u] = (*emeta).foot_contacts.z;
    raw_obs_out[base + 48u] = (*emeta).foot_contacts.w;

    // 49..53: local target dir + normalized dist
    let to_t = (*emeta).target_pos.xyz - c_pos;
    let dist = length(to_t);
    var ldir = vec3<f32>(0.0, 0.0, -1.0);
    if (dist > 1e-4) {
        ldir = quat_rot_inv(c_rot, to_t / dist);
    }
    raw_obs_out[base + 49u] = ldir.x;
    raw_obs_out[base + 50u] = ldir.y;
    raw_obs_out[base + 51u] = ldir.z;
    raw_obs_out[base + 52u] = clamp(dist / 25.0, 0.0, 1.0);

    // Yaw frame for 7 obstacle raycasts + 6 height probes
    let fwd_w = quat_rot(c_rot, vec3<f32>(0.0, 0.0, -1.0));
    var yaw_fwd = vec3<f32>(fwd_w.x, 0.0, fwd_w.z);
    if (dot(yaw_fwd, yaw_fwd) < 1e-4) {
        yaw_fwd = vec3<f32>(0.0, 0.0, -1.0);
    } else {
        yaw_fwd = normalize(yaw_fwd);
    }
    let yaw_right = vec3<f32>(-yaw_fwd.z, 0.0, yaw_fwd.x);

    // 53..60: 7 low-slung chest/knee-level obstacle raycasts (-60..+60 deg, range 14m)
    let ro = c_pos - vec3<f32>(0.0, 0.15, 0.0);
    var center_ray_sum = 0.0;
    for (var i = 0u; i < 7u; i = i + 1u) {
        let rad = (-60.0 + f32(i) * 20.0) * (PI / 180.0);
        let rd = normalize(yaw_fwd * cos(rad) + yaw_right * sin(rad));
        let hit_d = cast_world_ray(arena_id, ro, rd, 14.0);
        let r_norm = clamp(hit_d / 14.0, 0.0, 1.0);
        raw_obs_out[base + 53u + i] = r_norm;
        if (i >= 2u && i <= 4u) {
            center_ray_sum += r_norm;
        }
    }
    let center_clear = center_ray_sum / 3.0;

    // 60..72: 12-point forward local elevation heightmap (4 forward rows x 3 lateral cols)
    let fwd_dists = array<f32, 4>(0.60, 1.25, 2.05, 3.05);
    let lat_offs = array<f32, 3>(-0.65, 0.0, 0.65);
    var fwd_step_h = -1.0;
    for (var r = 0u; r < 4u; r = r + 1u) {
        let fd = fwd_dists[r];
        for (var c = 0u; c < 3u; c = c + 1u) {
            let off = yaw_fwd * fd + yaw_right * lat_offs[c];
            let gy = probe_ground_y(arena_id, c_pos.x + off.x, c_pos.y + 3.5, c_pos.z + off.z);
            let h_norm = clamp((gy - c_pos.y) / 2.5, -1.0, 1.0);
            raw_obs_out[base + 60u + r * 3u + c] = h_norm;
            if (r < 3u && c == 1u) {
                fwd_step_h = max(fwd_step_h, h_norm);
            }
        }
    }

    // 72..76: leg integrity
    raw_obs_out[base + 72u] = (*emeta).leg_integrity.x;
    raw_obs_out[base + 73u] = (*emeta).leg_integrity.y;
    raw_obs_out[base + 74u] = (*emeta).leg_integrity.z;
    raw_obs_out[base + 75u] = (*emeta).leg_integrity.w;

    // 76..78: gait oscillator
    let phase = (*emeta).scalars_a.w;
    raw_obs_out[base + 76u] = sin(phase);
    raw_obs_out[base + 77u] = cos(phase);

    // 78..81: recent gunfire impact dir
    let aggro = clamp((*emeta).recent_hit.w / 1.5, 0.0, 1.0);
    raw_obs_out[base + 78u] = (*emeta).recent_hit.x * aggro;
    raw_obs_out[base + 79u] = (*emeta).recent_hit.y * aggro;
    raw_obs_out[base + 80u] = (*emeta).recent_hit.z * aggro;

    // 81..85: Biological animal seeking & 3D climb sense (pure forward vision + vestibular memory, NO 360 lidar!)
    let prev_clear = (*emeta).seek_state.z;
    let front_open_delta = clamp((center_clear - prev_clear) * 3.5, -1.0, 1.0);
    let new_prev_clear = prev_clear * 0.75 + center_clear * 0.25;

    let horiz_spd = length(vec2<f32>(c_vel.x, c_vel.z));
    var stuck_lvl = (*emeta).seek_state.x;
    if (dist > 2.6 && (horiz_spd < 0.60 || center_clear < 0.16)) {
        stuck_lvl = min(stuck_lvl + 0.05 / 1.4, 1.0);
    } else {
        stuck_lvl = max(stuck_lvl - 0.05 * 1.4, 0.0);
    }

    let yaw_norm = clamp(la.y * 2.0, -1.0, 1.0);
    let scan_mem = (*emeta).seek_state.y * 0.78 + yaw_norm * 0.22;
    let target_elev_diff = clamp(((*emeta).target_pos.y - c_pos.y) / 4.0, -1.0, 1.0);

    (*emeta).seek_state.x = stuck_lvl;
    (*emeta).seek_state.y = scan_mem;
    (*emeta).seek_state.z = new_prev_clear;

    raw_obs_out[base + 81u] = stuck_lvl;
    raw_obs_out[base + 82u] = scan_mem;
    raw_obs_out[base + 83u] = front_open_delta;
    raw_obs_out[base + 84u] = target_elev_diff;

    return vec4<f32>(center_clear, front_open_delta, fwd_step_h, 0.0);
}

// ============================================================================
// Kernel 1: Initialize / Reset All Envs & Write Initial Observations
// ============================================================================
@compute @workgroup_size(64)
fn init_envs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let env = gid.x;
    if (env >= sp.num_envs) { return; }
    do_reset_env(env);
    var b_arr: array<Body, 9>;
    let b_base = env * NUM_BODIES;
    for (var i = 0u; i < NUM_BODIES; i = i + 1u) {
        b_arr[i] = bodies[b_base + i];
    }
    var emeta = metas[env];
    // Stagger initial episode step counters in training mode so episode completions stream
    // continuously every iteration and decorrelate PPO minibatches (classic Isaac Gym trick!)
    if (sp.force_orient_mode == 0u && sp.max_steps > 64u) {
        let stagger = (env * 37u) % ((sp.max_steps * 3u) / 4u);
        emeta.scalars_a.x = f32(stagger);
    }
    let _info = write_observation(env, &b_arr, &emeta);
    metas[env] = emeta;
}

// ============================================================================
// Kernel 2: Step XPBD Articulated Physics (18 substeps) + Observe + Reward
// ============================================================================
@compute @workgroup_size(64)
fn step_xpbd_and_observe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let env = gid.x;
    if (env >= sp.num_envs) { return; }

    let b_base = env * NUM_BODIES;
    var b: array<Body, 9>;
    for (var i = 0u; i < NUM_BODIES; i = i + 1u) {
        b[i] = bodies[b_base + i];
    }
    var emeta = metas[env];
    let arena_id = u32(emeta.rand_params.w);
    let fric_scale = emeta.rand_params.y;
    let motor_scale = emeta.rand_params.z;
    var rng = emeta.flags.w;

    let prev_c_pos = b[0].pos_invm.xyz;

    // Low-pass action filter matching dust-sim (0.35 * prev + 0.65 * cmd)
    var prev_act_flat: array<f32, 12>;
    var cur_act: array<f32, 12>;
    for (var k = 0u; k < 3u; k = k + 1u) {
        let v = emeta.prev_act[k];
        prev_act_flat[k * 4u + 0u] = v.x;
        prev_act_flat[k * 4u + 1u] = v.y;
        prev_act_flat[k * 4u + 2u] = v.z;
        prev_act_flat[k * 4u + 3u] = v.w;
    }
    let act_base = env * HOUND_ACT_DIM;
    for (var j = 0u; j < HOUND_ACT_DIM; j = j + 1u) {
        let cmd = clamp(actions_in[act_base + j], -1.0, 1.0);
        cur_act[j] = prev_act_flat[j] * 0.20 + cmd * 0.80;
    }
    for (var k = 0u; k < 3u; k = k + 1u) {
        emeta.prev_act[k] = vec4<f32>(
            cur_act[k * 4u + 0u],
            cur_act[k * 4u + 1u],
            cur_act[k * 4u + 2u],
            cur_act[k * 4u + 3u],
        );
    }

    // Mid-episode leg severing shock!
    let cur_step = u32(emeta.scalars_a.x);
    if (cur_step == emeta.flags.z && emeta.counts.z == 0u) {
        let l_idx = pcg_next(&rng) % 4u;
        emeta.counts.z = emeta.counts.z | (1u << l_idx);
        emeta.leg_integrity[l_idx] = 0.0;
        let out_d = normalize(quat_rot(b[0].quat, leg_offset(l_idx)));
        b[1u + l_idx].vel_pad = vec4<f32>(b[1u + l_idx].vel_pad.xyz + out_d * 8.0 + vec3<f32>(0.0, 4.0, 0.0), 0.0);
        b[0].vel_pad = vec4<f32>(b[0].vel_pad.xyz - out_d * 1.2 + vec3<f32>(0.0, 0.5, 0.0), 0.0);
        emeta.recent_hit = vec4<f32>(quat_rot_inv(b[0].quat, out_d), 1.5);
    }

    // Random gunfire impulse poke
    if (sp.poke_prob > 0.0 && rng_f32(&rng) < sp.poke_prob) {
        let pdir = normalize(vec3<f32>(rng_range(&rng, -1.0, 1.0), rng_range(&rng, 0.1, 0.45), rng_range(&rng, -1.0, 1.0)));
        let mag = rng_range(&rng, 12.0, 24.0);
        b[0].vel_pad = vec4<f32>(b[0].vel_pad.xyz + pdir * (mag * b[0].pos_invm.w), 0.0);
        let torq = vec3<f32>(rng_range(&rng, -1.0, 1.0), rng_range(&rng, -0.5, 0.5), rng_range(&rng, -1.0, 1.0)) * (mag * 0.18);
        b[0].angvel_pad = vec4<f32>(b[0].angvel_pad.xyz + apply_inv_i_world(b[0].quat, b[0].inv_i_pad.xyz, torq), 0.0);
        emeta.recent_hit = vec4<f32>(quat_rot_inv(b[0].quat, -pdir), 1.5);
    }

    let sev_mask = emeta.counts.z;
    let ctrl_dt = 0.05; // 20Hz = 3 * 1/60s
    let substeps = 18u; // 6 XPBD substeps per 60Hz tick (h = 2.78ms)
    let h = ctrl_dt / f32(substeps);
    let foot_mu = 2.6 * fric_scale;
    let hull_mu = 0.55 * fric_scale;

    var foot_hit = vec4<f32>(0.0);

    for (var sub = 0u; sub < substeps; sub = sub + 1u) {
        var prev_pos: array<vec3<f32>, 9>;
        var prev_quat: array<vec4<f32>, 9>;
        var prev_j_ang: array<f32, 12>;

        // 1. Record pre-substep joint angles for exact XPBD motor Rayleigh damping + Gravity + Predict
        for (var leg = 0u; leg < 4u; leg = leg + 1u) {
            let jb = leg * 3u;
            if ((sev_mask & (1u << leg)) != 0u) {
                prev_j_ang[jb] = 0.0;
                prev_j_ang[jb + 1u] = 0.0;
                prev_j_ang[jb + 2u] = 0.0;
                continue;
            }
            let f_idx = 1u + leg;
            let s_idx = 5u + leg;
            let f1_hip = quat_norm(quat_mul(b[0].quat, leg_hip_f1_rot(leg)));
            let yxz = quat_to_yxz(quat_mul(quat_conj(f1_hip), b[f_idx].quat));
            let f1_kn = quat_norm(quat_mul(b[f_idx].quat, quat_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), leg_knee_neutral_pitch(leg))));
            let kn_ang = twist_angle_x(quat_mul(quat_conj(f1_kn), b[s_idx].quat));
            prev_j_ang[jb] = yxz.x;
            prev_j_ang[jb + 1u] = yxz.y;
            prev_j_ang[jb + 2u] = kn_ang;
        }

        for (var i = 0u; i < NUM_BODIES; i = i + 1u) {
            prev_pos[i] = b[i].pos_invm.xyz;
            prev_quat[i] = b[i].quat;
            b[i].vel_pad = vec4<f32>(b[i].vel_pad.xyz + vec3<f32>(0.0, -9.81 * h, 0.0), 0.0);
            b[i].pos_invm = vec4<f32>(b[i].pos_invm.xyz + b[i].vel_pad.xyz * h, b[i].pos_invm.w);
            let dq = 0.5 * h * quat_mul(vec4<f32>(b[i].angvel_pad.xyz, 0.0), b[i].quat);
            b[i].quat = quat_norm(b[i].quat + dq);
        }

        var lam_foot = vec4<f32>(0.0);
        var lam_knee = vec4<f32>(0.0);
        var lam_hull: array<f32, 10>;
        for (var k = 0u; k < 10u; k = k + 1u) { lam_hull[k] = 0.0; }
        var lam_motor: array<f32, 12>;
        for (var k = 0u; k < 12u; k = k + 1u) { lam_motor[k] = 0.0; }

        // 2. Coupled XPBD Gauss-Seidel Position Solver (6 iterations/substep):
        //    Split-Impulse Contacts (g_it == 0 only so joint push-off transfers full launch impulse!)
        //    + Static Coulomb Friction + Articulated Joint Anchors & Limits!
        for (var g_it = 0u; g_it < 6u; g_it = g_it + 1u) {
            let allow_depen = (g_it == 0u);
            // 2a. Foot & Knee Ground/OBB Contacts with Split-Impulse & Static Coulomb Friction
            for (var leg = 0u; leg < 4u; leg = leg + 1u) {
                let s_idx = 5u + leg;
                var bs = b[s_idx];
                var ps_prev = prev_pos[s_idx];
                let lf_prev = lam_foot[leg];
                let lf_new = solve_contact_xpbd(
                    &bs, &ps_prev, prev_quat[s_idx],
                    arena_id, vec3<f32>(0.0, 0.0, -LEG_SHIN_HALF), LEG_SHIN_RADIUS, foot_mu, lf_prev, allow_depen
                );
                lam_foot[leg] = lf_new;
                lam_knee[leg] = solve_contact_xpbd(
                    &bs, &ps_prev, prev_quat[s_idx],
                    arena_id, vec3<f32>(0.0, 0.0, LEG_SHIN_HALF), LEG_FEMUR_RADIUS, hull_mu, lam_knee[leg], allow_depen
                );
                prev_pos[s_idx] = ps_prev;
                b[s_idx] = bs;
                if (lf_new > lf_prev && (sev_mask & (1u << leg)) == 0u) {
                    foot_hit[leg] = 1.0;
                }
            }

            // 2b. Chassis 8 Corners + 2 Rounded Dorsal Spine Spheres
            var bc_c = b[0];
            var pc_prev = prev_pos[0];
            let hx = 0.34; let hy = 0.14; let hz = 0.52;
            lam_hull[0] = solve_contact_xpbd(&bc_c, &pc_prev, prev_quat[0], arena_id, vec3<f32>(-hx, -hy, -hz), 0.04, hull_mu, lam_hull[0], allow_depen);
            lam_hull[1] = solve_contact_xpbd(&bc_c, &pc_prev, prev_quat[0], arena_id, vec3<f32>( hx, -hy, -hz), 0.04, hull_mu, lam_hull[1], allow_depen);
            lam_hull[2] = solve_contact_xpbd(&bc_c, &pc_prev, prev_quat[0], arena_id, vec3<f32>(-hx, -hy,  hz), 0.04, hull_mu, lam_hull[2], allow_depen);
            lam_hull[3] = solve_contact_xpbd(&bc_c, &pc_prev, prev_quat[0], arena_id, vec3<f32>( hx, -hy,  hz), 0.04, hull_mu, lam_hull[3], allow_depen);
            lam_hull[4] = solve_contact_xpbd(&bc_c, &pc_prev, prev_quat[0], arena_id, vec3<f32>(-hx,  hy, -hz), 0.04, hull_mu, lam_hull[4], allow_depen);
            lam_hull[5] = solve_contact_xpbd(&bc_c, &pc_prev, prev_quat[0], arena_id, vec3<f32>( hx,  hy, -hz), 0.04, hull_mu, lam_hull[5], allow_depen);
            lam_hull[6] = solve_contact_xpbd(&bc_c, &pc_prev, prev_quat[0], arena_id, vec3<f32>(-hx,  hy,  hz), 0.04, hull_mu, lam_hull[6], allow_depen);
            lam_hull[7] = solve_contact_xpbd(&bc_c, &pc_prev, prev_quat[0], arena_id, vec3<f32>( hx,  hy,  hz), 0.04, hull_mu, lam_hull[7], allow_depen);
            lam_hull[8] = solve_contact_xpbd(&bc_c, &pc_prev, prev_quat[0], arena_id, vec3<f32>(0.0, 0.16, -0.32), 0.21, 0.40 * fric_scale, lam_hull[8], allow_depen);
            lam_hull[9] = solve_contact_xpbd(&bc_c, &pc_prev, prev_quat[0], arena_id, vec3<f32>(0.0, 0.16,  0.32), 0.21, 0.40 * fric_scale, lam_hull[9], allow_depen);
            prev_pos[0] = pc_prev;
            b[0] = bc_c;

            // 2c. Articulated Legs: Coupled XPBD Motors + Anchors + Limits (distal-to-proximal!)
            for (var leg = 0u; leg < 4u; leg = leg + 1u) {
                let jb = leg * 3u;
                let f_idx = 1u + leg;
                let s_idx = 5u + leg;
                var bf = b[f_idx];
                var bs = b[s_idx];

                // Knee Revolute Joint (Anchor + Swing Lock + Coupled XPBD Motor + Pitch Limits)
                solve_point_anchor(&bf, &bs, vec3<f32>(0.0, 0.0, -LEG_FEMUR_HALF), vec3<f32>(0.0, 0.0, LEG_SHIN_HALF));
                let f1_kn = quat_norm(quat_mul(bf.quat, quat_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), leg_knee_neutral_pitch(leg))));
                let kn_yxz = quat_to_yxz(quat_mul(quat_conj(f1_kn), bs.quat));
                solve_ang_axis(&bf, &bs, quat_rot(f1_kn, vec3<f32>(0.0, 1.0, 0.0)), -kn_yxz.x);
                solve_ang_axis(&bf, &bs, quat_rot(f1_kn, vec3<f32>(0.0, 0.0, 1.0)), -kn_yxz.z);
                if ((sev_mask & (1u << leg)) == 0u) {
                    let f1_kn_m = quat_norm(quat_mul(bf.quat, quat_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), leg_knee_neutral_pitch(leg))));
                    let kn_cur = twist_angle_x(quat_mul(quat_conj(f1_kn_m), bs.quat));
                    lam_motor[jb + 2u] = solve_motor_xpbd(
                        &bf, &bs,
                        quat_rot(f1_kn_m, vec3<f32>(1.0, 0.0, 0.0)),
                        kn_cur, prev_j_ang[jb + 2u], cur_act[jb + 2u] * KNEE_PITCH_LIMIT,
                        KNEE_K * motor_scale, KNEE_D * motor_scale, KNEE_MAXF * motor_scale, h,
                        lam_motor[jb + 2u]
                    );
                }
                let f1_kn2 = quat_norm(quat_mul(bf.quat, quat_from_axis_angle(vec3<f32>(1.0, 0.0, 0.0), leg_knee_neutral_pitch(leg))));
                let kn_lim = twist_angle_x(quat_mul(quat_conj(f1_kn2), bs.quat));
                if (kn_lim > KNEE_PITCH_LIMIT) {
                    solve_ang_axis(&bf, &bs, quat_rot(f1_kn2, vec3<f32>(1.0, 0.0, 0.0)), KNEE_PITCH_LIMIT - kn_lim);
                } else if (kn_lim < -KNEE_PITCH_LIMIT) {
                    solve_ang_axis(&bf, &bs, quat_rot(f1_kn2, vec3<f32>(1.0, 0.0, 0.0)), -KNEE_PITCH_LIMIT - kn_lim);
                }

                // Universal Hip Joint (Anchor + Axial Lock + Coupled XPBD Roll/Pitch Motors + Limits)
                if ((sev_mask & (1u << leg)) == 0u) {
                    var bc = b[0];
                    solve_point_anchor(&bc, &bf, leg_offset(leg), vec3<f32>(0.0, 0.0, LEG_FEMUR_HALF));
                    let f1_hip = quat_norm(quat_mul(bc.quat, leg_hip_f1_rot(leg)));
                    let yxz = quat_to_yxz(quat_mul(quat_conj(f1_hip), bf.quat));
                    solve_ang_axis(&bc, &bf, quat_rot(bf.quat, vec3<f32>(0.0, 0.0, 1.0)), -yxz.z);
                    lam_motor[jb] = solve_motor_xpbd(
                        &bc, &bf,
                        quat_rot(f1_hip, vec3<f32>(0.0, 1.0, 0.0)),
                        yxz.x, prev_j_ang[jb], cur_act[jb] * HIP_ROLL_LIMIT,
                        HIP_ROLL_K * motor_scale, HIP_ROLL_D * motor_scale, HIP_ROLL_MAXF * motor_scale, h,
                        lam_motor[jb]
                    );
                    let f1_hip_p = quat_norm(quat_mul(bc.quat, leg_hip_f1_rot(leg)));
                    let yxz_p = quat_to_yxz(quat_mul(quat_conj(f1_hip_p), bf.quat));
                    lam_motor[jb + 1u] = solve_motor_xpbd(
                        &bc, &bf,
                        quat_rot(bf.quat, vec3<f32>(1.0, 0.0, 0.0)),
                        yxz_p.y, prev_j_ang[jb + 1u], cur_act[jb + 1u] * HIP_PITCH_LIMIT,
                        HIP_PITCH_K * motor_scale, HIP_PITCH_D * motor_scale, HIP_PITCH_MAXF * motor_scale, h,
                        lam_motor[jb + 1u]
                    );
                    let f1_hip_l = quat_norm(quat_mul(bc.quat, leg_hip_f1_rot(leg)));
                    let yxz_l = quat_to_yxz(quat_mul(quat_conj(f1_hip_l), bf.quat));
                    if (yxz_l.x > HIP_ROLL_LIMIT) {
                        solve_ang_axis(&bc, &bf, quat_rot(f1_hip_l, vec3<f32>(0.0, 1.0, 0.0)), HIP_ROLL_LIMIT - yxz_l.x);
                    } else if (yxz_l.x < -HIP_ROLL_LIMIT) {
                        solve_ang_axis(&bc, &bf, quat_rot(f1_hip_l, vec3<f32>(0.0, 1.0, 0.0)), -HIP_ROLL_LIMIT - yxz_l.x);
                    }
                    if (yxz_l.y > HIP_PITCH_LIMIT) {
                        solve_ang_axis(&bc, &bf, quat_rot(bf.quat, vec3<f32>(1.0, 0.0, 0.0)), HIP_PITCH_LIMIT - yxz_l.y);
                    } else if (yxz_l.y < -HIP_PITCH_LIMIT) {
                        solve_ang_axis(&bc, &bf, quat_rot(bf.quat, vec3<f32>(1.0, 0.0, 0.0)), -HIP_PITCH_LIMIT - yxz_l.y);
                    }
                    b[0] = bc;
                }

                b[f_idx] = bf;
                b[s_idx] = bs;
            }
        }

        // 3. Derive Exact XPBD Velocities from Constrained Position/Orientation Deltas
        let inv_h = 1.0 / h;
        for (var i = 0u; i < NUM_BODIES; i = i + 1u) {
            let v_new = (b[i].pos_invm.xyz - prev_pos[i]) * inv_h;
            var dq = quat_mul(b[i].quat, quat_conj(prev_quat[i]));
            if (dq.w < 0.0) { dq = -dq; }
            let w_new = dq.xyz * (2.0 * inv_h);
            // Clamp extreme single-substep contact impulse spikes + apply Rapier-matching damping
            let v_clamped = clamp(v_new, vec3<f32>(-28.0), vec3<f32>(28.0));
            let w_clamped = clamp(w_new, vec3<f32>(-35.0), vec3<f32>(35.0));
            b[i].vel_pad = vec4<f32>(v_clamped * (1.0 - 0.05 * h), 0.0);
            b[i].angvel_pad = vec4<f32>(w_clamped * (1.0 - 0.14 * h), 0.0);
        }

        // 4. Velocity-Level Bounce Cancellation on Grounded Feet
        for (var leg = 0u; leg < 4u; leg = leg + 1u) {
            if (lam_foot[leg] > 0.0) {
                var bs = b[5u + leg];
                cancel_contact_bounce(&bs, arena_id, vec3<f32>(0.0, 0.0, -LEG_SHIN_HALF), LEG_SHIN_RADIUS);
                b[5u + leg] = bs;
            }
        }
    }

    // Update timers, gait clock, moving target
    emeta.prev_foot_contacts = emeta.foot_contacts;
    emeta.foot_contacts = foot_hit;
    emeta.scalars_a.x = emeta.scalars_a.x + 1.0;
    emeta.scalars_a.w = (emeta.scalars_a.w + ctrl_dt * TAU * 2.5) % TAU;
    emeta.recent_hit.w = max(emeta.recent_hit.w - ctrl_dt, 0.0);

    if (dot(emeta.target_vel.xyz, emeta.target_vel.xyz) > 1e-4) {
        let bound = ARENA_HALF - 8.0;
        var tp = emeta.target_pos.xyz + emeta.target_vel.xyz * ctrl_dt;
        var tv = emeta.target_vel.xyz;
        if (abs(tp.x) > bound) { tv.x = -tv.x; tp.x = clamp(tp.x, -bound, bound); }
        if (abs(tp.z) > bound) { tv.z = -tv.z; tp.z = clamp(tp.z, -bound, bound); }
        tp.y = sample_terrain_height(arena_id, tp.x, tp.z) + 0.9;
        emeta.target_pos = vec4<f32>(tp, emeta.target_pos.w);
        emeta.target_vel = vec4<f32>(tv, 0.0);
    }

    // ---- Observe First (updates biological seek_state & gives forward ray/heightmap stats with zero extra raycasts!) ----
    let obs_info = write_observation(env, &b, &emeta);
    let center_clear = obs_info.x;
    let front_open_delta = obs_info.y;
    let fwd_step_h = obs_info.z;

    // ---- Compute Exact Universal Fall-Recovery, Corner-Seeking & 3D Parkour Reward ----
    let c_pos = b[0].pos_invm.xyz;
    let c_rot = b[0].quat;
    let c_vel = b[0].vel_pad.xyz;
    let c_ang = b[0].angvel_pad.xyz;
    let lg = quat_rot_inv(c_rot, vec3<f32>(0.0, -1.0, 0.0));
    let up_y = -lg.y;
    let ground_y = probe_ground_y(arena_id, c_pos.x, c_pos.y + 0.4, c_pos.z);
    let delta_ground_y = ground_y - emeta.seek_state.w;
    emeta.seek_state.w = ground_y;
    let clearance = c_pos.y - ground_y;
    let upright = up_y > 0.62 && clearance > 0.46;

    if (upright) {
        emeta.scalars_b.z = emeta.scalars_b.z + 1.0;
        emeta.scalars_a.y = 0.0;
    } else if (up_y < 0.25 || clearance < 0.30) {
        emeta.scalars_a.y = emeta.scalars_a.y + 1.0;
    }

    var r_self_right = 0.0;
    let delta_up = clamp(up_y - emeta.scalars_a.z, -0.30, 0.40);
    let delta_clr = clamp(clearance - emeta.target_pos.w, -0.25, 0.30);
    emeta.scalars_a.z = up_y;
    emeta.target_pos.w = clearance;
    if (emeta.flags.y != 0u) {
        r_self_right += 3.5 * delta_up + 2.0 * delta_clr + 0.35 * (up_y + 1.0);
        if (up_y > 0.75 && clearance > 0.50) {
            r_self_right += 14.0;
            emeta.flags.y = 0u;
            emeta.counts.y = emeta.counts.y + 1u;
        }
    } else if (up_y < 0.60 || clearance < 0.48) {
        // Universal fall recovery: if ANY Hound trips onto its face/side, violently scramble back up!
        r_self_right += 2.8 * delta_up + 2.2 * delta_clr - 0.65;
    }

    let to_t_xz = vec3<f32>(emeta.target_pos.x - c_pos.x, 0.0, emeta.target_pos.z - c_pos.z);
    let dist = length(to_t_xz);
    var dir_t = vec3<f32>(0.0, 0.0, -1.0);
    if (dist > 1e-4) { dir_t = to_t_xz / dist; }
    let side_t = vec3<f32>(-dir_t.z, 0.0, dir_t.x);

    let fwd_w = quat_rot(c_rot, vec3<f32>(0.0, 0.0, -1.0));
    var fwd_xz = vec3<f32>(fwd_w.x, 0.0, fwd_w.z);
    if (dot(fwd_xz, fwd_xz) > 1e-4) { fwd_xz = normalize(fwd_xz); }
    let facing_dot = dot(fwd_xz, dir_t);

    let vel_xz = vec3<f32>(c_vel.x, 0.0, c_vel.z);
    let vel_toward = dot(vel_xz, dir_t);
    let vel_lateral = abs(dot(vel_xz, side_t));

    let prev_dist = length(vec3<f32>(emeta.target_pos.x - prev_c_pos.x, 0.0, emeta.target_pos.z - prev_c_pos.z));
    let raw_delta_dist = prev_dist - dist;

    // Feet air-time reward (only when flat & charging, never from waving front legs in a wheelie!)
    var r_air = 0.0;
    for (var l = 0u; l < 4u; l = l + 1u) {
        if ((sev_mask & (1u << l)) != 0u) {
            emeta.foot_air[l] = 0.0;
            continue;
        }
        let g = emeta.foot_contacts[l] > 0.5;
        let pg = emeta.prev_foot_contacts[l] > 0.5;
        if (!g) {
            emeta.foot_air[l] = emeta.foot_air[l] + ctrl_dt;
        } else {
            if (!pg && vel_toward > 0.9 && upright && up_y > 0.72) {
                r_air += 0.65 * clamp(emeta.foot_air[l] - 0.07, 0.0, 0.35);
            }
            emeta.foot_air[l] = 0.0;
        }
    }

    let intact_legs = (4u - u32(sev_mask != 0u)); // Boost reward on battle-damaged hounds
    let dmg_boost = select(1.0, 1.35, intact_legs < 4u);

    // Biological forward-vision corner/wall detection (ZERO 360 omniscience!)
    let stuck_lvl = emeta.seek_state.x;
    let wall_blocked = dist > 2.6 && (center_clear < 0.16 || stuck_lvl > 0.35);
    let vel_min = select(-2.5, -0.25, wall_blocked);
    let prog_min = select(-0.5, -0.08, wall_blocked);
    let delta_dist = clamp(raw_delta_dist, prog_min, 0.85);

    let r_vel = select(0.15 * clamp(vel_toward, -1.5, 4.0), 1.15 * dmg_boost * clamp(vel_toward, vel_min, 10.0), upright);
    let r_prog = 4.0 * dmg_boost * delta_dist;
    let r_face = select(select(0.05 * facing_dot, 0.42 * facing_dot, upright), 0.0, wall_blocked);
    let r_crab = select(0.0, -0.03 * min(vel_lateral, 5.0), upright && !wall_blocked);

    // Animal look-around & corner-escape seeking reward when facing a wall / trapped in a room:
    var r_seek = 0.0;
    if (wall_blocked && upright && emeta.flags.y == 0u) {
        let local_yaw_rate = abs(quat_rot_inv(c_rot, c_ang).y);
        let fwd_speed = dot(vel_xz, fwd_xz);
        let horiz_spd = length(vel_xz);
        if (center_clear < 0.18) {
            r_seek += 0.45 * (min(local_yaw_rate, 2.5) / 2.5);
            r_seek += 0.75 * clamp(front_open_delta, -0.3, 0.5);
        } else if (center_clear > 0.28) {
            r_seek += 0.55 * clamp(fwd_speed, 0.0, 3.5);
        }
        if (horiz_spd < 0.55) {
            r_seek -= 0.75 * stuck_lvl;
        }
    }

    let feet_down = emeta.foot_contacts.x + emeta.foot_contacts.y + emeta.foot_contacts.z + emeta.foot_contacts.w;

    // 3D Vertical Parkour & Ledge-Climb Reward (jumping onto boxes, overhangs & roofs!)
    let elev_need = emeta.target_pos.y - c_pos.y;
    var r_climb = 0.0;
    if (upright && elev_need > 0.40 && dist < 8.5) {
        r_climb += 2.6 * clamp(c_pos.y - prev_c_pos.y, -0.15, 0.55);
        if (dist < 5.5) {
            r_climb += 0.50 * clamp(c_vel.y, 0.0, 6.0);
        }
        if (feet_down >= 1.0 && delta_ground_y > 0.15) {
            r_climb += 4.0 * clamp(delta_ground_y, 0.0, 1.5);
        }
    }

    // Flat-back predatory posture: Legged-Gym flat_orientation_l2 + asymmetric anti-wheelie killer!
    // Turned OFF during flip recovery (flags.y != 0) so it never inhibits kip-up rolling.
    let flat_w = clamp((up_y - 0.65) / 0.35, 0.0, 1.0);
    let h_err = (clearance - 0.95) / 0.24;
    let r_height = select(0.0, 0.35 * flat_w * exp(-h_err * h_err), upright);
    let r_flat = select(
        0.0,
        -0.95 * (lg.x * lg.x + lg.z * lg.z) - 0.70 * max(lg.z - 0.18, 0.0),
        up_y > 0.45 && emeta.flags.y == 0u
    );
    let r_over_height = select(
        0.0,
        -0.60 * (clearance - 1.32),
        upright && feet_down >= 1.0 && clearance > 1.32 && elev_need <= 0.35 && fwd_step_h < 0.22
    );
    let roll_sq = cur_act[0] * cur_act[0] + cur_act[3] * cur_act[3]
        + cur_act[6] * cur_act[6] + cur_act[9] * cur_act[9];
    let r_hip_tuck = select(0.0, -0.04 * roll_sq, up_y > 0.75 && emeta.flags.y == 0u);
    let r_lazy = select(0.0, -0.25, upright && emeta.flags.y == 0u && !wall_blocked && dist > 3.5 && vel_toward < 0.45);
    let r_post = r_height + r_flat + r_over_height + r_hip_tuck + r_lazy;

    // True 4-feet-airborne predator leap/vault (rewards roof-to-roof bounds & vertical climbs, NEVER wheelies!)
    let is_horiz_leap = dist > 2.0 && dist < 11.0 && vel_toward > 3.2;
    let is_vert_vault = (elev_need > 0.40 || fwd_step_h > 0.28) && c_vel.y > 1.5;
    var r_pounce = 0.0;
    if (feet_down < 0.5 && up_y > 0.72 && abs(lg.z) < 0.55 && (is_horiz_leap || is_vert_vault)) {
        r_pounce = 0.45;
    }

    var da_sq = 0.0;
    for (var j = 0u; j < HOUND_ACT_DIM; j = j + 1u) {
        let d = cur_act[j] - prev_act_flat[j];
        da_sq += d * d;
    }
    let r_smooth = -0.012 * (da_sq / f32(HOUND_ACT_DIM));

    var reward = r_self_right + r_vel + r_prog + r_face + r_crab + r_seek + r_climb + r_post + r_air + r_pounce + r_smooth;
    if (dist < 2.4 && abs(c_pos.y - emeta.target_pos.y) < 1.05 && up_y > 0.2) {
        reward += 18.0;
        emeta.counts.x = emeta.counts.x + 1u;
        var nt_pos = vec3<f32>(0.0);
        var nt_vel = vec3<f32>(0.0);
        pick_target(arena_id, c_pos, c_rot, &rng, &nt_pos, &nt_vel);
        emeta.target_pos = vec4<f32>(nt_pos, clearance);
        emeta.target_vel = vec4<f32>(nt_vel, 0.0);
    }

    let early_crash = (emeta.flags.x == 0u) && (sp.stage == 0u) && (emeta.scalars_a.y >= 12.0);
    let invalid = !(c_pos.x == c_pos.x && c_pos.y == c_pos.y && c_pos.z == c_pos.z)
        || c_pos.y < -35.0 || abs(c_pos.x) > ARENA_HALF - 2.0 || abs(c_pos.z) > ARENA_HALF - 2.0;
    let done = invalid || (u32(emeta.scalars_a.x) >= sp.max_steps) || early_crash;
    if (invalid || early_crash) {
        reward -= 4.0;
    }

    emeta.scalars_b.x = emeta.scalars_b.x + reward;
    emeta.scalars_b.y = emeta.scalars_b.y + vel_toward;
    emeta.scalars_b.w = emeta.scalars_b.w + delta_dist;
    emeta.flags.w = rng;

    // Write reward & done directly to GPU PPO RolloutBuffer!
    if (sp.record_rollout != 0u) {
        let slot = sp.step_idx * sp.num_envs + env;
        rew_done_out[slot * 2u + 0u] = reward;
        rew_done_out[slot * 2u + 1u] = select(0.0, 1.0, done);
    }

    // Store updated bodies & meta
    for (var i = 0u; i < NUM_BODIES; i = i + 1u) {
        bodies[b_base + i] = b[i];
    }
    metas[env] = emeta;

    if (done) {
        // Atomically accumulate fixed-point telemetry (offset by +10000 for signed values)
        let steps_f = max(emeta.scalars_a.x, 1.0);
        atomicAdd(&stats_accum[0], 1u);
        atomicAdd(&stats_accum[1], u32(clamp(emeta.scalars_b.x + 1000.0, 0.0, 20000.0) * 10.0));
        atomicAdd(&stats_accum[2], u32(clamp((emeta.scalars_b.y / steps_f) + 20.0, 0.0, 60.0) * 100.0));
        atomicAdd(&stats_accum[3], u32(clamp((emeta.scalars_b.z / steps_f) * 1000.0, 0.0, 1000.0)));
        atomicAdd(&stats_accum[4], u32(clamp(emeta.scalars_b.w + 200.0, 0.0, 2000.0) * 10.0));
        atomicAdd(&stats_accum[5], emeta.counts.x);
        atomicAdd(&stats_accum[6], emeta.counts.y);

        // Immediately reset env in-place on GPU and write fresh obs for next step!
        do_reset_env(env);
        for (var i = 0u; i < NUM_BODIES; i = i + 1u) {
            b[i] = bodies[b_base + i];
        }
        emeta = metas[env];
        let _rinfo = write_observation(env, &b, &emeta);
        metas[env] = emeta;
    }
}
