use glam::Vec3;
use rapier3d::prelude::InteractionGroups;

use crate::ai::LocomotionCommand;
use crate::physics::{GROUP_AGENT, PhysicsWorld, WORLD_SOLID_GROUPS};

/// 6 own + 10 perceived player + 3*8 nearest packmates + 16 local cover/occlusion rays = 56
pub const TACTICS_OBS_DIM: usize = 56;
/// [move_local_x, move_local_z, speed_raw, crouch_raw, pack_ping]
pub const TACTICS_ACT_DIM: usize = 5;
pub const TACTICS_MAX_PACKMATES: usize = 3;
pub const TACTICS_RAY_RANGE: f32 = 20.0;

/// Compact egocentric view of one packmate for Layer 2 observations.
#[derive(Clone, Copy, Debug, Default)]
pub struct PackmateView {
    pub pos: Vec3,
    pub vel: Vec3,
    pub hp_frac: f32,
    pub in_aim_or_under_fire: bool,
    pub pack_ping: f32,
}

/// Complete sensory context passed to `build_tactics_obs`.
#[derive(Clone, Debug)]
pub struct TacticalObsContext {
    pub pos: Vec3,
    pub yaw_fwd: Vec3,
    pub speed: f32,
    pub hp_frac: f32,
    pub intact_legs: usize,
    pub in_player_aim_cone: bool,
    pub under_fire: bool,
    pub is_search_mode: bool,

    pub target_pos: Vec3,
    pub target_vel: Vec3,
    pub target_aim: Vec3,
    pub has_los: bool,
    pub time_since_seen: f32,

    /// Living packmates (any order; `build_tactics_obs` sorts by distance & keeps nearest 3).
    pub packmates: Vec<PackmateView>,

    /// 8 horizontal obstacle ray distances normalized to `[0, 1]` (dirs: 0, +45, +90, +135, 180, -135, -90, -45 deg).
    pub cover_rays: [f32; 8],
    /// 8 binary flags (`0.0` or `1.0`): is a 4m probe along dir `i` occluded from `target_pos`?
    pub cover_occluded: [f32; 8],
}

/// Target-facing horizontal basis `(ref_fwd, ref_right)` from Hound `pos` toward `target_pos`.
/// Using the target-facing frame makes flanking (`act[0] = +-1`), closing/bait-spacing (`act[1]`),
/// player aim direction, and packmate side-of-target immediately stationary and easy for RL to master!
#[inline]
pub fn tactics_ref_basis(pos: Vec3, target_pos: Vec3, fallback_fwd: Vec3) -> (Vec3, Vec3) {
    let to_t = Vec3::new(target_pos.x - pos.x, 0.0, target_pos.z - pos.z);
    let ref_fwd = if to_t.length_squared() > 1e-4 {
        to_t.normalize()
    } else {
        let f = Vec3::new(fallback_fwd.x, 0.0, fallback_fwd.z).normalize_or_zero();
        if f.length_squared() > 1e-4 {
            f
        } else {
            Vec3::NEG_Z
        }
    };
    let ref_right = Vec3::new(-ref_fwd.z, 0.0, ref_fwd.x);
    (ref_fwd, ref_right)
}

/// Horizontal ray direction in world space for index `0..8` relative to `(ref_fwd, ref_right)`.
#[inline]
pub fn tactics_ray_dir(ref_fwd: Vec3, ref_right: Vec3, idx: usize) -> Vec3 {
    let ang = (idx as f32) * std::f32::consts::FRAC_PI_4;
    (ref_fwd * ang.cos() + ref_right * ang.sin()).normalize_or_zero()
}

/// Compute the 8 cover rays + 8 player-occlusion probes using Rapier3D physics in `SimWorld`.
pub fn sample_rapier_cover_map(
    physics: &PhysicsWorld,
    pos: Vec3,
    yaw_fwd: Vec3,
    target_pos: Vec3,
) -> ([f32; 8], [f32; 8]) {
    let (ref_fwd, ref_right) = tactics_ref_basis(pos, target_pos, yaw_fwd);
    let solid_groups = InteractionGroups::new(GROUP_AGENT, WORLD_SOLID_GROUPS);
    let origin = pos + Vec3::Y * 0.15;
    let target_chest = target_pos + Vec3::Y * 0.55;

    let mut rays = [1.0_f32; 8];
    let mut occluded = [0.0_f32; 8];
    for i in 0..8 {
        let dir = tactics_ray_dir(ref_fwd, ref_right, i);
        let hit_dist = physics
            .cast_ray(origin, dir, TACTICS_RAY_RANGE, solid_groups, None)
            .map(|h| h.toi)
            .unwrap_or(TACTICS_RAY_RANGE);
        rays[i] = (hit_dist / TACTICS_RAY_RANGE).clamp(0.0, 1.0);

        let probe_dist = (hit_dist - 0.5).clamp(0.5, 4.0);
        let probe = origin + dir * probe_dist;
        let to_t = target_chest - probe;
        let to_len = to_t.length();
        if to_len > 0.5 {
            let blocked = physics
                .cast_ray(probe, to_t / to_len, to_len - 0.2, solid_groups, None)
                .is_some();
            occluded[i] = if blocked { 1.0 } else { 0.0 };
        }
    }
    (rays, occluded)
}

/// Build the exact 56-D target-relative Layer 2 observation vector.
pub fn build_tactics_obs(ctx: &TacticalObsContext) -> Vec<f32> {
    let mut obs = Vec::with_capacity(TACTICS_OBS_DIM);

    let (ref_fwd, ref_right) = tactics_ref_basis(ctx.pos, ctx.target_pos, ctx.yaw_fwd);

    let to_local_xz = |v: Vec3| -> (f32, f32) {
        // +X = right of target line, -Z = directly toward target
        (v.dot(ref_right), -v.dot(ref_fwd))
    };

    // 0..6: Own state
    obs.push(ctx.hp_frac.clamp(0.0, 1.0));
    obs.push((ctx.intact_legs as f32 / 4.0).clamp(0.0, 1.0));
    obs.push((ctx.speed / 5.0).clamp(0.0, 2.0));
    obs.push(if ctx.in_player_aim_cone { 1.0 } else { 0.0 });
    obs.push(if ctx.under_fire { 1.0 } else { 0.0 });
    obs.push(if ctx.is_search_mode { 1.0 } else { 0.0 });

    // 6..16: Perceived Player state in target-facing frame
    // Note: rel_x = 0, rel_z = -dist/30; player_aim_z > 0 means player is aiming RIGHT AT US!
    //       player_aim_z < 0 means player's BACK IS TURNED to us!
    let to_t = ctx.target_pos - ctx.pos;
    let dist = Vec3::new(to_t.x, 0.0, to_t.z).length();
    let (tx, tz) = to_local_xz(to_t);
    let (tvx, tvz) = to_local_xz(ctx.target_vel);
    let (tax, taz) = to_local_xz(ctx.target_aim.normalize_or_zero());
    obs.push((tx / 30.0).clamp(-2.0, 2.0));
    obs.push((to_t.y / 10.0).clamp(-2.0, 2.0));
    obs.push((tz / 30.0).clamp(-2.0, 2.0));
    obs.push((dist / 30.0).clamp(0.0, 2.0));
    obs.push((tvx / 7.0).clamp(-2.0, 2.0));
    obs.push((tvz / 7.0).clamp(-2.0, 2.0));
    obs.push(tax.clamp(-1.0, 1.0));
    obs.push(taz.clamp(-1.0, 1.0));
    obs.push(if ctx.has_los { 1.0 } else { 0.0 });
    obs.push((ctx.time_since_seen / 16.0).clamp(0.0, 1.0));

    // 16..40: Nearest K = 3 Packmates sorted by horizontal distance
    let mut mates: Vec<(f32, &PackmateView)> = ctx
        .packmates
        .iter()
        .map(|m| {
            let d2 = (m.pos.x - ctx.pos.x).powi(2) + (m.pos.z - ctx.pos.z).powi(2);
            (d2, m)
        })
        .collect();
    mates.sort_by(|a, b| a.0.total_cmp(&b.0));

    for k in 0..TACTICS_MAX_PACKMATES {
        if let Some((_, m)) = mates.get(k) {
            let (mx, mz) = to_local_xz(m.pos - ctx.pos);
            let (mvx, mvz) = to_local_xz(m.vel);
            obs.push(1.0);
            obs.push((mx / 30.0).clamp(-2.0, 2.0));
            obs.push((mz / 30.0).clamp(-2.0, 2.0));
            obs.push((mvx / 5.0).clamp(-2.0, 2.0));
            obs.push((mvz / 5.0).clamp(-2.0, 2.0));
            obs.push(m.hp_frac.clamp(0.0, 1.0));
            obs.push(if m.in_aim_or_under_fire { 1.0 } else { 0.0 });
            obs.push(m.pack_ping.clamp(-1.0, 1.0));
        } else {
            obs.extend_from_slice(&[0.0; 8]);
        }
    }

    // 40..56: 8 obstacle rays + 8 player-occlusion flags
    obs.extend_from_slice(&ctx.cover_rays);
    obs.extend_from_slice(&ctx.cover_occluded);

    debug_assert_eq!(obs.len(), TACTICS_OBS_DIM);
    obs
}

/// Decode a 5-D Layer 2 tactical action (in target-facing frame) into a smooth `LocomotionCommand` + `pack_ping`.
/// Enforces forward-hemisphere predatory aggression (Hounds NEVER run away from the player!):
/// - Solo Hounds (`!has_packmates`) pursue relentlessly with tight `±40 deg` serpentine evasion.
/// - Pack Hounds (`has_packmates`) execute wide `±80 deg` flanking/encircling arcs while closing in!
pub fn decode_tactics_action(
    act: &[f32],
    pos: Vec3,
    yaw_fwd: Vec3,
    perceived_target: Vec3,
    smoothed_dir: &mut Vec3,
    intact_legs: usize,
    has_packmates: bool,
    surface_height_at: impl Fn(f32, f32) -> f32,
) -> (LocomotionCommand, f32) {
    debug_assert_eq!(act.len(), TACTICS_ACT_DIM);
    let (ref_fwd, ref_right) = tactics_ref_basis(pos, perceived_target, yaw_fwd);

    let mut mx = act[0].clamp(-1.0, 1.0);
    let mut mz = act[1].clamp(-1.0, 1.0);
    let raw_speed = ((act[2].clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0);
    let pack_ping = act[4].clamp(-1.0, 1.0);

    // Robotic Hounds have zero self-preservation instinct -> NEVER retreat (`mz > 0`) away from prey!
    if !has_packmates || intact_legs < 4 {
        // Solo or crippled Hound: aggressive serpentine hunt straight toward the player!
        mx = mx.clamp(-0.65, 0.65);
        mz = mz.min(-0.78);
    } else {
        // Pack Hound: wide +-80 deg flanking & baiting arcs that ALWAYS keep closing/encircling!
        mz = mz.min(-0.20);
    }

    // Convert target-facing move vector (+X flank right, -Z rush toward target) into world XZ
    let raw_dir = (ref_right * mx - ref_fwd * mz).normalize_or_zero();
    let world_dir = if raw_dir.length_squared() > 0.05 {
        if smoothed_dir.length_squared() < 0.05 {
            *smoothed_dir = raw_dir;
        } else {
            *smoothed_dir = smoothed_dir.lerp(raw_dir, 0.45).normalize_or_zero();
        }
        *smoothed_dir
    } else {
        ref_fwd
    };

    let dist_to_target =
        Vec3::new(perceived_target.x - pos.x, 0.0, perceived_target.z - pos.z).length();
    let heading_toward_target = world_dir.dot(ref_fwd) > 0.50;

    // Combat always runs full athletic aggression (0.80..1.0; 1.0 when solo, injured, or closing < 9m)
    let desired_speed = if !has_packmates || intact_legs < 4 || dist_to_target < 9.0 {
        1.0
    } else {
        (0.80 + 0.20 * raw_speed).clamp(0.80, 1.0)
    };

    // Snap directly to target when closing inside 7.5m (or solo within 11m) for relentless pounce closure;
    // otherwise project 14m along the smoothed flanking arc (matching Layer 1's 12..22m training range!).
    let snap_dist = if has_packmates { 7.5 } else { 11.0 };
    let waypoint = if dist_to_target < snap_dist && heading_toward_target {
        perceived_target
    } else {
        let lookahead = 14.0_f32;
        let p = pos + world_dir * lookahead;
        let gy = surface_height_at(p.x, p.z);
        let wy = if dist_to_target < 12.0 && world_dir.dot(ref_fwd) > 0.65 {
            perceived_target.y
        } else {
            gy + 0.85
        };
        Vec3::new(p.x, wy, p.z)
    };

    (
        LocomotionCommand {
            waypoint,
            desired_speed,
        },
        pack_ping,
    )
}

/// Exact left-right mirror involution for 5-D Layer 2 tactical actions.
pub fn mirror_tactics_act(act: &[f32], out: &mut [f32]) {
    debug_assert_eq!(act.len(), TACTICS_ACT_DIM);
    debug_assert_eq!(out.len(), TACTICS_ACT_DIM);
    out[0] = -act[0]; // move_local_x flips
    out[1] = act[1];
    out[2] = act[2];
    out[3] = act[3];
    out[4] = act[4];
}

/// Exact left-right mirror involution for 56-D Layer 2 tactical observations.
pub fn mirror_tactics_obs(obs: &[f32], out: &mut [f32]) {
    debug_assert_eq!(obs.len(), TACTICS_OBS_DIM);
    debug_assert_eq!(out.len(), TACTICS_OBS_DIM);

    // 0..6 own state (all left-right invariant)
    out[0..6].copy_from_slice(&obs[0..6]);

    // 6..16 perceived player
    out[6] = -obs[6]; // rel_x
    out[7] = obs[7];
    out[8] = obs[8];
    out[9] = obs[9];
    out[10] = -obs[10]; // player_vel_x
    out[11] = obs[11];
    out[12] = -obs[12]; // player_aim_x
    out[13] = obs[13];
    out[14] = obs[14];
    out[15] = obs[15];

    // 16..40 nearest 3 packmates
    for k in 0..TACTICS_MAX_PACKMATES {
        let b = 16 + k * 8;
        out[b] = obs[b];
        out[b + 1] = -obs[b + 1]; // rel_x
        out[b + 2] = obs[b + 2];
        out[b + 3] = -obs[b + 3]; // vel_x
        out[b + 4] = obs[b + 4];
        out[b + 5] = obs[b + 5];
        out[b + 6] = obs[b + 6];
        out[b + 7] = obs[b + 7];
    }

    // 40..48 obstacle rays & 48..56 occlusion flags (8-dir mirror: i <-> (8 - i) % 8)
    for i in 0..8 {
        let m = (8 - i) % 8;
        out[40 + i] = obs[40 + m];
        out[48 + i] = obs[48 + m];
    }
}

/// Clean tactical fallback used in `SimWorld` whenever `models/hound_tactics.json` is not loaded yet.
/// Provides readable pack flanking, anti-clumping spacing, and fanned-out search sweeps out of the box!
pub fn heuristic_tactical_command(
    ctx: &TacticalObsContext,
    slot_in_pack: u32,
    search_sweep_angle: f32,
    surface_height_at: impl Fn(f32, f32) -> f32,
) -> (LocomotionCommand, f32) {
    let to_t = ctx.target_pos - ctx.pos;
    let to_t_xz = Vec3::new(to_t.x, 0.0, to_t.z);
    let dist = to_t_xz.length();
    let dir_to_t = if dist > 1e-4 {
        to_t_xz / dist
    } else {
        Vec3::NEG_Z
    };
    let right_to_t = Vec3::new(-dir_to_t.z, 0.0, dir_to_t.x);

    // Search mode: advance to predicted intercept, then fan out by slot angle around last known pos
    if ctx.is_search_mode {
        let predicted = ctx.target_pos + ctx.target_vel * 1.4;
        let offset_dir = Vec3::new(
            dir_to_t.x * search_sweep_angle.cos() - dir_to_t.z * search_sweep_angle.sin(),
            0.0,
            dir_to_t.x * search_sweep_angle.sin() + dir_to_t.z * search_sweep_angle.cos(),
        );
        let wp_xz = predicted + offset_dir * 6.0;
        let wy = surface_height_at(wp_xz.x, wp_xz.z) + 0.85;
        return (
            LocomotionCommand {
                waypoint: Vec3::new(wp_xz.x, wy, wp_xz.z),
                desired_speed: if ctx.intact_legs < 4 { 1.0 } else { 0.72 },
            },
            0.0,
        );
    }

    // Combat mode: check if a packmate is already drawing player aim or closer
    let any_mate_baiting = ctx.packmates.iter().any(|m| m.in_aim_or_under_fire);
    let flank_side = if slot_in_pack % 2 == 0 {
        1.0_f32
    } else {
        -1.0_f32
    };

    // Anti-clumping separation from nearest packmate
    let mut sep = Vec3::ZERO;
    for m in &ctx.packmates {
        let away = Vec3::new(ctx.pos.x - m.pos.x, 0.0, ctx.pos.z - m.pos.z);
        let d = away.length();
        if d > 1e-3 && d < 5.5 {
            sep += (away / d) * ((5.5 - d) / 5.5) * 3.5;
        }
    }

    if ctx.in_player_aim_cone && dist > 6.5 && !ctx.packmates.is_empty() {
        // Front Hound acts as agile distractor/bait: weave laterally at medium range rather than suiciding straight in
        let desired_range = 9.0_f32;
        let radial = if dist > desired_range { 0.45 } else { -0.25 };
        let move_dir =
            (dir_to_t * radial + right_to_t * (flank_side * 0.90) + sep * 0.35).normalize_or_zero();
        let p = ctx.pos + move_dir * 14.0;
        let wy = surface_height_at(p.x, p.z) + 0.85;
        (
            LocomotionCommand {
                waypoint: Vec3::new(p.x, wy, p.z),
                desired_speed: if ctx.intact_legs < 4 { 1.0 } else { 0.85 },
            },
            1.0, // Ping packmates: "I have aggro, flank now!"
        )
    } else if dist > 5.5 && (any_mate_baiting || slot_in_pack > 0) {
        // Flanker swings wide around the player's blindside, then dives straight in once close!
        let player_aim_xz = Vec3::new(ctx.target_aim.x, 0.0, ctx.target_aim.z).normalize_or_zero();
        let behind_player = ctx.target_pos - player_aim_xz * 4.5 + right_to_t * (flank_side * 3.0);
        let flank_dir = Vec3::new(
            behind_player.x - ctx.pos.x,
            0.0,
            behind_player.z - ctx.pos.z,
        )
        .normalize_or_zero();
        let wp_xz = ctx.pos + (flank_dir * 14.0) + sep;
        let wy = surface_height_at(wp_xz.x, wp_xz.z) + 0.85;
        (
            LocomotionCommand {
                waypoint: Vec3::new(wp_xz.x, wy, wp_xz.z),
                desired_speed: 1.0,
            },
            -0.5,
        )
    } else {
        // Close-range commit / solo pounce!
        let wp = if sep.length_squared() > 0.25 && dist > 3.2 {
            let p = ctx.target_pos + sep * 0.5;
            Vec3::new(p.x, ctx.target_pos.y, p.z)
        } else {
            ctx.target_pos
        };
        (LocomotionCommand::full_sprint(wp), 0.2)
    }
}
