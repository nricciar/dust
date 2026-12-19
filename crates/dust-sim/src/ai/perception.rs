use glam::{Quat, Vec3};
use rapier3d::prelude::InteractionGroups;

use crate::physics::{GROUP_AGENT, PhysicsWorld, WORLD_SOLID_GROUPS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoiseKind {
    Walk,
    Sprint,
    JumpLand,
    Gunfire,
}

#[derive(Clone, Copy, Debug)]
pub struct NoiseEvent {
    pub pos: Vec3,
    pub radius: f32,
    pub kind: NoiseKind,
}

impl NoiseEvent {
    pub fn gunfire(pos: Vec3) -> Self {
        Self {
            pos,
            radius: 60.0,
            kind: NoiseKind::Gunfire,
        }
    }

    pub fn sprint(pos: Vec3) -> Self {
        Self {
            pos,
            radius: 16.0,
            kind: NoiseKind::Sprint,
        }
    }

    pub fn jump_land(pos: Vec3) -> Self {
        Self {
            pos,
            radius: 10.0,
            kind: NoiseKind::JumpLand,
        }
    }

    pub fn walk(pos: Vec3) -> Self {
        Self {
            pos,
            radius: 5.5,
            kind: NoiseKind::Walk,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PerceptionConfig {
    /// Horizontal half-FOV in radians (~58 deg -> 116 deg forward cone).
    pub fov_half_angle_rad: f32,
    /// Maximum visual acquisition distance in meters.
    pub vision_range: f32,
    /// 360-degree proximity awareness so a player cannot stand silently 1m behind a Hound.
    pub close_sense_radius: f32,
    /// Multiplier on incoming `NoiseEvent::radius`.
    pub hearing_multiplier: f32,
    /// Local pack vocal/radio alert range in meters.
    pub pack_comms_radius: f32,
    /// Reaction delay (seconds) before an alerted packmate processes a pack callout.
    pub pack_comms_delay: f32,
    /// Suspicion gain per second at mid-range when target is in unobstructed FOV.
    pub base_suspicion_rate: f32,
    /// Suspicion decay per second when target is neither seen nor heard.
    pub suspicion_decay_rate: f32,
}

impl Default for PerceptionConfig {
    fn default() -> Self {
        Self {
            fov_half_angle_rad: 58.0_f32.to_radians(),
            vision_range: 40.0,
            close_sense_radius: 3.5,
            hearing_multiplier: 1.0,
            pack_comms_radius: 28.0,
            pack_comms_delay: 0.35,
            base_suspicion_rate: 1.6,
            suspicion_decay_rate: 0.25,
        }
    }
}

/// Delayed local pack alert propagated from one Hound to nearby packmates.
#[derive(Clone, Copy, Debug)]
pub struct PackAlert {
    pub delay_remaining: f32,
    pub target_pos: Vec3,
    pub target_vel: Vec3,
    pub target_aim: Vec3,
    pub confirmed_combat: bool,
}

/// Per-Hound sensory belief & memory of the player.
#[derive(Clone, Debug)]
pub struct TargetBelief {
    pub has_los: bool,
    pub has_known_target: bool,
    pub last_seen_pos: Vec3,
    pub last_seen_vel: Vec3,
    pub last_seen_aim: Vec3,
    pub time_since_seen: f32,
    /// `0.0` = unaware, `>= 0.35` = suspicious/investigate, `1.0` = confirmed detection.
    pub suspicion: f32,
    /// Remaining seconds this Hound considers itself under active gunfire / recently struck.
    pub under_fire_timer: f32,
    /// Whether this Hound heard a fresh noise stimulus on this update.
    pub last_heard_pos: Option<Vec3>,
    pub last_heard_kind: Option<NoiseKind>,
    /// Queued local alert from a nearby packmate waiting out reaction delay.
    pub pending_pack_alert: Option<PackAlert>,
    /// Cooldown preventing continuous redundant pack broadcasts every tick.
    pub pack_broadcast_cooldown: f32,
}

impl Default for TargetBelief {
    fn default() -> Self {
        Self {
            has_los: false,
            has_known_target: false,
            last_seen_pos: Vec3::ZERO,
            last_seen_vel: Vec3::ZERO,
            last_seen_aim: Vec3::NEG_Z,
            time_since_seen: 999.0,
            suspicion: 0.0,
            under_fire_timer: 0.0,
            last_heard_pos: None,
            last_heard_kind: None,
            pending_pack_alert: None,
            pack_broadcast_cooldown: 0.0,
        }
    }
}

impl TargetBelief {
    /// Check unobstructed line of sight from a Hound's visor to a target position (chest & head probes).
    pub fn check_visual_los(
        physics: &PhysicsWorld,
        chassis_pos: Vec3,
        chassis_rot: Quat,
        target_pos: Vec3,
        cfg: &PerceptionConfig,
    ) -> (bool, f32) {
        let visor = chassis_pos + chassis_rot * Vec3::new(0.0, 0.14, -0.52);
        let to_target = target_pos - visor;
        let dist = to_target.length();
        if dist > cfg.vision_range {
            return (false, dist);
        }

        // Check horizontal FOV cone unless within 360-degree close sense radius.
        if dist > cfg.close_sense_radius {
            let fwd_world = chassis_rot * Vec3::NEG_Z;
            let fwd_xz = Vec3::new(fwd_world.x, 0.0, fwd_world.z).normalize_or_zero();
            let to_xz = Vec3::new(to_target.x, 0.0, to_target.z).normalize_or_zero();
            if fwd_xz.length_squared() > 1e-4 && to_xz.length_squared() > 1e-4 {
                let cos_ang = fwd_xz.dot(to_xz);
                if cos_ang < cfg.fov_half_angle_rad.cos() {
                    return (false, dist);
                }
            }
        }

        let solid_groups = InteractionGroups::new(GROUP_AGENT, WORLD_SOLID_GROUPS);
        // Probe chest and eye levels so partial waist cover does not cause false-negative blindness
        // while full walls/boulders reliably occlude LOS.
        for y_off in [0.35_f32, 0.72_f32] {
            let aim_pt = target_pos + Vec3::Y * y_off;
            let delta = aim_pt - visor;
            let ray_len = delta.length();
            if ray_len < 0.25 {
                return (true, dist);
            }
            let hit = physics.cast_ray(visor, delta / ray_len, ray_len - 0.12, solid_groups, None);
            if hit.is_none() {
                return (true, dist);
            }
        }
        (false, dist)
    }

    /// Update perception from vision, noise events, damage aggro, and any delayed pack alert.
    /// Returns `true` if this Hound should broadcast a fresh confirmed alert to nearby packmates.
    pub fn update(
        &mut self,
        physics: &PhysicsWorld,
        chassis_pos: Vec3,
        chassis_rot: Quat,
        aggro_timer: f32,
        player_pos: Vec3,
        player_vel: Vec3,
        player_aim_dir: Vec3,
        noises: &[NoiseEvent],
        cfg: &PerceptionConfig,
        dt: f32,
    ) -> bool {
        self.under_fire_timer = (self.under_fire_timer - dt).max(0.0);
        self.pack_broadcast_cooldown = (self.pack_broadcast_cooldown - dt).max(0.0);
        self.last_heard_pos = None;
        self.last_heard_kind = None;

        let mut should_broadcast = false;

        // 1. Visual sensor (FOV + Rapier3D LOS raycast)
        let (seen, dist) =
            Self::check_visual_los(physics, chassis_pos, chassis_rot, player_pos, cfg);
        self.has_los = seen;
        if seen {
            // Closer targets lock on much faster; < 10m is almost instant.
            let proximity_scale = (2.8 - (dist / cfg.vision_range) * 1.8).clamp(0.7, 3.2);
            let gain = if dist <= cfg.close_sense_radius {
                6.0
            } else {
                cfg.base_suspicion_rate * proximity_scale
            };
            let was_confirmed = self.suspicion >= 1.0;
            self.suspicion = (self.suspicion + gain * dt).min(1.0);
            self.last_seen_pos = player_pos;
            self.last_seen_vel = player_vel;
            self.last_seen_aim = player_aim_dir.normalize_or_zero();
            self.time_since_seen = 0.0;
            self.has_known_target = true;

            if self.suspicion >= 1.0 && (!was_confirmed || self.pack_broadcast_cooldown <= 0.0) {
                should_broadcast = true;
            }
        } else {
            self.time_since_seen = (self.time_since_seen + dt).min(999.0);
            self.suspicion = (self.suspicion - cfg.suspicion_decay_rate * dt).max(0.0);
        }

        // 2. Acoustic sensor (gunfire / sprint / jump / footsteps)
        let mut strongest_noise: Option<(f32, NoiseEvent)> = None;
        for &n in noises {
            let eff_radius = n.radius * cfg.hearing_multiplier;
            let nd = chassis_pos.distance(n.pos);
            if nd <= eff_radius {
                let strength = 1.0 - (nd / eff_radius).clamp(0.0, 1.0);
                let replace = strongest_noise
                    .map(|(best_s, _)| strength > best_s)
                    .unwrap_or(true);
                if replace {
                    strongest_noise = Some((strength, n));
                }
            }
        }
        if let Some((strength, noise)) = strongest_noise {
            self.last_heard_pos = Some(noise.pos);
            self.last_heard_kind = Some(noise.kind);
            if !self.has_los {
                let boost = match noise.kind {
                    NoiseKind::Gunfire => 0.70 + 0.30 * strength,
                    NoiseKind::Sprint => 0.40 + 0.30 * strength,
                    NoiseKind::JumpLand => 0.35 + 0.25 * strength,
                    NoiseKind::Walk => 0.25 + 0.20 * strength,
                };
                self.suspicion = self.suspicion.max(boost.min(0.95));
                if self.time_since_seen > 1.0 {
                    self.last_seen_pos = noise.pos;
                    self.last_seen_vel = Vec3::ZERO;
                }
                self.has_known_target = true;
            }
        }

        // 3. Direct bullet impact alert (instant aggro + approximate threat direction/source)
        if aggro_timer > 1.35 {
            self.under_fire_timer = 1.8;
            self.suspicion = 1.0;
            self.last_seen_pos = player_pos;
            self.last_seen_vel = player_vel;
            self.last_seen_aim = player_aim_dir.normalize_or_zero();
            self.time_since_seen = 0.0;
            self.has_known_target = true;
            if self.pack_broadcast_cooldown <= 0.0 {
                should_broadcast = true;
            }
        }

        // 4. Process any delayed local pack alert
        if let Some(mut alert) = self.pending_pack_alert {
            alert.delay_remaining -= dt;
            if alert.delay_remaining <= 0.0 {
                self.pending_pack_alert = None;
                if !self.has_los {
                    self.last_seen_pos = alert.target_pos;
                    self.last_seen_vel = alert.target_vel;
                    self.last_seen_aim = alert.target_aim;
                    self.has_known_target = true;
                    if alert.confirmed_combat {
                        self.suspicion = 1.0;
                        self.time_since_seen = self.time_since_seen.min(0.5);
                    } else {
                        self.suspicion = self.suspicion.max(0.55);
                    }
                }
            } else {
                self.pending_pack_alert = Some(alert);
            }
        }

        if should_broadcast {
            self.pack_broadcast_cooldown = 1.5;
        }
        should_broadcast
    }

    pub fn enqueue_pack_alert(&mut self, alert: PackAlert) {
        match self.pending_pack_alert {
            Some(existing) if existing.confirmed_combat && !alert.confirmed_combat => {}
            Some(existing) => {
                // Keep the shorter remaining delay while updating target coordinates.
                self.pending_pack_alert = Some(PackAlert {
                    delay_remaining: existing.delay_remaining.min(alert.delay_remaining),
                    ..alert
                });
            }
            None => {
                self.pending_pack_alert = Some(alert);
            }
        }
    }
}
