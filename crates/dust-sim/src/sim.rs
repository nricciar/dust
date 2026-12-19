use glam::Vec3;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::agents::hound::HoundRig;
use crate::agents::{AgentBody, DebugLine, HoundVfxState, PartShape, RenderPart};
use crate::ai::{
    BehaviorMode, HoundBrain, NoiseEvent, PackAlert, PackmateView, TacticalObsContext, Territory,
    build_tactics_obs, decode_tactics_action, heuristic_tactical_command,
    tactics::sample_rapier_cover_map,
};
use crate::physics::{PhysicsWorld, SIM_DT};
use crate::player::{Player, PlayerInput};
use crate::world::{ProceduralWorld, StructureKind, WorldConfig};

#[derive(Clone, Copy, Debug)]
pub struct TracerEffect {
    pub start: Vec3,
    pub end: Vec3,
    pub ttl: f32,
    pub max_ttl: f32,
    pub hit_agent: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct SparkEffect {
    pub pos: Vec3,
    pub vel: Vec3,
    pub color: [f32; 3],
    pub ttl: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ImpactVfxEvent {
    pub pos: Vec3,
    pub normal: Vec3,
    pub hit_agent: bool,
    pub severed_leg: bool,
}

#[derive(Clone, Debug)]
pub struct SimSnapshot {
    pub camera_pos: Vec3,
    pub camera_dir: Vec3,
    pub camera_fov_deg: f32,
    pub recoil_kick: f32,
    pub ads_blend: f32,
    pub walk_bob_phase: f32,
    pub muzzle_flash: bool,
    pub reloading: bool,
    pub reload_frac: f32,
    pub ammo: u32,
    pub mag_size: u32,
    pub player_hp: f32,
    pub player_max_hp: f32,
    pub hitmarker: f32,
    pub damage_flash: f32,
    pub active_hounds: usize,
    pub alive_hounds: usize,
    /// Counts of living Hounds by BehaviorMode: `[patrol, investigate, combat, search]`.
    pub mode_counts: [usize; 4],
    pub parts: Vec<RenderPart>,
    pub tracers: Vec<TracerEffect>,
    pub sparks: Vec<SparkEffect>,
    pub hound_vfx: Vec<HoundVfxState>,
    pub debug_lines: Vec<DebugLine>,
}

/// Top-level playable simulation tying together ProceduralWorld, PhysicsWorld,
/// FPS Player, and any number of RL-driven hounds + hierarchical pack brains.
pub struct SimWorld {
    pub physics: PhysicsWorld,
    pub world: ProceduralWorld,
    pub player: Player,
    pub hounds: Vec<HoundRig>,
    pub brains: Vec<HoundBrain>,
    pub pending_noises: Vec<NoiseEvent>,
    pub tracers: Vec<TracerEffect>,
    pub sparks: Vec<SparkEffect>,
    pub impact_events: Vec<ImpactVfxEvent>,
    pub tick: u64,
    next_pack_id: u32,
    prev_player_grounded: bool,
    footstep_noise_accum: f32,
    rng: StdRng,
}

impl SimWorld {
    pub fn new(config: WorldConfig) -> Self {
        let seed = config.seed;
        let mut physics = PhysicsWorld::new();
        let world = ProceduralWorld::generate(config, &mut physics);

        let player_y = world.sampler.height_at(0.0, 12.0) + 1.2;
        let player = Player::spawn(&mut physics, Vec3::new(0.0, player_y, 12.0));

        let mut sim = Self {
            physics,
            world,
            player,
            hounds: Vec::new(),
            brains: Vec::new(),
            pending_noises: Vec::new(),
            tracers: Vec::new(),
            sparks: Vec::new(),
            impact_events: Vec::new(),
            tick: 0,
            next_pack_id: 1,
            prev_player_grounded: false,
            footstep_noise_accum: 0.0,
            rng: StdRng::seed_from_u64(seed as u64 ^ 0xA5A5_1337),
        };

        // Spawn an initial Hound right downrange in clear view of the player!
        sim.spawn_hound_at(0.0, -4.0, std::f32::consts::PI);
        sim
    }

    pub fn drain_impact_events(&mut self) -> Vec<ImpactVfxEvent> {
        std::mem::take(&mut self.impact_events)
    }

    pub fn spawn_hound_with_brain(
        &mut self,
        x: f32,
        z: f32,
        yaw: f32,
        pack_id: u32,
        slot_in_pack: u32,
        territory: Territory,
    ) {
        use crate::physics::{GROUP_AGENT, WORLD_SOLID_GROUPS};
        use rapier3d::prelude::InteractionGroups;

        let half = self.world.config.half_extent() - 10.0;
        let cx = x.clamp(-half, half);
        let cz = z.clamp(-half, half);
        let terrain_y = self.world.sampler.height_at(cx, cz);
        let groups = InteractionGroups::new(GROUP_AGENT, WORLD_SOLID_GROUPS);
        let surface_y = self
            .physics
            .cast_ray(
                Vec3::new(cx, terrain_y + 12.0, cz),
                Vec3::NEG_Y,
                16.0,
                groups,
                None,
            )
            .map(|h| h.point.y.max(terrain_y))
            .unwrap_or(terrain_y);
        let pos = Vec3::new(cx, surface_y + 1.22, cz);
        let mut hound = HoundRig::spawn(&mut self.physics, pos, yaw);
        let brain = HoundBrain::new(
            pack_id,
            slot_in_pack,
            territory,
            pos,
            &self.world,
            &mut self.rng,
        );
        hound.behavior_mode_code = 1; // Starts in Patrol
        self.hounds.push(hound);
        self.brains.push(brain);
    }

    pub fn spawn_hound_at(&mut self, x: f32, z: f32, yaw: f32) {
        let pack_id = self.next_pack_id;
        self.next_pack_id += 1;
        let ty = self.world.sampler.height_at(x, z);
        let territory = Territory::zone(Vec3::new(x, ty, z), 20.0);
        self.spawn_hound_with_brain(x, z, yaw, pack_id, 0, territory);
    }

    /// Spawn a coordinated pack of `count` Hounds sharing `pack_id` and `territory`.
    pub fn spawn_hound_pack_at(
        &mut self,
        center_x: f32,
        center_z: f32,
        count: usize,
        territory: Territory,
    ) {
        let pack_id = self.next_pack_id;
        self.next_pack_id += 1;
        let n = count.clamp(1, 6);
        let base_yaw = self.rng.gen_range(0.0..std::f32::consts::TAU);
        for slot in 0..n {
            let ang = base_yaw + (slot as f32 / n as f32) * std::f32::consts::TAU;
            let r = if n == 1 { 0.0 } else { 3.2 };
            let hx = center_x + ang.cos() * r;
            let hz = center_z + ang.sin() * r;
            let yaw = ang + std::f32::consts::FRAC_PI_2;
            self.spawn_hound_with_brain(hx, hz, yaw, pack_id, slot as u32, territory.clone());
        }
        self.physics.update_query_pipeline();
    }

    pub fn spawn_hound_near_player(&mut self) {
        let angle = self.rng.gen_range(0.0..std::f32::consts::TAU);
        let dist = self.rng.gen_range(12.0..20.0);
        let x = self.player.position.x + angle.cos() * dist;
        let z = self.player.position.z + angle.sin() * dist;
        let to_player = Vec3::new(self.player.position.x - x, 0.0, self.player.position.z - z);
        let yaw = (-to_player.x).atan2(-to_player.z);
        self.spawn_hound_at(x, z, yaw);
    }

    /// Spawn a Hound at the exact ground/structure surface the player is currently aiming at.
    /// Refuses if aiming at the sky, a vertical wall, too close to the player, out of bounds,
    /// or if another Hound is already occupying that spot.
    pub fn spawn_hound_at_aim(&mut self) -> Result<Vec3, &'static str> {
        use crate::physics::{GROUP_AGENT, GROUP_PLAYER, GROUP_STRUCTURE, GROUP_TERRAIN};
        use rapier3d::prelude::InteractionGroups;

        let origin = self.player.eye_position();
        let dir = self.player.look_direction();
        let aim_groups =
            InteractionGroups::new(GROUP_PLAYER, GROUP_TERRAIN | GROUP_STRUCTURE | GROUP_AGENT);
        let Some(hit) =
            self.physics
                .cast_ray(origin, dir, 90.0, aim_groups, Some(self.player.collider))
        else {
            return Err("not aiming at a surface within 90m");
        };

        if let Some(col) = self.physics.collider_set.get(hit.collider) {
            if col.collision_groups().memberships.contains(GROUP_AGENT) {
                return Err("a Hound is already there");
            }
        }

        if hit.normal.y < 0.45 {
            return Err("surface too steep to spawn a Hound");
        }

        let half = self.world.config.half_extent() - 10.0;
        if hit.point.x.abs() > half || hit.point.z.abs() > half {
            return Err("target is outside playable world bounds");
        }

        if hit.point.distance(self.player.position) < 2.5 {
            return Err("too close to player");
        }

        let spawn_pos = Vec3::new(hit.point.x, hit.point.y + 1.22, hit.point.z);
        for h in &self.hounds {
            let hp = h.chassis_pos(&self.physics);
            let horiz_sq = (hp.x - spawn_pos.x).powi(2) + (hp.z - spawn_pos.z).powi(2);
            if horiz_sq < 2.4_f32.powi(2) && (hp.y - spawn_pos.y).abs() < 2.2 {
                return Err("a Hound is already at that spot");
            }
        }

        let to_player = Vec3::new(
            self.player.position.x - spawn_pos.x,
            0.0,
            self.player.position.z - spawn_pos.z,
        );
        let yaw = (-to_player.x).atan2(-to_player.z);
        let pack_id = self.next_pack_id;
        self.next_pack_id += 1;
        let territory = Territory::zone(hit.point, 20.0);
        let mut hound = HoundRig::spawn(&mut self.physics, spawn_pos, yaw);
        let brain = HoundBrain::new(pack_id, 0, territory, spawn_pos, &self.world, &mut self.rng);
        hound.behavior_mode_code = 1;
        self.hounds.push(hound);
        self.brains.push(brain);
        self.physics.update_query_pipeline();
        Ok(spawn_pos)
    }

    /// Spawn a coordinated pack of `count` Hounds at the aimed surface (press `P` in dust-client!).
    /// Automatically assigns `BuildingGuard` if aimed near a landmark, otherwise `Zone`.
    pub fn spawn_hound_pack_at_aim(&mut self, count: usize) -> Result<Vec3, &'static str> {
        use crate::physics::{GROUP_AGENT, GROUP_PLAYER, GROUP_STRUCTURE, GROUP_TERRAIN};
        use rapier3d::prelude::InteractionGroups;

        let origin = self.player.eye_position();
        let dir = self.player.look_direction();
        let aim_groups =
            InteractionGroups::new(GROUP_PLAYER, GROUP_TERRAIN | GROUP_STRUCTURE | GROUP_AGENT);
        let Some(hit) =
            self.physics
                .cast_ray(origin, dir, 110.0, aim_groups, Some(self.player.collider))
        else {
            return Err("not aiming at a surface within 110m");
        };
        if hit.normal.y < 0.45 {
            return Err("surface too steep to spawn a pack");
        }
        let half = self.world.config.half_extent() - 12.0;
        if hit.point.x.abs() > half || hit.point.z.abs() > half {
            return Err("target is outside playable world bounds");
        }
        if hit.point.distance(self.player.position) < 5.0 {
            return Err("too close to player");
        }

        let near_landmark = self
            .world
            .landmarks
            .iter()
            .find(|lm| lm.pos.distance(hit.point) < 10.0)
            .map(|lm| lm.pos);
        let territory = if let Some(anchor) = near_landmark {
            Territory::building_guard(anchor, 14.0, &self.world)
        } else {
            Territory::zone(hit.point, 22.0)
        };
        self.spawn_hound_pack_at(hit.point.x, hit.point.z, count, territory);
        Ok(hit.point)
    }

    /// Sever a random intact leg on the nearest live Hound (for instant testing / debugging).
    pub fn sever_nearest_hound_leg(&mut self) -> bool {
        let p = self.player.position;
        let mut best_idx = None;
        let mut best_d = f32::INFINITY;
        for (i, h) in self.hounds.iter().enumerate() {
            if !h.is_dead() && h.intact_leg_count() > 0 {
                let d = h.chassis_pos(&self.physics).distance(p);
                if d < best_d {
                    best_d = d;
                    best_idx = Some(i);
                }
            }
        }
        let Some(hi) = best_idx else { return false };
        let intact: Vec<usize> = (0..4)
            .filter(|&li| !self.hounds[hi].leg_severed(li))
            .collect();
        if intact.is_empty() {
            return false;
        }
        let leg_idx = intact[self.rng.gen_range(0..intact.len())];
        if let Some(spos) = self.hounds[hi].sever_leg(&mut self.physics, leg_idx, Vec3::Y * 6.0) {
            self.impact_events.push(ImpactVfxEvent {
                pos: spos,
                normal: Vec3::Y,
                hit_agent: true,
                severed_leg: true,
            });
            for _ in 0..24 {
                let dir = Vec3::new(
                    self.rng.gen_range(-1.0..1.0),
                    self.rng.gen_range(0.1..1.4),
                    self.rng.gen_range(-1.0..1.0),
                )
                .normalize_or_zero();
                self.sparks.push(SparkEffect {
                    pos: spos,
                    vel: dir * self.rng.gen_range(3.5..9.5),
                    color: [1.0, 0.42, 0.08],
                    ttl: self.rng.gen_range(0.25..0.55),
                });
            }
            return true;
        }
        false
    }

    /// Blast/flip the nearest live Hound onto its side/back (press F to test self-righting!).
    pub fn flip_nearest_hound(&mut self) -> bool {
        let p = self.player.position;
        let mut best_idx = None;
        let mut best_d = f32::INFINITY;
        for (i, h) in self.hounds.iter().enumerate() {
            if !h.is_dead() {
                let d = h.chassis_pos(&self.physics).distance(p);
                if d < best_d {
                    best_d = d;
                    best_idx = Some(i);
                }
            }
        }
        let Some(hi) = best_idx else { return false };
        let side = if self.rng.gen_bool(0.5) { 1.0 } else { -1.0 };
        self.hounds[hi].flip_knockdown(&mut self.physics, side);
        true
    }

    /// Build the 56-D egocentric Layer 2 context for Hound `idx`.
    pub fn build_tactical_context(&self, idx: usize) -> TacticalObsContext {
        let h = &self.hounds[idx];
        let b = &self.brains[idx];
        let (c_pos, c_rot, c_vel, _) = h.chassis_state(&self.physics);
        let fwd_w = c_rot * Vec3::NEG_Z;
        let yaw_fwd = {
            let f = Vec3::new(fwd_w.x, 0.0, fwd_w.z).normalize_or_zero();
            if f.length_squared() < 1e-4 {
                Vec3::NEG_Z
            } else {
                f
            }
        };

        let target_pos = if b.belief.has_known_target {
            b.belief.last_seen_pos
        } else {
            self.player.position + Vec3::Y * 0.5
        };

        let mut packmates = Vec::new();
        for (j, (mh, mb)) in self.hounds.iter().zip(self.brains.iter()).enumerate() {
            if j == idx || mh.is_dead() || mb.pack_id != b.pack_id {
                continue;
            }
            let (m_pos, _, m_vel, _) = mh.chassis_state(&self.physics);
            if m_pos.distance(c_pos) <= b.perception_cfg.pack_comms_radius * 1.4 {
                packmates.push(PackmateView {
                    pos: m_pos,
                    vel: m_vel,
                    hp_frac: (mh.hp / mh.max_hp).clamp(0.0, 1.0),
                    in_aim_or_under_fire: mb.in_player_aim_cone
                        || mb.belief.under_fire_timer > 0.05,
                    pack_ping: mb.pack_ping,
                });
            }
        }

        let (cover_rays, cover_occluded) =
            sample_rapier_cover_map(&self.physics, c_pos, yaw_fwd, target_pos);

        TacticalObsContext {
            pos: c_pos,
            yaw_fwd,
            speed: Vec3::new(c_vel.x, 0.0, c_vel.z).length(),
            hp_frac: (h.hp / h.max_hp).clamp(0.0, 1.0),
            intact_legs: h.intact_leg_count(),
            in_player_aim_cone: b.in_player_aim_cone,
            under_fire: b.belief.under_fire_timer > 0.05,
            is_search_mode: matches!(b.mode, BehaviorMode::Search { .. }),
            target_pos,
            target_vel: b.belief.last_seen_vel,
            target_aim: b.belief.last_seen_aim,
            has_los: b.belief.has_los,
            time_since_seen: b.belief.time_since_seen,
            packmates,
            cover_rays,
            cover_occluded,
        }
    }

    /// Collect Layer 2 tactical observations (56-D) for all living Hounds currently in Combat or Search.
    pub fn observe_tactics(&self) -> Vec<(usize, Vec<f32>)> {
        let mut out = Vec::new();
        for (i, (h, b)) in self.hounds.iter().zip(self.brains.iter()).enumerate() {
            if !h.is_dead() && b.mode.is_tactical() {
                let ctx = self.build_tactical_context(i);
                out.push((i, build_tactics_obs(&ctx)));
            }
        }
        out
    }

    /// Apply decoded Layer 2 RL tactical actions (`[(hound_idx, act_5d)]`) into each Hound's `LocomotionCommand`.
    pub fn apply_tactics_actions(&mut self, actions: &[(usize, Vec<f32>)]) {
        for (idx, act) in actions {
            let Some(pack_id) = self.brains.get(*idx).map(|b| b.pack_id) else {
                continue;
            };
            let has_packmates = self
                .hounds
                .iter()
                .zip(self.brains.iter())
                .enumerate()
                .any(|(j, (mh, mb))| j != *idx && !mh.is_dead() && mb.pack_id == pack_id);
            if let (Some(h), Some(b)) = (self.hounds.get(*idx), self.brains.get_mut(*idx)) {
                if h.is_dead() || !b.mode.is_tactical() {
                    continue;
                }
                let (c_pos, c_rot, _, _) = h.chassis_state(&self.physics);
                let fwd_w = c_rot * Vec3::NEG_Z;
                let yaw_fwd = Vec3::new(fwd_w.x, 0.0, fwd_w.z).normalize_or_zero();
                let perceived = b.belief.last_seen_pos;
                let intact_legs = h.intact_leg_count();
                let sampler = &self.world.sampler;
                let (cmd, ping) = decode_tactics_action(
                    act,
                    c_pos,
                    yaw_fwd,
                    perceived,
                    &mut b.smoothed_tactical_dir,
                    intact_legs,
                    has_packmates,
                    |x, z| sampler.height_at(x, z),
                );
                b.current_cmd = cmd;
                b.pack_ping = ping;
            }
        }
    }

    /// Fallback Layer 2 pack tactics when `models/hound_tactics.json` is not loaded yet.
    pub fn apply_heuristic_tactics(&mut self) {
        let n = self.hounds.len();
        let mut updates = Vec::new();
        for i in 0..n {
            if self.hounds[i].is_dead() || !self.brains[i].mode.is_tactical() {
                continue;
            }
            let ctx = self.build_tactical_context(i);
            let sweep = match self.brains[i].mode {
                BehaviorMode::Search { sweep_angle, .. } => sweep_angle,
                _ => 0.0,
            };
            let slot = self.brains[i].slot_in_pack;
            let sampler = &self.world.sampler;
            let (cmd, ping) =
                heuristic_tactical_command(&ctx, slot, sweep, |x, z| sampler.height_at(x, z));
            updates.push((i, cmd, ping));
        }
        for (i, cmd, ping) in updates {
            self.brains[i].current_cmd = cmd;
            self.brains[i].pack_ping = ping;
        }
    }

    pub fn observe_hounds(&mut self) -> Vec<Vec<f32>> {
        self.hounds
            .iter_mut()
            .zip(self.brains.iter())
            .map(|(h, b)| {
                let mut cmd = b.current_cmd;
                // Injured (<4 legs) Hounds always command 1.0 effort so they power up and limp aggressively!
                if h.intact_leg_count() < 4 && cmd.desired_speed > 0.05 {
                    cmd.desired_speed = 1.0;
                }
                h.observe_with_command(&self.physics, cmd)
            })
            .collect()
    }

    pub fn apply_hound_actions(&mut self, actions: &[Vec<f32>]) {
        for ((h, b), act) in self
            .hounds
            .iter_mut()
            .zip(self.brains.iter())
            .zip(actions.iter())
        {
            h.apply_action_with_command(&mut self.physics, act, b.current_cmd);
        }
    }

    pub fn step(&mut self, input: &PlayerInput) {
        self.tick += 1;
        let dt = SIM_DT;

        // 1. Step FPS player & handle gunfire + emit realistic acoustic NoiseEvents
        let shot = self.player.step(
            input,
            &mut self.physics,
            dt,
            self.world.config.half_extent(),
        );

        let player_horiz_spd =
            Vec3::new(self.player.velocity.x, 0.0, self.player.velocity.z).length();
        if !self.prev_player_grounded && self.player.grounded {
            self.pending_noises
                .push(NoiseEvent::jump_land(self.player.position));
        }
        self.prev_player_grounded = self.player.grounded;
        if self.player.grounded && player_horiz_spd > 1.8 {
            self.footstep_noise_accum += player_horiz_spd * dt;
            if self.footstep_noise_accum >= 1.8 {
                self.footstep_noise_accum = 0.0;
                if player_horiz_spd > 5.4 {
                    self.pending_noises
                        .push(NoiseEvent::sprint(self.player.position));
                } else {
                    self.pending_noises
                        .push(NoiseEvent::walk(self.player.position));
                }
            }
        }

        if let Some(shot) = shot {
            self.pending_noises
                .push(NoiseEvent::gunfire(self.player.position));
            let mut hit_agent = false;
            let mut severed_pos = None;
            if let Some(col) = shot.hit_collider {
                for hound in &mut self.hounds {
                    let outcome = hound.apply_bullet_hit(
                        &mut self.physics,
                        col,
                        shot.end,
                        shot.impulse,
                        shot.damage,
                    );
                    if outcome.hit {
                        hit_agent = true;
                        severed_pos = outcome.severed_leg_pos;
                        self.player.hitmarker_timer = 0.16;
                        break;
                    }
                }
                if !hit_agent {
                    self.world
                        .structures
                        .damage(&mut self.physics, col, shot.damage);
                }
            }

            // Huge fiery spark shower when a Hound leg blows off!
            if let Some(spos) = severed_pos {
                self.impact_events.push(ImpactVfxEvent {
                    pos: spos,
                    normal: shot.hit_normal.unwrap_or(Vec3::Y),
                    hit_agent: true,
                    severed_leg: true,
                });
                for _ in 0..24 {
                    let dir = Vec3::new(
                        self.rng.gen_range(-1.0..1.0),
                        self.rng.gen_range(0.1..1.4),
                        self.rng.gen_range(-1.0..1.0),
                    )
                    .normalize_or_zero();
                    self.sparks.push(SparkEffect {
                        pos: spos,
                        vel: dir * self.rng.gen_range(3.5..9.5),
                        color: [1.0, 0.42, 0.08],
                        ttl: self.rng.gen_range(0.25..0.55),
                    });
                }
            }

            self.tracers.push(TracerEffect {
                start: shot.origin,
                end: shot.end,
                ttl: 0.09,
                max_ttl: 0.09,
                hit_agent,
            });

            // Impact sparks & dust/smoke burst event
            if let Some(normal) = shot.hit_normal {
                self.impact_events.push(ImpactVfxEvent {
                    pos: shot.end + normal * 0.04,
                    normal,
                    hit_agent,
                    severed_leg: false,
                });
                let count = if hit_agent { 10 } else { 5 };
                for _ in 0..count {
                    let jitter = Vec3::new(
                        self.rng.gen_range(-1.0..1.0),
                        self.rng.gen_range(0.0..1.2),
                        self.rng.gen_range(-1.0..1.0),
                    );
                    let vel = (normal * 3.5 + jitter * 3.0) * self.rng.gen_range(0.6..1.5);
                    self.sparks.push(SparkEffect {
                        pos: shot.end + normal * 0.04,
                        vel,
                        color: if hit_agent {
                            [1.0, 0.55, 0.12]
                        } else {
                            [0.85, 0.72, 0.52]
                        },
                        ttl: self.rng.gen_range(0.14..0.34),
                    });
                }
            }
        }

        // 2. Step physics
        self.physics.step();

        // 3. Hound timers, Layer 3 Perception + Delayed Pack Alerts + Behavior FSM, and lunge attacks
        let player_pos = self.player.position;
        let player_vel = self.player.velocity;
        let player_aim = self.player.look_direction();
        let player_aim_xz = Vec3::new(player_aim.x, 0.0, player_aim.z).normalize_or_zero();
        let n_hounds = self.hounds.len();

        let mut hound_poses = Vec::with_capacity(n_hounds);
        for h in &self.hounds {
            hound_poses.push(h.chassis_state(&self.physics));
        }

        let mut pack_broadcasts: Vec<(usize, u32, Vec3, f32, f32)> = Vec::new();
        for i in 0..n_hounds {
            let hound = &mut self.hounds[i];
            hound.advance_timers(dt);
            let (c_pos, c_rot, c_vel, _) = hound_poses[i];

            if !hound.is_dead() {
                let brain = &mut self.brains[i];
                let should_broadcast = brain.belief.update(
                    &self.physics,
                    c_pos,
                    c_rot,
                    hound.aggro_timer,
                    player_pos + Vec3::Y * 0.5,
                    player_vel,
                    player_aim,
                    &self.pending_noises,
                    &brain.perception_cfg,
                    dt,
                );

                // Track if this Hound is currently inside the player's frontal aim cone
                let to_h_xz = Vec3::new(c_pos.x - player_pos.x, 0.0, c_pos.z - player_pos.z)
                    .normalize_or_zero();
                brain.in_player_aim_cone =
                    brain.belief.has_los && player_aim_xz.dot(to_h_xz) > 0.78;

                if should_broadcast {
                    pack_broadcasts.push((
                        i,
                        brain.pack_id,
                        c_pos,
                        brain.perception_cfg.pack_comms_radius,
                        brain.perception_cfg.pack_comms_delay,
                    ));
                }

                brain.step_fsm(c_pos, &self.world, dt, &mut self.rng);
                hound.behavior_mode_code = match brain.mode {
                    BehaviorMode::Combat => 0,
                    BehaviorMode::Patrol { .. } => 1,
                    BehaviorMode::Investigate { .. } => 2,
                    BehaviorMode::Search { .. } => 3,
                };

                // Aggressive lunge/slam damage when a live Hound charges into the player
                if hound.attack_cooldown <= 0.0 {
                    let dist = c_pos.distance(player_pos);
                    if dist < 2.0 && c_vel.length() > 1.4 {
                        self.player.hp = (self.player.hp - 16.0).max(0.0);
                        self.player.damage_flash_timer = 0.28;
                        let push = (player_pos - c_pos).normalize_or_zero() * 7.5 + Vec3::Y * 3.8;
                        self.player.velocity += push;
                        hound.attack_cooldown = 0.95;
                    }
                }
            }
        }

        // Propagate delayed local pack alerts within pack_comms_radius (28m)
        for (sender_idx, pack_id, sender_pos, comms_radius, comms_delay) in pack_broadcasts {
            let alert_pos = self.brains[sender_idx].belief.last_seen_pos;
            let alert_vel = self.brains[sender_idx].belief.last_seen_vel;
            let alert_aim = self.brains[sender_idx].belief.last_seen_aim;
            for j in 0..n_hounds {
                if j == sender_idx || self.hounds[j].is_dead() || self.brains[j].pack_id != pack_id
                {
                    continue;
                }
                if hound_poses[j].0.distance(sender_pos) <= comms_radius {
                    self.brains[j].belief.enqueue_pack_alert(PackAlert {
                        delay_remaining: comms_delay,
                        target_pos: alert_pos,
                        target_vel: alert_vel,
                        target_aim: alert_aim,
                        confirmed_combat: true,
                    });
                }
            }
        }
        self.pending_noises.clear();

        // Auto-revive player at low HP if killed so sandbox play stays smooth
        if self.player.hp <= 0.0 {
            self.player.hp = self.player.max_hp;
            let ry = self.world.sampler.height_at(0.0, 18.0) + 1.4;
            self.player.position = Vec3::new(0.0, ry, 18.0);
            self.player.velocity = Vec3::ZERO;
        }

        // 4. Update transient visual effects
        self.tracers.retain_mut(|t| {
            t.ttl -= dt;
            t.ttl > 0.0
        });
        self.sparks.retain_mut(|s| {
            s.ttl -= dt;
            s.vel.y -= 14.0 * dt;
            s.pos += s.vel * dt;
            s.ttl > 0.0
        });
    }

    pub fn snapshot(&self, include_debug: bool) -> SimSnapshot {
        let mut parts =
            Vec::with_capacity(self.world.structures.structures.len() + self.hounds.len() * 20);

        // World structures (boulders, brutalist monoliths, ruin walls, crates)
        for s in self.world.structures.structures.values() {
            let (metallic, roughness) = match s.kind {
                StructureKind::Boulder => (0.02, 0.88),
                StructureKind::LedgeStep | StructureKind::Ramp => (0.04, 0.84),
                StructureKind::RuinWall | StructureKind::BuildingWall => (0.05, 0.80),
                StructureKind::BuildingFloor => {
                    // Rusted corrugated roof is reddish-brown, concrete foundation is grey
                    if s.color[0] > s.color[2] + 0.15 {
                        (0.55, 0.56)
                    } else {
                        (0.04, 0.82)
                    }
                }
                StructureKind::Monolith => (0.34, 0.56),
                StructureKind::SupplyCrate => (0.52, 0.46),
            };
            parts.push(RenderPart {
                position: s.position,
                rotation: s.rotation,
                shape: PartShape::Box(s.half_extents),
                color: s.color,
                emissive: 0.0,
                metallic,
                roughness,
            });
        }

        // Hounds (parts + VFX emitters for visor lights, smoke, fire, and severed-socket sparks)
        let mut hound_vfx = Vec::with_capacity(self.hounds.len());
        for hound in &self.hounds {
            hound.render_parts(&self.physics, &mut parts);
            hound_vfx.push(hound.vfx_state(&self.physics));
        }

        let mut debug_lines = Vec::new();
        if include_debug {
            for (i, (hound, brain)) in self.hounds.iter().zip(self.brains.iter()).enumerate() {
                if hound.is_dead() {
                    continue;
                }
                let mate_positions: Vec<Vec3> = self
                    .hounds
                    .iter()
                    .zip(self.brains.iter())
                    .enumerate()
                    .filter(|&(j, (mh, mb))| j > i && !mh.is_dead() && mb.pack_id == brain.pack_id)
                    .map(|(_, (mh, _))| mh.chassis_pos(&self.physics))
                    .collect();
                hound.debug_lines_with_brain(
                    &self.physics,
                    brain,
                    &mate_positions,
                    &mut debug_lines,
                );
            }
        }

        let mut alive_hounds = 0usize;
        let mut mode_counts = [0usize; 4];
        for (h, b) in self.hounds.iter().zip(self.brains.iter()) {
            if !h.is_dead() {
                alive_hounds += 1;
                let slot = match b.mode {
                    BehaviorMode::Patrol { .. } => 0,
                    BehaviorMode::Investigate { .. } => 1,
                    BehaviorMode::Combat => 2,
                    BehaviorMode::Search { .. } => 3,
                };
                mode_counts[slot] += 1;
            }
        }

        SimSnapshot {
            camera_pos: self.player.eye_position(),
            camera_dir: self.player.look_direction(),
            camera_fov_deg: 78.0 - self.player.ads_blend * 20.0,
            recoil_kick: self.player.recoil_kick,
            ads_blend: self.player.ads_blend,
            walk_bob_phase: self.player.walk_bob_phase,
            muzzle_flash: self.player.muzzle_flash_timer > 0.0,
            reloading: self.player.reload_timer > 0.0,
            reload_frac: (self.player.reload_timer / 1.5).clamp(0.0, 1.0),
            ammo: self.player.ammo,
            mag_size: self.player.mag_size,
            player_hp: self.player.hp,
            player_max_hp: self.player.max_hp,
            hitmarker: (self.player.hitmarker_timer / 0.14).clamp(0.0, 1.0),
            damage_flash: (self.player.damage_flash_timer / 0.25).clamp(0.0, 1.0),
            active_hounds: self.hounds.len(),
            alive_hounds,
            mode_counts,
            parts,
            tracers: self.tracers.clone(),
            sparks: self.sparks.clone(),
            hound_vfx,
            debug_lines,
        }
    }
}
