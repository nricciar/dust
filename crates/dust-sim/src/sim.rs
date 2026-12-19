use glam::{Quat, Vec3};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::agents::hound::HoundRig;
use crate::agents::{AgentBody, DebugLine, PartShape, RenderPart};
use crate::physics::{PhysicsWorld, SIM_DT};
use crate::player::{Player, PlayerInput};
use crate::world::{ProceduralWorld, WorldConfig};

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
    pub parts: Vec<RenderPart>,
    pub tracers: Vec<TracerEffect>,
    pub sparks: Vec<SparkEffect>,
    pub debug_lines: Vec<DebugLine>,
}

/// Top-level playable simulation tying together ProceduralWorld, PhysicsWorld,
/// FPS Player, and any number of RL-driven hounds.
pub struct SimWorld {
    pub physics: PhysicsWorld,
    pub world: ProceduralWorld,
    pub player: Player,
    pub hounds: Vec<HoundRig>,
    pub tracers: Vec<TracerEffect>,
    pub sparks: Vec<SparkEffect>,
    pub tick: u64,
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
            tracers: Vec::new(),
            sparks: Vec::new(),
            tick: 0,
            rng: StdRng::seed_from_u64(seed as u64 ^ 0xA5A5_1337),
        };

        // Spawn an initial Hound right downrange in clear view of the player!
        sim.spawn_hound_at(0.0, -4.0, std::f32::consts::PI);
        sim
    }

    pub fn spawn_hound_at(&mut self, x: f32, z: f32, yaw: f32) {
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
        let cy = surface_y + 1.22;
        let hound = HoundRig::spawn(&mut self.physics, Vec3::new(cx, cy, cz), yaw);
        self.hounds.push(hound);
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
        let hound = HoundRig::spawn(&mut self.physics, spawn_pos, yaw);
        self.hounds.push(hound);
        self.physics.update_query_pipeline();
        Ok(spawn_pos)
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

    pub fn observe_hounds(&mut self) -> Vec<Vec<f32>> {
        let target = self.player.position + Vec3::Y * 0.5;
        self.hounds
            .iter_mut()
            .map(|h| h.observe(&self.physics, target))
            .collect()
    }

    pub fn apply_hound_actions(&mut self, actions: &[Vec<f32>]) {
        for (h, act) in self.hounds.iter_mut().zip(actions.iter()) {
            h.apply_action(&mut self.physics, act);
        }
    }

    pub fn step(&mut self, input: &PlayerInput) {
        self.tick += 1;
        let dt = SIM_DT;

        // 1. Step FPS player & handle gunfire
        let shot = self.player.step(
            input,
            &mut self.physics,
            dt,
            self.world.config.half_extent(),
        );

        if let Some(shot) = shot {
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

            // Impact sparks
            if let Some(normal) = shot.hit_normal {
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

        // 3. Hound timers & aggressive lunge/slam damage when a live Hound charges into the player
        let player_pos = self.player.position;
        for hound in &mut self.hounds {
            hound.advance_timers(dt);
            if !hound.is_dead() && hound.attack_cooldown <= 0.0 {
                let (c_pos, _, c_vel, _) = hound.chassis_state(&self.physics);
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
            parts.push(RenderPart {
                position: s.position,
                rotation: s.rotation,
                shape: PartShape::Box(s.half_extents),
                color: s.color,
                emissive: 0.0,
            });
        }

        // Sparks as tiny glowing cubes
        for sp in &self.sparks {
            parts.push(RenderPart {
                position: sp.pos,
                rotation: Quat::IDENTITY,
                shape: PartShape::Box(Vec3::splat(0.045)),
                color: sp.color,
                emissive: 1.5,
            });
        }

        // hounds
        for hound in &self.hounds {
            hound.render_parts(&self.physics, &mut parts);
        }

        let mut debug_lines = Vec::new();
        if include_debug {
            let target = self.player.position + Vec3::Y * 0.5;
            for hound in &self.hounds {
                hound.debug_lines(&self.physics, target, &mut debug_lines);
            }
        }

        let alive_hounds = self.hounds.iter().filter(|h| !h.is_dead()).count();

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
            parts,
            tracers: self.tracers.clone(),
            sparks: self.sparks.clone(),
            debug_lines,
        }
    }
}
