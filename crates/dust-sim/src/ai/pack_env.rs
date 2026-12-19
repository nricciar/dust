use glam::Vec3;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::ai::tactics::{
    PackmateView, TACTICS_ACT_DIM, TACTICS_OBS_DIM, TACTICS_RAY_RANGE, TacticalObsContext,
    build_tactics_obs, tactics_ray_dir, tactics_ref_basis,
};

const TACTICS_DT: f32 = 0.25; // 4 Hz tactical decision cadence
const ARENA_HALF: f32 = 28.0;
const HOUND_RADIUS: f32 = 0.65;
const PLAYER_RADIUS: f32 = 0.45;
const POUNCE_RANGE: f32 = 2.15;

#[derive(Clone, Copy, Debug)]
struct CoverBox {
    center_x: f32,
    center_z: f32,
    half_x: f32,
    half_z: f32,
    cos_y: f32,
    sin_y: f32,
}

impl CoverBox {
    fn new(cx: f32, cz: f32, hx: f32, hz: f32, yaw: f32) -> Self {
        Self {
            center_x: cx,
            center_z: cz,
            half_x: hx,
            half_z: hz,
            cos_y: yaw.cos(),
            sin_y: yaw.sin(),
        }
    }

    #[inline]
    fn world_to_local(&self, wx: f32, wz: f32) -> (f32, f32) {
        let dx = wx - self.center_x;
        let dz = wz - self.center_z;
        (
            dx * self.cos_y + dz * self.sin_y,
            -dx * self.sin_y + dz * self.cos_y,
        )
    }

    #[inline]
    fn local_to_world_vec(&self, lx: f32, lz: f32) -> (f32, f32) {
        (
            lx * self.cos_y - lz * self.sin_y,
            lx * self.sin_y + lz * self.cos_y,
        )
    }

    /// Exact 2D ray-vs-OBB slab intersection returning hit distance in `[0, max_t]`.
    fn ray_hit(&self, ox: f32, oz: f32, dx: f32, dz: f32, max_t: f32) -> Option<f32> {
        let (lox, loz) = self.world_to_local(ox, oz);
        let ldx = dx * self.cos_y + dz * self.sin_y;
        let ldz = -dx * self.sin_y + dz * self.cos_y;

        let mut tmin = 0.0_f32;
        let mut tmax = max_t;

        if ldx.abs() < 1e-6 {
            if lox.abs() > self.half_x {
                return None;
            }
        } else {
            let inv = 1.0 / ldx;
            let mut t1 = (-self.half_x - lox) * inv;
            let mut t2 = (self.half_x - lox) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }

        if ldz.abs() < 1e-6 {
            if loz.abs() > self.half_z {
                return None;
            }
        } else {
            let inv = 1.0 / ldz;
            let mut t1 = (-self.half_z - loz) * inv;
            let mut t2 = (self.half_z - loz) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }

        if tmin >= 0.0 && tmin <= max_t {
            Some(tmin)
        } else {
            None
        }
    }

    /// Resolve circle-vs-OBB overlap, returning pushout `(px, pz)` in world space.
    fn resolve_circle(&self, wx: f32, wz: f32, radius: f32) -> (f32, f32) {
        let (lx, lz) = self.world_to_local(wx, wz);
        let cx = lx.clamp(-self.half_x, self.half_x);
        let cz = lz.clamp(-self.half_z, self.half_z);
        let dx = lx - cx;
        let dz = lz - cz;
        let d2 = dx * dx + dz * dz;

        if d2 >= radius * radius {
            return (0.0, 0.0);
        }

        let (plx, plz) = if d2 > 1e-6 {
            let d = d2.sqrt();
            let push = radius - d;
            (dx / d * push, dz / d * push)
        } else {
            // Center is inside box: push out along shallowest axis
            let ox = self.half_x - lx.abs() + radius;
            let oz = self.half_z - lz.abs() + radius;
            if ox < oz {
                (if lx >= 0.0 { ox } else { -ox }, 0.0)
            } else {
                (0.0, if lz >= 0.0 { oz } else { -oz })
            }
        };
        self.local_to_world_vec(plx, plz)
    }
}

#[derive(Clone, Debug)]
struct ProxyHound {
    pos: Vec3,
    vel: Vec3,
    yaw: f32,
    hp: f32,
    max_hp: f32,
    intact_legs: usize,
    crouch: f32,
    attack_cooldown: f32,
    under_fire_timer: f32,
    pack_ping: f32,
    has_los: bool,
    in_player_aim: bool,
    last_seen_pos: Vec3,
    last_seen_vel: Vec3,
    last_seen_aim: Vec3,
    time_since_seen: f32,
    alive: bool,
    prev_dist_to_target: f32,
    /// Track whether we already emitted the one-time death terminal step
    death_reported: bool,
}

impl ProxyHound {
    fn max_speed(&self) -> f32 {
        match self.intact_legs {
            4 => 5.4,
            3 => 3.2,
            2 => 1.8,
            _ => 0.9,
        }
    }

    fn yaw_fwd(&self) -> Vec3 {
        Vec3::new(-self.yaw.sin(), 0.0, -self.yaw.cos())
    }
}

#[derive(Clone, Debug)]
struct ProxyPlayer {
    pos: Vec3,
    vel: Vec3,
    yaw: f32,
    hp: f32,
    ammo: u32,
    reload_timer: f32,
    turn_rate: f32,
    move_speed: f32,
    strafe_sign: f32,
    strafe_timer: f32,
    reaction_aim_target: Option<Vec3>,
    reaction_timer: f32,
}

impl ProxyPlayer {
    fn aim_dir(&self) -> Vec3 {
        Vec3::new(-self.yaw.sin(), 0.0, -self.yaw.cos())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PackEnvConfig {
    pub pack_size: usize,
    pub max_steps: usize,
    /// Curriculum stage: 0 = mostly stationary armed player + spread shaping,
    /// 1 = kiting rifleman, 2 = agile cover-using evasive FPS player!
    pub stage: u32,
    /// Weight on early encirclement angle shaping (anneal from 1.0 -> 0.0 over training).
    pub spread_shaping: f32,
}

impl PackEnvConfig {
    pub fn for_stage(pack_size: usize, stage: u32) -> Self {
        Self {
            pack_size: pack_size.clamp(1, 4),
            max_steps: 140,
            stage,
            spread_shaping: match stage {
                0 => 1.0,
                1 => 0.45,
                _ => 0.10,
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct PackStepResult {
    pub rewards: Vec<f32>,
    pub dones: Vec<bool>,
    pub episode_done: bool,
    pub pack_won: bool,
    pub total_hits: u32,
    pub flank_hits: u32,
    pub surviving_hounds: usize,
    pub search_reacquires: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PackEvalSummary {
    pub episodes: u32,
    pub win_rate_pct: f32,
    pub flank_hit_pct: f32,
    pub survival_pct: f32,
    pub avg_steps: f32,
    pub total_hits: u32,
    pub flank_hits: u32,
}

/// Fast 2.5D multi-hound tactical RL arena for training Layer 2 Pack Tactics (4 Hz).
/// Reuses the exact 56-D observation and 5-D action interface used live in `SimWorld`.
pub struct PackTacticsEnv {
    pub cfg: PackEnvConfig,
    boxes: Vec<CoverBox>,
    hounds: Vec<ProxyHound>,
    player: ProxyPlayer,
    pub step_count: usize,
    episode_idx: u64,
    rng: StdRng,
    pub ep_hits: u32,
    pub ep_flank_hits: u32,
    pub ep_search_reacquires: u32,
}

impl PackTacticsEnv {
    pub fn new(seed: u64, cfg: PackEnvConfig) -> Self {
        let rng = StdRng::seed_from_u64(seed);
        let mut env = Self {
            cfg,
            boxes: Vec::new(),
            hounds: Vec::new(),
            player: ProxyPlayer {
                pos: Vec3::ZERO,
                vel: Vec3::ZERO,
                yaw: 0.0,
                hp: 100.0,
                ammo: 30,
                reload_timer: 0.0,
                turn_rate: 3.6,
                move_speed: 4.4,
                strafe_sign: 1.0,
                strafe_timer: 2.0,
                reaction_aim_target: None,
                reaction_timer: 0.0,
            },
            step_count: 0,
            episode_idx: 0,
            rng,
            ep_hits: 0,
            ep_flank_hits: 0,
            ep_search_reacquires: 0,
        };
        env.reset(cfg);
        env
    }

    fn generate_cover_layout(&mut self) {
        self.boxes.clear();
        // 1. A small ruined bunker with a wide doorway (mirrors ProceduralWorld's buildings)
        let bx = self.rng.gen_range(-8.0..8.0);
        let bz = self.rng.gen_range(-8.0..8.0);
        let byaw = self.rng.gen_range(0.0..std::f32::consts::TAU);
        let (cy, sy) = (byaw.cos(), byaw.sin());
        let rot =
            |lx: f32, lz: f32| -> (f32, f32) { (bx + lx * cy - lz * sy, bz + lx * sy + lz * cy) };
        let (wx, wz) = rot(0.0, 3.2);
        self.boxes.push(CoverBox::new(wx, wz, 3.3, 0.28, byaw));
        let (wx, wz) = rot(-3.2, 0.0);
        self.boxes.push(CoverBox::new(wx, wz, 0.28, 3.2, byaw));
        let (wx, wz) = rot(-2.2, -3.2);
        self.boxes.push(CoverBox::new(wx, wz, 1.0, 0.28, byaw));
        let (wx, wz) = rot(2.2, -3.2);
        self.boxes.push(CoverBox::new(wx, wz, 1.0, 0.28, byaw));

        // 2. Scatter 5..7 well-spaced boulders & ruin cover walls for realistic flanking lanes & LOS cover!
        let count = self.rng.gen_range(5..=7);
        for _ in 0..count {
            let cx = self.rng.gen_range(-20.0..20.0);
            let cz = self.rng.gen_range(-20.0..20.0);
            if (cx - bx).powi(2) + (cz - bz).powi(2) < 6.5_f32.powi(2) {
                continue;
            }
            let roll: f32 = self.rng.gen_range(0.0..1.0);
            let (hx, hz) = if roll < 0.55 {
                // Boulder / monolith
                (self.rng.gen_range(1.0..1.8), self.rng.gen_range(1.0..1.8))
            } else {
                // Cover wall
                (self.rng.gen_range(1.8..3.0), 0.35)
            };
            let yaw = self.rng.gen_range(0.0..std::f32::consts::TAU);
            self.boxes.push(CoverBox::new(cx, cz, hx, hz, yaw));
        }
    }

    fn cast_ray_2d(&self, ox: f32, oz: f32, dx: f32, dz: f32, max_t: f32) -> f32 {
        let mut best = max_t;
        for b in &self.boxes {
            if let Some(t) = b.ray_hit(ox, oz, dx, dz, best) {
                best = t;
            }
        }
        best
    }

    fn has_los_2d(&self, a: Vec3, b: Vec3) -> bool {
        let dx = b.x - a.x;
        let dz = b.z - a.z;
        let dist = (dx * dx + dz * dz).sqrt();
        if dist < 0.2 {
            return true;
        }
        let hit = self.cast_ray_2d(a.x, a.z, dx / dist, dz / dist, dist - 0.15);
        hit >= dist - 0.18
    }

    fn resolve_position(&self, mut pos: Vec3, radius: f32) -> Vec3 {
        let bound = ARENA_HALF - 1.5;
        pos.x = pos.x.clamp(-bound, bound);
        pos.z = pos.z.clamp(-bound, bound);
        for _ in 0..2 {
            for b in &self.boxes {
                let (px, pz) = b.resolve_circle(pos.x, pos.z, radius);
                pos.x += px;
                pos.z += pz;
            }
            pos.x = pos.x.clamp(-bound, bound);
            pos.z = pos.z.clamp(-bound, bound);
        }
        pos
    }

    fn sample_clear_pos(&mut self, min_r: f32, max_r: f32, around: Vec3, radius: f32) -> Vec3 {
        for _ in 0..32 {
            let ang = self.rng.gen_range(0.0..std::f32::consts::TAU);
            let r = self.rng.gen_range(min_r..max_r);
            let p = Vec3::new(around.x + ang.cos() * r, 0.85, around.z + ang.sin() * r);
            if p.x.abs() > ARENA_HALF - 3.0 || p.z.abs() > ARENA_HALF - 3.0 {
                continue;
            }
            let resolved = self.resolve_position(p, radius + 0.35);
            if resolved.distance(p) < 0.05 {
                return p;
            }
        }
        let fx = self.rng.gen_range(-16.0..16.0);
        let fz = self.rng.gen_range(-16.0..16.0);
        self.resolve_position(Vec3::new(fx, 0.85, fz), radius)
    }

    pub fn reset(&mut self, cfg: PackEnvConfig) -> Vec<Vec<f32>> {
        self.cfg = cfg;
        self.episode_idx += 1;
        self.step_count = 0;
        self.ep_hits = 0;
        self.ep_flank_hits = 0;
        self.ep_search_reacquires = 0;

        if self.boxes.is_empty() || self.episode_idx % 4 == 1 {
            self.generate_cover_layout();
        }

        // Spawn armed FPS-proxy player near the center (calibrated to dust-sim/src/player.rs ADS/backpedal speeds!)
        let p_pos = self.sample_clear_pos(0.0, 9.0, Vec3::ZERO, PLAYER_RADIUS);
        let turn_rate = match cfg.stage {
            0 => self.rng.gen_range(2.0..2.7),
            1 => self.rng.gen_range(2.4..3.2),
            _ => self.rng.gen_range(2.8..3.6),
        };
        let move_speed = match cfg.stage {
            0 => self.rng.gen_range(1.2..2.2),
            1 => self.rng.gen_range(2.2..3.0),
            _ => self.rng.gen_range(2.6..3.4),
        };

        // Pick a pack cluster direction so hounds start like a real patrol pack spotting the player
        let cluster_ang = self.rng.gen_range(0.0..std::f32::consts::TAU);
        let cluster_dist = self.rng.gen_range(14.0..21.0);
        let cluster_center = Vec3::new(
            (p_pos.x + cluster_ang.cos() * cluster_dist).clamp(-22.0, 22.0),
            0.85,
            (p_pos.z + cluster_ang.sin() * cluster_dist).clamp(-22.0, 22.0),
        );
        // Player initially faces roughly toward the pack cluster (so hounds MUST break out & flank!)
        let to_pack = cluster_center - p_pos;
        let player_yaw = (-to_pack.x).atan2(-to_pack.z) + self.rng.gen_range(-0.45..0.45);

        self.player = ProxyPlayer {
            pos: p_pos,
            vel: Vec3::ZERO,
            yaw: player_yaw,
            hp: 100.0,
            ammo: 30,
            reload_timer: 0.0,
            turn_rate,
            move_speed,
            strafe_sign: if self.rng.gen_bool(0.5) { 1.0 } else { -1.0 },
            strafe_timer: self.rng.gen_range(1.5..3.5),
            reaction_aim_target: None,
            reaction_timer: 0.0,
        };

        self.hounds.clear();
        for _ in 0..cfg.pack_size {
            let h_pos = self.sample_clear_pos(1.8, 6.5, cluster_center, HOUND_RADIUS);
            let to_p = p_pos - h_pos;
            let yaw = (-to_p.x).atan2(-to_p.z);
            let dist = Vec3::new(to_p.x, 0.0, to_p.z).length();
            self.hounds.push(ProxyHound {
                pos: h_pos,
                vel: Vec3::ZERO,
                yaw,
                hp: 220.0,
                max_hp: 220.0,
                intact_legs: 4,
                crouch: 0.0,
                attack_cooldown: 0.0,
                under_fire_timer: 0.0,
                pack_ping: 0.0,
                has_los: true,
                in_player_aim: false,
                last_seen_pos: p_pos,
                last_seen_vel: Vec3::ZERO,
                last_seen_aim: self.player.aim_dir(),
                time_since_seen: 0.0,
                alive: true,
                prev_dist_to_target: dist,
                death_reported: false,
            });
        }

        self.refresh_perception(0.0);
        self.observe_all()
    }

    fn refresh_perception(&mut self, dt: f32) -> Vec<bool> {
        let p_pos = self.player.pos;
        let p_vel = self.player.vel;
        let p_aim = self.player.aim_dir();

        let mut reacquired = vec![false; self.hounds.len()];
        let mut any_los = false;
        let mut shared_pos = p_pos;
        let mut shared_vel = p_vel;
        let mut shared_aim = p_aim;

        for i in 0..self.hounds.len() {
            if !self.hounds[i].alive {
                self.hounds[i].has_los = false;
                self.hounds[i].in_player_aim = false;
                continue;
            }
            let h_pos = self.hounds[i].pos;
            let los = self.has_los_2d(h_pos, p_pos);
            let h = &mut self.hounds[i];
            let was_searching = h.time_since_seen >= 2.0;
            h.has_los = los;
            if los {
                if was_searching {
                    reacquired[i] = true;
                }
                h.last_seen_pos = p_pos;
                h.last_seen_vel = p_vel;
                h.last_seen_aim = p_aim;
                h.time_since_seen = 0.0;
                any_los = true;
                shared_pos = p_pos;
                shared_vel = p_vel;
                shared_aim = p_aim;
            } else {
                h.time_since_seen = (h.time_since_seen + dt).min(20.0);
            }

            let to_h = Vec3::new(h_pos.x - p_pos.x, 0.0, h_pos.z - p_pos.z).normalize_or_zero();
            h.in_player_aim = los && p_aim.dot(to_h) > 0.78; // ~38 deg half-cone
        }

        // Local pack alert sharing within 28m when a packmate currently has LOS
        if any_los {
            let spotters: Vec<Vec3> = self
                .hounds
                .iter()
                .filter(|h| h.alive && h.has_los)
                .map(|h| h.pos)
                .collect();
            for h in &mut self.hounds {
                if h.alive && !h.has_los {
                    if spotters.iter().any(|&sp| sp.distance(h.pos) <= 28.0) {
                        h.last_seen_pos = shared_pos;
                        h.last_seen_vel = shared_vel;
                        h.last_seen_aim = shared_aim;
                        h.time_since_seen = h.time_since_seen.min(0.4);
                    }
                }
            }
        }
        reacquired
    }

    pub fn observe_all(&self) -> Vec<Vec<f32>> {
        let mut all_obs = Vec::with_capacity(self.hounds.len());
        for (i, h) in self.hounds.iter().enumerate() {
            if !h.alive {
                all_obs.push(vec![0.0; TACTICS_OBS_DIM]);
                continue;
            }
            let yaw_fwd = h.yaw_fwd();
            let (ref_fwd, ref_right) = tactics_ref_basis(h.pos, h.last_seen_pos, yaw_fwd);

            let mut cover_rays = [1.0_f32; 8];
            let mut cover_occluded = [0.0_f32; 8];
            for r in 0..8 {
                let dir = tactics_ray_dir(ref_fwd, ref_right, r);
                let hit_d = self.cast_ray_2d(h.pos.x, h.pos.z, dir.x, dir.z, TACTICS_RAY_RANGE);
                cover_rays[r] = (hit_d / TACTICS_RAY_RANGE).clamp(0.0, 1.0);
                let pd = (hit_d - 0.5).clamp(0.5, 4.0);
                let probe = h.pos + dir * pd;
                cover_occluded[r] = if !self.has_los_2d(probe, h.last_seen_pos) {
                    1.0
                } else {
                    0.0
                };
            }

            let packmates: Vec<PackmateView> = self
                .hounds
                .iter()
                .enumerate()
                .filter(|&(j, m)| j != i && m.alive)
                .map(|(_, m)| PackmateView {
                    pos: m.pos,
                    vel: m.vel,
                    hp_frac: (m.hp / m.max_hp).clamp(0.0, 1.0),
                    in_aim_or_under_fire: m.in_player_aim || m.under_fire_timer > 0.05,
                    pack_ping: m.pack_ping,
                })
                .collect();

            let ctx = TacticalObsContext {
                pos: h.pos,
                yaw_fwd,
                speed: Vec3::new(h.vel.x, 0.0, h.vel.z).length(),
                hp_frac: (h.hp / h.max_hp).clamp(0.0, 1.0),
                intact_legs: h.intact_legs,
                in_player_aim_cone: h.in_player_aim,
                under_fire: h.under_fire_timer > 0.05,
                is_search_mode: !h.has_los && h.time_since_seen >= 2.0,
                target_pos: h.last_seen_pos,
                target_vel: h.last_seen_vel,
                target_aim: h.last_seen_aim,
                has_los: h.has_los,
                time_since_seen: h.time_since_seen,
                packmates,
                cover_rays,
                cover_occluded,
            };
            all_obs.push(build_tactics_obs(&ctx));
        }
        all_obs
    }

    pub fn step(&mut self, actions: &[Vec<f32>]) -> (Vec<Vec<f32>>, PackStepResult) {
        debug_assert_eq!(actions.len(), self.hounds.len());
        self.step_count += 1;
        let n = self.hounds.len();
        let mut rewards = vec![0.0_f32; n];
        let mut dmg_taken = vec![0.0_f32; n];
        let mut died_this_step = vec![false; n];
        let mut severed_this_step = vec![false; n];

        // 1. Move living hounds according to their 5-D tactical actions (calibrated kinematics proxy)
        for i in 0..n {
            if !self.hounds[i].alive {
                continue;
            }
            let act = &actions[i];
            debug_assert_eq!(act.len(), TACTICS_ACT_DIM);
            let mut mx = act[0].clamp(-1.0, 1.0);
            let mut mz = act[1].clamp(-1.0, 1.0);
            let has_packmates = self
                .hounds
                .iter()
                .enumerate()
                .any(|(j, m)| j != i && m.alive);
            if !has_packmates || self.hounds[i].intact_legs < 4 {
                mx = mx.clamp(-0.65, 0.65);
                mz = mz.min(-0.78);
            } else {
                mz = mz.min(-0.20);
            }
            let desired_speed =
                (0.30 + 0.70 * ((act[2].clamp(-1.0, 1.0) + 1.0) * 0.5)).clamp(0.0, 1.0);
            let crouch = ((act[3].clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0);
            let ping = act[4].clamp(-1.0, 1.0);

            let yaw_fwd = self.hounds[i].yaw_fwd();
            let (ref_fwd, ref_right) =
                tactics_ref_basis(self.hounds[i].pos, self.hounds[i].last_seen_pos, yaw_fwd);
            let wish_dir = (ref_right * mx - ref_fwd * mz).normalize_or_zero();

            // Crouched stalking caps speed slightly (just like the physical rig)
            let crouch_mult = 1.0 - 0.20 * crouch;
            let max_spd = self.hounds[i].max_speed() * crouch_mult;
            let target_vel = wish_dir * (desired_speed * max_spd);

            // Smooth acceleration matching physical Hound inertia
            self.hounds[i].vel = self.hounds[i].vel.lerp(target_vel, 0.55);
            let new_pos = self.hounds[i].pos + self.hounds[i].vel * TACTICS_DT;
            self.hounds[i].pos = self.resolve_position(new_pos, HOUND_RADIUS);
            self.hounds[i].crouch = crouch;
            self.hounds[i].pack_ping = ping;
            self.hounds[i].attack_cooldown = (self.hounds[i].attack_cooldown - TACTICS_DT).max(0.0);
            self.hounds[i].under_fire_timer =
                (self.hounds[i].under_fire_timer - TACTICS_DT).max(0.0);

            // Turn yaw smoothly toward movement direction (or toward target when holding/stalking)
            let desired_face = if desired_speed > 0.20 && wish_dir.length_squared() > 0.05 {
                wish_dir
            } else {
                let to_t = self.hounds[i].last_seen_pos - self.hounds[i].pos;
                Vec3::new(to_t.x, 0.0, to_t.z).normalize_or_zero()
            };
            if desired_face.length_squared() > 0.05 {
                let target_yaw = (-desired_face.x).atan2(-desired_face.z);
                let mut diff = target_yaw - self.hounds[i].yaw;
                while diff > std::f32::consts::PI {
                    diff -= std::f32::consts::TAU;
                }
                while diff < -std::f32::consts::PI {
                    diff += std::f32::consts::TAU;
                }
                let max_turn = 4.2 * TACTICS_DT;
                self.hounds[i].yaw += diff.clamp(-max_turn, max_turn);
            }
        }

        // Soft hound-hound separation so packmates don't stack on the exact same pixel
        for i in 0..n {
            if !self.hounds[i].alive {
                continue;
            }
            for j in (i + 1)..n {
                if !self.hounds[j].alive {
                    continue;
                }
                let d = Vec3::new(
                    self.hounds[i].pos.x - self.hounds[j].pos.x,
                    0.0,
                    self.hounds[i].pos.z - self.hounds[j].pos.z,
                );
                let dist = d.length();
                if dist > 1e-4 && dist < HOUND_RADIUS * 2.0 {
                    let push = (d / dist) * (HOUND_RADIUS * 2.0 - dist) * 0.5;
                    self.hounds[i].pos =
                        self.resolve_position(self.hounds[i].pos + push, HOUND_RADIUS);
                    self.hounds[j].pos =
                        self.resolve_position(self.hounds[j].pos - push, HOUND_RADIUS);
                }
            }
        }

        // 2. Step the Armed FPS-Proxy Player (target selection, aiming, kiting, shooting, reloading)
        self.step_proxy_player(&mut dmg_taken, &mut severed_this_step, &mut died_this_step);

        // 3. Hound pounce attacks on the player (blindside flanks hit harder & avoid gunfire!)
        let player_aim = self.player.aim_dir();
        let mut step_hits = 0u32;
        let mut step_flank_hits = 0u32;
        let mut hit_rewards = vec![0.0_f32; n];
        let mut team_hit_bonus = 0.0_f32;

        for i in 0..n {
            if !self.hounds[i].alive || self.hounds[i].attack_cooldown > 0.0 {
                continue;
            }
            let h_pos = self.hounds[i].pos;
            let dist = Vec3::new(
                h_pos.x - self.player.pos.x,
                0.0,
                h_pos.z - self.player.pos.z,
            )
            .length();
            if dist < POUNCE_RANGE && self.has_los_2d(h_pos, self.player.pos) {
                let from_player = Vec3::new(
                    h_pos.x - self.player.pos.x,
                    0.0,
                    h_pos.z - self.player.pos.z,
                )
                .normalize_or_zero();
                let is_flank = player_aim.dot(from_player) < 0.707; // outside +-45 deg frontal cone!
                let dmg = if is_flank { 34.0 } else { 22.0 };
                self.player.hp = (self.player.hp - dmg).max(0.0);
                self.hounds[i].attack_cooldown = 0.85;
                step_hits += 1;
                self.ep_hits += 1;
                if is_flank {
                    step_flank_hits += 1;
                    self.ep_flank_hits += 1;
                }

                // Player reacts to being bitten from behind by turning toward attacker!
                self.player.reaction_aim_target = Some(h_pos);
                self.player.reaction_timer = 0.75;

                // Strong blindside flank multiplier (+35 flank vs +15 frontal), shared with pack so bait hounds profit!
                let base_r = if is_flank { 35.0 } else { 15.0 };
                hit_rewards[i] += base_r * 0.65;
                team_hit_bonus += base_r * 0.35;
            }
        }

        // 4. Refresh perception & pack sharing
        let reacquired = self.refresh_perception(TACTICS_DT);
        let mut step_reacquires = 0u32;
        for &r in &reacquired {
            if r {
                step_reacquires += 1;
                self.ep_search_reacquires += 1;
            }
        }

        // 5. Compute Team + Individual Pack Rewards
        let living_count = self.hounds.iter().filter(|h| h.alive).count();
        let pack_won = self.player.hp <= 0.0;
        let all_dead = living_count == 0;
        let episode_done = pack_won || all_dead || self.step_count >= self.cfg.max_steps;

        let mut r_timeout = 0.0_f32;
        let timed_out = self.step_count >= self.cfg.max_steps && !pack_won;
        if timed_out {
            r_timeout = -15.0; // Strictly destroys "hide behind cover until timeout" local optimum!
        }

        let p_aim_now = self.player.aim_dir();
        for i in 0..n {
            if !self.hounds[i].alive && !died_this_step[i] {
                rewards[i] = 0.0;
                continue;
            }

            let mut r = -0.10; // Relentless predator urgency
            r += hit_rewards[i];
            if self.hounds[i].alive {
                r += team_hit_bonus;
                r += r_timeout;
            }

            // Light gunfire tie-breaker penalty — actual survival-to-takedown naturally drives flanking & baiting
            // without creating cowardice or double-punishing aggressive commits!
            r -= 0.012 * dmg_taken[i];
            if severed_this_step[i] {
                r -= 1.0;
            }
            if died_this_step[i] {
                r -= 2.5;
            }

            if self.hounds[i].alive {
                // Dense closing progress toward perceived target (extra weight outside player's aim barrel!)
                let d_now = Vec3::new(
                    self.hounds[i].last_seen_pos.x - self.hounds[i].pos.x,
                    0.0,
                    self.hounds[i].last_seen_pos.z - self.hounds[i].pos.z,
                )
                .length();
                let delta_d = (self.hounds[i].prev_dist_to_target - d_now).clamp(-1.5, 1.5);
                self.hounds[i].prev_dist_to_target = d_now;

                let close_w = if !self.hounds[i].in_player_aim
                    || d_now < 6.0
                    || self.player.reload_timer > 0.0
                {
                    0.90
                } else {
                    0.35
                };
                r += close_w * delta_d;

                // Reward re-acquiring LOS after Search
                if reacquired[i] {
                    r += 2.5;
                }

                // Encirclement / blindside spread shaping (strong in Stage 0, anneals cleanly in Stage 2)
                if self.cfg.spread_shaping > 0.01 && living_count >= 2 && d_now < 16.0 {
                    let from_p_i = Vec3::new(
                        self.hounds[i].pos.x - self.player.pos.x,
                        0.0,
                        self.hounds[i].pos.z - self.player.pos.z,
                    )
                    .normalize_or_zero();
                    let mut min_cos = 1.0_f32;
                    for j in 0..n {
                        if j != i && self.hounds[j].alive {
                            let from_p_j = Vec3::new(
                                self.hounds[j].pos.x - self.player.pos.x,
                                0.0,
                                self.hounds[j].pos.z - self.player.pos.z,
                            )
                            .normalize_or_zero();
                            min_cos = min_cos.min(from_p_i.dot(from_p_j));
                        }
                    }
                    // Good angular spread (> 60 deg from another packmate) + outside player's narrow aim cone!
                    if min_cos < 0.5 && p_aim_now.dot(from_p_i) < 0.78 {
                        r += 0.35 * self.cfg.spread_shaping;
                    }
                }

                if pack_won {
                    r += 80.0;
                }
            }

            rewards[i] = r;
        }

        // Per-slot done flags: a dead hound emits `done = true` on death and stays done until reset
        let mut dones = vec![false; n];
        for i in 0..n {
            if episode_done {
                dones[i] = true;
            } else if died_this_step[i] {
                self.hounds[i].death_reported = true;
                dones[i] = true;
            } else if !self.hounds[i].alive && self.hounds[i].death_reported {
                dones[i] = true;
            }
        }

        let obs = self.observe_all();
        (
            obs,
            PackStepResult {
                rewards,
                dones,
                episode_done,
                pack_won,
                total_hits: step_hits,
                flank_hits: step_flank_hits,
                surviving_hounds: living_count,
                search_reacquires: step_reacquires,
            },
        )
    }

    fn step_proxy_player(
        &mut self,
        dmg_taken: &mut [f32],
        severed: &mut [bool],
        died: &mut [bool],
    ) {
        self.player.reaction_timer = (self.player.reaction_timer - TACTICS_DT).max(0.0);
        self.player.strafe_timer -= TACTICS_DT;
        if self.player.strafe_timer <= 0.0 {
            self.player.strafe_sign = -self.player.strafe_sign;
            self.player.strafe_timer = self.rng.gen_range(1.4..3.2);
        }

        if self.player.reload_timer > 0.0 {
            self.player.reload_timer = (self.player.reload_timer - TACTICS_DT).max(0.0);
            if self.player.reload_timer <= 0.0 {
                self.player.ammo = 30;
            }
        }

        // 1. Identify highest-threat visible hound in player's awareness
        let p_pos = self.player.pos;
        let p_aim = self.player.aim_dir();
        let mut best_target: Option<(usize, f32)> = None;
        let mut nearest_vis_dir = Vec3::ZERO;
        let mut nearest_vis_dist = f32::INFINITY;

        for (i, h) in self.hounds.iter().enumerate() {
            if !h.alive {
                continue;
            }
            if !self.has_los_2d(p_pos, h.pos) {
                continue;
            }
            let to_h = Vec3::new(h.pos.x - p_pos.x, 0.0, h.pos.z - p_pos.z);
            let dist = to_h.length().max(0.2);
            let dir = to_h / dist;
            // Player sees 140 deg frontal cone + 5.5m close awareness
            let in_view = p_aim.dot(dir) > 0.34 || dist < 5.5;
            if !in_view {
                continue;
            }
            if dist < nearest_vis_dist {
                nearest_vis_dist = dist;
                nearest_vis_dir = dir;
            }
            // Prefer closer hounds & those already near crosshair
            let threat = (1.0 / (dist + 1.5)) + 0.08 * p_aim.dot(dir).max(0.0);
            if best_target.map(|(_, s)| threat > s).unwrap_or(true) {
                best_target = Some((i, threat));
            }
        }

        // 2. Rotate player aim toward chosen target (or bite-reaction target) at finite turn rate
        let aim_goal = if let Some((idx, _)) = best_target {
            Some(self.hounds[idx].pos)
        } else if self.player.reaction_timer > 0.0 {
            self.player.reaction_aim_target
        } else {
            None
        };

        if let Some(goal) = aim_goal {
            let to_g = Vec3::new(goal.x - p_pos.x, 0.0, goal.z - p_pos.z);
            if to_g.length_squared() > 1e-4 {
                let target_yaw = (-to_g.x).atan2(-to_g.z);
                let mut diff = target_yaw - self.player.yaw;
                while diff > std::f32::consts::PI {
                    diff -= std::f32::consts::TAU;
                }
                while diff < -std::f32::consts::PI {
                    diff += std::f32::consts::TAU;
                }
                let max_turn = self.player.turn_rate * TACTICS_DT;
                self.player.yaw += diff.clamp(-max_turn, max_turn);
            }
        } else {
            // Scan around when no hound is visible
            self.player.yaw += self.player.strafe_sign * 1.4 * TACTICS_DT;
        }

        // 3. Kite / strafe movement (Stage 1+ actively backs away & ducks around cover!)
        let mut move_dir = Vec3::ZERO;
        if nearest_vis_dist < 22.0 {
            let right = Vec3::new(-nearest_vis_dir.z, 0.0, nearest_vis_dir.x);
            let back_w = if nearest_vis_dist < 10.0 { 0.85 } else { 0.35 };
            move_dir = (-nearest_vis_dir * back_w + right * (self.player.strafe_sign * 0.70))
                .normalize_or_zero();
        } else if self.cfg.stage >= 1 {
            let to_center = Vec3::new(-p_pos.x, 0.0, -p_pos.z).normalize_or_zero();
            move_dir = (to_center * 0.4 + p_aim * 0.6).normalize_or_zero();
        }
        let target_v = move_dir * self.player.move_speed;
        self.player.vel = self.player.vel.lerp(target_v, 0.65);
        self.player.pos = self.resolve_position(
            self.player.pos + self.player.vel * TACTICS_DT,
            PLAYER_RADIUS,
        );

        // 4. Fire realistic assault rifle burst (~2 rounds/tick with recoil dispersion) at aimed visible hound!
        if self.player.reload_timer <= 0.0 {
            let aim_now = self.player.aim_dir();
            if let Some((idx, _)) = best_target {
                let h_pos = self.hounds[idx].pos;
                let to_h = Vec3::new(
                    h_pos.x - self.player.pos.x,
                    0.0,
                    h_pos.z - self.player.pos.z,
                );
                let dist = to_h.length().max(0.2);
                let dir = to_h / dist;
                // Aim locked within +-14 deg cone & within rifle range
                if dist < 34.0 && aim_now.dot(dir) > 0.97 && self.has_los_2d(self.player.pos, h_pos)
                {
                    let rounds = 2u32.min(self.player.ammo);
                    self.player.ammo -= rounds;
                    if self.player.ammo == 0 {
                        self.player.reload_timer = 1.5;
                    }

                    // Lateral evasion & crouched silhouette reduce hit probability
                    let right = Vec3::new(-dir.z, 0.0, dir.x);
                    let lat_spd = self.hounds[idx].vel.dot(right).abs();
                    let hit_prob = (0.70
                        - (dist / 42.0) * 0.34
                        - (lat_spd / 5.5) * 0.20
                        - self.hounds[idx].crouch * 0.10)
                        .clamp(0.14, 0.75);

                    // Ramp rifle lethality across curriculum (Stage 0 = light tap, Stage 1 = 60%, Stage 2 = 100%)
                    // so packs master relentless multi-angle takedowns first, then evolve cover & bait-and-switch!
                    let dmg_per_round = match self.cfg.stage {
                        0 => 4.0,
                        1 => 14.0,
                        _ => 24.0,
                    };
                    let mut total_dmg = 0.0_f32;
                    for _ in 0..rounds {
                        if self.rng.gen_range(0.0_f32..1.0_f32) < hit_prob {
                            total_dmg += dmg_per_round;
                        }
                    }

                    if total_dmg > 0.0 {
                        let prev_hp_frac = self.hounds[idx].hp / self.hounds[idx].max_hp;
                        self.hounds[idx].hp = (self.hounds[idx].hp - total_dmg).max(0.0);
                        self.hounds[idx].under_fire_timer = 1.4;
                        // Bullet knockback stagger slows frontal charger
                        self.hounds[idx].vel *= 0.65;
                        dmg_taken[idx] += total_dmg;

                        let new_hp_frac = self.hounds[idx].hp / self.hounds[idx].max_hp;
                        if self.hounds[idx].intact_legs > 2
                            && ((prev_hp_frac > 0.65 && new_hp_frac <= 0.65)
                                || (prev_hp_frac > 0.35 && new_hp_frac <= 0.35))
                        {
                            self.hounds[idx].intact_legs -= 1;
                            severed[idx] = true;
                        }
                        if self.hounds[idx].hp <= 0.0 {
                            self.hounds[idx].alive = false;
                            died[idx] = true;
                        }
                    }
                }
            }
        }
    }
}
