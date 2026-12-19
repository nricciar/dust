use bytemuck::{Pod, Zeroable};
use dust_sim::{ImpactVfxEvent, SimSnapshot, TerrainSampler};
use glam::{Quat, Vec3};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Prevailing desert wind vector (m/s).
pub const DESERT_WIND: Vec3 = Vec3::new(3.6, 0.0, 1.8);

const SAND_WISP_COUNT: usize = 120;
const DUST_MOTE_COUNT: usize = 180;
const SAND_BOX_SIZE: f32 = 54.0;
const MOTE_BOX_SIZE: f32 = 36.0;
const MAX_DYN_PARTICLES: usize = 1500;

/// Vertex for the shared camera-facing billboard quad (`[-1, 1]^2`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ParticleQuadVertex {
    pub corner: [f32; 2],
}

/// Per-instance GPU particle data (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ParticleInstance {
    /// xyz = world center, w = half-size (meters)
    pub pos_size: [f32; 4],
    /// xyz = world velocity / stretch axis, w = rotation angle (rad)
    pub vel_rot: [f32; 4],
    /// rgb = linear color, a = alpha
    pub color: [f32; 4],
    /// x = style (0=cloud/smoke, 1=sand_wisp, 2=flame, 3=spark_streak, 4=halo_glow),
    /// y = age_frac (0..1), z = stretch_factor, w = random seed
    pub params: [f32; 4],
}

pub fn build_particle_quad_mesh() -> ([ParticleQuadVertex; 4], [u16; 6]) {
    let verts = [
        ParticleQuadVertex {
            corner: [-1.0, -1.0],
        },
        ParticleQuadVertex {
            corner: [1.0, -1.0],
        },
        ParticleQuadVertex { corner: [1.0, 1.0] },
        ParticleQuadVertex {
            corner: [-1.0, 1.0],
        },
    ];
    let inds = [0, 1, 2, 0, 2, 3];
    (verts, inds)
}

#[derive(Clone, Copy, Debug)]
struct AmbientParticle {
    /// World XZ position (wrapped around camera box)
    x: f32,
    z: f32,
    /// Height above local terrain
    height_above_ground: f32,
    /// Cached terrain height at (x, z)
    ground_y: f32,
    size: f32,
    alpha: f32,
    rot: f32,
    rot_vel: f32,
    speed_mult: f32,
    phase: f32,
    seed: f32,
    is_wisp: bool,
}

#[derive(Clone, Copy, Debug)]
struct DynParticle {
    pos: Vec3,
    vel: Vec3,
    age: f32,
    max_age: f32,
    start_size: f32,
    end_size: f32,
    rot: f32,
    rot_vel: f32,
    color_start: [f32; 3],
    color_end: [f32; 3],
    alpha: f32,
    gravity: f32,
    drag: f32,
    wind_scale: f32,
    style: f32,
    additive: bool,
    stretch: f32,
    seed: f32,
}

pub struct ParticleSystem {
    ambient: Vec<AmbientParticle>,
    ambient_initialized: bool,
    dyn_particles: Vec<DynParticle>,
    rng: StdRng,
    time: f32,
    prev_muzzle_flash: bool,
}

impl ParticleSystem {
    pub fn new(seed: u64) -> Self {
        Self {
            ambient: Vec::with_capacity(SAND_WISP_COUNT + DUST_MOTE_COUNT),
            ambient_initialized: false,
            dyn_particles: Vec::with_capacity(MAX_DYN_PARTICLES),
            rng: StdRng::seed_from_u64(seed),
            time: 0.0,
            prev_muzzle_flash: false,
        }
    }

    pub fn reset_for_new_world(&mut self) {
        self.ambient.clear();
        self.ambient_initialized = false;
        self.dyn_particles.clear();
    }

    pub fn elapsed_time(&self) -> f32 {
        self.time
    }

    fn init_ambient(&mut self, cam_pos: Vec3, sampler: &TerrainSampler) {
        self.ambient.clear();

        // Low ground-hugging wafting desert sand ribbons
        for _ in 0..SAND_WISP_COUNT {
            let x = cam_pos.x
                + self
                    .rng
                    .gen_range(-SAND_BOX_SIZE * 0.5..SAND_BOX_SIZE * 0.5);
            let z = cam_pos.z
                + self
                    .rng
                    .gen_range(-SAND_BOX_SIZE * 0.5..SAND_BOX_SIZE * 0.5);
            let ground_y = sampler.height_at(x, z);
            self.ambient.push(AmbientParticle {
                x,
                z,
                height_above_ground: self.rng.gen_range(0.35..2.75),
                ground_y,
                size: self.rng.gen_range(1.75..3.65),
                alpha: self.rng.gen_range(0.095..0.185),
                rot: self.rng.gen_range(-0.35..0.35),
                rot_vel: self.rng.gen_range(-0.18..0.18),
                speed_mult: self.rng.gen_range(0.75..1.35),
                phase: self.rng.gen_range(0.0..std::f32::consts::TAU),
                seed: self.rng.gen_range(0.0..100.0),
                is_wisp: true,
            });
        }

        // Sunlit airborne desert dust motes
        for _ in 0..DUST_MOTE_COUNT {
            let x = cam_pos.x
                + self
                    .rng
                    .gen_range(-MOTE_BOX_SIZE * 0.5..MOTE_BOX_SIZE * 0.5);
            let z = cam_pos.z
                + self
                    .rng
                    .gen_range(-MOTE_BOX_SIZE * 0.5..MOTE_BOX_SIZE * 0.5);
            let ground_y = sampler.height_at(x, z);
            self.ambient.push(AmbientParticle {
                x,
                z,
                height_above_ground: self.rng.gen_range(0.45..10.5),
                ground_y,
                size: self.rng.gen_range(0.045..0.13),
                alpha: self.rng.gen_range(0.28..0.58),
                rot: self.rng.gen_range(0.0..std::f32::consts::TAU),
                rot_vel: self.rng.gen_range(-0.8..0.8),
                speed_mult: self.rng.gen_range(0.35..0.85),
                phase: self.rng.gen_range(0.0..std::f32::consts::TAU),
                seed: self.rng.gen_range(0.0..100.0),
                is_wisp: false,
            });
        }

        self.ambient_initialized = true;
    }

    fn push_dyn(&mut self, p: DynParticle) {
        if self.dyn_particles.len() < MAX_DYN_PARTICLES {
            self.dyn_particles.push(p);
        }
    }

    fn spawn_smoke(&mut self, pos: Vec3, vel: Vec3, darkness: f32, scale: f32) {
        let base_c = (0.34 - darkness * 0.24).clamp(0.06, 0.42);
        let end_c = (base_c * 0.72).clamp(0.05, 0.34);
        let p = DynParticle {
            pos,
            vel,
            age: 0.0,
            max_age: self.rng.gen_range(1.15..2.25),
            start_size: scale * self.rng.gen_range(0.18..0.30),
            end_size: scale * self.rng.gen_range(0.85..1.45),
            rot: self.rng.gen_range(0.0..std::f32::consts::TAU),
            rot_vel: self.rng.gen_range(-0.9..0.9),
            color_start: [base_c * 1.04, base_c * 0.98, base_c * 0.92],
            color_end: [end_c, end_c * 0.96, end_c * 0.92],
            alpha: (0.42 + darkness * 0.28).clamp(0.32, 0.72),
            gravity: -0.35, // slight buoyancy upward
            drag: 0.85,
            wind_scale: 0.48,
            style: 0.0,
            additive: false,
            stretch: 0.0,
            seed: self.rng.gen_range(0.0..100.0),
        };
        self.push_dyn(p);
    }

    fn spawn_flame(&mut self, pos: Vec3, vel: Vec3, scale: f32) {
        let p = DynParticle {
            pos,
            vel,
            age: 0.0,
            max_age: self.rng.gen_range(0.22..0.44),
            start_size: scale * self.rng.gen_range(0.20..0.34),
            end_size: scale * self.rng.gen_range(0.06..0.14),
            rot: self.rng.gen_range(-0.35..0.35),
            rot_vel: self.rng.gen_range(-2.2..2.2),
            color_start: [1.35, 0.88, 0.28],
            color_end: [1.05, 0.22, 0.03],
            alpha: self.rng.gen_range(0.75..0.95),
            gravity: -2.4, // rises briskly
            drag: 1.4,
            wind_scale: 0.16,
            style: 2.0,
            additive: true,
            stretch: 0.0,
            seed: self.rng.gen_range(0.0..100.0),
        };
        self.push_dyn(p);
    }

    fn spawn_spark(&mut self, pos: Vec3, vel: Vec3, color: [f32; 3], max_age: f32, size: f32) {
        let p = DynParticle {
            pos,
            vel,
            age: 0.0,
            max_age,
            start_size: size,
            end_size: size * 0.35,
            rot: 0.0,
            rot_vel: 0.0,
            color_start: color,
            color_end: [color[0] * 0.85, color[1] * 0.35, color[2] * 0.12],
            alpha: 0.95,
            gravity: 12.5,
            drag: 0.7,
            wind_scale: 0.12,
            style: 3.0,
            additive: true,
            stretch: 1.0,
            seed: self.rng.gen_range(0.0..100.0),
        };
        self.push_dyn(p);
    }

    fn spawn_ember(&mut self, pos: Vec3, vel: Vec3) {
        let p = DynParticle {
            pos,
            vel,
            age: 0.0,
            max_age: self.rng.gen_range(0.55..1.35),
            start_size: self.rng.gen_range(0.035..0.065),
            end_size: 0.012,
            rot: 0.0,
            rot_vel: 0.0,
            color_start: [1.4, 0.72, 0.18],
            color_end: [0.9, 0.18, 0.02],
            alpha: 0.92,
            gravity: -1.6, // buoyant embers float up with smoke
            drag: 1.1,
            wind_scale: 0.55,
            style: 3.0,
            additive: true,
            stretch: 0.65,
            seed: self.rng.gen_range(0.0..100.0),
        };
        self.push_dyn(p);
    }

    fn spawn_dust_puff(&mut self, pos: Vec3, vel: Vec3, scale: f32, alpha: f32) {
        let p = DynParticle {
            pos,
            vel,
            age: 0.0,
            max_age: self.rng.gen_range(0.55..1.15),
            start_size: scale * self.rng.gen_range(0.16..0.28),
            end_size: scale * self.rng.gen_range(0.65..1.15),
            rot: self.rng.gen_range(0.0..std::f32::consts::TAU),
            rot_vel: self.rng.gen_range(-1.4..1.4),
            color_start: [0.76, 0.58, 0.43],
            color_end: [0.68, 0.53, 0.41],
            alpha,
            gravity: 0.35,
            drag: 2.2,
            wind_scale: 0.42,
            style: 0.0,
            additive: false,
            stretch: 0.0,
            seed: self.rng.gen_range(0.0..100.0),
        };
        self.push_dyn(p);
    }

    fn emit_rate(&mut self, rate_per_sec: f32, dt: f32) -> usize {
        let expected = rate_per_sec * dt;
        let whole = expected.floor() as usize;
        let frac = expected - whole as f32;
        whole + usize::from(self.rng.gen_range(0.0..1.0) < frac)
    }

    /// Advance all desert ambient & dynamic VFX particles and build GPU instance buffers.
    pub fn update_and_build(
        &mut self,
        dt: f32,
        snap: &SimSnapshot,
        cam_rot: Quat,
        impacts: &[ImpactVfxEvent],
        sampler: &TerrainSampler,
    ) -> (Vec<ParticleInstance>, Vec<ParticleInstance>) {
        let dt = dt.clamp(0.0001, 0.05);
        self.time += dt;

        if !self.ambient_initialized {
            self.init_ambient(snap.camera_pos, sampler);
        }

        let gust = 1.0 + 0.28 * (self.time * 0.42).sin() + 0.14 * (self.time * 1.13).cos();
        let wind = DESERT_WIND * gust;

        // 1. Advance & camera-wrap ambient wafting desert sand & sunlit dust motes
        for p in &mut self.ambient {
            let box_sz = if p.is_wisp {
                SAND_BOX_SIZE
            } else {
                MOTE_BOX_SIZE
            };
            let half = box_sz * 0.5;
            let swirl_x = (self.time * 0.65 + p.phase).sin() * if p.is_wisp { 0.45 } else { 0.75 };
            let swirl_z =
                (self.time * 0.53 + p.phase * 1.3).cos() * if p.is_wisp { 0.35 } else { 0.75 };
            p.x += (wind.x * p.speed_mult + swirl_x) * dt;
            p.z += (wind.z * p.speed_mult + swirl_z) * dt;
            p.rot += p.rot_vel * dt;

            let mut wrapped = false;
            let dx = p.x - snap.camera_pos.x;
            if dx > half {
                p.x -= box_sz;
                wrapped = true;
            } else if dx < -half {
                p.x += box_sz;
                wrapped = true;
            }
            let dz = p.z - snap.camera_pos.z;
            if dz > half {
                p.z -= box_sz;
                wrapped = true;
            } else if dz < -half {
                p.z += box_sz;
                wrapped = true;
            }
            // Refresh cached terrain height on wrap or gently track slope for low sand wisps
            if wrapped || p.is_wisp {
                p.ground_y = sampler.height_at(p.x, p.z);
            }
        }

        // 2. Emit impact bursts (sand/concrete clouds, metallic hits, fiery leg-sever blasts)
        for ev in impacts {
            if ev.severed_leg {
                for _ in 0..5 {
                    let jitter = Vec3::new(
                        self.rng.gen_range(-0.25..0.25),
                        self.rng.gen_range(0.0..0.3),
                        self.rng.gen_range(-0.25..0.25),
                    );
                    self.spawn_flame(
                        ev.pos + jitter * 0.5,
                        ev.normal * 1.4 + jitter * 4.5 + Vec3::Y * 1.8,
                        1.45,
                    );
                }
                for _ in 0..8 {
                    let jitter = Vec3::new(
                        self.rng.gen_range(-1.0..1.0),
                        self.rng.gen_range(0.2..1.4),
                        self.rng.gen_range(-1.0..1.0),
                    );
                    self.spawn_smoke(
                        ev.pos + jitter * 0.15,
                        jitter * 1.8 + Vec3::Y * 1.5,
                        0.85,
                        1.35,
                    );
                }
                for _ in 0..10 {
                    let dir = Vec3::new(
                        self.rng.gen_range(-1.0..1.0),
                        self.rng.gen_range(0.3..1.5),
                        self.rng.gen_range(-1.0..1.0),
                    )
                    .normalize_or_zero();
                    let spd = self.rng.gen_range(2.2..6.5);
                    self.spawn_ember(ev.pos, dir * spd);
                }
            } else if ev.hit_agent {
                for _ in 0..2 {
                    let j = Vec3::new(
                        self.rng.gen_range(-0.6..0.6),
                        self.rng.gen_range(0.3..1.1),
                        self.rng.gen_range(-0.6..0.6),
                    );
                    self.spawn_smoke(ev.pos, ev.normal * 0.8 + j, 0.6, 0.72);
                }
                self.spawn_flame(ev.pos, ev.normal * 1.2 + Vec3::Y * 0.6, 0.65);
            } else {
                // Terrain / concrete impact dust burst
                for _ in 0..6 {
                    let j = Vec3::new(
                        self.rng.gen_range(-1.0..1.0),
                        self.rng.gen_range(0.1..1.2),
                        self.rng.gen_range(-1.0..1.0),
                    );
                    let v = ev.normal * self.rng.gen_range(1.2..2.8) + j * 1.5;
                    let s = self.rng.gen_range(0.75..1.35);
                    self.spawn_dust_puff(ev.pos, v, s, 0.44);
                }
            }
        }

        // 3. Muzzle gunsmoke wisps on shot fired
        let muzzle_world = snap.camera_pos
            + cam_rot
                * Vec3::new(
                    0.22 * (1.0 - snap.ads_blend),
                    -0.19 + 0.065 * snap.ads_blend,
                    -0.96 + 0.08 * snap.ads_blend,
                );
        if snap.muzzle_flash && !self.prev_muzzle_flash {
            for _ in 0..3 {
                let jitter = Vec3::new(
                    self.rng.gen_range(-0.5..0.5),
                    self.rng.gen_range(0.2..0.8),
                    self.rng.gen_range(-0.5..0.5),
                );
                let p = DynParticle {
                    pos: muzzle_world,
                    vel: snap.camera_dir * self.rng.gen_range(1.5..3.2) + jitter * 0.6,
                    age: 0.0,
                    max_age: self.rng.gen_range(0.32..0.62),
                    start_size: 0.07,
                    end_size: 0.34,
                    rot: self.rng.gen_range(0.0..std::f32::consts::TAU),
                    rot_vel: self.rng.gen_range(-2.0..2.0),
                    color_start: [0.78, 0.72, 0.64],
                    color_end: [0.62, 0.56, 0.50],
                    alpha: 0.24,
                    gravity: -0.45,
                    drag: 3.4,
                    wind_scale: 0.35,
                    style: 0.0,
                    additive: false,
                    stretch: 0.0,
                    seed: self.rng.gen_range(0.0..100.0),
                };
                self.push_dyn(p);
            }
        }
        self.prev_muzzle_flash = snap.muzzle_flash;

        // 4. Damaged Hound smoke, fire, rising embers, severed-socket sparks, and sprint footstep dust
        for h in &snap.hound_vfx {
            let severed_count = h.severed_sockets.iter().filter(|s| s.is_some()).count();
            let dmg = (1.0 - h.hp_frac)
                .max(severed_count as f32 * 0.26)
                .clamp(0.0, 1.0);

            // Chassis smoke (damaged or dead/smoldering)
            if dmg > 0.14 || !h.alive {
                let smoke_rate = if !h.alive { 7.5 } else { 3.5 + dmg * 20.0 };
                let n = self.emit_rate(smoke_rate, dt);
                for _ in 0..n {
                    let off = Vec3::new(
                        self.rng.gen_range(-0.28..0.28),
                        self.rng.gen_range(0.06..0.24),
                        self.rng.gen_range(-0.34..0.34),
                    );
                    let vel = Vec3::new(
                        self.rng.gen_range(-0.45..0.45),
                        self.rng.gen_range(1.0..2.2),
                        self.rng.gen_range(-0.45..0.45),
                    ) + h.chassis_vel * 0.22;
                    let darkness = if !h.alive { 0.78 } else { 0.25 + dmg * 0.65 };
                    let scale = if !h.alive { 0.95 } else { 0.75 + dmg * 0.65 };
                    self.spawn_smoke(h.chassis_pos + off, vel, darkness, scale);
                }
            }

            // Chassis fire & rising hot embers (heavily damaged or critically crippled)
            let burning = (h.alive && (h.hp_frac < 0.50 || severed_count >= 2))
                || (!h.alive && severed_count >= 1);
            if burning {
                let fire_strength = if h.alive {
                    ((0.55 - h.hp_frac) / 0.55)
                        .max(severed_count as f32 * 0.35)
                        .clamp(0.25, 1.0)
                } else {
                    0.38
                };
                let n_flames = self.emit_rate(10.0 + fire_strength * 18.0, dt);
                for _ in 0..n_flames {
                    let off = Vec3::new(
                        self.rng.gen_range(-0.24..0.24),
                        self.rng.gen_range(0.05..0.22),
                        self.rng.gen_range(-0.30..0.30),
                    );
                    let vel = Vec3::new(
                        self.rng.gen_range(-0.4..0.4),
                        self.rng.gen_range(1.4..2.8),
                        self.rng.gen_range(-0.4..0.4),
                    ) + h.chassis_vel * 0.35;
                    self.spawn_flame(h.chassis_pos + off, vel, 0.72 + fire_strength * 0.55);
                }

                let n_embers = self.emit_rate(6.0 + fire_strength * 12.0, dt);
                for _ in 0..n_embers {
                    let off = Vec3::new(
                        self.rng.gen_range(-0.26..0.26),
                        self.rng.gen_range(0.08..0.26),
                        self.rng.gen_range(-0.32..0.32),
                    );
                    let vel = Vec3::new(
                        self.rng.gen_range(-0.9..0.9),
                        self.rng.gen_range(1.6..3.6),
                        self.rng.gen_range(-0.9..0.9),
                    ) + h.chassis_vel * 0.25;
                    self.spawn_ember(h.chassis_pos + off, vel);
                }
            }

            // Severed leg sockets continuously spit electrical spark bursts & smoke wisps!
            for socket_pos in h.severed_sockets.into_iter().flatten() {
                if self.emit_rate(if h.alive { 5.5 } else { 2.5 }, dt) > 0 {
                    let svel = Vec3::new(
                        self.rng.gen_range(-0.3..0.3),
                        self.rng.gen_range(0.8..1.6),
                        self.rng.gen_range(-0.3..0.3),
                    );
                    self.spawn_smoke(socket_pos, svel, 0.52, 0.55);
                }
                let spark_bursts = self.emit_rate(if h.alive { 2.8 } else { 0.8 }, dt);
                for _ in 0..spark_bursts {
                    let electric = self.rng.gen_bool(0.32);
                    let count = self.rng.gen_range(2..=4);
                    for _ in 0..count {
                        let dir = Vec3::new(
                            self.rng.gen_range(-1.0..1.0),
                            self.rng.gen_range(0.2..1.3),
                            self.rng.gen_range(-1.0..1.0),
                        )
                        .normalize_or_zero();
                        let col = if electric {
                            [0.55, 0.90, 1.35]
                        } else {
                            [1.25, 0.65, 0.16]
                        };
                        let vel = dir * self.rng.gen_range(2.2..6.2) + h.chassis_vel * 0.4;
                        let life = self.rng.gen_range(0.16..0.38);
                        let sz = self.rng.gen_range(0.032..0.055);
                        self.spawn_spark(socket_pos, vel, col, life, sz);
                    }
                }
            }

            // Sprinting / bounding Hound footstep desert dust puffs
            let horiz_speed = Vec3::new(h.chassis_vel.x, 0.0, h.chassis_vel.z).length();
            if h.alive && horiz_speed > 2.1 {
                let foot_rate = ((horiz_speed - 1.8) * 2.2).clamp(2.0, 9.0);
                for paw_pos in h.grounded_feet.into_iter().flatten() {
                    if self.emit_rate(foot_rate, dt) > 0 {
                        let kick_vel = -Vec3::new(h.chassis_vel.x, 0.0, h.chassis_vel.z) * 0.18
                            + Vec3::new(
                                self.rng.gen_range(-0.5..0.5),
                                self.rng.gen_range(0.45..1.15),
                                self.rng.gen_range(-0.5..0.5),
                            );
                        self.spawn_dust_puff(paw_pos + Vec3::Y * 0.06, kick_vel, 0.62, 0.28);
                    }
                }
            }
        }

        // 5. Integrate dynamic particles
        self.dyn_particles.retain_mut(|p| {
            p.age += dt;
            if p.age >= p.max_age {
                return false;
            }
            let drag_f = (-p.drag * dt).exp();
            p.vel.y -= p.gravity * dt;
            p.vel = p.vel * drag_f + wind * (p.wind_scale * (1.0 - drag_f));
            p.pos += p.vel * dt;
            p.rot += p.rot_vel * dt;
            true
        });

        // 6. Pack GPU instances into alpha-blended & additive lists
        let mut alpha_with_dist: Vec<(f32, ParticleInstance)> =
            Vec::with_capacity(self.ambient.len() + self.dyn_particles.len());
        let mut add_instances: Vec<ParticleInstance> =
            Vec::with_capacity(self.dyn_particles.len() / 2 + snap.sparks.len() + 16);

        // Ambient sand wisps & dust motes (alpha-blended)
        for p in &self.ambient {
            let box_sz = if p.is_wisp {
                SAND_BOX_SIZE
            } else {
                MOTE_BOX_SIZE
            };
            let half = box_sz * 0.5;
            let bob = (self.time * if p.is_wisp { 0.8 } else { 1.3 } + p.phase).sin()
                * if p.is_wisp { 0.18 } else { 0.35 };
            let world_pos = Vec3::new(p.x, p.ground_y + p.height_above_ground + bob, p.z);

            let rel = world_pos - snap.camera_pos;
            let dist_sq = rel.length_squared();
            let edge_x = 1.0 - ((p.x - snap.camera_pos.x).abs() / half).clamp(0.0, 1.0);
            let edge_z = 1.0 - ((p.z - snap.camera_pos.z).abs() / half).clamp(0.0, 1.0);
            let edge_fade = (edge_x.min(edge_z) * 4.5).clamp(0.0, 1.0);
            let near_fade = if p.is_wisp {
                ((dist_sq.sqrt() - 1.8) / 3.5).clamp(0.0, 1.0)
            } else {
                ((dist_sq.sqrt() - 0.55) / 1.2).clamp(0.0, 1.0)
            };
            let a = p.alpha * edge_fade * near_fade;
            if a <= 0.004 {
                continue;
            }

            let inst = if p.is_wisp {
                ParticleInstance {
                    pos_size: [world_pos.x, world_pos.y, world_pos.z, p.size],
                    vel_rot: [wind.x, wind.y, wind.z, p.rot],
                    color: [0.80, 0.62, 0.45, a],
                    params: [1.0, 0.5, 2.2, p.seed],
                }
            } else {
                ParticleInstance {
                    pos_size: [world_pos.x, world_pos.y, world_pos.z, p.size],
                    vel_rot: [wind.x * 0.5, 0.0, wind.z * 0.5, p.rot],
                    color: [0.95, 0.80, 0.58, a],
                    params: [4.0, 0.5, 0.0, p.seed],
                }
            };
            alpha_with_dist.push((dist_sq, inst));
        }

        // Dynamic smoke, fire, dust, embers & socket sparks
        for p in &self.dyn_particles {
            let t = (p.age / p.max_age).clamp(0.0, 1.0);
            let size = p.start_size + (p.end_size - p.start_size) * t;
            let fade_in = (t * 6.5).clamp(0.0, 1.0);
            let fade_out = (1.0 - t).powf(if p.additive { 1.3 } else { 1.15 });
            let a = p.alpha * fade_in * fade_out;
            if a <= 0.005 {
                continue;
            }
            let col = [
                p.color_start[0] + (p.color_end[0] - p.color_start[0]) * t,
                p.color_start[1] + (p.color_end[1] - p.color_start[1]) * t,
                p.color_start[2] + (p.color_end[2] - p.color_start[2]) * t,
                a,
            ];
            let inst = ParticleInstance {
                pos_size: [p.pos.x, p.pos.y, p.pos.z, size],
                vel_rot: [p.vel.x, p.vel.y, p.vel.z, p.rot],
                color: col,
                params: [p.style, t, p.stretch, p.seed],
            };
            if p.additive {
                add_instances.push(inst);
            } else {
                let dist_sq = (p.pos - snap.camera_pos).length_squared();
                alpha_with_dist.push((dist_sq, inst));
            }
        }

        // Simulation sparks -> velocity-stretched glowing spark streaks!
        for sp in &snap.sparks {
            let fade = (sp.ttl / 0.35).clamp(0.0, 1.0);
            add_instances.push(ParticleInstance {
                pos_size: [sp.pos.x, sp.pos.y, sp.pos.z, 0.048],
                vel_rot: [sp.vel.x, sp.vel.y, sp.vel.z, 0.0],
                color: [
                    sp.color[0] * 1.35,
                    sp.color[1] * 1.25,
                    sp.color[2] * 1.15,
                    fade * 0.95,
                ],
                params: [3.0, 1.0 - fade, 1.15, 0.0],
            });
        }

        // Soft additive glow halos around living Hound visors (bloom feel in SDR!)
        for h in &snap.hound_vfx {
            if h.alive && h.visor_intensity > 0.05 {
                let pulse = 0.92 + 0.08 * (self.time * 7.5 + h.chassis_pos.x).sin();
                add_instances.push(ParticleInstance {
                    pos_size: [h.visor_pos.x, h.visor_pos.y, h.visor_pos.z, 0.44],
                    vel_rot: [0.0, 0.0, 0.0, 0.0],
                    color: [
                        h.visor_color[0] * 1.15,
                        h.visor_color[1] * 1.15,
                        h.visor_color[2] * 1.15,
                        (0.32 * h.visor_intensity * pulse).clamp(0.0, 0.62),
                    ],
                    params: [4.0, 0.5, 0.0, 0.0],
                });
            }
        }

        // Sort alpha-blended particles back-to-front for clean smoke/sand layering
        alpha_with_dist.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let alpha_instances: Vec<ParticleInstance> =
            alpha_with_dist.into_iter().map(|(_, inst)| inst).collect();

        (alpha_instances, add_instances)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dust_sim::{SimWorld, WorldConfig};

    #[test]
    fn particle_system_wraps_sand_and_emits_damage_vfx() {
        let mut sim = SimWorld::new(WorldConfig::default());
        // Heavily damage & sever a leg on the initial Hound to trigger fire + smoke + socket sparks
        sim.hounds[0].hp = 40.0;
        let _ = sim.sever_nearest_hound_leg();
        let impacts = sim.drain_impact_events();
        let snap = sim.snapshot(false);

        let mut ps = ParticleSystem::new(42);
        let (alpha, add) = ps.update_and_build(
            1.0 / 30.0,
            &snap,
            Quat::IDENTITY,
            &impacts,
            &sim.world.sampler,
        );
        // Should have ambient sand/dust + smoke puffs + flame/spark streaks + visor halo
        assert!(
            alpha.len() >= 150,
            "expected ambient desert sand & smoke particles, got {}",
            alpha.len()
        );
        assert!(
            !add.is_empty(),
            "expected additive sparks/flames/visor halos on damaged Hound"
        );
    }
}
