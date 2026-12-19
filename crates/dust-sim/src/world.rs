use std::collections::HashMap;

use glam::{Quat, Vec3};
use noise::{NoiseFn, Simplex};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rapier3d::na::DMatrix;
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};

use crate::physics::{GROUP_STRUCTURE, GROUP_TERRAIN, PhysicsWorld, to_na_iso};

/// World chunk coordinate — designed to scale up to a full Rust-style streaming map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChunkCoord {
    pub x: i32,
    pub z: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorldConfig {
    pub seed: u32,
    pub chunk_size: f32,
    /// Number of grid cells per chunk side (heightfield has cells+1 vertices per side).
    pub chunk_subdivs: usize,
    /// Half-count of chunks in X and Z (e.g. `2` -> `4x4` chunks covering `-64..+64m`).
    pub chunk_radius: i32,
    /// `0.0` = completely flat, `1.0` = full rocky ridges & uneven terrain.
    pub roughness_scale: f32,
    /// Whether to add gentle perimeter basin ridges so entities stay in the playable area.
    pub perimeter_bowl: bool,
    /// Number of procedural boulders / brutalist ruins per chunk.
    pub structures_per_chunk: usize,
    /// Include climbable stepped ledges, rubble piles, ramps, and small ruined buildings!
    pub enable_parkour_landmarks: bool,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            seed: 1337,
            chunk_size: 32.0,
            chunk_subdivs: 16,
            chunk_radius: 2,
            roughness_scale: 1.0,
            perimeter_bowl: true,
            structures_per_chunk: 5,
            enable_parkour_landmarks: true,
        }
    }
}

impl WorldConfig {
    pub fn half_extent(&self) -> f32 {
        self.chunk_radius as f32 * self.chunk_size
    }

    pub fn training_patch(
        seed: u32,
        roughness_scale: f32,
        structures: usize,
        enable_parkour_landmarks: bool,
    ) -> Self {
        Self {
            seed,
            chunk_size: 48.0,
            chunk_subdivs: 24,
            chunk_radius: 1, // 2x2 chunks = 96m x 96m arena
            roughness_scale,
            perimeter_bowl: false,
            structures_per_chunk: structures,
            enable_parkour_landmarks,
        }
    }
}

/// Deterministic multi-octave Simplex terrain height & normal sampler with rocky terraces.
pub struct TerrainSampler {
    simplex_primary: Simplex,
    simplex_detail: Simplex,
    roughness_scale: f32,
    half_extent: f32,
    perimeter_bowl: bool,
}

impl TerrainSampler {
    pub fn new(config: &WorldConfig) -> Self {
        Self {
            simplex_primary: Simplex::new(config.seed),
            simplex_detail: Simplex::new(config.seed.wrapping_add(7919)),
            roughness_scale: config.roughness_scale,
            half_extent: config.half_extent(),
            perimeter_bowl: config.perimeter_bowl,
        }
    }

    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        let mut h = 0.0_f32;

        if self.roughness_scale > 1e-4 {
            let p1 = self
                .simplex_primary
                .get([x as f64 * 0.020, z as f64 * 0.020]) as f32;
            let p2 = self
                .simplex_primary
                .get([x as f64 * 0.052, z as f64 * 0.052]) as f32;
            let p3 = self.simplex_detail.get([x as f64 * 0.14, z as f64 * 0.14]) as f32;

            // Sharp ridged rocky outcrops + subtle stepped mesa ledges
            let ridge = 1.0 - p2.abs();
            let raw = p1 * 3.8 + (ridge * ridge - 0.35) * 2.5 + p3 * 0.55;
            // Subtle rocky terracing so hills have natural ledges & ankle-breaking rock steps
            let terrace = (raw * 1.4).round() / 1.4;
            let base = raw * 0.78 + terrace * 0.22;

            let dist_center = (x * x + z * z).sqrt();
            let clearing_factor = ((dist_center - 7.0) / 14.0).clamp(0.30, 1.0);
            h += base * clearing_factor * self.roughness_scale;
        }

        if self.perimeter_bowl {
            let margin = self.half_extent - 12.0;
            let edge = x.abs().max(z.abs());
            if edge > margin {
                let t = ((edge - margin) / 12.0).clamp(0.0, 1.5);
                h += t * t * 9.5;
            }
        }

        h
    }

    pub fn normal_at(&self, x: f32, z: f32) -> Vec3 {
        let e = 0.35;
        let hx0 = self.height_at(x - e, z);
        let hx1 = self.height_at(x + e, z);
        let hz0 = self.height_at(x, z - e);
        let hz1 = self.height_at(x, z + e);
        Vec3::new(hx0 - hx1, 2.0 * e, hz0 - hz1).normalize_or_zero()
    }
}

/// Static terrain chunk metadata & Rapier heightfield collider handle.
pub struct TerrainChunk {
    pub coord: ChunkCoord,
    pub collider: ColliderHandle,
    pub origin_x: f32,
    pub origin_z: f32,
    pub size: f32,
    pub subdivs: usize,
}

/// Future-proofed world structure kinds: procedural rocky outcrops, stepped ledges,
/// ruined Rust-style shelters, ramps, and supply crates today; player-placed bases tomorrow!
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StructureKind {
    Boulder,
    Monolith,
    RuinWall,
    SupplyCrate,
    LedgeStep,
    Ramp,
    BuildingFloor,
    BuildingWall,
}

#[derive(Clone, Debug)]
pub struct StructureInstance {
    pub id: u64,
    pub chunk: ChunkCoord,
    pub kind: StructureKind,
    pub position: Vec3,
    pub rotation: Quat,
    pub half_extents: Vec3,
    pub color: [f32; 3],
    pub hp: f32,
    pub max_hp: f32,
    pub collider: ColliderHandle,
}

/// Mutable registry of world props, buildings, ledges, and future player-built structures.
pub struct StructureLayer {
    next_id: u64,
    pub structures: HashMap<u64, StructureInstance>,
    pub collider_to_id: HashMap<ColliderHandle, u64>,
}

impl Default for StructureLayer {
    fn default() -> Self {
        Self::new()
    }
}

impl StructureLayer {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            structures: HashMap::new(),
            collider_to_id: HashMap::new(),
        }
    }

    pub fn place_box(
        &mut self,
        physics: &mut PhysicsWorld,
        chunk: ChunkCoord,
        kind: StructureKind,
        position: Vec3,
        rotation: Quat,
        half_extents: Vec3,
        color: [f32; 3],
        max_hp: f32,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;

        let collider = ColliderBuilder::cuboid(half_extents.x, half_extents.y, half_extents.z)
            .position(to_na_iso(position, rotation))
            .friction(1.1)
            .restitution(0.04)
            .collision_groups(InteractionGroups::new(GROUP_STRUCTURE, Group::ALL))
            .build();
        let handle = physics.collider_set.insert(collider);

        self.collider_to_id.insert(handle, id);
        self.structures.insert(
            id,
            StructureInstance {
                id,
                chunk,
                kind,
                position,
                rotation,
                half_extents,
                color,
                hp: max_hp,
                max_hp,
                collider: handle,
            },
        );
        id
    }

    /// Damage a destructible structure. Returns true if destroyed.
    pub fn damage(
        &mut self,
        physics: &mut PhysicsWorld,
        collider: ColliderHandle,
        amount: f32,
    ) -> bool {
        let Some(&id) = self.collider_to_id.get(&collider) else {
            return false;
        };
        let destroyed = if let Some(s) = self.structures.get_mut(&id) {
            if s.max_hp.is_infinite() {
                return false;
            }
            s.hp -= amount;
            s.hp <= 0.0
        } else {
            false
        };
        if destroyed {
            self.remove(physics, id);
        }
        destroyed
    }

    pub fn remove(&mut self, physics: &mut PhysicsWorld, id: u64) {
        if let Some(inst) = self.structures.remove(&id) {
            self.collider_to_id.remove(&inst.collider);
            physics.collider_set.remove(
                inst.collider,
                &mut physics.island_manager,
                &mut physics.rigid_body_set,
                true,
            );
        }
    }
}

/// Notable training/combat points (building interiors, raised ledge tops, rubble crowns)
/// so RL training can intentionally place prey on top of ledges or inside ruined buildings!
#[derive(Clone, Copy, Debug)]
pub struct LandmarkPoint {
    pub pos: Vec3,
    pub elevated: bool,
}

/// Complete procedural world holding chunked terrain colliders + structure layer + landmarks.
pub struct ProceduralWorld {
    pub config: WorldConfig,
    pub sampler: TerrainSampler,
    pub chunks: HashMap<ChunkCoord, TerrainChunk>,
    pub structures: StructureLayer,
    pub landmarks: Vec<LandmarkPoint>,
}

impl ProceduralWorld {
    pub fn generate(config: WorldConfig, physics: &mut PhysicsWorld) -> Self {
        let sampler = TerrainSampler::new(&config);
        let mut world = Self {
            config: config.clone(),
            sampler,
            chunks: HashMap::new(),
            structures: StructureLayer::new(),
            landmarks: Vec::new(),
        };

        for cz in -config.chunk_radius..config.chunk_radius {
            for cx in -config.chunk_radius..config.chunk_radius {
                world.load_chunk(ChunkCoord { x: cx, z: cz }, physics);
            }
        }
        physics.update_query_pipeline();
        world
    }

    pub fn load_chunk(&mut self, coord: ChunkCoord, physics: &mut PhysicsWorld) {
        if self.chunks.contains_key(&coord) {
            return;
        }
        let size = self.config.chunk_size;
        let subdivs = self.config.chunk_subdivs;
        let verts = subdivs + 1;
        let origin_x = coord.x as f32 * size;
        let origin_z = coord.z as f32 * size;
        let step = size / subdivs as f32;

        // Rapier3D HeightField maps row `r` along Z (`-sz/2..+sz/2`) and col `c` along X (`-sx/2..+sx/2`).
        let heights = DMatrix::from_fn(verts, verts, |r, c| {
            let wx = origin_x + c as f32 * step;
            let wz = origin_z + r as f32 * step;
            self.sampler.height_at(wx, wz)
        });

        let center_x = origin_x + size * 0.5;
        let center_z = origin_z + size * 0.5;
        let collider = ColliderBuilder::heightfield_with_flags(
            heights,
            vector![size, 1.0, size],
            HeightFieldFlags::FIX_INTERNAL_EDGES,
        )
        .translation(vector![center_x, 0.0, center_z])
        .friction(1.15)
        .restitution(0.02)
        .collision_groups(InteractionGroups::new(GROUP_TERRAIN, Group::ALL))
        .build();
        let handle = physics.collider_set.insert(collider);

        self.chunks.insert(
            coord,
            TerrainChunk {
                coord,
                collider: handle,
                origin_x,
                origin_z,
                size,
                subdivs,
            },
        );

        self.populate_chunk_structures(coord, origin_x, origin_z, size, physics);
    }

    /// Spawn a small Rust-like ruined bunker / shelter with an open doorway and a roof-access ramp.
    fn spawn_small_building(
        &mut self,
        coord: ChunkCoord,
        center_x: f32,
        center_z: f32,
        yaw: f32,
        physics: &mut PhysicsWorld,
    ) {
        let base_y = self.sampler.height_at(center_x, center_z);
        let rot = Quat::from_rotation_y(yaw);
        let origin = Vec3::new(center_x, base_y, center_z);
        let wall_col = [0.46, 0.43, 0.39];
        let floor_col = [0.36, 0.35, 0.34];
        let rust_col = [0.58, 0.30, 0.18];

        // Concrete foundation slab (slightly raised 0.35m step-up!)
        let floor_h = 0.35;
        self.structures.place_box(
            physics,
            coord,
            StructureKind::BuildingFloor,
            origin + Vec3::Y * (floor_h * 0.5),
            rot,
            Vec3::new(3.4, floor_h, 3.4),
            floor_col,
            f32::INFINITY,
        );

        let wall_h = 1.45; // half-height -> 2.9m tall walls
        let wall_y = floor_h + wall_h;

        // Back wall (+Z local)
        self.structures.place_box(
            physics,
            coord,
            StructureKind::BuildingWall,
            origin + rot * Vec3::new(0.0, wall_y, 3.2),
            rot,
            Vec3::new(3.4, wall_h, 0.22),
            wall_col,
            400.0,
        );
        // Left wall (-X local)
        self.structures.place_box(
            physics,
            coord,
            StructureKind::BuildingWall,
            origin + rot * Vec3::new(-3.2, wall_y, 0.0),
            rot,
            Vec3::new(0.22, wall_h, 3.2),
            wall_col,
            400.0,
        );
        // Right wall (+X local) — half-height broken ruin wall the Hound can scramble over!
        self.structures.place_box(
            physics,
            coord,
            StructureKind::BuildingWall,
            origin + rot * Vec3::new(3.2, floor_h + 0.45, 0.0),
            rot,
            Vec3::new(0.22, 0.45, 3.2),
            wall_col,
            260.0,
        );
        // Front wall (-Z local) with a wide 2.8m open doorway in the middle
        for side in [-1.0_f32, 1.0_f32] {
            self.structures.place_box(
                physics,
                coord,
                StructureKind::BuildingWall,
                origin + rot * Vec3::new(side * 2.4, wall_y, -3.2),
                rot,
                Vec3::new(1.0, wall_h, 0.22),
                wall_col,
                400.0,
            );
        }
        // Partial rusted corrugated roof over the back half
        self.structures.place_box(
            physics,
            coord,
            StructureKind::BuildingFloor,
            origin + rot * Vec3::new(0.0, floor_h + wall_h * 2.0 + 0.14, 1.2),
            rot,
            Vec3::new(3.5, 0.14, 2.2),
            rust_col,
            f32::INFINITY,
        );
        // Climbable concrete debris ramp leaning up to the roof from the back-left!
        let ramp_rot = rot * Quat::from_rotation_x(0.42);
        self.structures.place_box(
            physics,
            coord,
            StructureKind::Ramp,
            origin + rot * Vec3::new(-1.4, floor_h + 1.45, 5.8),
            ramp_rot,
            Vec3::new(1.4, 0.16, 3.2),
            [0.42, 0.40, 0.37],
            f32::INFINITY,
        );

        // Register interior & roof as valid RL target landmarks!
        self.landmarks.push(LandmarkPoint {
            pos: origin + Vec3::Y * (floor_h + 0.9),
            elevated: false,
        });
        self.landmarks.push(LandmarkPoint {
            pos: origin + rot * Vec3::new(0.0, floor_h + wall_h * 2.0 + 1.1, 1.2),
            elevated: true,
        });
    }

    /// Spawn a climbable stepped rocky/concrete terrace ledge (forces climbing & balance!).
    fn spawn_stepped_ledge(
        &mut self,
        coord: ChunkCoord,
        center_x: f32,
        center_z: f32,
        yaw: f32,
        physics: &mut PhysicsWorld,
    ) {
        let base_y = self.sampler.height_at(center_x, center_z);
        let rot = Quat::from_rotation_y(yaw);
        let origin = Vec3::new(center_x, base_y, center_z);
        let col_a = [0.38, 0.36, 0.34];
        let col_b = [0.44, 0.38, 0.32];

        // 4 broad climbable steps rising 0.36m each -> 1.44m elevated plateau!
        for step_i in 0..4 {
            let h_top = (step_i as f32 + 1.0) * 0.36;
            let z_off = (step_i as f32) * 1.45 - 2.2;
            let depth = if step_i == 3 { 2.4 } else { 0.85 };
            self.structures.place_box(
                physics,
                coord,
                StructureKind::LedgeStep,
                origin
                    + rot
                        * Vec3::new(
                            0.0,
                            h_top * 0.5,
                            z_off + if step_i == 3 { 1.4 } else { 0.0 },
                        ),
                rot,
                Vec3::new(2.6, h_top * 0.5, depth),
                if step_i % 2 == 0 { col_a } else { col_b },
                f32::INFINITY,
            );
        }

        // Elevated crown landmark on top of the ledge!
        self.landmarks.push(LandmarkPoint {
            pos: origin + rot * Vec3::new(0.0, 1.44 + 0.85, 3.3),
            elevated: true,
        });
    }

    /// Spawn an uneven rocky rubble pile / boulder field that tips careless robots!
    fn spawn_rubble_pile(
        &mut self,
        coord: ChunkCoord,
        center_x: f32,
        center_z: f32,
        rng: &mut StdRng,
        physics: &mut PhysicsWorld,
    ) {
        for _ in 0..5 {
            let ox = rng.gen_range(-2.8..2.8);
            let oz = rng.gen_range(-2.8..2.8);
            let wx = center_x + ox;
            let wz = center_z + oz;
            let wy = self.sampler.height_at(wx, wz);
            let sx = rng.gen_range(0.55..1.35);
            let sy = rng.gen_range(0.28..0.68);
            let sz = rng.gen_range(0.55..1.35);
            let rot = Quat::from_euler(
                glam::EulerRot::YXZ,
                rng.gen_range(0.0..std::f32::consts::TAU),
                rng.gen_range(-0.32..0.32),
                rng.gen_range(-0.32..0.32),
            );
            let shade = rng.gen_range(0.28..0.40);
            self.structures.place_box(
                physics,
                coord,
                StructureKind::Boulder,
                Vec3::new(wx, wy + sy * 0.45, wz),
                rot,
                Vec3::new(sx, sy, sz),
                [shade * 1.12, shade * 0.96, shade * 0.86],
                f32::INFINITY,
            );
        }
        let cy = self.sampler.height_at(center_x, center_z);
        self.landmarks.push(LandmarkPoint {
            pos: Vec3::new(center_x, cy + 1.1, center_z),
            elevated: true,
        });
    }

    fn populate_chunk_structures(
        &mut self,
        coord: ChunkCoord,
        origin_x: f32,
        origin_z: f32,
        size: f32,
        physics: &mut PhysicsWorld,
    ) {
        let chunk_seed = (self.config.seed as u64)
            ^ ((coord.x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ ((coord.z as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let mut rng = StdRng::seed_from_u64(chunk_seed);

        // 1. Parkour / Realism Landmarks: Small Ruined Buildings, Stepped Ledges, & Rocky Rubble Piles!
        if self.config.enable_parkour_landmarks {
            let lx = origin_x + rng.gen_range(8.0..(size - 8.0));
            let lz = origin_z + rng.gen_range(8.0..(size - 8.0));
            if lx * lx + lz * lz > 11.0 * 11.0 {
                let yaw = rng.gen_range(0.0..std::f32::consts::TAU);
                let kind_hash = (coord.x.wrapping_mul(31) ^ coord.z.wrapping_mul(17)).rem_euclid(3);
                match kind_hash {
                    0 => self.spawn_small_building(coord, lx, lz, yaw, physics),
                    1 => self.spawn_stepped_ledge(coord, lx, lz, yaw, physics),
                    _ => self.spawn_rubble_pile(coord, lx, lz, &mut rng, physics),
                }
            }
        }

        if self.config.structures_per_chunk == 0 {
            return;
        }

        for _ in 0..self.config.structures_per_chunk {
            let wx = origin_x + rng.gen_range(3.0..(size - 3.0));
            let wz = origin_z + rng.gen_range(3.0..(size - 3.0));
            if wx * wx + wz * wz < 10.0 * 10.0 {
                continue;
            }
            let wy = self.sampler.height_at(wx, wz);
            let roll: f32 = rng.gen_range(0.0..1.0);

            if roll < 0.42 {
                // Rocky outcrop / climbable boulder
                let sx = rng.gen_range(0.8..2.0);
                let sy = rng.gen_range(0.4..1.15);
                let sz = rng.gen_range(0.8..2.0);
                let rot = Quat::from_euler(
                    glam::EulerRot::YXZ,
                    rng.gen_range(0.0..std::f32::consts::TAU),
                    rng.gen_range(-0.25..0.25),
                    rng.gen_range(-0.25..0.25),
                );
                let shade = rng.gen_range(0.30..0.42);
                self.structures.place_box(
                    physics,
                    coord,
                    StructureKind::Boulder,
                    Vec3::new(wx, wy + sy * 0.50, wz),
                    rot,
                    Vec3::new(sx, sy, sz),
                    [shade * 1.15, shade * 0.96, shade * 0.85],
                    f32::INFINITY,
                );
            } else if roll < 0.65 {
                // Brutalist rusted monolith / pylon
                let sx = rng.gen_range(0.7..1.2);
                let sy = rng.gen_range(2.4..5.2);
                let sz = rng.gen_range(0.7..1.3);
                let rot = Quat::from_euler(
                    glam::EulerRot::YXZ,
                    rng.gen_range(0.0..std::f32::consts::TAU),
                    rng.gen_range(-0.14..0.14),
                    rng.gen_range(-0.14..0.14),
                );
                self.structures.place_box(
                    physics,
                    coord,
                    StructureKind::Monolith,
                    Vec3::new(wx, wy + sy * 0.75, wz),
                    rot,
                    Vec3::new(sx, sy, sz),
                    [0.34, 0.35, 0.37],
                    f32::INFINITY,
                );
            } else if roll < 0.86 {
                // Low concrete hurdle / cover wall (climbable / vaultable!)
                let sx = rng.gen_range(1.8..3.4);
                let sy = rng.gen_range(0.45..0.90);
                let sz = 0.34;
                let rot = Quat::from_rotation_y(rng.gen_range(0.0..std::f32::consts::TAU));
                self.structures.place_box(
                    physics,
                    coord,
                    StructureKind::RuinWall,
                    Vec3::new(wx, wy + sy * 0.65, wz),
                    rot,
                    Vec3::new(sx, sy, sz),
                    [0.48, 0.44, 0.40],
                    240.0,
                );
            } else {
                // Destructible rusted orange supply crate
                let s = rng.gen_range(0.45..0.65);
                let rot = Quat::from_rotation_y(rng.gen_range(0.0..std::f32::consts::TAU));
                self.structures.place_box(
                    physics,
                    coord,
                    StructureKind::SupplyCrate,
                    Vec3::new(wx, wy + s * 0.85, wz),
                    rot,
                    Vec3::splat(s),
                    [0.72, 0.34, 0.16],
                    60.0,
                );
            }
        }
    }
}
