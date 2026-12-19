use bytemuck::{Pod, Zeroable};
use dust_sim::{PhysicsWorld, ProceduralWorld, WorldConfig};

pub const NUM_ARENAS: usize = 16;
pub const GRID_RES: usize = 49; // 49x49 heightfield covering [-48m, +48m] (2m cell spacing)
pub const ARENA_HALF_EXTENT: f32 = 48.0;
pub const MAX_BOXES_PER_ARENA: usize = 48;
pub const MAX_LANDMARKS_PER_ARENA: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuObb {
    pub center_valid: [f32; 4], // xyz = center, w = 1.0 if active else 0.0
    pub half_extents: [f32; 4], // xyz = half extents, w = pad
    pub inv_rot: [f32; 4],      // xyzw = inverse unit quaternion
    pub rot: [f32; 4],          // xyzw = unit quaternion
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuLandmark {
    pub pos_valid: [f32; 4], // xyz = target position, w = 1.0 if valid
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuArenaHeader {
    pub num_boxes: u32,
    pub num_landmarks: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

pub struct ArenaPoolData {
    pub headers: Vec<GpuArenaHeader>,
    pub heights: Vec<f32>, // NUM_ARENAS * GRID_RES * GRID_RES
    pub boxes: Vec<GpuObb>,
    pub landmarks: Vec<GpuLandmark>,
}

impl ArenaPoolData {
    /// Generate `NUM_ARENAS` diverse procedural worlds using `dust_sim::ProceduralWorld`
    /// (exact same rocky ridges, stepped concrete ledges, rubble piles, and small ruined buildings!).
    pub fn generate(
        base_seed: u32,
        roughness_scale: f32,
        structures_per_chunk: usize,
        enable_parkour: bool,
    ) -> Self {
        let mut headers = Vec::with_capacity(NUM_ARENAS);
        let mut heights = Vec::with_capacity(NUM_ARENAS * GRID_RES * GRID_RES);
        let mut boxes = vec![GpuObb::default(); NUM_ARENAS * MAX_BOXES_PER_ARENA];
        let mut landmarks = vec![GpuLandmark::default(); NUM_ARENAS * MAX_LANDMARKS_PER_ARENA];

        let step = (ARENA_HALF_EXTENT * 2.0) / (GRID_RES - 1) as f32;

        for a_idx in 0..NUM_ARENAS {
            let seed = base_seed.wrapping_add((a_idx as u32 + 1).wrapping_mul(2654435761));
            let mut phys = PhysicsWorld::new();
            let cfg = WorldConfig::training_patch(
                seed,
                roughness_scale,
                structures_per_chunk,
                enable_parkour,
            );
            let world = ProceduralWorld::generate(cfg, &mut phys);

            // Sample exact TerrainSampler heightfield grid (row = z, col = x)
            for rz in 0..GRID_RES {
                let wz = -ARENA_HALF_EXTENT + rz as f32 * step;
                for cx in 0..GRID_RES {
                    let wx = -ARENA_HALF_EXTENT + cx as f32 * step;
                    heights.push(world.sampler.height_at(wx, wz));
                }
            }

            // Pack up to MAX_BOXES_PER_ARENA oriented bounding boxes
            let mut box_count = 0usize;
            for inst in world.structures.structures.values() {
                if box_count >= MAX_BOXES_PER_ARENA {
                    break;
                }
                let inv_r = inst.rotation.inverse().normalize();
                let r = inst.rotation.normalize();
                boxes[a_idx * MAX_BOXES_PER_ARENA + box_count] = GpuObb {
                    center_valid: [inst.position.x, inst.position.y, inst.position.z, 1.0],
                    half_extents: [
                        inst.half_extents.x,
                        inst.half_extents.y,
                        inst.half_extents.z,
                        0.0,
                    ],
                    inv_rot: [inv_r.x, inv_r.y, inv_r.z, inv_r.w],
                    rot: [r.x, r.y, r.z, r.w],
                };
                box_count += 1;
            }

            // Pack elevated ledges & ruined-building interior landmarks
            let mut lm_count = 0usize;
            for lm in &world.landmarks {
                if lm_count >= MAX_LANDMARKS_PER_ARENA {
                    break;
                }
                landmarks[a_idx * MAX_LANDMARKS_PER_ARENA + lm_count] = GpuLandmark {
                    pos_valid: [lm.pos.x, lm.pos.y, lm.pos.z, 1.0],
                };
                lm_count += 1;
            }

            headers.push(GpuArenaHeader {
                num_boxes: box_count as u32,
                num_landmarks: lm_count as u32,
                _pad0: 0,
                _pad1: 0,
            });
        }

        Self {
            headers,
            heights,
            boxes,
            landmarks,
        }
    }
}
