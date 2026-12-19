use bytemuck::{Pod, Zeroable};
use dust_sim::ProceduralWorld;
use glam::Vec3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct TerrainVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PartVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct InstanceRaw {
    pub pos_emissive: [f32; 4],
    pub rot_quat: [f32; 4],
    pub scale: [f32; 4],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LineVertex {
    pub pos: [f32; 3],
    pub color: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct HudVertex {
    pub pos: [f32; 2],
    pub color: [f32; 4],
}

/// Build vertex & index buffers for all loaded procedural terrain chunks.
/// Colors blend dusty rust-sand, weathered slate rock on slopes, and dry scrub in hollows.
pub fn build_terrain_mesh(world: &ProceduralWorld) -> (Vec<TerrainVertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for chunk in world.chunks.values() {
        let base_vertex = vertices.len() as u32;
        let verts_per_side = chunk.subdivs + 1;
        let step = chunk.size / chunk.subdivs as f32;

        for r in 0..verts_per_side {
            for c in 0..verts_per_side {
                let wx = chunk.origin_x + c as f32 * step;
                let wz = chunk.origin_z + r as f32 * step;
                let wy = world.sampler.height_at(wx, wz);
                let normal = world.sampler.normal_at(wx, wz);

                let slope = (1.0 - normal.y).clamp(0.0, 1.0);
                // Deterministic micro-speckle for ground readability while running
                let grain = ((wx * 0.73).sin() * (wz * 0.61).cos()) * 0.035;

                // Rust wasteland palette: dusty terracotta sand, dark rocky ridges, scrub valleys
                let dust = Vec3::new(0.56, 0.42, 0.31);
                let rock = Vec3::new(0.28, 0.27, 0.28);
                let scrub = Vec3::new(0.36, 0.35, 0.24);
                let high_ochre = Vec3::new(0.64, 0.46, 0.30);

                let low_t = ((-wy + 1.2) / 3.5).clamp(0.0, 1.0);
                let high_t = ((wy - 2.0) / 5.5).clamp(0.0, 1.0);
                let mut col = dust.lerp(scrub, low_t * 0.65);
                col = col.lerp(high_ochre, high_t * 0.5);
                let rock_t = ((slope - 0.10) / 0.25).clamp(0.0, 1.0);
                col = col.lerp(rock, rock_t);
                col = (col + Vec3::splat(grain)).clamp(Vec3::ZERO, Vec3::ONE);

                vertices.push(TerrainVertex {
                    pos: [wx, wy, wz],
                    normal: normal.to_array(),
                    color: col.to_array(),
                });
            }
        }

        let row_stride = verts_per_side as u32;
        for r in 0..chunk.subdivs as u32 {
            for c in 0..chunk.subdivs as u32 {
                let i00 = base_vertex + r * row_stride + c;
                let i10 = base_vertex + r * row_stride + (c + 1);
                let i01 = base_vertex + (r + 1) * row_stride + c;
                let i11 = base_vertex + (r + 1) * row_stride + (c + 1);
                // Counter-clockwise upward-facing triangles (+Y normal)
                indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
            }
        }
    }

    (vertices, indices)
}

/// Unit box spanning `[-1, 1]^3` (so scaling by `half_extents` matches Rapier cuboids 1:1).
pub fn build_unit_box_mesh() -> (Vec<PartVertex>, Vec<u32>) {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        // +Z
        (
            [0.0, 0.0, 1.0],
            [
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ],
        ),
        // -Z
        (
            [0.0, 0.0, -1.0],
            [
                [1.0, -1.0, -1.0],
                [-1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0],
            ],
        ),
        // +X
        (
            [1.0, 0.0, 0.0],
            [
                [1.0, -1.0, 1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [1.0, 1.0, 1.0],
            ],
        ),
        // -X
        (
            [-1.0, 0.0, 0.0],
            [
                [-1.0, -1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [-1.0, 1.0, 1.0],
                [-1.0, 1.0, -1.0],
            ],
        ),
        // +Y
        (
            [0.0, 1.0, 0.0],
            [
                [-1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
            ],
        ),
        // -Y
        (
            [0.0, -1.0, 0.0],
            [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, -1.0, 1.0],
                [-1.0, -1.0, 1.0],
            ],
        ),
    ];

    let mut verts = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (n, corners) in faces {
        let base = verts.len() as u32;
        for p in corners {
            verts.push(PartVertex { pos: p, normal: n });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (verts, indices)
}

/// Beveled 8-sided industrial robotic strut along local Z (`[-1, 1]` in X, Y, Z)
/// so Hound limbs look like sleek machined robotics!
pub fn build_unit_strut_z_mesh() -> (Vec<PartVertex>, Vec<u32>) {
    const SIDES: usize = 8;
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    // Rings: (z, radius_scale)
    let rings: [(f32, f32); 4] = [(-1.0, 0.55), (-0.82, 1.0), (0.82, 1.0), (1.0, 0.55)];

    for seg in 0..(rings.len() - 1) {
        let (z0, r0) = rings[seg];
        let (z1, r1) = rings[seg + 1];
        for i in 0..SIDES {
            let a0 = (i as f32) * std::f32::consts::TAU / SIDES as f32;
            let a1 = ((i + 1) as f32) * std::f32::consts::TAU / SIDES as f32;
            let p00 = Vec3::new(a0.cos() * r0, a0.sin() * r0, z0);
            let p10 = Vec3::new(a1.cos() * r0, a1.sin() * r0, z0);
            let p11 = Vec3::new(a1.cos() * r1, a1.sin() * r1, z1);
            let p01 = Vec3::new(a0.cos() * r1, a0.sin() * r1, z1);
            let n = (p10 - p00).cross(p01 - p00).normalize_or_zero().to_array();

            let base = verts.len() as u32;
            for p in [p00, p10, p11, p01] {
                verts.push(PartVertex {
                    pos: p.to_array(),
                    normal: n,
                });
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    // End caps
    for &(z, r, nz) in &[(-1.0_f32, 0.55_f32, -1.0_f32), (1.0_f32, 0.55_f32, 1.0_f32)] {
        let center_idx = verts.len() as u32;
        verts.push(PartVertex {
            pos: [0.0, 0.0, z],
            normal: [0.0, 0.0, nz],
        });
        for i in 0..SIDES {
            let a = (i as f32) * std::f32::consts::TAU / SIDES as f32;
            verts.push(PartVertex {
                pos: [a.cos() * r, a.sin() * r, z],
                normal: [0.0, 0.0, nz],
            });
        }
        for i in 0..SIDES as u32 {
            let next = (i + 1) % SIDES as u32;
            if nz > 0.0 {
                indices.extend_from_slice(&[center_idx, center_idx + 1 + i, center_idx + 1 + next]);
            } else {
                indices.extend_from_slice(&[center_idx, center_idx + 1 + next, center_idx + 1 + i]);
            }
        }
    }

    (verts, indices)
}
