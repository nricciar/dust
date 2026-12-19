use bytemuck::{Pod, Zeroable};
use dust_sim::{PhysicsWorld, ProceduralWorld, WorldConfig};
use glam::{Quat, Vec3};

pub const NUM_ARENAS: usize = 16;
pub const GRID_RES: usize = 49; // 49x49 heightfield covering [-48m, +48m] (2m cell spacing)
pub const ARENA_HALF_EXTENT: f32 = 48.0;
pub const MAX_BOXES_PER_ARENA: usize = 64;
pub const MAX_LANDMARKS_PER_ARENA: usize = 12;
pub const MAX_SPAWNS_PER_ARENA: usize = 8;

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

/// Curated scenario spawn + paired target (for corner-escape rooms, vertical climbs,
/// overhangs, rooftop-to-rooftop gaps, and hurdle vaults).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuSpawnScenario {
    /// xyz = ground/roof point under Hound, w = initial yaw (facing -Z rotated by yaw)
    pub spawn_pos_yaw: [f32; 4],
    /// xyz = paired initial target position, w = 1.0 if paired target is active
    pub target_pos_flags: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuArenaHeader {
    pub num_boxes: u32,
    pub num_landmarks: u32,
    pub num_spawns: u32,
    pub arena_kind: u32, // 0=Wasteland, 1=CornerEscape, 2=VerticalClimb, 3=RooftopGap, 4=HurdleGauntlet
}

pub struct ArenaPoolData {
    pub headers: Vec<GpuArenaHeader>,
    pub heights: Vec<f32>, // NUM_ARENAS * GRID_RES * GRID_RES
    pub boxes: Vec<GpuObb>,
    pub landmarks: Vec<GpuLandmark>,
    pub spawns: Vec<GpuSpawnScenario>,
}

struct ArenaBuilder<'a> {
    boxes: &'a mut [GpuObb],
    landmarks: &'a mut [GpuLandmark],
    spawns: &'a mut [GpuSpawnScenario],
    box_count: usize,
    lm_count: usize,
    spawn_count: usize,
}

impl<'a> ArenaBuilder<'a> {
    fn add_box_rot(&mut self, center: Vec3, half_extents: Vec3, rot: Quat) {
        if self.box_count >= MAX_BOXES_PER_ARENA {
            return;
        }
        let r = rot.normalize();
        let ir = r.inverse().normalize();
        self.boxes[self.box_count] = GpuObb {
            center_valid: [center.x, center.y, center.z, 1.0],
            half_extents: [half_extents.x, half_extents.y, half_extents.z, 0.0],
            inv_rot: [ir.x, ir.y, ir.z, ir.w],
            rot: [r.x, r.y, r.z, r.w],
        };
        self.box_count += 1;
    }

    fn add_box(&mut self, center: Vec3, half_extents: Vec3, yaw: f32) {
        self.add_box_rot(center, half_extents, Quat::from_rotation_y(yaw));
    }

    fn add_landmark(&mut self, pos: Vec3) {
        if self.lm_count >= MAX_LANDMARKS_PER_ARENA {
            return;
        }
        self.landmarks[self.lm_count] = GpuLandmark {
            pos_valid: [pos.x, pos.y, pos.z, 1.0],
        };
        self.lm_count += 1;
    }

    fn add_scenario(&mut self, spawn_ground: Vec3, face_dir: Vec3, target_pos: Vec3) {
        if self.spawn_count >= MAX_SPAWNS_PER_ARENA {
            return;
        }
        let d = Vec3::new(face_dir.x, 0.0, face_dir.z).normalize_or_zero();
        let yaw = if d.length_squared() > 1e-4 {
            (-d.x).atan2(-d.z)
        } else {
            0.0
        };
        self.spawns[self.spawn_count] = GpuSpawnScenario {
            spawn_pos_yaw: [spawn_ground.x, spawn_ground.y, spawn_ground.z, yaw],
            target_pos_flags: [target_pos.x, target_pos.y, target_pos.z, 1.0],
        };
        self.spawn_count += 1;
    }
}

/// Build an arena of 3-walled room corners, L-shaped dead-end corridors, walled courtyards
/// with offset doorways, and half-boxed alcoves — teaching true animal look-around seeking!
fn build_corner_escape_arena(b: &mut ArenaBuilder<'_>, rot_offset: f32) {
    let wall_h = 1.45; // 2.9m tall solid walls
    let wall_t = 0.30;

    // Helper to place a rotated room module at (ox, oz) with local yaw `ry`
    let place_wall =
        |b: &mut ArenaBuilder<'_>, origin: Vec3, ry: f32, local_pos: Vec3, he: Vec3| {
            let q = Quat::from_rotation_y(ry);
            b.add_box(origin + q * local_pos, he, ry);
        };

    // 1 & 2: Two tight 3-walled ruined bunkers (doorway on -Z local, Hound trapped in back corners facing wall!)
    for (idx, (ox, oz, base_ry)) in [(-14.0, -14.0, 0.0_f32), (14.0, -14.0, 1.57_f32)]
        .into_iter()
        .enumerate()
    {
        let ry = base_ry + rot_offset + idx as f32 * 0.4;
        let orig = Vec3::new(ox, 0.0, oz);
        let q = Quat::from_rotation_y(ry);
        // Back wall (+Z)
        place_wall(
            b,
            orig,
            ry,
            Vec3::new(0.0, wall_h, 3.0),
            Vec3::new(3.2, wall_h, wall_t),
        );
        // Left & right walls (-X, +X)
        place_wall(
            b,
            orig,
            ry,
            Vec3::new(-3.0, wall_h, 0.0),
            Vec3::new(wall_t, wall_h, 3.2),
        );
        place_wall(
            b,
            orig,
            ry,
            Vec3::new(3.0, wall_h, 0.0),
            Vec3::new(wall_t, wall_h, 3.2),
        );
        // Front wall (-Z) split with a 2.6m open doorway in center
        place_wall(
            b,
            orig,
            ry,
            Vec3::new(-2.15, wall_h, -3.0),
            Vec3::new(1.05, wall_h, wall_t),
        );
        place_wall(
            b,
            orig,
            ry,
            Vec3::new(2.15, wall_h, -3.0),
            Vec3::new(1.05, wall_h, wall_t),
        );

        let target_out = orig + q * Vec3::new(0.0, 0.9, -7.8);
        let target_behind = orig + q * Vec3::new(0.0, 0.9, 6.2); // right behind the solid corner wall!
        b.add_landmark(target_out);
        b.add_landmark(target_behind);

        // Scenario A: wedged in back-left corner facing directly into the corner walls; prey is outside doorway!
        let sp_l = orig + q * Vec3::new(-1.7, 0.0, 1.7);
        b.add_scenario(sp_l, q * Vec3::new(-0.7, 0.0, 0.7), target_out);
        // Scenario B: wedged in back-right corner facing wall; prey is RIGHT BEHIND that wall (must turn 180 & exit!)
        let sp_r = orig + q * Vec3::new(1.7, 0.0, 1.7);
        b.add_scenario(sp_r, q * Vec3::new(0.6, 0.0, 0.8), target_behind);
    }

    // 3: L-shaped dead-end corridor at (-14, +14)
    {
        let ry = rot_offset + 0.8;
        let orig = Vec3::new(-14.0, 0.0, 14.0);
        let q = Quat::from_rotation_y(ry);
        // Outer L walls
        place_wall(
            b,
            orig,
            ry,
            Vec3::new(0.0, wall_h, 3.6),
            Vec3::new(4.2, wall_h, wall_t),
        );
        place_wall(
            b,
            orig,
            ry,
            Vec3::new(-4.0, wall_h, 0.0),
            Vec3::new(wall_t, wall_h, 3.8),
        );
        // Inner L block creating a 3.6m-wide dogleg turn
        place_wall(
            b,
            orig,
            ry,
            Vec3::new(1.4, wall_h, -1.6),
            Vec3::new(2.6, wall_h, 2.0),
        );
        // End-cap dead-end wall on right
        place_wall(
            b,
            orig,
            ry,
            Vec3::new(4.0, wall_h, 2.0),
            Vec3::new(wall_t, wall_h, 1.8),
        );

        let exit_t = orig + q * Vec3::new(-2.2, 0.9, -6.5);
        b.add_landmark(exit_t);
        let sp_dead = orig + q * Vec3::new(2.4, 0.0, 2.0);
        b.add_scenario(sp_dead, q * Vec3::new(1.0, 0.0, 0.2), exit_t);
        let sp_mid = orig + q * Vec3::new(-2.0, 0.0, 2.1);
        b.add_scenario(sp_mid, q * Vec3::new(-0.6, 0.0, 0.8), exit_t);
    }

    // 4: Walled courtyard with offset gate + climbable 1.05m escape crate on one wall at (+14, +14)
    {
        let ry = rot_offset - 0.5;
        let orig = Vec3::new(14.0, 0.0, 14.0);
        let q = Quat::from_rotation_y(ry);
        // Solid front wall blocking direct line to target
        place_wall(
            b,
            orig,
            ry,
            Vec3::new(-1.0, wall_h, -3.2),
            Vec3::new(3.2, wall_h, wall_t),
        );
        // Back wall & left wall
        place_wall(
            b,
            orig,
            ry,
            Vec3::new(0.0, wall_h, 3.2),
            Vec3::new(4.2, wall_h, wall_t),
        );
        place_wall(
            b,
            orig,
            ry,
            Vec3::new(-4.0, wall_h, 0.0),
            Vec3::new(wall_t, wall_h, 3.4),
        );
        // Right side has a 1.05m climbable crate wall (either climb over OR exit front-right offset gate!)
        place_wall(
            b,
            orig,
            ry,
            Vec3::new(4.0, 0.525, 0.6),
            Vec3::new(0.65, 0.525, 2.6),
        );
        // Center pillar inside courtyard
        place_wall(
            b,
            orig,
            ry,
            Vec3::new(-0.5, wall_h, 0.0),
            Vec3::new(0.65, wall_h, 0.65),
        );

        let t_front = orig + q * Vec3::new(-1.2, 0.9, -7.2);
        let t_crate = orig + q * Vec3::new(7.5, 0.9, 0.6);
        b.add_landmark(t_front);
        b.add_landmark(t_crate);

        // Spawn nose-to-wall facing solid front wall with prey directly behind it
        let sp1 = orig + q * Vec3::new(-1.8, 0.0, -1.7);
        b.add_scenario(sp1, q * Vec3::new(0.0, 0.0, -1.0), t_front);
        // Spawn deep in back-left corner facing corner
        let sp2 = orig + q * Vec3::new(-2.4, 0.0, 1.8);
        b.add_scenario(sp2, q * Vec3::new(-0.8, 0.0, 0.6), t_crate);
    }
}

/// Build an arena of progressive vertical jump blocks (0.80m -> 1.75m), 3-tier climb towers,
/// and cantilevered overhang balconies — forcing true mechanical vertical leaping!
fn build_vertical_climb_arena(b: &mut ArenaBuilder<'_>, rot_offset: f32) {
    // 4 progressive standalone pedestals around center
    let pedestals: [(f32, f32, f32, f32); 4] = [
        (-13.0, -13.0, 0.80, 0.0),
        (13.0, -13.0, 1.15, 0.7),
        (-13.0, 13.0, 1.45, 1.4),
        (13.0, 13.0, 1.75, 2.1),
    ];
    for (ox, oz, h, base_ry) in pedestals {
        let ry = base_ry + rot_offset;
        let orig = Vec3::new(ox, 0.0, oz);
        let q = Quat::from_rotation_y(ry);
        b.add_box(orig + Vec3::Y * (h * 0.5), Vec3::new(2.4, h * 0.5, 2.4), ry);
        // Add a modest low launch-lip/crate on the side for the tallest (1.75m) block too
        if h >= 1.65 {
            b.add_box(
                orig + q * Vec3::new(3.1, 0.42, 0.0),
                Vec3::new(0.95, 0.42, 1.6),
                ry,
            );
        }
        let top_t = orig + Vec3::Y * (h + 0.75);
        b.add_landmark(top_t);
        let sp = orig + q * Vec3::new(0.0, 0.0, -5.2);
        b.add_scenario(sp, q * Vec3::new(0.0, 0.0, 1.0), top_t);
    }

    // 2 Stepped 3-tier climb towers at (0, -16) and (0, +16)
    for (oz, base_ry) in [(-18.0_f32, 0.0_f32), (18.0_f32, std::f32::consts::PI)] {
        let ry = base_ry + rot_offset * 0.5;
        let orig = Vec3::new(0.0, 0.0, oz);
        let q = Quat::from_rotation_y(ry);
        b.add_box(
            orig + q * Vec3::new(0.0, 0.40, -3.2),
            Vec3::new(2.4, 0.40, 1.6),
            ry,
        );
        b.add_box(
            orig + q * Vec3::new(0.0, 0.80, 0.0),
            Vec3::new(2.4, 0.80, 1.6),
            ry,
        );
        b.add_box(
            orig + q * Vec3::new(0.0, 1.20, 3.2),
            Vec3::new(2.4, 1.20, 1.8),
            ry,
        );
        let crown = orig + q * Vec3::new(0.0, 2.40 + 0.75, 3.2);
        b.add_landmark(crown);
        let sp = orig + q * Vec3::new(0.0, 0.0, -7.5);
        b.add_scenario(sp, q * Vec3::new(0.0, 0.0, 1.0), crown);
    }

    // 2 Cantilevered Overhang / Balcony Decks at (-18, 0) and (+18, 0)
    for (ox, base_ry) in [(-18.0_f32, 1.57_f32), (18.0_f32, -1.57_f32)] {
        let ry = base_ry + rot_offset * 0.4;
        let orig = Vec3::new(ox, 0.0, 0.0);
        let q = Quat::from_rotation_y(ry);
        // Elevated overhang slab (top at 1.45m, 0.28m thick -> open space underneath!)
        b.add_box(
            orig + q * Vec3::new(0.0, 1.31, 0.0),
            Vec3::new(2.5, 0.14, 2.2),
            ry,
        );
        // Two rear support pillars holding up the overhang
        b.add_box(
            orig + q * Vec3::new(-2.1, 0.60, 1.7),
            Vec3::new(0.30, 0.60, 0.30),
            ry,
        );
        b.add_box(
            orig + q * Vec3::new(2.1, 0.60, 1.7),
            Vec3::new(0.30, 0.60, 0.30),
            ry,
        );
        // Side rubble crate (0.72m) for an alternate two-hop route up onto the overhang
        b.add_box(
            orig + q * Vec3::new(3.2, 0.36, -0.5),
            Vec3::new(0.95, 0.36, 1.1),
            ry,
        );

        let deck_t = orig + q * Vec3::new(0.0, 1.45 + 0.75, 0.3);
        b.add_landmark(deck_t);
        let sp = orig + q * Vec3::new(0.0, 0.0, -4.8);
        b.add_scenario(sp, q * Vec3::new(0.0, 0.0, 1.0), deck_t);
    }
}

/// Build rooftop-to-rooftop gap-jumping compounds (1.6m -> 3.6m chasms between 1.9m tall roofs)
/// with ground-level climb-back step blocks so it learns dramatic Leaper rooftop leaps!
fn build_rooftop_gap_arena(b: &mut ArenaBuilder<'_>, rot_offset: f32) {
    let roof_h = 1.90;
    let roof_half = 2.60; // 5.2m x 5.2m roofs

    let pairs: [(f32, f32, f32, f32); 4] = [
        (-13.5, -13.5, 1.60, 0.0),
        (13.5, -13.5, 2.30, 1.57),
        (-13.5, 13.5, 3.00, 0.6),
        (13.5, 13.5, 3.60, -0.8),
    ];

    for (ox, oz, gap, base_ry) in pairs {
        let ry = base_ry + rot_offset;
        let orig = Vec3::new(ox, 0.0, oz);
        let q = Quat::from_rotation_y(ry);
        let sep = roof_half + gap * 0.5;

        // Roof A (-Z local) and Roof B (+Z local)
        let c_a = orig + q * Vec3::new(0.0, roof_h * 0.5, -sep);
        let c_b = orig + q * Vec3::new(0.0, roof_h * 0.5, sep);
        b.add_box(c_a, Vec3::new(roof_half, roof_h * 0.5, roof_half), ry);
        b.add_box(c_b, Vec3::new(roof_half, roof_h * 0.5, roof_half), ry);

        // Ground-level step-up box (0.95m) on the outer side of Roof A so fallen Hounds can climb back up!
        b.add_box(
            orig + q * Vec3::new(roof_half + 1.15, 0.475, -sep),
            Vec3::new(1.05, 0.475, 1.5),
            ry,
        );
        // And one on Roof B's opposite side
        b.add_box(
            orig + q * Vec3::new(-(roof_half + 1.15), 0.475, sep),
            Vec3::new(1.05, 0.475, 1.5),
            ry,
        );

        let lm_a = orig + q * Vec3::new(0.0, roof_h + 0.75, -sep);
        let lm_b = orig + q * Vec3::new(0.0, roof_h + 0.75, sep);
        b.add_landmark(lm_a);
        b.add_landmark(lm_b);

        // Spawn on Roof A facing Roof B across the chasm -> paired target is on Roof B!
        let sp_a = orig + q * Vec3::new(0.0, roof_h, -sep - 0.8);
        b.add_scenario(sp_a, q * Vec3::new(0.0, 0.0, 1.0), lm_b);

        // Second scenario: spawn on Roof B facing back toward Roof A!
        let sp_b = orig + q * Vec3::new(0.0, roof_h, sep + 0.8);
        b.add_scenario(sp_b, q * Vec3::new(0.0, 0.0, -1.0), lm_a);
    }
}

/// Build wide hurdle / barrier vault lanes (0.75m -> 1.65m) and tall 2.8m flank-wall lanes
/// teaching the Hound to read its forward elevation heightmap and vault OR flank at full speed!
fn build_hurdle_gauntlet_arena(b: &mut ArenaBuilder<'_>, rot_offset: f32) {
    // 4 progressive jumpable barriers
    let hurdles: [(f32, f32, f32, f32); 4] = [
        (-13.0, -13.0, 0.75, 0.0),
        (13.0, -13.0, 1.05, 0.9),
        (-13.0, 13.0, 1.35, -0.7),
        (13.0, 13.0, 1.60, 1.57),
    ];
    for (ox, oz, h, base_ry) in hurdles {
        let ry = base_ry + rot_offset;
        let orig = Vec3::new(ox, 0.0, oz);
        let q = Quat::from_rotation_y(ry);
        // Wide barrier wall (8.4m wide x 0.70m thick)
        b.add_box(
            orig + Vec3::Y * (h * 0.5),
            Vec3::new(4.2, h * 0.5, 0.35),
            ry,
        );
        // Side guide walls framing the lane so vaulting straight over is clearly fastest!
        b.add_box(
            orig + q * Vec3::new(-4.5, 1.4, 0.0),
            Vec3::new(0.30, 1.4, 4.2),
            ry,
        );
        b.add_box(
            orig + q * Vec3::new(4.5, 1.4, 0.0),
            Vec3::new(0.30, 1.4, 4.2),
            ry,
        );

        let t_far = orig + q * Vec3::new(0.0, 0.9, 5.2);
        b.add_landmark(t_far);
        let sp = orig + q * Vec3::new(0.0, 0.0, -5.2);
        b.add_scenario(sp, q * Vec3::new(0.0, 0.0, 1.0), t_far);
    }

    // 2 Tall impassable 2.8m walls with a flank gap + side 1.05m vault crate at (0, -18) and (0, +18)
    for (oz, base_ry) in [(-18.0_f32, 0.0_f32), (18.0_f32, std::f32::consts::PI)] {
        let ry = base_ry + rot_offset * 0.5;
        let orig = Vec3::new(0.0, 0.0, oz);
        let q = Quat::from_rotation_y(ry);
        b.add_box(orig + Vec3::Y * 1.4, Vec3::new(3.2, 1.4, 0.35), ry);
        b.add_box(
            orig + q * Vec3::new(4.6, 0.52, 0.0),
            Vec3::new(1.2, 0.52, 0.8),
            ry,
        );

        let t_behind = orig + q * Vec3::new(0.0, 0.9, 5.4);
        b.add_landmark(t_behind);
        let sp = orig + q * Vec3::new(0.0, 0.0, -4.4);
        b.add_scenario(sp, q * Vec3::new(0.0, 0.0, 1.0), t_behind);
        // Also spawn right up close to the 2.8m wall (1.8m away) to force rapid flanking!
        let sp_close = orig + q * Vec3::new(0.4, 0.0, -1.8);
        b.add_scenario(sp_close, q * Vec3::new(0.0, 0.0, 1.0), t_behind);
    }
}

impl ArenaPoolData {
    /// Generate `NUM_ARENAS` diverse training arenas:
    /// - Stage 0 (`!enable_parkour`): flat open terrain across all 16 arenas for pure gallop mastery.
    /// - Stages 1..3 (`enable_parkour`):
    ///   - Arenas 0..7: Procedural Rust wasteland (hills, ridges, boulders, ruins, ramps, ledges)
    ///   - Arenas 7..10: Corner-trap & multi-room escape compounds (animal look-around seeking!)
    ///   - Arenas 10..12: Vertical jump pedestals (0.80m..1.75m), 3-tier climb towers & overhangs
    ///   - Arenas 12..14: Rooftop-to-rooftop gap-jump compounds (1.6m..3.6m chasms!)
    ///   - Arenas 14..16: Hurdle, barrier vault & flank-wall gauntlets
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
        let mut spawns = vec![GpuSpawnScenario::default(); NUM_ARENAS * MAX_SPAWNS_PER_ARENA];

        let step = (ARENA_HALF_EXTENT * 2.0) / (GRID_RES - 1) as f32;

        for a_idx in 0..NUM_ARENAS {
            let seed = base_seed.wrapping_add((a_idx as u32 + 1).wrapping_mul(2654435761));
            let arena_kind: u32 = if !enable_parkour || a_idx < 7 {
                0
            } else if a_idx < 10 {
                1 // CornerEscape
            } else if a_idx < 12 {
                2 // VerticalClimb & Overhangs
            } else if a_idx < 14 {
                3 // RooftopGap
            } else {
                4 // HurdleGauntlet
            };

            let box_slice =
                &mut boxes[a_idx * MAX_BOXES_PER_ARENA..(a_idx + 1) * MAX_BOXES_PER_ARENA];
            let lm_slice = &mut landmarks
                [a_idx * MAX_LANDMARKS_PER_ARENA..(a_idx + 1) * MAX_LANDMARKS_PER_ARENA];
            let sp_slice =
                &mut spawns[a_idx * MAX_SPAWNS_PER_ARENA..(a_idx + 1) * MAX_SPAWNS_PER_ARENA];

            if arena_kind == 0 {
                let mut phys = PhysicsWorld::new();
                let cfg = WorldConfig::training_patch(
                    seed,
                    roughness_scale,
                    structures_per_chunk,
                    enable_parkour,
                );
                let world = ProceduralWorld::generate(cfg, &mut phys);

                for rz in 0..GRID_RES {
                    let wz = -ARENA_HALF_EXTENT + rz as f32 * step;
                    for cx in 0..GRID_RES {
                        let wx = -ARENA_HALF_EXTENT + cx as f32 * step;
                        heights.push(world.sampler.height_at(wx, wz));
                    }
                }

                let mut box_count = 0usize;
                for inst in world.structures.structures.values() {
                    if box_count >= MAX_BOXES_PER_ARENA {
                        break;
                    }
                    let inv_r = inst.rotation.inverse().normalize();
                    let r = inst.rotation.normalize();
                    box_slice[box_count] = GpuObb {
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

                let mut lm_count = 0usize;
                for lm in &world.landmarks {
                    if lm_count >= MAX_LANDMARKS_PER_ARENA {
                        break;
                    }
                    lm_slice[lm_count] = GpuLandmark {
                        pos_valid: [lm.pos.x, lm.pos.y, lm.pos.z, 1.0],
                    };
                    lm_count += 1;
                }

                headers.push(GpuArenaHeader {
                    num_boxes: box_count as u32,
                    num_landmarks: lm_count as u32,
                    num_spawns: 0,
                    arena_kind: 0,
                });
            } else {
                // Clean flat architectural foundation (y = 0) with gentle perimeter bowl at edges
                for rz in 0..GRID_RES {
                    let wz = -ARENA_HALF_EXTENT + rz as f32 * step;
                    for cx in 0..GRID_RES {
                        let wx = -ARENA_HALF_EXTENT + cx as f32 * step;
                        let edge = wx.abs().max(wz.abs());
                        let h = if edge > 38.0 {
                            let t = ((edge - 38.0) / 10.0).clamp(0.0, 1.2);
                            t * t * 6.0
                        } else {
                            0.0
                        };
                        heights.push(h);
                    }
                }

                let rot_offset = ((seed % 628) as f32) * 0.01;
                let mut builder = ArenaBuilder {
                    boxes: box_slice,
                    landmarks: lm_slice,
                    spawns: sp_slice,
                    box_count: 0,
                    lm_count: 0,
                    spawn_count: 0,
                };
                match arena_kind {
                    1 => build_corner_escape_arena(&mut builder, rot_offset),
                    2 => build_vertical_climb_arena(&mut builder, rot_offset),
                    3 => build_rooftop_gap_arena(&mut builder, rot_offset),
                    _ => build_hurdle_gauntlet_arena(&mut builder, rot_offset),
                }

                headers.push(GpuArenaHeader {
                    num_boxes: builder.box_count as u32,
                    num_landmarks: builder.lm_count as u32,
                    num_spawns: builder.spawn_count as u32,
                    arena_kind,
                });
            }
        }

        Self {
            headers,
            heights,
            boxes,
            landmarks,
            spawns,
        }
    }
}
