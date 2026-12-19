use glam::Vec3;
use rand::Rng;

use crate::world::ProceduralWorld;

/// Spawn-assigned territory controlling where a Hound (or pack) roams in default Patrol mode.
#[derive(Clone, Debug)]
pub enum Territory {
    /// Roam freely inside a circular zone while tracking angular sector coverage
    /// so the Hound naturally sweeps across its whole territory instead of pacing one line.
    Zone {
        center: Vec3,
        radius: f32,
        sector_last_visited: [f32; 8],
    },
    /// Guard & sweep around/inside a building or landmark cluster.
    BuildingGuard {
        anchor: Vec3,
        radius: f32,
        points: Vec<Vec3>,
        next_idx: usize,
    },
    /// Follow an explicit ordered patrol route.
    WaypointRoute {
        points: Vec<Vec3>,
        current_idx: usize,
        loop_route: bool,
        forward: bool,
    },
}

impl Territory {
    pub fn zone(center: Vec3, radius: f32) -> Self {
        Self::Zone {
            center,
            radius: radius.max(6.0),
            sector_last_visited: [-100.0; 8],
        }
    }

    pub fn building_guard(anchor: Vec3, radius: f32, world: &ProceduralWorld) -> Self {
        let r = radius.max(6.0);
        let mut points = Vec::with_capacity(6);
        let half = world.config.half_extent() - 8.0;
        // Include interior/anchor + 4 perimeter flank points so the Hound circles and checks entrances
        let offsets = [
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, -r * 0.85),
            Vec3::new(r * 0.85, 0.0, 0.0),
            Vec3::new(0.0, 0.0, r * 0.85),
            Vec3::new(-r * 0.85, 0.0, 0.0),
        ];
        for off in offsets {
            let wx = (anchor.x + off.x).clamp(-half, half);
            let wz = (anchor.z + off.z).clamp(-half, half);
            let wy = world.sampler.height_at(wx, wz) + 0.8;
            points.push(Vec3::new(wx, wy, wz));
        }
        Self::BuildingGuard {
            anchor,
            radius: r,
            points,
            next_idx: 0,
        }
    }

    pub fn waypoint_route(points: Vec<Vec3>, loop_route: bool) -> Self {
        Self::WaypointRoute {
            points,
            current_idx: 0,
            loop_route,
            forward: true,
        }
    }

    /// Anchor center of this territory (used for return-to-territory distance checks).
    pub fn center(&self) -> Vec3 {
        match self {
            Self::Zone { center, .. } => *center,
            Self::BuildingGuard { anchor, .. } => *anchor,
            Self::WaypointRoute { points, .. } => points.first().copied().unwrap_or(Vec3::ZERO),
        }
    }

    pub fn radius(&self) -> f32 {
        match self {
            Self::Zone { radius, .. } => *radius,
            Self::BuildingGuard { radius, .. } => *radius,
            Self::WaypointRoute { .. } => 24.0,
        }
    }

    /// Record that the Hound visited `pos` at simulation time `sim_time`.
    pub fn mark_visited(&mut self, pos: Vec3, sim_time: f32) {
        if let Self::Zone {
            center,
            sector_last_visited,
            ..
        } = self
        {
            let rel = pos - *center;
            if rel.x * rel.x + rel.z * rel.z > 4.0 {
                let ang = rel.z.atan2(rel.x).rem_euclid(std::f32::consts::TAU);
                let sector = ((ang / std::f32::consts::TAU) * 8.0) as usize % 8;
                sector_last_visited[sector] = sim_time;
            }
        }
    }

    /// Pick the next patrol waypoint inside this territory, snapped to terrain height.
    pub fn next_patrol_point(
        &mut self,
        current_pos: Vec3,
        world: &ProceduralWorld,
        sim_time: f32,
        rng: &mut impl Rng,
    ) -> Vec3 {
        let half = world.config.half_extent() - 8.0;
        match self {
            Self::Zone {
                center,
                radius,
                sector_last_visited,
            } => {
                // Find the least-recently-visited sector (with slight tie-break randomness)
                let mut best_sector = 0usize;
                let mut oldest_score = f32::INFINITY;
                for (i, &last_t) in sector_last_visited.iter().enumerate() {
                    let jitter = rng.gen_range(-4.0..4.0);
                    let score = last_t + jitter;
                    if score < oldest_score {
                        oldest_score = score;
                        best_sector = i;
                    }
                }
                sector_last_visited[best_sector] = sim_time;

                let sector_span = std::f32::consts::TAU / 8.0;
                let base_ang = best_sector as f32 * sector_span;
                let ang = base_ang + rng.gen_range(0.1..sector_span - 0.1);
                let r = (*radius) * rng.gen_range(0.35..0.92);
                let wx = (center.x + ang.cos() * r).clamp(-half, half);
                let wz = (center.z + ang.sin() * r).clamp(-half, half);
                let wy = world.sampler.height_at(wx, wz) + 0.85;
                let candidate = Vec3::new(wx, wy, wz);
                if candidate.distance(current_pos) < 3.0 {
                    // Push across the zone if we happened to pick near current spot
                    let opp = ang + std::f32::consts::PI;
                    let ox = (center.x + opp.cos() * r).clamp(-half, half);
                    let oz = (center.z + opp.sin() * r).clamp(-half, half);
                    let oy = world.sampler.height_at(ox, oz) + 0.85;
                    Vec3::new(ox, oy, oz)
                } else {
                    candidate
                }
            }
            Self::BuildingGuard {
                points, next_idx, ..
            } => {
                if points.is_empty() {
                    return current_pos;
                }
                let pt = points[*next_idx % points.len()];
                *next_idx = (*next_idx + 1) % points.len();
                pt
            }
            Self::WaypointRoute {
                points,
                current_idx,
                loop_route,
                forward,
            } => {
                if points.is_empty() {
                    return current_pos;
                }
                let pt = points[*current_idx % points.len()];
                if points.len() > 1 {
                    if *loop_route {
                        *current_idx = (*current_idx + 1) % points.len();
                    } else if *forward {
                        if *current_idx + 1 >= points.len() {
                            *forward = false;
                            *current_idx = points.len() - 2;
                        } else {
                            *current_idx += 1;
                        }
                    } else if *current_idx == 0 {
                        *forward = true;
                        *current_idx = 1;
                    } else {
                        *current_idx -= 1;
                    }
                }
                pt
            }
        }
    }
}
