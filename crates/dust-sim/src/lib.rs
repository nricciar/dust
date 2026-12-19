pub mod agents;
pub mod physics;
pub mod player;
pub mod sim;
pub mod world;

pub use agents::hound::{
    CurriculumParams, EnvStepResult, HOUND_ACT_DIM, HOUND_ACTION_REPEAT, HOUND_OBS_DIM, HoundEnv,
    HoundRig, SpawnOrientation, mirror_hound_act, mirror_hound_obs,
};
pub use agents::{AgentBody, DebugLine, PartShape, RenderPart};
pub use physics::{PhysicsWorld, SIM_DT};
pub use player::{Player, PlayerInput};
pub use sim::{SimSnapshot, SimWorld, TracerEffect};
pub use world::{ChunkCoord, ProceduralWorld, StructureKind, TerrainSampler, WorldConfig};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use rapier3d::na::DMatrix;
    use rapier3d::prelude::*;

    #[test]
    fn heightfield_axes_match_world_sampler() {
        // Verify our Rapier3D HeightField row/col mapping against an asymmetric tilted plane!
        let mut physics = PhysicsWorld::new();
        let size = 32.0_f32;
        let subdivs = 16usize;
        let verts = subdivs + 1;
        let step = size / subdivs as f32;
        let height_fn = |x: f32, z: f32| 0.4 * x + 0.1 * z + 2.0;

        // Same mapping used in ProceduralWorld::load_chunk: row -> z, col -> x
        let heights = DMatrix::from_fn(verts, verts, |r, c| {
            let wx = c as f32 * step;
            let wz = r as f32 * step;
            height_fn(wx, wz)
        });
        let collider = ColliderBuilder::heightfield(heights, vector![size, 1.0, size])
            .translation(vector![size * 0.5, 0.0, size * 0.5])
            .build();
        physics.collider_set.insert(collider);
        physics.update_query_pipeline();

        let test_pts = [(4.0, 26.0), (26.0, 4.0), (12.0, 20.0), (22.0, 10.0)];
        for (x, z) in test_pts {
            let hit = physics
                .cast_ray(
                    Vec3::new(x, 50.0, z),
                    Vec3::NEG_Y,
                    100.0,
                    InteractionGroups::all(),
                    None,
                )
                .expect("ray should hit heightfield");
            let expected = height_fn(x, z);
            assert!(
                (hit.point.y - expected).abs() < 0.05,
                "HeightField axis mismatch at ({x}, {z}): got {}, expected {expected}",
                hit.point.y
            );
        }
    }

    #[test]
    fn hound_rig_is_numerically_stable_over_600_steps() {
        let mut env = HoundEnv::new(42, CurriculumParams::for_stage(1));
        let action = [0.0_f32; HOUND_ACT_DIM];
        for _ in 0..300 {
            let (obs, res) = env.step(&action);
            assert_eq!(obs.len(), HOUND_OBS_DIM);
            assert!(obs.iter().all(|v| v.is_finite()), "obs must stay finite");
            assert!(res.reward.is_finite());
        }
        let pos = env.hound.chassis_pos(&env.physics);
        assert!(pos.is_finite());
        assert!(
            pos.y > -5.0 && pos.y < 15.0,
            "unexpected chassis y: {}",
            pos.y
        );
    }

    #[test]
    fn assault_rifle_hits_hound_and_applies_physical_impulse() {
        let mut cfg = WorldConfig::default();
        cfg.roughness_scale = 0.0;
        cfg.structures_per_chunk = 0;
        let mut sim = SimWorld::new(cfg);

        // Position player on ground 6m away from the Hound and aim directly at its chassis
        let hound_pos = sim.hounds[0].chassis_pos(&sim.physics);
        sim.player.position = Vec3::new(hound_pos.x, 1.0, hound_pos.z + 6.0);
        sim.physics.update_query_pipeline();

        let aim_vec = (hound_pos - sim.player.eye_position()).normalize();
        let aim_pitch = aim_vec.y.asin();
        let aim_yaw = (-aim_vec.x).atan2(-aim_vec.z);

        let initial_hp = sim.hounds[0].hp;
        let input = PlayerInput {
            fire: true,
            yaw: aim_yaw,
            pitch: aim_pitch,
            ..Default::default()
        };

        let mut hit = false;
        for _ in 0..10 {
            sim.step(&input);
            if sim.hounds[0].hp < initial_hp {
                hit = true;
                break;
            }
        }
        assert!(hit, "Rifle shot should hit the Hound and deal damage");
        let (_, _, linvel, _) = sim.hounds[0].chassis_state(&sim.physics);
        assert!(
            linvel.length() > 0.2,
            "Bullet hit should impart physical impulse to Hound, got vel={linvel:?}"
        );
    }

    #[test]
    fn hound_rig_can_physically_leap_and_sever_legs() {
        let mut env = HoundEnv::new(99, CurriculumParams::for_stage(0));
        env.reset_with_orientation(
            CurriculumParams::for_stage(0),
            SpawnOrientation::Upright,
            None,
        );
        // 1. Crouch down then snap all 4 knees straight to verify explosive leap capability
        let crouch = [
            0.0, -0.7, 0.85, 0.0, -0.7, 0.85, 0.0, -0.7, 0.85, 0.0, -0.7, 0.85,
        ];
        for _ in 0..14 {
            env.step(&crouch);
        }
        let extend = [
            0.0, 0.6, -0.95, 0.0, 0.6, -0.95, 0.0, 0.6, -0.95, 0.0, 0.6, -0.95,
        ];
        let mut max_vy = 0.0_f32;
        for _ in 0..10 {
            env.step(&extend);
            let (_, _, vel, _) = env.hound.chassis_state(&env.physics);
            max_vy = max_vy.max(vel.y);
        }
        assert!(
            max_vy > 1.0,
            "12-DOF Spot/Leaper Hound rig should be physically able to leap (max_vy={max_vy:.2} m/s)"
        );

        // 2. Verify physical leg severing detaches limb cleanly & updates obs[66..70]
        assert_eq!(env.hound.intact_leg_count(), 4);
        let severed = env
            .hound
            .sever_leg(&mut env.physics, 0, Vec3::new(5.0, 4.0, 0.0));
        assert!(severed.is_some());
        assert_eq!(env.hound.intact_leg_count(), 3);
        let (obs, res) = env.step(&[0.0; HOUND_ACT_DIM]);
        assert!(obs.iter().all(|v| v.is_finite()));
        assert!(res.reward.is_finite());
        assert_eq!(obs[72], 0.0, "obs[72] should report leg 0 severed (0.0)");
        assert_eq!(obs[73], 1.0, "obs[73] should report leg 1 intact (1.0)");
    }

    #[test]
    fn hound_mirror_symmetry_is_exact_involution() {
        let obs: Vec<f32> = (0..HOUND_OBS_DIM)
            .map(|i| (i as f32 * 0.37).sin())
            .collect();
        let mut obs_m = vec![0.0; HOUND_OBS_DIM];
        let mut obs_mm = vec![0.0; HOUND_OBS_DIM];
        mirror_hound_obs(&obs, &mut obs_m);
        mirror_hound_obs(&obs_m, &mut obs_mm);
        for i in 0..HOUND_OBS_DIM {
            assert!(
                (obs[i] - obs_mm[i]).abs() < 1e-6,
                "obs mirror not involution at {i}"
            );
        }

        let act: Vec<f32> = (0..HOUND_ACT_DIM)
            .map(|i| (i as f32 * 0.51).cos())
            .collect();
        let mut act_m = vec![0.0; HOUND_ACT_DIM];
        let mut act_mm = vec![0.0; HOUND_ACT_DIM];
        mirror_hound_act(&act, &mut act_m);
        mirror_hound_act(&act_m, &mut act_mm);
        for i in 0..HOUND_ACT_DIM {
            assert!(
                (act[i] - act_mm[i]).abs() < 1e-6,
                "act mirror not involution at {i}"
            );
        }
    }

    #[test]
    fn hound_random_orientation_drops_and_parkour_landmarks_work() {
        let cfg = CurriculumParams::for_stage(2);
        let mut env = HoundEnv::new(123, cfg);
        assert!(
            !env.world.landmarks.is_empty(),
            "Stage 2 training world should contain buildings, stepped ledges, and rubble landmarks"
        );
        for orient in [
            SpawnOrientation::DroppedOnBack,
            SpawnOrientation::DroppedOnSide,
            SpawnOrientation::AirDropTumble,
        ] {
            let obs = env.reset_with_orientation(cfg, orient, None);
            assert_eq!(obs.len(), HOUND_OBS_DIM);
            for _ in 0..40 {
                let (o, res) = env.step(&[0.0; HOUND_ACT_DIM]);
                assert!(o.iter().all(|v| v.is_finite()));
                assert!(res.reward.is_finite());
            }
        }
    }

    #[test]
    fn hound_feet_never_tunnel_below_heightfield_under_vigorous_actuation() {
        let mut env = HoundEnv::new(777, CurriculumParams::for_stage(1));
        let mut min_rel = f32::INFINITY;
        for step in 0..160 {
            let t = step as f32 * 0.35;
            let mut act = [0.0_f32; HOUND_ACT_DIM];
            for leg in 0..4 {
                let ph = t + if leg % 2 == 0 {
                    0.0
                } else {
                    std::f32::consts::PI
                };
                act[leg * 3] = 0.25 * (ph * 0.5).sin();
                act[leg * 3 + 1] = 0.85 * ph.sin();
                act[leg * 3 + 2] = -0.85 * ph.cos();
            }
            let _ = env.step(&act);
            for tip in env.hound.foot_tip_positions(&env.physics) {
                let rel = tip.y - env.world.sampler.height_at(tip.x, tip.z);
                min_rel = min_rel.min(rel);
            }
        }
        assert!(
            min_rel > -0.06,
            "Hound foot tunneled below heightfield under vigorous actuation: min_rel={min_rel:.3}m"
        );
    }

    #[test]
    fn spawn_hound_at_aim_places_at_crosshair_and_refuses_overlap_or_sky() {
        let mut cfg = WorldConfig::default();
        cfg.roughness_scale = 0.0;
        cfg.structures_per_chunk = 0;
        let mut sim = SimWorld::new(cfg);

        // Aim up at the sky -> refused
        sim.player.yaw = 0.0;
        sim.player.pitch = 0.8;
        assert!(sim.spawn_hound_at_aim().is_err());

        // Aim downrange at open flat ground (away from initial Hound at z=-4) -> succeeds
        sim.player.yaw = std::f32::consts::FRAC_PI_2; // look along -X
        sim.player.pitch = -0.22;
        let before = sim.hounds.len();
        let pos = sim
            .spawn_hound_at_aim()
            .expect("aiming at open ground should spawn a Hound");
        assert_eq!(sim.hounds.len(), before + 1);
        assert!(
            pos.x < -2.0,
            "expected Hound spawned along -X aim, got {pos:?}"
        );

        // Pressing G again at the exact same spot -> refused because a Hound is already there!
        assert!(
            sim.spawn_hound_at_aim().is_err(),
            "should refuse spawning a second Hound on top of an existing one"
        );
        assert_eq!(sim.hounds.len(), before + 1);
    }
}
