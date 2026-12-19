pub mod agents;
pub mod ai;
pub mod physics;
pub mod player;
pub mod sim;
pub mod world;

pub use agents::hound::{
    CurriculumParams, EnvStepResult, HOUND_ACT_DIM, HOUND_ACTION_REPEAT, HOUND_OBS_DIM, HoundEnv,
    HoundRig, SpawnOrientation, mirror_hound_act, mirror_hound_obs,
};
pub use agents::{AgentBody, DebugLine, HoundVfxState, PartShape, RenderPart};
pub use ai::{
    BehaviorMode, HoundBrain, LocomotionCommand, NoiseEvent, NoiseKind, PackAlert, PackEnvConfig,
    PackEvalSummary, PackStepResult, PackTacticsEnv, PackmateView, PerceptionConfig,
    TACTICS_ACT_DIM, TACTICS_MAX_PACKMATES, TACTICS_OBS_DIM, TacticalObsContext, TargetBelief,
    Territory, build_tactics_obs, decode_tactics_action, heuristic_tactical_command,
    mirror_tactics_act, mirror_tactics_obs,
};
pub use physics::{PhysicsWorld, SIM_DT};
pub use player::{Player, PlayerInput};
pub use sim::{ImpactVfxEvent, SimSnapshot, SimWorld, SparkEffect, TracerEffect};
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

    #[test]
    fn tactics_mirror_symmetry_is_exact_involution() {
        let obs: Vec<f32> = (0..TACTICS_OBS_DIM)
            .map(|i| (i as f32 * 0.43).sin())
            .collect();
        let mut obs_m = vec![0.0; TACTICS_OBS_DIM];
        let mut obs_mm = vec![0.0; TACTICS_OBS_DIM];
        mirror_tactics_obs(&obs, &mut obs_m);
        mirror_tactics_obs(&obs_m, &mut obs_mm);
        for i in 0..TACTICS_OBS_DIM {
            assert!(
                (obs[i] - obs_mm[i]).abs() < 1e-6,
                "tactics obs mirror not involution at {i}"
            );
        }

        let act: Vec<f32> = (0..TACTICS_ACT_DIM)
            .map(|i| (i as f32 * 0.67).cos())
            .collect();
        let mut act_m = vec![0.0; TACTICS_ACT_DIM];
        let mut act_mm = vec![0.0; TACTICS_ACT_DIM];
        mirror_tactics_act(&act, &mut act_m);
        mirror_tactics_act(&act_m, &mut act_mm);
        for i in 0..TACTICS_ACT_DIM {
            assert!(
                (act[i] - act_mm[i]).abs() < 1e-6,
                "tactics act mirror not involution at {i}"
            );
        }
    }

    #[test]
    fn perception_respects_fov_los_occlusion_hearing_and_pack_delay() {
        use glam::Quat;
        let mut physics = PhysicsWorld::new();
        let mut world =
            ProceduralWorld::generate(WorldConfig::training_patch(42, 0.0, 0, false), &mut physics);
        let cfg = PerceptionConfig::default();

        // 1. Hound at origin facing -Z (yaw=0): player behind at +Z (18m) -> NOT seen (outside FOV)
        let (seen_behind, _) = TargetBelief::check_visual_los(
            &physics,
            Vec3::new(0.0, 1.0, 0.0),
            Quat::IDENTITY,
            Vec3::new(0.0, 1.0, 18.0),
            &cfg,
        );
        assert!(
            !seen_behind,
            "player 18m directly behind should be outside FOV"
        );

        // 2. Player 18m directly ahead (-Z) in open ground -> SEEN!
        let (seen_front, _) = TargetBelief::check_visual_los(
            &physics,
            Vec3::new(0.0, 1.0, 0.0),
            Quat::IDENTITY,
            Vec3::new(0.0, 1.0, -18.0),
            &cfg,
        );
        assert!(
            seen_front,
            "player 18m directly ahead in clear ground should be seen"
        );

        // 3. Place solid concrete BuildingWall right between them -> LOS occluded!
        world.structures.place_box(
            &mut physics,
            ChunkCoord { x: 0, z: 0 },
            StructureKind::BuildingWall,
            Vec3::new(0.0, 1.5, -9.0),
            Quat::IDENTITY,
            Vec3::new(4.0, 2.0, 0.3),
            [0.5, 0.5, 0.5],
            f32::INFINITY,
        );
        physics.update_query_pipeline();

        let (seen_blocked, _) = TargetBelief::check_visual_los(
            &physics,
            Vec3::new(0.0, 1.0, 0.0),
            Quat::IDENTITY,
            Vec3::new(0.0, 1.0, -18.0),
            &cfg,
        );
        assert!(!seen_blocked, "solid building wall must block visual LOS");

        // 4. Gunfire noise within 60m raises suspicion & records last_heard_pos even behind wall
        let mut belief = TargetBelief::default();
        let noises = [NoiseEvent::gunfire(Vec3::new(0.0, 1.0, -18.0))];
        belief.update(
            &physics,
            Vec3::new(0.0, 1.0, 0.0),
            Quat::IDENTITY,
            0.0,
            Vec3::new(0.0, 1.0, -18.0),
            Vec3::ZERO,
            Vec3::Z,
            &noises,
            &cfg,
            0.05,
        );
        assert!(
            belief.last_heard_pos.is_some(),
            "gunfire at 18m should be heard"
        );
        assert!(
            belief.suspicion > 0.5,
            "gunfire should significantly elevate suspicion"
        );

        // 5. Delayed pack alert triggers only after pack_comms_delay elapses
        let mut mate_belief = TargetBelief::default();
        mate_belief.enqueue_pack_alert(PackAlert {
            delay_remaining: 0.35,
            target_pos: Vec3::new(5.0, 1.0, -12.0),
            target_vel: Vec3::ZERO,
            target_aim: Vec3::Z,
            confirmed_combat: true,
        });
        mate_belief.update(
            &physics,
            Vec3::new(10.0, 1.0, 0.0),
            Quat::IDENTITY,
            0.0,
            Vec3::new(50.0, 1.0, 50.0),
            Vec3::ZERO,
            Vec3::Z,
            &[],
            &cfg,
            0.15,
        );
        assert!(
            mate_belief.suspicion < 1.0,
            "pack alert should still be waiting out reaction delay"
        );
        mate_belief.update(
            &physics,
            Vec3::new(10.0, 1.0, 0.0),
            Quat::IDENTITY,
            0.0,
            Vec3::new(50.0, 1.0, 50.0),
            Vec3::ZERO,
            Vec3::Z,
            &[],
            &cfg,
            0.25,
        );
        assert_eq!(
            mate_belief.suspicion, 1.0,
            "pack alert should confirm combat after delay expires"
        );
    }

    #[test]
    fn territory_and_behavior_fsm_full_lifecycle() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let mut physics = PhysicsWorld::new();
        let world =
            ProceduralWorld::generate(WorldConfig::training_patch(99, 0.0, 0, false), &mut physics);
        let mut rng = StdRng::seed_from_u64(1234);

        let center = Vec3::new(0.0, 0.0, 0.0);
        let mut territory = Territory::zone(center, 18.0);
        let mut pts = Vec::new();
        for i in 0..8 {
            let p = territory.next_patrol_point(center, &world, i as f32 * 5.0, &mut rng);
            let d = Vec3::new(p.x - center.x, 0.0, p.z - center.z).length();
            assert!(
                d <= 18.5,
                "patrol point must stay inside territory radius (got {d})"
            );
            pts.push(p);
        }

        let mut brain =
            HoundBrain::new(1, 0, territory, Vec3::new(0.0, 1.0, 0.0), &world, &mut rng);
        assert!(matches!(brain.mode, BehaviorMode::Patrol { .. }));

        // Noise stimulus -> Patrol transitions to Investigate
        brain.belief.last_heard_pos = Some(Vec3::new(6.0, 1.0, -6.0));
        brain.belief.suspicion = 0.6;
        brain.step_fsm(Vec3::new(0.0, 1.0, 0.0), &world, 0.05, &mut rng);
        assert!(matches!(brain.mode, BehaviorMode::Investigate { .. }));

        // Confirmed visual contact -> transitions to Combat
        brain.belief.has_los = true;
        brain.belief.suspicion = 1.0;
        brain.belief.time_since_seen = 0.0;
        brain.belief.last_seen_pos = Vec3::new(5.0, 1.0, -5.0);
        brain.step_fsm(Vec3::new(0.0, 1.0, 0.0), &world, 0.05, &mut rng);
        assert!(matches!(brain.mode, BehaviorMode::Combat));

        // Lose LOS past grace period -> transitions to Search
        brain.belief.has_los = false;
        brain.belief.last_heard_pos = None;
        brain.belief.time_since_seen = 3.0;
        brain.belief.suspicion = 0.4;
        brain.step_fsm(Vec3::new(0.0, 1.0, 0.0), &world, 0.05, &mut rng);
        assert!(matches!(brain.mode, BehaviorMode::Search { .. }));

        // Exhaust give-up timer -> returns cleanly to Patrol!
        for _ in 0..360 {
            brain.step_fsm(Vec3::new(0.0, 1.0, 0.0), &world, 0.05, &mut rng);
        }
        assert!(
            matches!(brain.mode, BehaviorMode::Patrol { .. }),
            "Hound should give up after search timeout and return to Patrol, got {:?}",
            brain.mode
        );
    }

    #[test]
    fn pack_tactics_env_is_stable_across_pack_sizes() {
        for pack_size in 1..=4 {
            let cfg = PackEnvConfig::for_stage(pack_size, 2);
            let mut env = PackTacticsEnv::new(42 + pack_size as u64, cfg);
            let mut obs = env.reset(cfg);
            assert_eq!(obs.len(), pack_size);
            for _ in 0..160 {
                let acts: Vec<Vec<f32>> = obs
                    .iter()
                    .map(|o| {
                        assert_eq!(o.len(), TACTICS_OBS_DIM);
                        assert!(
                            o.iter().all(|v| v.is_finite()),
                            "tactics obs must be finite"
                        );
                        let tx = o[6];
                        let tz = o[8];
                        let len = (tx * tx + tz * tz).sqrt().max(1e-4);
                        vec![tx / len, tz / len, 0.8, -0.4, 0.1]
                    })
                    .collect();
                let (next_obs, res) = env.step(&acts);
                assert!(res.rewards.iter().all(|r| r.is_finite()));
                obs = if res.episode_done {
                    env.reset(cfg)
                } else {
                    next_obs
                };
            }
        }
    }

    #[test]
    fn command_conditioned_hound_env_regimes_are_finite() {
        let mut env = HoundEnv::new(555, CurriculumParams::for_stage(1));
        for spd in [0.0_f32, 0.42, 0.70, 1.0] {
            env.set_fixed_command(spd);
            let obs0 = env.reset_with_orientation(
                CurriculumParams::for_stage(1),
                SpawnOrientation::Upright,
                None,
            );
            assert_eq!(obs0.len(), HOUND_OBS_DIM);
            for _ in 0..30 {
                let (o, res) = env.step(&[0.0; HOUND_ACT_DIM]);
                assert_eq!(o.len(), HOUND_OBS_DIM);
                assert!(o.iter().all(|v| v.is_finite()));
                assert!(res.reward.is_finite());
            }
        }
    }
}
