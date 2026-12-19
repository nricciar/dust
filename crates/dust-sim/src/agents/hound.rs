use glam::{EulerRot, Quat, Vec3};
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};
use rapier3d::prelude::*;

use crate::agents::{AgentBody, BulletHitOutcome, DebugLine, HoundVfxState, PartShape, RenderPart};
use crate::ai::{BehaviorMode, HoundBrain, LocomotionCommand};
use crate::physics::{
    GROUP_AGENT, GROUP_PLAYER, GROUP_STRUCTURE, GROUP_TERRAIN, PhysicsWorld, SIM_DT,
    WORLD_SOLID_GROUPS, from_na_vec, to_na_iso, to_na_vec,
};
use crate::world::{ProceduralWorld, WorldConfig};

/// 9 chassis + 24 joints + 12 prev_act + 4 contacts + 4 target + 7 low rays + 12 fwd heightmap
/// + 4 leg_hp + 2 clock + 3 hit + 4 biological seek/climb proprioception = 85
pub const HOUND_OBS_DIM: usize = 85;
/// 4 legs x 3 Spot/Leaper DOFs (hip_roll + hip_pitch + knee_pitch) = 12 actuators on 9 rigid bodies!
pub const HOUND_ACT_DIM: usize = 12;
pub const HOUND_ACTION_REPEAT: usize = 3; // 20Hz neural control over 60Hz physics

const LEG_FEMUR_HALF: f32 = 0.28;
const LEG_FEMUR_RADIUS: f32 = 0.072;
const LEG_SHIN_HALF: f32 = 0.33;
const LEG_SHIN_RADIUS: f32 = 0.062;

// Expanded Spot/Go2-class ROM on direct 2-DOF Universal Hip Joints:
// Reaching past 90 deg lets legs plant firmly on the ground when flipped on its back, side, or face!
const HIP_ROLL_LIMIT: f32 = 2.20; // +-126 deg Spot-class lateral abduction -> effortless 180-deg kip-up!
const HIP_PITCH_LIMIT: f32 = 1.65; // +-95 deg full galloping stride, obstacle tuck & faceplant push-up
const KNEE_PITCH_LIMIT: f32 = 1.45; // +-83 deg explosive knee drive & deep crouch

// Crisp athletic PD actuators (near-critical damping, NOT overdamped molasses!)
const HIP_ROLL_STIFFNESS: f32 = 320.0;
const HIP_ROLL_DAMPING: f32 = 12.0;
const HIP_ROLL_MAX_FORCE: f32 = 360.0;

const HIP_PITCH_STIFFNESS: f32 = 360.0;
const HIP_PITCH_DAMPING: f32 = 12.0;
const HIP_PITCH_MAX_FORCE: f32 = 420.0;

const KNEE_STIFFNESS: f32 = 340.0;
const KNEE_DAMPING: f32 = 11.0;
const KNEE_MAX_FORCE: f32 = 380.0;

const HEIGHTMAP_FWD_DISTS: [f32; 4] = [0.60, 1.25, 2.05, 3.05];
const HEIGHTMAP_LAT_OFFS: [f32; 3] = [-0.65, 0.0, 0.65];

#[derive(Clone, Copy, Debug)]
struct LegMountSpec {
    offset: Vec3,
    /// Slight outward splay around chassis +Z for wide athletic stance
    roll_neutral: f32,
    /// Neutral femur pitch relative to straight-down (-Y)
    hip_neutral_pitch: f32,
    /// Neutral knee bend relative to femur
    knee_neutral_pitch: f32,
}

const LEG_SPECS: [LegMountSpec; 4] = [
    // 0: Front-Left
    LegMountSpec {
        offset: Vec3::new(-0.46, -0.02, -0.46),
        roll_neutral: -0.14,
        hip_neutral_pitch: -0.30,
        knee_neutral_pitch: 0.64,
    },
    // 1: Front-Right
    LegMountSpec {
        offset: Vec3::new(0.46, -0.02, -0.46),
        roll_neutral: 0.14,
        hip_neutral_pitch: -0.30,
        knee_neutral_pitch: 0.64,
    },
    // 2: Rear-Left
    LegMountSpec {
        offset: Vec3::new(-0.46, -0.02, 0.46),
        roll_neutral: -0.14,
        hip_neutral_pitch: -0.42,
        knee_neutral_pitch: 0.76,
    },
    // 3: Rear-Right
    LegMountSpec {
        offset: Vec3::new(0.46, -0.02, 0.46),
        roll_neutral: 0.14,
        hip_neutral_pitch: -0.42,
        knee_neutral_pitch: 0.76,
    },
];

/// Exact left-right mirror involution for 12-DOF Hound actions.
pub fn mirror_hound_act(act: &[f32], out: &mut [f32]) {
    debug_assert_eq!(act.len(), HOUND_ACT_DIM);
    debug_assert_eq!(out.len(), HOUND_ACT_DIM);
    for (l, r) in [(0usize, 1usize), (2, 3)] {
        let lb = l * 3;
        let rb = r * 3;
        out[lb] = -act[rb];
        out[lb + 1] = act[rb + 1];
        out[lb + 2] = act[rb + 2];
        out[rb] = -act[lb];
        out[rb + 1] = act[lb + 1];
        out[rb + 2] = act[lb + 2];
    }
}

/// Exact left-right mirror involution for 75-D Hound observations.
pub fn mirror_hound_obs(obs: &[f32], out: &mut [f32]) {
    debug_assert_eq!(obs.len(), HOUND_OBS_DIM);
    debug_assert_eq!(out.len(), HOUND_OBS_DIM);

    out[0] = -obs[0];
    out[1] = obs[1];
    out[2] = obs[2];

    out[3] = -obs[3];
    out[4] = obs[4];
    out[5] = obs[5];

    out[6] = obs[6];
    out[7] = -obs[7];
    out[8] = -obs[8];

    mirror_hound_act(&obs[9..21], &mut out[9..21]);
    mirror_hound_act(&obs[21..33], &mut out[21..33]);
    mirror_hound_act(&obs[33..45], &mut out[33..45]);

    out[45] = obs[46];
    out[46] = obs[45];
    out[47] = obs[48];
    out[48] = obs[47];

    out[49] = -obs[49];
    out[50] = obs[50];
    out[51] = obs[51];
    out[52] = obs[52];

    for i in 0..7 {
        out[53 + i] = obs[53 + (6 - i)];
    }

    // 12-point forward local heightmap (4 rows x 3 cols: left, center, right)
    for r in 0..4 {
        let base = 60 + r * 3;
        out[base] = obs[base + 2];
        out[base + 1] = obs[base + 1];
        out[base + 2] = obs[base];
    }

    out[72] = obs[73];
    out[73] = obs[72];
    out[74] = obs[75];
    out[75] = obs[74];

    out[76] = -obs[76];
    out[77] = -obs[77];

    out[78] = -obs[78];
    out[79] = obs[79];
    out[80] = obs[80];

    // 81..85: stuck_level, scan_turn_mem (yaw rate flips!), front_open_delta, target_elev_diff
    out[81] = obs[81];
    out[82] = -obs[82];
    out[83] = obs[83];
    out[84] = obs[84];
}

struct LegRig {
    spec: LegMountSpec,
    femur_body: RigidBodyHandle,
    shin_body: RigidBodyHandle,
    femur_col: ColliderHandle,
    shin_col: ColliderHandle,
    /// Direct 2-DOF Universal Hip Joint (AngY = lateral roll/abduction, AngX = sagittal pitch)
    hip_joint: Option<ImpulseJointHandle>,
    knee_joint: ImpulseJointHandle,
    hp: f32,
    max_hp: f32,
    severed: bool,
    hit_flash: f32,
}

impl LegRig {
    fn integrity(&self) -> f32 {
        if self.severed {
            0.0
        } else {
            (self.hp / self.max_hp).clamp(0.0, 1.0)
        }
    }

    fn motor_strength_factor(&self) -> f32 {
        if self.severed {
            0.0
        } else {
            0.45 + 0.55 * self.integrity()
        }
    }
}

/// 12-DOF Spot/Leaper quadruped built on 9 rigid bodies with direct 2-DOF universal hip joints
/// (zero spongy knuckle bodies!) + rounded roll-friendly dorsal spine.
pub struct HoundRig {
    pub chassis_body: RigidBodyHandle,
    pub chassis_col: ColliderHandle,
    pub spine_col: ColliderHandle,
    legs: [LegRig; 4],
    pub hp: f32,
    pub max_hp: f32,
    pub hit_flash: f32,
    pub aggro_timer: f32,
    pub recent_hit_local: Vec3,
    pub gait_phase: f32,
    pub prev_action: [f32; HOUND_ACT_DIM],
    pub foot_contacts: [f32; 4],
    pub prev_foot_contacts: [f32; 4],
    pub foot_air_time: [f32; 4],
    pub last_obstacle_rays: [(Vec3, Vec3, bool); 7],
    pub last_height_probes: [(Vec3, Vec3); 12],
    pub stuck_level: f32,
    pub scan_turn_mem: f32,
    pub prev_front_clear: f32,
    pub last_front_open_delta: f32,
    pub attack_cooldown: f32,
    /// Visual visor mode code synced from Layer 3 (`0 = Combat, 1 = Patrol, 2 = Investigate, 3 = Search`).
    pub behavior_mode_code: u8,
}

impl HoundRig {
    pub fn spawn(physics: &mut PhysicsWorld, position: Vec3, yaw: f32) -> Self {
        Self::spawn_oriented(physics, position, Quat::from_rotation_y(yaw), Vec3::ZERO)
    }

    pub fn spawn_oriented(
        physics: &mut PhysicsWorld,
        position: Vec3,
        chassis_rot: Quat,
        initial_angvel: Vec3,
    ) -> Self {
        let agent_groups =
            InteractionGroups::new(GROUP_AGENT, GROUP_TERRAIN | GROUP_STRUCTURE | GROUP_PLAYER);

        let chassis_rb = RigidBodyBuilder::dynamic()
            .position(to_na_iso(position, chassis_rot))
            .angvel(to_na_vec(initial_angvel))
            .linear_damping(0.05)
            .angular_damping(0.20)
            .can_sleep(false)
            .build();
        let chassis_body = physics.rigid_body_set.insert(chassis_rb);

        let chassis_col = physics.collider_set.insert_with_parent(
            ColliderBuilder::cuboid(0.38, 0.17, 0.56)
                .density(24.5) // ~7.4 kg hull
                .friction(0.60)
                .restitution(0.06)
                .collision_groups(agent_groups)
                .build(),
            chassis_body,
            &mut physics.rigid_body_set,
        );

        // Rounded dorsal spine keel so it rocks effortlessly off its back during kip-up recovery!
        let spine_col = physics.collider_set.insert_with_parent(
            ColliderBuilder::capsule_z(0.36, 0.21)
                .translation(vector![0.0, 0.16, 0.0])
                .mass(1.1)
                .friction(0.40)
                .restitution(0.08)
                .collision_groups(agent_groups)
                .build(),
            chassis_body,
            &mut physics.rigid_body_set,
        );

        let down_q = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        // Lock 3 translations + axial bone twist (ANG_Z); leave ANG_X (pitch) & ANG_Y (roll/abduct) free!
        let universal_hip_locked = JointAxesMask::LIN_X
            | JointAxesMask::LIN_Y
            | JointAxesMask::LIN_Z
            | JointAxesMask::ANG_Z;

        let mut legs_vec = Vec::with_capacity(4);
        for &spec in &LEG_SPECS {
            let hip_f1_rot = Quat::from_rotation_z(spec.roll_neutral)
                * down_q
                * Quat::from_rotation_x(spec.hip_neutral_pitch);
            let hip_world = position + chassis_rot * spec.offset;
            let femur_rot = chassis_rot * hip_f1_rot;
            let femur_pos = hip_world + femur_rot * Vec3::new(0.0, 0.0, -LEG_FEMUR_HALF);

            let femur_body = physics.rigid_body_set.insert(
                RigidBodyBuilder::dynamic()
                    .position(to_na_iso(femur_pos, femur_rot))
                    .angvel(to_na_vec(initial_angvel))
                    .linear_damping(0.05)
                    .angular_damping(0.14)
                    .can_sleep(false)
                    .build(),
            );
            let femur_col = physics.collider_set.insert_with_parent(
                ColliderBuilder::capsule_z(LEG_FEMUR_HALF, LEG_FEMUR_RADIUS)
                    .mass(1.25)
                    .friction(0.95)
                    .restitution(0.04)
                    .collision_groups(agent_groups)
                    .build(),
                femur_body,
                &mut physics.rigid_body_set,
            );

            // Direct 2-DOF Universal Hip Joint (Chassis <-> Femur)
            let hip_j = GenericJointBuilder::new(universal_hip_locked)
                .local_frame1(to_na_iso(spec.offset, hip_f1_rot))
                .local_frame2(to_na_iso(
                    Vec3::new(0.0, 0.0, LEG_FEMUR_HALF),
                    Quat::IDENTITY,
                ))
                .limits(JointAxis::AngY, [-HIP_ROLL_LIMIT, HIP_ROLL_LIMIT])
                .motor_position(JointAxis::AngY, 0.0, HIP_ROLL_STIFFNESS, HIP_ROLL_DAMPING)
                .motor_max_force(JointAxis::AngY, HIP_ROLL_MAX_FORCE)
                .motor_model(JointAxis::AngY, MotorModel::ForceBased)
                .limits(JointAxis::AngX, [-HIP_PITCH_LIMIT, HIP_PITCH_LIMIT])
                .motor_position(JointAxis::AngX, 0.0, HIP_PITCH_STIFFNESS, HIP_PITCH_DAMPING)
                .motor_max_force(JointAxis::AngX, HIP_PITCH_MAX_FORCE)
                .motor_model(JointAxis::AngX, MotorModel::ForceBased)
                .build();
            let hip_joint = physics
                .impulse_joint_set
                .insert(chassis_body, femur_body, hip_j, true);

            // Knee Pitch / Drive (Femur <-> Shin)
            let knee_f1_rot = Quat::from_rotation_x(spec.knee_neutral_pitch);
            let knee_world = femur_pos + femur_rot * Vec3::new(0.0, 0.0, -LEG_FEMUR_HALF);
            let shin_rot = femur_rot * knee_f1_rot;
            let shin_pos = knee_world + shin_rot * Vec3::new(0.0, 0.0, -LEG_SHIN_HALF);

            let shin_body = physics.rigid_body_set.insert(
                RigidBodyBuilder::dynamic()
                    .position(to_na_iso(shin_pos, shin_rot))
                    .angvel(to_na_vec(initial_angvel))
                    .linear_damping(0.05)
                    .angular_damping(0.14)
                    .can_sleep(false)
                    .build(),
            );
            let shin_col = physics.collider_set.insert_with_parent(
                ColliderBuilder::capsule_z(LEG_SHIN_HALF, LEG_SHIN_RADIUS)
                    .mass(1.0)
                    .friction(2.6)
                    .restitution(0.03)
                    .collision_groups(agent_groups)
                    .build(),
                shin_body,
                &mut physics.rigid_body_set,
            );

            let knee_j = GenericJointBuilder::new(JointAxesMask::LOCKED_REVOLUTE_AXES)
                .local_frame1(to_na_iso(Vec3::new(0.0, 0.0, -LEG_FEMUR_HALF), knee_f1_rot))
                .local_frame2(to_na_iso(
                    Vec3::new(0.0, 0.0, LEG_SHIN_HALF),
                    Quat::IDENTITY,
                ))
                .limits(JointAxis::AngX, [-KNEE_PITCH_LIMIT, KNEE_PITCH_LIMIT])
                .motor_position(JointAxis::AngX, 0.0, KNEE_STIFFNESS, KNEE_DAMPING)
                .motor_max_force(JointAxis::AngX, KNEE_MAX_FORCE)
                .motor_model(JointAxis::AngX, MotorModel::ForceBased)
                .build();
            let knee_joint = physics
                .impulse_joint_set
                .insert(femur_body, shin_body, knee_j, true);

            legs_vec.push(LegRig {
                spec,
                femur_body,
                shin_body,
                femur_col,
                shin_col,
                hip_joint: Some(hip_joint),
                knee_joint,
                hp: 65.0,
                max_hp: 65.0,
                severed: false,
                hit_flash: 0.0,
            });
        }

        let legs: [LegRig; 4] = legs_vec.try_into().ok().unwrap();

        Self {
            chassis_body,
            chassis_col,
            spine_col,
            legs,
            hp: 260.0,
            max_hp: 260.0,
            hit_flash: 0.0,
            aggro_timer: 0.0,
            recent_hit_local: Vec3::ZERO,
            gait_phase: 0.0,
            prev_action: [0.0; HOUND_ACT_DIM],
            foot_contacts: [0.0; 4],
            prev_foot_contacts: [0.0; 4],
            foot_air_time: [0.0; 4],
            last_obstacle_rays: [(Vec3::ZERO, Vec3::ZERO, false); 7],
            last_height_probes: [(Vec3::ZERO, Vec3::ZERO); 12],
            stuck_level: 0.0,
            scan_turn_mem: 0.0,
            prev_front_clear: 1.0,
            last_front_open_delta: 0.0,
            attack_cooldown: 0.0,
            behavior_mode_code: 0,
        }
    }

    /// Physically detach leg `leg_idx` from the Hound's chassis and blast it spinning away!
    pub fn sever_leg(
        &mut self,
        physics: &mut PhysicsWorld,
        leg_idx: usize,
        extra_impulse: Vec3,
    ) -> Option<Vec3> {
        if leg_idx >= 4 || self.legs[leg_idx].severed {
            return None;
        }
        let (c_pos, c_rot) = physics.body_pose(self.chassis_body);
        let leg = &mut self.legs[leg_idx];
        leg.severed = true;
        leg.hp = 0.0;
        leg.hit_flash = 1.0;

        if let Some(jh) = leg.hip_joint.take() {
            physics.impulse_joint_set.remove(jh, true);
        }
        if let Some(j) = physics.impulse_joint_set.get_mut(leg.knee_joint, true) {
            j.data.set_motor_max_force(JointAxis::AngX, 1.5);
        }

        let socket_world = c_pos + c_rot * leg.spec.offset;
        let out_dir = (c_rot * leg.spec.offset).normalize_or_zero();
        let blast = out_dir * 9.0 + Vec3::Y * 4.5 + extra_impulse * 0.4;
        physics.apply_impulse_at_point(leg.femur_body, blast, socket_world);
        physics.apply_impulse_at_point(
            self.chassis_body,
            -out_dir * 6.0 + Vec3::Y * 2.8,
            socket_world,
        );
        self.aggro_timer = 1.5;
        Some(socket_world)
    }

    pub fn flip_knockdown(&mut self, physics: &mut PhysicsWorld, side_sign: f32) {
        if let Some(rb) = physics.rigid_body_set.get_mut(self.chassis_body) {
            rb.wake_up(true);
            rb.apply_impulse(vector![side_sign * 32.0, 72.0, 0.0], true);
            rb.apply_torque_impulse(vector![0.0, 0.0, side_sign * 42.0], true);
        }
        self.aggro_timer = 1.5;
    }

    pub fn remove_from_physics(&self, physics: &mut PhysicsWorld) {
        let mut bodies = Vec::with_capacity(9);
        bodies.push(self.chassis_body);
        for leg in &self.legs {
            bodies.push(leg.femur_body);
            bodies.push(leg.shin_body);
        }
        for b in bodies {
            physics.rigid_body_set.remove(
                b,
                &mut physics.island_manager,
                &mut physics.collider_set,
                &mut physics.impulse_joint_set,
                &mut physics.multibody_joint_set,
                true,
            );
        }
    }

    pub fn advance_timers(&mut self, dt: f32) {
        self.gait_phase =
            (self.gait_phase + dt * std::f32::consts::TAU * 2.5) % std::f32::consts::TAU;
        self.hit_flash = (self.hit_flash - dt * 5.0).max(0.0);
        self.aggro_timer = (self.aggro_timer - dt).max(0.0);
        if self.aggro_timer <= 0.0 {
            self.recent_hit_local = Vec3::ZERO;
        }
        self.attack_cooldown = (self.attack_cooldown - dt).max(0.0);
        for leg in &mut self.legs {
            leg.hit_flash = (leg.hit_flash - dt * 5.0).max(0.0);
        }
    }

    pub fn chassis_state(&self, physics: &PhysicsWorld) -> (Vec3, Quat, Vec3, Vec3) {
        if let Some(rb) = physics.rigid_body_set.get(self.chassis_body) {
            let (pos, rot) = crate::physics::from_na_iso(rb.position());
            let linvel = from_na_vec(rb.linvel());
            let angvel = from_na_vec(rb.angvel());
            (pos, rot, linvel, angvel)
        } else {
            (Vec3::ZERO, Quat::IDENTITY, Vec3::ZERO, Vec3::ZERO)
        }
    }

    #[inline]
    fn twist_angle_x(rel: Quat) -> f32 {
        let q = if rel.w < 0.0 { -rel } else { rel };
        2.0 * q.x.atan2(q.w)
    }

    fn read_joint_state(&self, physics: &PhysicsWorld) -> ([f32; 12], [f32; 12]) {
        let mut angles = [0.0_f32; 12];
        let mut vels = [0.0_f32; 12];

        let (_, c_rot, _, c_ang) = self.chassis_state(physics);
        let down_q = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);

        for (i, leg) in self.legs.iter().enumerate() {
            if leg.severed {
                continue;
            }
            let base = i * 3;
            let (_, f_rot) = physics.body_pose(leg.femur_body);
            let (_, s_rot) = physics.body_pose(leg.shin_body);

            let f_ang = physics
                .rigid_body_set
                .get(leg.femur_body)
                .map(|b| from_na_vec(b.angvel()))
                .unwrap_or(Vec3::ZERO);
            let s_ang = physics
                .rigid_body_set
                .get(leg.shin_body)
                .map(|b| from_na_vec(b.angvel()))
                .unwrap_or(Vec3::ZERO);

            let hip_f1_rot = Quat::from_rotation_z(leg.spec.roll_neutral)
                * down_q
                * Quat::from_rotation_x(leg.spec.hip_neutral_pitch);
            let f1_hip = c_rot * hip_f1_rot;
            let rel_hip = f1_hip.inverse() * f_rot;
            // Extract AngY (roll/abduction) and AngX (sagittal pitch) from the universal joint
            let (ang_y, ang_x, _ang_z) = rel_hip.to_euler(EulerRot::YXZ);
            angles[base] = (ang_y / HIP_ROLL_LIMIT).clamp(-1.5, 1.5);
            angles[base + 1] = (ang_x / HIP_PITCH_LIMIT).clamp(-1.5, 1.5);

            let rel_ang = f_ang - c_ang;
            vels[base] = (rel_ang.dot(f1_hip * Vec3::Y) / 10.0).clamp(-2.0, 2.0);
            vels[base + 1] = (rel_ang.dot(f1_hip * Vec3::X) / 10.0).clamp(-2.0, 2.0);

            let f1_knee = f_rot * Quat::from_rotation_x(leg.spec.knee_neutral_pitch);
            let rel_knee = f1_knee.inverse() * s_rot;
            angles[base + 2] = (Self::twist_angle_x(rel_knee) / KNEE_PITCH_LIMIT).clamp(-1.5, 1.5);
            vels[base + 2] = ((s_ang - f_ang).dot(f1_knee * Vec3::X) / 10.0).clamp(-2.0, 2.0);
        }

        (angles, vels)
    }

    pub fn ground_height_under_chassis(&self, physics: &PhysicsWorld) -> f32 {
        let (c_pos, _, _, _) = self.chassis_state(physics);
        let groups = InteractionGroups::new(GROUP_AGENT, WORLD_SOLID_GROUPS);
        if let Some(hit) = physics.cast_ray(c_pos + Vec3::Y * 0.4, Vec3::NEG_Y, 12.0, groups, None)
        {
            hit.point.y
        } else {
            c_pos.y - 1.0
        }
    }

    pub fn intact_leg_count(&self) -> usize {
        self.legs.iter().filter(|l| !l.severed).count()
    }

    pub fn leg_severed(&self, idx: usize) -> bool {
        self.legs.get(idx).map(|l| l.severed).unwrap_or(true)
    }

    pub fn foot_tip_positions(&self, physics: &PhysicsWorld) -> [Vec3; 4] {
        let mut tips = [Vec3::ZERO; 4];
        for (i, leg) in self.legs.iter().enumerate() {
            let (s_pos, s_rot) = physics.body_pose(leg.shin_body);
            tips[i] = s_pos + s_rot * Vec3::new(0.0, 0.0, -LEG_SHIN_HALF);
        }
        tips
    }

    /// Observe the physical rig + terrain + Layer 2/3 waypoint (pure 85-D motor observation).
    pub fn observe_with_command(
        &mut self,
        physics: &PhysicsWorld,
        cmd: LocomotionCommand,
    ) -> Vec<f32> {
        let target_pos = cmd.waypoint;
        let mut obs = Vec::with_capacity(HOUND_OBS_DIM);
        let (c_pos, c_rot, c_linvel, c_angvel) = self.chassis_state(physics);
        let inv_rot = c_rot.inverse();

        let local_grav = inv_rot * Vec3::NEG_Y;
        obs.extend_from_slice(&[local_grav.x, local_grav.y, local_grav.z]);

        let local_vel = (inv_rot * c_linvel) / 8.0;
        obs.extend_from_slice(&[
            local_vel.x.clamp(-3.0, 3.0),
            local_vel.y.clamp(-3.0, 3.0),
            local_vel.z.clamp(-3.0, 3.0),
        ]);

        let local_ang = (inv_rot * c_angvel) / 6.0;
        obs.extend_from_slice(&[
            local_ang.x.clamp(-3.0, 3.0),
            local_ang.y.clamp(-3.0, 3.0),
            local_ang.z.clamp(-3.0, 3.0),
        ]);

        let (j_angles, j_vels) = self.read_joint_state(physics);
        obs.extend_from_slice(&j_angles);
        obs.extend_from_slice(&j_vels);
        obs.extend_from_slice(&self.prev_action);

        self.prev_foot_contacts = self.foot_contacts;
        let world_groups = InteractionGroups::new(GROUP_AGENT, WORLD_SOLID_GROUPS);
        for (i, leg) in self.legs.iter().enumerate() {
            if leg.severed {
                self.foot_contacts[i] = 0.0;
            } else {
                let (s_pos, s_rot) = physics.body_pose(leg.shin_body);
                let foot_tip = s_pos + s_rot * Vec3::new(0.0, 0.0, -LEG_SHIN_HALF);
                let grounded = physics
                    .cast_ray(
                        foot_tip + Vec3::Y * 0.08,
                        Vec3::NEG_Y,
                        0.22,
                        world_groups,
                        None,
                    )
                    .is_some();
                self.foot_contacts[i] = if grounded { 1.0 } else { 0.0 };
            }
            obs.push(self.foot_contacts[i]);
        }

        let to_target = target_pos - c_pos;
        let dist = to_target.length();
        let local_dir = if dist > 1e-4 {
            inv_rot * (to_target / dist)
        } else {
            Vec3::NEG_Z
        };
        obs.extend_from_slice(&[
            local_dir.x,
            local_dir.y,
            local_dir.z,
            (dist / 25.0).clamp(0.0, 1.0),
        ]);

        let fwd_world = c_rot * Vec3::NEG_Z;
        let yaw_fwd = Vec3::new(fwd_world.x, 0.0, fwd_world.z).normalize_or_zero();
        let yaw_fwd = if yaw_fwd.length_squared() < 1e-4 {
            Vec3::NEG_Z
        } else {
            yaw_fwd
        };
        let yaw_right = Vec3::new(-yaw_fwd.z, 0.0, yaw_fwd.x);

        // 7 low-slung chest/knee-level obstacle raycasts (-60..+60 deg, range 14m)
        let ray_origin = c_pos - Vec3::Y * 0.15;
        let max_ray = 14.0_f32;
        for i in 0..7 {
            let deg = -60.0_f32 + i as f32 * 20.0;
            let rad = deg.to_radians();
            let dir = (yaw_fwd * rad.cos() + yaw_right * rad.sin()).normalize();
            if let Some(hit) = physics.cast_ray(ray_origin, dir, max_ray, world_groups, None) {
                self.last_obstacle_rays[i] = (ray_origin, hit.point, true);
                obs.push((hit.toi / max_ray).clamp(0.0, 1.0));
            } else {
                self.last_obstacle_rays[i] = (ray_origin, ray_origin + dir * max_ray, false);
                obs.push(1.0);
            }
        }

        // 12-point forward local elevation heightmap (4 forward rows x 3 lateral cols)
        let mut p_idx = 0usize;
        for &fwd_d in &HEIGHTMAP_FWD_DISTS {
            for &lat_d in &HEIGHTMAP_LAT_OFFS {
                let offset = yaw_fwd * fwd_d + yaw_right * lat_d;
                let probe_top = Vec3::new(c_pos.x + offset.x, c_pos.y + 3.5, c_pos.z + offset.z);
                if let Some(hit) = physics.cast_ray(probe_top, Vec3::NEG_Y, 9.0, world_groups, None)
                {
                    self.last_height_probes[p_idx] =
                        (Vec3::new(probe_top.x, c_pos.y, probe_top.z), hit.point);
                    obs.push(((hit.point.y - c_pos.y) / 2.5).clamp(-1.0, 1.0));
                } else {
                    self.last_height_probes[p_idx] = (
                        Vec3::new(probe_top.x, c_pos.y, probe_top.z),
                        Vec3::new(probe_top.x, c_pos.y - 2.5, probe_top.z),
                    );
                    obs.push(-1.0);
                }
                p_idx += 1;
            }
        }

        for leg in &self.legs {
            obs.push(leg.integrity());
        }

        obs.push(self.gait_phase.sin());
        obs.push(self.gait_phase.cos());

        let aggro = (self.aggro_timer / 1.5).clamp(0.0, 1.0);
        obs.extend_from_slice(&[
            self.recent_hit_local.x * aggro,
            self.recent_hit_local.y * aggro,
            self.recent_hit_local.z * aggro,
        ]);

        // 81..85: Biological animal seeking & 3D climb sense
        let center_clear = (obs[55] + obs[56] + obs[57]) / 3.0;
        let front_open_delta = ((center_clear - self.prev_front_clear) * 3.5).clamp(-1.0, 1.0);
        self.prev_front_clear = self.prev_front_clear * 0.75 + center_clear * 0.25;
        self.last_front_open_delta = front_open_delta;

        let horiz_spd = Vec3::new(c_linvel.x, 0.0, c_linvel.z).length();
        let ctrl_dt = SIM_DT * HOUND_ACTION_REPEAT as f32;
        if cmd.desired_speed > 0.15 && dist > 2.6 && (horiz_spd < 0.60 || center_clear < 0.16) {
            self.stuck_level = (self.stuck_level + ctrl_dt / 1.4).min(1.0);
        } else {
            self.stuck_level = (self.stuck_level - ctrl_dt * 1.4).max(0.0);
        }

        let yaw_norm = (local_ang.y * 2.0).clamp(-1.0, 1.0);
        self.scan_turn_mem = self.scan_turn_mem * 0.78 + yaw_norm * 0.22;

        let target_elev_diff = ((target_pos.y - c_pos.y) / 4.0).clamp(-1.0, 1.0);
        obs.extend_from_slice(&[
            self.stuck_level,
            self.scan_turn_mem,
            front_open_delta,
            target_elev_diff,
        ]);

        debug_assert_eq!(obs.len(), HOUND_OBS_DIM);
        obs
    }

    /// Apply 12-DOF neural actions with clean Patrol-stand blending (zero RL reward dilution!).
    /// Only blends toward calm neutral standing (`[0.0; 12]`) when explicitly holding in Patrol
    /// while fully upright with all 4 legs intact; any stumble, leg loss, or combat runs 100% raw RL!
    pub fn apply_action_with_command(
        &mut self,
        physics: &mut PhysicsWorld,
        action: &[f32],
        cmd: LocomotionCommand,
    ) {
        let (_, c_rot, _, _) = self.chassis_state(physics);
        let up_y = (c_rot * Vec3::Y).y;
        let fully_stable_4leg =
            self.intact_leg_count() == 4 && up_y > 0.80 && self.aggro_timer <= 0.05;

        if fully_stable_4leg && cmd.desired_speed < 0.08 {
            // Statue-still planted neutral stance during Patrol pauses!
            let calm = [0.0_f32; HOUND_ACT_DIM];
            self.apply_action(physics, &calm);
        } else if fully_stable_4leg && cmd.desired_speed < 0.65 {
            // Slightly calmer stride amplitude during Patrol / Investigate
            let scale = (0.58 + 0.42 * (cmd.desired_speed / 0.65)).clamp(0.58, 1.0);
            let mut scaled = [0.0_f32; HOUND_ACT_DIM];
            for i in 0..HOUND_ACT_DIM {
                scaled[i] = action[i] * scale;
            }
            self.apply_action(physics, &scaled);
        } else {
            self.apply_action(physics, action);
        }
    }

    /// Render F3 vision rays, FOV cone, tactical waypoint, last-known target, and pack links.
    pub fn debug_lines_with_brain(
        &self,
        physics: &PhysicsWorld,
        brain: &HoundBrain,
        packmate_positions: &[Vec3],
        out: &mut Vec<DebugLine>,
    ) {
        let (c_pos, c_rot, _, _) = self.chassis_state(physics);
        self.debug_lines(physics, brain.current_cmd.waypoint, out);

        // Draw horizontal vision FOV cone edges (10m indicator)
        let fwd_world = c_rot * Vec3::NEG_Z;
        let yaw_fwd = Vec3::new(fwd_world.x, 0.0, fwd_world.z).normalize_or_zero();
        let yaw_fwd = if yaw_fwd.length_squared() < 1e-4 {
            Vec3::NEG_Z
        } else {
            yaw_fwd
        };
        let yaw_right = Vec3::new(-yaw_fwd.z, 0.0, yaw_fwd.x);
        let fov = brain.perception_cfg.fov_half_angle_rad;
        let cone_col = match brain.mode {
            BehaviorMode::Patrol { .. } => [0.20, 0.80, 0.85],
            BehaviorMode::Investigate { .. } => [1.0, 0.88, 0.20],
            BehaviorMode::Combat => [1.0, 0.18, 0.12],
            BehaviorMode::Search { .. } => [1.0, 0.52, 0.10],
        };
        let visor = c_pos + Vec3::Y * 0.25;
        for sign in [-1.0_f32, 1.0_f32] {
            let edge_dir = (yaw_fwd * fov.cos() + yaw_right * (sign * fov.sin())).normalize();
            out.push(DebugLine {
                start: visor,
                end: visor + edge_dir * 12.0,
                color: cone_col,
            });
        }

        // Draw last known player belief when searching or investigating
        if brain.belief.has_known_target && !brain.belief.has_los {
            let lp = brain.belief.last_seen_pos;
            out.push(DebugLine {
                start: lp,
                end: lp + Vec3::Y * 2.2,
                color: [1.0, 0.55, 0.12],
            });
        }

        // Draw subtle packmate comms links within pack_comms_radius
        for &mp in packmate_positions {
            if mp.distance(c_pos) <= brain.perception_cfg.pack_comms_radius {
                out.push(DebugLine {
                    start: c_pos + Vec3::Y * 0.45,
                    end: mp + Vec3::Y * 0.45,
                    color: [0.35, 0.55, 1.0],
                });
            }
        }
    }
    /// Snapshot VFX telemetry for dynamic lighting (visor pool, firelight) and damage particles
    /// (rising smoke, burning chassis flames, sparking severed sockets, footstep dust).
    pub fn vfx_state(&self, physics: &PhysicsWorld) -> HoundVfxState {
        let (c_pos, c_rot, c_vel, _) = self.chassis_state(physics);
        let alive = !self.is_dead();
        let charging = alive && (c_vel.length() > 2.5 || self.aggro_timer > 0.1);

        let visor_color = if !alive {
            [0.12, 0.04, 0.04]
        } else if self.aggro_timer > 0.1 {
            [1.0, 0.45, 0.15]
        } else {
            match self.behavior_mode_code {
                1 => [0.18, 0.85, 0.88],
                2 => [1.0, 0.86, 0.14],
                3 => [1.0, 0.48, 0.06],
                _ => [1.0, 0.16, 0.08],
            }
        };
        let visor_intensity = if !alive {
            0.0
        } else if charging || self.behavior_mode_code == 0 {
            1.65
        } else {
            0.95
        };

        let mut severed_sockets = [None; 4];
        let mut grounded_feet = [None; 4];
        for (i, leg) in self.legs.iter().enumerate() {
            if leg.severed {
                severed_sockets[i] = Some(c_pos + c_rot * leg.spec.offset);
            } else if self.foot_contacts[i] > 0.5 {
                let (s_pos, s_rot) = physics.body_pose(leg.shin_body);
                let paw = s_pos + s_rot * Vec3::new(0.0, 0.0, -(LEG_SHIN_HALF + LEG_SHIN_RADIUS));
                grounded_feet[i] = Some(paw);
            }
        }

        HoundVfxState {
            chassis_pos: c_pos,
            chassis_vel: c_vel,
            visor_pos: c_pos + c_rot * Vec3::new(0.0, 0.02, -0.58),
            visor_dir: (c_rot * Vec3::NEG_Z).normalize_or_zero(),
            visor_color,
            visor_intensity,
            hp_frac: (self.hp / self.max_hp).clamp(0.0, 1.0),
            alive,
            severed_sockets,
            grounded_feet,
        }
    }
}

impl AgentBody for HoundRig {
    fn obs_dim(&self) -> usize {
        HOUND_OBS_DIM
    }

    fn action_dim(&self) -> usize {
        HOUND_ACT_DIM
    }

    fn observe(&mut self, physics: &PhysicsWorld, target_pos: Vec3) -> Vec<f32> {
        self.observe_with_command(physics, LocomotionCommand::full_sprint(target_pos))
    }

    fn apply_action(&mut self, physics: &mut PhysicsWorld, action: &[f32]) {
        debug_assert_eq!(action.len(), HOUND_ACT_DIM);

        for i in 0..HOUND_ACT_DIM {
            let cmd = action[i].clamp(-1.0, 1.0);
            self.prev_action[i] = self.prev_action[i] * 0.20 + cmd * 0.80;
        }

        let alive_mult = if self.is_dead() { 0.02 } else { 1.0 };

        for (leg_idx, leg) in self.legs.iter().enumerate() {
            if leg.severed {
                continue;
            }
            let base = leg_idx * 3;
            let strength = leg.motor_strength_factor() * alive_mult;

            let target_roll = self.prev_action[base] * HIP_ROLL_LIMIT;
            let target_pitch = self.prev_action[base + 1] * HIP_PITCH_LIMIT;
            let target_knee = self.prev_action[base + 2] * KNEE_PITCH_LIMIT;

            if let Some(jh) = leg.hip_joint {
                if let Some(j) = physics.impulse_joint_set.get_mut(jh, true) {
                    j.data.set_motor_position(
                        JointAxis::AngY,
                        target_roll,
                        HIP_ROLL_STIFFNESS * strength,
                        HIP_ROLL_DAMPING * strength.max(0.25),
                    );
                    j.data
                        .set_motor_max_force(JointAxis::AngY, HIP_ROLL_MAX_FORCE * strength);

                    j.data.set_motor_position(
                        JointAxis::AngX,
                        target_pitch,
                        HIP_PITCH_STIFFNESS * strength,
                        HIP_PITCH_DAMPING * strength.max(0.25),
                    );
                    j.data
                        .set_motor_max_force(JointAxis::AngX, HIP_PITCH_MAX_FORCE * strength);
                }
            }
            if let Some(j) = physics.impulse_joint_set.get_mut(leg.knee_joint, true) {
                j.data.set_motor_position(
                    JointAxis::AngX,
                    target_knee,
                    KNEE_STIFFNESS * strength,
                    KNEE_DAMPING * strength.max(0.25),
                );
                j.data
                    .set_motor_max_force(JointAxis::AngX, KNEE_MAX_FORCE * strength);
            }
        }
    }

    fn apply_bullet_hit(
        &mut self,
        physics: &mut PhysicsWorld,
        collider: ColliderHandle,
        hit_point: Vec3,
        impulse: Vec3,
        damage: f32,
    ) -> BulletHitOutcome {
        let was_dead = self.is_dead();
        let (_, c_rot) = physics.body_pose(self.chassis_body);
        let hit_dir_local = c_rot.inverse() * (-impulse.normalize_or_zero());

        if collider == self.chassis_col || collider == self.spine_col {
            self.hp = (self.hp - damage).max(0.0);
            self.hit_flash = 1.0;
            self.aggro_timer = 1.5;
            self.recent_hit_local = hit_dir_local;
            physics.apply_impulse_at_point(self.chassis_body, impulse, hit_point);
            return BulletHitOutcome {
                hit: true,
                severed_leg_pos: None,
                killed: !was_dead && self.is_dead(),
            };
        }

        let mut hit_leg_idx = None;
        let mut hit_body = None;
        for (idx, leg) in self.legs.iter().enumerate() {
            if collider == leg.femur_col {
                hit_leg_idx = Some(idx);
                hit_body = Some(leg.femur_body);
                break;
            } else if collider == leg.shin_col {
                hit_leg_idx = Some(idx);
                hit_body = Some(leg.shin_body);
                break;
            }
        }

        if let (Some(idx), Some(tb)) = (hit_leg_idx, hit_body) {
            let already_severed = self.legs[idx].severed;
            self.legs[idx].hit_flash = 1.0;
            if already_severed {
                physics.apply_impulse_at_point(tb, impulse * 0.5, hit_point);
                return BulletHitOutcome {
                    hit: true,
                    severed_leg_pos: None,
                    killed: false,
                };
            }

            self.legs[idx].hp = (self.legs[idx].hp - damage * 1.15).max(0.0);
            self.hp = (self.hp - damage * 0.45).max(0.0);
            self.aggro_timer = 1.5;
            self.recent_hit_local = hit_dir_local;
            physics.apply_impulse_at_point(tb, impulse * 0.6, hit_point);
            physics.apply_impulse_at_point(self.chassis_body, impulse * 0.55, hit_point);

            let severed_pos = if self.legs[idx].hp <= 0.0 {
                self.sever_leg(physics, idx, impulse)
            } else {
                None
            };

            return BulletHitOutcome {
                hit: true,
                severed_leg_pos: severed_pos,
                killed: !was_dead && self.is_dead(),
            };
        }

        BulletHitOutcome::default()
    }

    fn is_dead(&self) -> bool {
        self.hp <= 0.0
    }

    fn chassis_pos(&self, physics: &PhysicsWorld) -> Vec3 {
        physics.body_pose(self.chassis_body).0
    }

    fn render_parts(&self, physics: &PhysicsWorld, out: &mut Vec<RenderPart>) {
        let (c_pos, c_rot, c_vel, _) = self.chassis_state(physics);
        let dead = self.is_dead();
        let charging = !dead && (c_vel.length() > 2.5 || self.aggro_timer > 0.1);
        let dmg = 1.0 - (self.hp / self.max_hp).clamp(0.0, 1.0);
        // Darken & roughen armor slightly as the Hound gets scorched/damaged
        let scorch = (dmg * 0.42).clamp(0.0, 0.42);

        let base_col = if dead {
            [0.12, 0.12, 0.13]
        } else if self.hit_flash > 0.1 {
            [0.98, 0.58, 0.25]
        } else {
            let s = 1.0 - scorch;
            [0.24 * s, 0.26 * s, 0.29 * s]
        };
        out.push(RenderPart {
            position: c_pos,
            rotation: c_rot,
            shape: PartShape::Box(Vec3::new(0.38, 0.17, 0.56)),
            color: base_col,
            emissive: self.hit_flash * 0.7,
            metallic: if dead { 0.35 } else { 0.76 - scorch * 0.4 },
            roughness: if dead { 0.72 } else { 0.34 + scorch * 0.45 },
        });

        // Rounded industrial amber dorsal spine
        out.push(RenderPart {
            position: c_pos + c_rot * Vec3::new(0.0, 0.18, 0.0),
            rotation: c_rot,
            shape: PartShape::CapsuleZ(0.36, 0.17),
            color: if dead {
                [0.20, 0.16, 0.12]
            } else {
                let s = 1.0 - scorch * 0.7;
                [0.82 * s, 0.46 * s, 0.12 * s]
            },
            emissive: 0.0,
            metallic: if dead { 0.30 } else { 0.58 },
            roughness: if dead { 0.70 } else { 0.40 + scorch * 0.35 },
        });

        // Glowing scanner Visor (-Z front), color-coded by BehaviorMode for instant player readability!
        let eye_col = if dead {
            [0.12, 0.04, 0.04]
        } else if self.aggro_timer > 0.1 {
            [1.0, 0.45, 0.15]
        } else {
            match self.behavior_mode_code {
                1 => [0.18, 0.85, 0.88], // Patrol: cool cyan-teal scanner
                2 => [1.0, 0.86, 0.14],  // Investigate: alert yellow
                3 => [1.0, 0.48, 0.06],  // Search: pulsing orange
                _ => [1.0, 0.14, 0.06],  // Combat: fierce crimson
            }
        };
        out.push(RenderPart {
            position: c_pos + c_rot * Vec3::new(0.0, 0.02, -0.56),
            rotation: c_rot,
            shape: PartShape::Box(Vec3::new(0.28, 0.088, 0.06)),
            color: eye_col,
            emissive: if dead {
                0.0
            } else if charging {
                2.4
            } else {
                1.4
            },
            metallic: 0.15,
            roughness: 0.14,
        });

        // Twin hound sensor "ears"
        for side in [-1.0_f32, 1.0_f32] {
            let ear_rot = c_rot * Quat::from_euler(EulerRot::YXZ, 0.0, -0.25, side * -0.22);
            out.push(RenderPart {
                position: c_pos + c_rot * Vec3::new(side * 0.25, 0.30, -0.34),
                rotation: ear_rot,
                shape: PartShape::Box(Vec3::new(0.042, 0.14, 0.055)),
                color: [0.19, 0.20, 0.23],
                emissive: 0.0,
                metallic: 0.78,
                roughness: 0.32,
            });
        }

        // 4 Articulated Legs + Sparking Severed Sockets
        for leg in &self.legs {
            let severed = leg.severed;
            let hip_pos = c_pos + c_rot * leg.spec.offset;
            out.push(RenderPart {
                position: hip_pos,
                rotation: c_rot,
                shape: PartShape::Box(Vec3::splat(0.11)),
                color: if severed {
                    [1.0, 0.30, 0.06]
                } else if leg.hit_flash > 0.1 {
                    [1.0, 0.68, 0.2]
                } else {
                    [0.88, 0.38, 0.10]
                },
                emissive: if dead {
                    0.0
                } else if severed {
                    1.25
                } else if leg.hit_flash > 0.1 {
                    0.9
                } else {
                    0.22
                },
                metallic: 0.68,
                roughness: 0.36,
            });

            let (f_pos, f_rot) = physics.body_pose(leg.femur_body);
            let (s_pos, s_rot) = physics.body_pose(leg.shin_body);

            let femur_col = if severed {
                [0.18, 0.16, 0.16]
            } else if leg.hit_flash > 0.1 {
                [0.98, 0.52, 0.20]
            } else {
                [0.34, 0.36, 0.40]
            };
            out.push(RenderPart {
                position: f_pos,
                rotation: f_rot,
                shape: PartShape::CapsuleZ(LEG_FEMUR_HALF, LEG_FEMUR_RADIUS),
                color: femur_col,
                emissive: leg.hit_flash * 0.6,
                metallic: 0.82,
                roughness: 0.30,
            });

            let knee_pos = f_pos + f_rot * Vec3::new(0.0, 0.0, -LEG_FEMUR_HALF);
            out.push(RenderPart {
                position: knee_pos,
                rotation: f_rot,
                shape: PartShape::Box(Vec3::splat(0.095)),
                color: if severed {
                    [0.20, 0.14, 0.12]
                } else {
                    [0.88, 0.38, 0.10]
                },
                emissive: if severed || dead { 0.0 } else { 0.25 },
                metallic: 0.72,
                roughness: 0.34,
            });

            out.push(RenderPart {
                position: s_pos,
                rotation: s_rot,
                shape: PartShape::CapsuleZ(LEG_SHIN_HALF, LEG_SHIN_RADIUS),
                color: if severed {
                    [0.15, 0.14, 0.14]
                } else {
                    [0.22, 0.23, 0.26]
                },
                emissive: leg.hit_flash * 0.5,
                metallic: 0.80,
                roughness: 0.32,
            });
        }
    }

    fn debug_lines(&self, physics: &PhysicsWorld, target_pos: Vec3, out: &mut Vec<DebugLine>) {
        let c_pos = self.chassis_pos(physics);

        out.push(DebugLine {
            start: c_pos + Vec3::Y * 0.35,
            end: target_pos + Vec3::Y * 0.6,
            color: [0.15, 0.92, 1.0],
        });

        for &(start, end, hit) in &self.last_obstacle_rays {
            out.push(DebugLine {
                start,
                end,
                color: if hit {
                    [1.0, 0.25, 0.15]
                } else {
                    [0.2, 0.85, 0.35]
                },
            });
        }

        for &(top, bot) in &self.last_height_probes {
            out.push(DebugLine {
                start: top,
                end: bot,
                color: [1.0, 0.72, 0.18],
            });
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpawnOrientation {
    Upright,
    DroppedOnBack,
    DroppedOnSide,
    AirDropTumble,
}

#[derive(Clone, Copy, Debug)]
pub struct CurriculumParams {
    pub stage: u32,
    pub terrain_roughness: f32,
    pub structures_per_chunk: usize,
    pub enable_parkour_landmarks: bool,
    pub target_speed: f32,
    pub poke_probability: f32,
    pub sever_leg_prob: f32,
    pub random_orient_prob: f32,
}

impl CurriculumParams {
    pub fn for_stage(stage: u32) -> Self {
        match stage {
            // Stage 0: Flat omnidirectional sprint & sharp turning FIRST -> tall athletic 3.5+ m/s stride!
            0 => Self {
                stage: 0,
                terrain_roughness: 0.0,
                structures_per_chunk: 0,
                enable_parkour_landmarks: false,
                target_speed: 0.0,
                poke_probability: 0.0,
                sever_leg_prob: 0.0,
                random_orient_prob: 0.0,
            },
            // Stage 1: Rocky slopes + small buildings + stepped ledges + moving prey (pure upright parkour!)
            1 => Self {
                stage: 1,
                terrain_roughness: 0.65,
                structures_per_chunk: 4,
                enable_parkour_landmarks: true,
                target_speed: 2.2,
                poke_probability: 0.004,
                sever_leg_prob: 0.0,
                random_orient_prob: 0.0,
            },
            // Stage 2: Introduce battle-damage 3-leg drills (25%) & back/side/air-drop kip-ups (25%)!
            2 => Self {
                stage: 2,
                terrain_roughness: 0.85,
                structures_per_chunk: 5,
                enable_parkour_landmarks: true,
                target_speed: 3.2,
                poke_probability: 0.010,
                sever_leg_prob: 0.25,
                random_orient_prob: 0.25,
            },
            // Stage 3: Full brutal wasteland apex predator + buildings + agile prey + 32% air-drops + 32% 3-leg!
            _ => Self {
                stage: 3,
                terrain_roughness: 1.0,
                structures_per_chunk: 6,
                enable_parkour_landmarks: true,
                target_speed: 4.2,
                poke_probability: 0.015,
                sever_leg_prob: 0.32,
                random_orient_prob: 0.32,
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EnvStepResult {
    pub reward: f32,
    pub done: bool,
    pub upright: bool,
    pub recovered_flip: bool,
    pub vel_toward: f32,
    pub dist_closed: f32,
    pub targets_reached: u32,
}

pub struct HoundEnv {
    pub physics: PhysicsWorld,
    pub world: ProceduralWorld,
    pub hound: HoundRig,
    pub target_pos: Vec3,
    target_vel: Vec3,
    pub cmd_desired_speed: f32,
    cmd_steps_left: usize,
    fixed_command: bool,
    pub step_count: usize,
    pub max_steps: usize,
    fallen_steps: usize,
    is_recovery_episode: bool,
    was_knocked_down: bool,
    prev_up_y: f32,
    prev_clearance: f32,
    prev_ground_y: f32,
    mid_ep_sever_step: Option<usize>,
    pub curriculum: CurriculumParams,
    rng: StdRng,
    episode_idx: u64,
    pub episode_return: f32,
    pub episode_upright_steps: usize,
    pub episode_dist_closed: f32,
    pub episode_vel_sum: f32,
    pub episode_targets_reached: u32,
    pub episode_flips_recovered: u32,
}

impl HoundEnv {
    pub fn new(seed: u64, curriculum: CurriculumParams) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let world_seed = rng.next_u32();
        let mut physics = PhysicsWorld::new();
        let cfg = WorldConfig::training_patch(
            world_seed,
            curriculum.terrain_roughness,
            curriculum.structures_per_chunk,
            curriculum.enable_parkour_landmarks,
        );
        let world = ProceduralWorld::generate(cfg, &mut physics);
        let spawn_y = world.sampler.height_at(0.0, 0.0) + 1.15;
        let hound = HoundRig::spawn(&mut physics, Vec3::new(0.0, spawn_y, 0.0), 0.0);

        let mut env = Self {
            physics,
            world,
            hound,
            target_pos: Vec3::new(0.0, spawn_y, -14.0),
            target_vel: Vec3::ZERO,
            cmd_desired_speed: 1.0,
            cmd_steps_left: 95,
            fixed_command: false,
            step_count: 0,
            max_steps: 250,
            fallen_steps: 0,
            is_recovery_episode: false,
            was_knocked_down: false,
            prev_up_y: 1.0,
            prev_clearance: 0.90,
            prev_ground_y: spawn_y - 1.15,
            mid_ep_sever_step: None,
            curriculum,
            rng,
            episode_idx: 0,
            episode_return: 0.0,
            episode_upright_steps: 0,
            episode_dist_closed: 0.0,
            episode_vel_sum: 0.0,
            episode_targets_reached: 0,
            episode_flips_recovered: 0,
        };
        env.spawn_random_target();
        env
    }

    /// Lock a specific locomotion speed command for deterministic evaluation drills.
    pub fn set_fixed_command(&mut self, desired_speed: f32) {
        self.cmd_desired_speed = desired_speed.clamp(0.0, 1.0);
        self.fixed_command = true;
    }

    pub fn current_command(&self) -> LocomotionCommand {
        LocomotionCommand {
            waypoint: self.target_pos,
            desired_speed: self.cmd_desired_speed,
        }
    }

    fn sample_command_regime(&mut self) {
        // Pure 85-D apex motor control: Layer 1 always trains at full 1.0 athletic drive
        // (Patrol calmness & standing pauses are handled cleanly without diluting motor RL!).
        self.cmd_desired_speed = 1.0;
        self.cmd_steps_left = 250;
    }

    fn spawn_random_target(&mut self) {
        let (c_pos, c_rot, _, _) = self.hound.chassis_state(&self.physics);

        if self.curriculum.stage >= 1
            && !self.world.landmarks.is_empty()
            && self.rng.gen_range(0.0_f32..1.0_f32) < 0.35
        {
            let lm = self.world.landmarks[self.rng.gen_range(0..self.world.landmarks.len())];
            if lm.pos.distance(c_pos) > 4.0 {
                self.target_pos = lm.pos;
                self.target_vel = Vec3::ZERO;
                return;
            }
        }

        let dir = if self.curriculum.stage == 0 && self.rng.gen_bool(0.50) {
            let fwd = c_rot * Vec3::NEG_Z;
            let base_yaw = (-fwd.x).atan2(-fwd.z);
            let offset = self.rng.gen_range(-0.60_f32..0.60_f32);
            let ang = base_yaw + offset;
            Vec3::new(-ang.sin(), 0.0, -ang.cos())
        } else {
            let ang = self.rng.gen_range(0.0..std::f32::consts::TAU);
            Vec3::new(ang.cos(), 0.0, ang.sin())
        };
        let dist = self.rng.gen_range(12.0..22.0);
        let half = self.world.config.half_extent() - 8.0;
        let tx = (c_pos.x + dir.x * dist).clamp(-half, half);
        let tz = (c_pos.z + dir.z * dist).clamp(-half, half);
        let ty = self.world.sampler.height_at(tx, tz) + 0.9;
        self.target_pos = Vec3::new(tx, ty, tz);

        if self.curriculum.target_speed > 0.01 {
            let v_ang = self.rng.gen_range(0.0..std::f32::consts::TAU);
            self.target_vel =
                Vec3::new(v_ang.cos(), 0.0, v_ang.sin()) * self.curriculum.target_speed;
        } else {
            self.target_vel = Vec3::ZERO;
        }
    }

    pub fn reset(&mut self, curriculum: CurriculumParams) -> Vec<f32> {
        let orient = if curriculum.random_orient_prob > 0.0
            && self.rng.gen_range(0.0_f32..1.0_f32) < curriculum.random_orient_prob
        {
            match self.rng.gen_range(0..3) {
                0 => SpawnOrientation::DroppedOnBack,
                1 => SpawnOrientation::DroppedOnSide,
                _ => SpawnOrientation::AirDropTumble,
            }
        } else {
            SpawnOrientation::Upright
        };
        self.reset_with_orientation(curriculum, orient, None)
    }

    pub fn reset_with_orientation(
        &mut self,
        curriculum: CurriculumParams,
        orient: SpawnOrientation,
        force_sever_leg: Option<usize>,
    ) -> Vec<f32> {
        let stage_changed = curriculum.stage != self.curriculum.stage;
        self.curriculum = curriculum;
        self.episode_idx += 1;

        if stage_changed || self.episode_idx % 6 == 0 {
            self.physics = PhysicsWorld::new();
            let world_seed = self.rng.next_u32();
            let cfg = WorldConfig::training_patch(
                world_seed,
                curriculum.terrain_roughness,
                curriculum.structures_per_chunk,
                curriculum.enable_parkour_landmarks,
            );
            self.world = ProceduralWorld::generate(cfg, &mut self.physics);
        } else {
            self.hound.remove_from_physics(&mut self.physics);
        }

        let sx = self.rng.gen_range(-8.0..8.0);
        let sz = self.rng.gen_range(-8.0..8.0);
        let ground_y = self.world.sampler.height_at(sx, sz);
        let yaw = self.rng.gen_range(0.0..std::f32::consts::TAU);

        let (spawn_pos, spawn_rot, spawn_angvel, is_recovery) = match orient {
            SpawnOrientation::Upright => (
                Vec3::new(sx, ground_y + 1.15, sz),
                Quat::from_rotation_y(yaw),
                Vec3::ZERO,
                false,
            ),
            SpawnOrientation::DroppedOnBack => {
                let roll = std::f32::consts::PI + self.rng.gen_range(-0.42..0.42);
                let pitch = self.rng.gen_range(-0.30..0.30);
                (
                    Vec3::new(sx, ground_y + self.rng.gen_range(0.85..1.55), sz),
                    Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll),
                    Vec3::new(
                        self.rng.gen_range(-1.5..1.5),
                        self.rng.gen_range(-1.5..1.5),
                        self.rng.gen_range(-2.0..2.0),
                    ),
                    true,
                )
            }
            SpawnOrientation::DroppedOnSide => {
                let side = if self.rng.gen_bool(0.5) { 1.0 } else { -1.0 };
                let roll = side * (std::f32::consts::FRAC_PI_2 + self.rng.gen_range(-0.32..0.32));
                let pitch = self.rng.gen_range(-0.28..0.28);
                (
                    Vec3::new(sx, ground_y + self.rng.gen_range(0.85..1.45), sz),
                    Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll),
                    Vec3::new(
                        self.rng.gen_range(-1.2..1.2),
                        0.0,
                        self.rng.gen_range(-1.8..1.8),
                    ),
                    true,
                )
            }
            SpawnOrientation::AirDropTumble => {
                let roll = self.rng.gen_range(0.0..std::f32::consts::TAU);
                let pitch = self.rng.gen_range(-1.2..1.2);
                (
                    Vec3::new(sx, ground_y + self.rng.gen_range(1.7..3.1), sz),
                    Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll),
                    Vec3::new(
                        self.rng.gen_range(-3.0..3.0),
                        self.rng.gen_range(-2.5..2.5),
                        self.rng.gen_range(-3.5..3.5),
                    ),
                    true,
                )
            }
        };

        self.hound =
            HoundRig::spawn_oriented(&mut self.physics, spawn_pos, spawn_rot, spawn_angvel);
        self.hound.gait_phase = self.rng.gen_range(0.0..std::f32::consts::TAU);

        if !is_recovery {
            for _ in 0..4 {
                self.physics.step();
            }
        }

        self.mid_ep_sever_step = None;
        if let Some(leg_idx) = force_sever_leg {
            self.hound.sever_leg(&mut self.physics, leg_idx, Vec3::ZERO);
        } else if self.curriculum.sever_leg_prob > 0.0
            && self.rng.gen_range(0.0_f32..1.0_f32) < self.curriculum.sever_leg_prob
        {
            if self.rng.gen_bool(0.60) {
                let idx = self.rng.gen_range(0..4);
                self.hound.sever_leg(&mut self.physics, idx, Vec3::ZERO);
            } else {
                self.mid_ep_sever_step = Some(self.rng.gen_range(25..135));
            }
        }

        let (c_pos, c_rot, _, _) = self.hound.chassis_state(&self.physics);
        let init_up = (c_rot * Vec3::Y).y;
        let init_ground = self.hound.ground_height_under_chassis(&self.physics);
        let init_clr = c_pos.y - init_ground;

        self.step_count = 0;
        self.fallen_steps = 0;
        self.is_recovery_episode = is_recovery;
        self.was_knocked_down = is_recovery;
        self.prev_up_y = init_up;
        self.prev_clearance = init_clr;
        self.prev_ground_y = init_ground;
        self.episode_return = 0.0;
        self.episode_upright_steps = 0;
        self.episode_dist_closed = 0.0;
        self.episode_vel_sum = 0.0;
        self.episode_targets_reached = 0;
        self.episode_flips_recovered = 0;
        self.spawn_random_target();
        self.sample_command_regime();
        self.hound
            .observe_with_command(&self.physics, self.current_command())
    }

    pub fn step(&mut self, action: &[f32]) -> (Vec<f32>, EnvStepResult) {
        let prev_act = self.hound.prev_action;
        let prev_c_pos = self.hound.chassis_pos(&self.physics);
        self.hound.apply_action(&mut self.physics, action);

        if self.mid_ep_sever_step == Some(self.step_count) {
            let idx = self.rng.gen_range(0..4);
            let dir = Vec3::new(
                self.rng.gen_range(-1.0..1.0),
                0.35,
                self.rng.gen_range(-1.0..1.0),
            )
            .normalize_or_zero();
            self.hound.sever_leg(&mut self.physics, idx, dir * 18.0);
            // Mark knocked down if leg blast tips it over so it gets the full self-righting reward!
            self.was_knocked_down = true;
        }

        if self.curriculum.poke_probability > 0.0
            && self.rng.gen_range(0.0_f32..1.0_f32) < self.curriculum.poke_probability
        {
            let dir = Vec3::new(
                self.rng.gen_range(-1.0..1.0),
                self.rng.gen_range(0.1..0.45),
                self.rng.gen_range(-1.0..1.0),
            )
            .normalize_or_zero();
            let (c_pos, c_rot) = self.physics.body_pose(self.hound.chassis_body);
            let offset = Vec3::new(
                self.rng.gen_range(-0.35..0.35),
                self.rng.gen_range(-0.1..0.15),
                self.rng.gen_range(-0.35..0.35),
            );
            let impulse = dir * self.rng.gen_range(12.0..24.0);
            self.physics
                .apply_impulse_at_point(self.hound.chassis_body, impulse, c_pos + offset);
            self.hound.aggro_timer = 1.5;
            self.hound.recent_hit_local = c_rot.inverse() * (-dir);
        }

        let ctrl_dt = SIM_DT * HOUND_ACTION_REPEAT as f32;
        for _ in 0..HOUND_ACTION_REPEAT {
            self.physics.step();
        }
        self.hound.advance_timers(ctrl_dt);
        self.step_count += 1;

        if self.target_vel.length_squared() > 1e-4 {
            let half = self.world.config.half_extent() - 8.0;
            self.target_pos.x += self.target_vel.x * ctrl_dt;
            self.target_pos.z += self.target_vel.z * ctrl_dt;
            if self.target_pos.x.abs() > half {
                self.target_vel.x = -self.target_vel.x;
                self.target_pos.x = self.target_pos.x.clamp(-half, half);
            }
            if self.target_pos.z.abs() > half {
                self.target_vel.z = -self.target_vel.z;
                self.target_pos.z = self.target_pos.z.clamp(-half, half);
            }
            self.target_pos.y = self
                .world
                .sampler
                .height_at(self.target_pos.x, self.target_pos.z)
                + 0.9;
        }

        if !self.fixed_command {
            if self.hound.intact_leg_count() < 4 || self.was_knocked_down {
                self.cmd_desired_speed = 1.0;
            } else if self.cmd_steps_left == 0 {
                self.sample_command_regime();
            } else {
                self.cmd_steps_left -= 1;
            }
        }

        let cmd = self.current_command();
        let obs = self.hound.observe_with_command(&self.physics, cmd);
        let (c_pos, c_rot, c_vel, c_ang) = self.hound.chassis_state(&self.physics);

        let cmd_spd = cmd.desired_speed;
        let is_hold_cmd = cmd_spd < 0.12;
        let is_sprint_cmd = cmd_spd >= 0.90;
        let target_spd_mps = cmd_spd * 4.6;

        let lg = c_rot.inverse() * Vec3::NEG_Y;
        let up_y = -lg.y;
        let ground_y = self.hound.ground_height_under_chassis(&self.physics);
        let delta_ground_y = ground_y - self.prev_ground_y;
        self.prev_ground_y = ground_y;
        let clearance = c_pos.y - ground_y;
        let upright = up_y > 0.62 && clearance > 0.46;

        if upright {
            self.episode_upright_steps += 1;
            self.fallen_steps = 0;
        } else if up_y < 0.25 || clearance < 0.30 {
            self.fallen_steps += 1;
        }

        // === UNIVERSAL FALL-RECOVERY & ANTI-REWARD-HACK SELF-RIGHTING REWARD ===
        let mut r_self_right = 0.0_f32;
        let mut recovered_flip = false;
        let delta_up = (up_y - self.prev_up_y).clamp(-0.30, 0.40);
        let delta_clr = (clearance - self.prev_clearance).clamp(-0.25, 0.30);
        self.prev_up_y = up_y;
        self.prev_clearance = clearance;

        if self.was_knocked_down {
            r_self_right += 3.5 * delta_up + 2.0 * delta_clr + 0.35 * (up_y + 1.0);
            if up_y > 0.75 && clearance > 0.50 {
                r_self_right += 14.0;
                self.was_knocked_down = false;
                recovered_flip = true;
                self.episode_flips_recovered += 1;
            }
        } else if up_y < 0.62 || clearance < 0.50 {
            // Even normally-spawned or 3-legged Hounds that dip/collapse MUST hoist back up!
            r_self_right += 3.0 * delta_up + 2.5 * delta_clr - 0.75;
        }

        let to_target_xz = Vec3::new(
            self.target_pos.x - c_pos.x,
            0.0,
            self.target_pos.z - c_pos.z,
        );
        let dist = to_target_xz.length();
        let dir_to_target = if dist > 1e-4 {
            to_target_xz / dist
        } else {
            Vec3::NEG_Z
        };
        let side_to_target = Vec3::new(-dir_to_target.z, 0.0, dir_to_target.x);

        let fwd_world = c_rot * Vec3::NEG_Z;
        let fwd_xz = Vec3::new(fwd_world.x, 0.0, fwd_world.z).normalize_or_zero();
        let facing_dot = fwd_xz.dot(dir_to_target);

        let vel_xz = Vec3::new(c_vel.x, 0.0, c_vel.z);
        let horiz_spd = vel_xz.length();
        let vel_toward = vel_xz.dot(dir_to_target);
        let vel_lateral = vel_xz.dot(side_to_target).abs();

        let prev_to_curr_target = Vec3::new(
            self.target_pos.x - prev_c_pos.x,
            0.0,
            self.target_pos.z - prev_c_pos.z,
        )
        .length();
        let delta_dist = (prev_to_curr_target - dist).clamp(-0.5, 0.85);

        let feet_down: f32 = self.hound.foot_contacts.iter().sum();

        // Feet air-time reward -> crisp athletic bounding strides (disabled in Hold mode)
        let mut r_air_time = 0.0_f32;
        for i in 0..4 {
            if self.hound.leg_severed(i) {
                self.hound.foot_air_time[i] = 0.0;
                continue;
            }
            let grounded = self.hound.foot_contacts[i] > 0.5;
            let was_grounded = self.hound.prev_foot_contacts[i] > 0.5;
            if !grounded {
                self.hound.foot_air_time[i] += ctrl_dt;
            } else {
                if !is_hold_cmd
                    && !was_grounded
                    && vel_toward > 0.85 * cmd_spd
                    && upright
                    && up_y > 0.72
                {
                    let t = (self.hound.foot_air_time[i] - 0.07).clamp(0.0, 0.35);
                    r_air_time += 0.65 * cmd_spd * t;
                }
                self.hound.foot_air_time[i] = 0.0;
            }
        }

        let damaged_boost = if self.hound.intact_leg_count() < 4 {
            1.45
        } else {
            1.0
        };

        let center_clear = (obs[55] + obs[56] + obs[57]) / 3.0;
        let wall_blocked =
            !is_hold_cmd && dist > 2.6 && (center_clear < 0.16 || self.hound.stuck_level > 0.35);

        let vel_min = if wall_blocked { -0.25 } else { -2.5 };
        let prog_min = if wall_blocked { -0.08 } else { -0.5 };

        let (r_vel, r_progress, r_facing) = if is_hold_cmd {
            // Planted calm Stand / Hold ground: requires tall upright stance + 3-4 feet planted!
            let planted = upright && up_y > 0.85 && feet_down >= 3.0;
            let ang_sq = c_ang.length_squared().min(8.0);
            let rv = if planted {
                1.40 * (-horiz_spd * horiz_spd / 0.18).exp()
                    - 0.35 * horiz_spd.min(5.0)
                    - 0.08 * ang_sq
            } else if upright {
                -0.35 * horiz_spd.min(5.0) - 0.08 * ang_sq
            } else {
                0.0
            };
            let rf = if upright { 0.35 * facing_dot } else { 0.0 };
            (rv, 0.0, rf)
        } else if is_sprint_cmd {
            let rv = if upright {
                1.15 * damaged_boost * vel_toward.clamp(vel_min, 10.0)
            } else {
                0.15 * vel_toward.clamp(-1.5, 4.0)
            };
            let rp = 4.0 * damaged_boost * delta_dist.clamp(prog_min, 0.85);
            let rf = if wall_blocked {
                0.0
            } else if upright {
                0.42 * facing_dot
            } else {
                0.05 * facing_dot
            };
            (rv, rp, rf)
        } else {
            // Continuous gap-free trot / flank speed tracking (0.30..0.88)
            let spd_err = (vel_toward - target_spd_mps) / 0.95;
            let rv = if upright {
                1.75 * damaged_boost * (-spd_err * spd_err).exp()
                    - 0.22 * (vel_toward - target_spd_mps - 0.55).max(0.0)
            } else {
                0.15 * vel_toward.clamp(-1.5, 3.0)
            };
            let rp = 2.0 * damaged_boost * delta_dist.clamp(prog_min, 0.65);
            let rf = if wall_blocked {
                0.0
            } else if upright {
                0.48 * facing_dot
            } else {
                0.05 * facing_dot
            };
            (rv, rp, rf)
        };

        let r_anti_crab = if upright && !wall_blocked && !is_hold_cmd {
            -0.03 * vel_lateral.min(5.0)
        } else {
            0.0
        };

        // Animal look-around & escape seeking reward when wedged in a room corner / facing a wall:
        let mut r_seek = 0.0_f32;
        if wall_blocked && upright && !self.was_knocked_down {
            let local_yaw_rate = (c_rot.inverse() * c_ang).y.abs();
            let fwd_speed = vel_xz.dot(fwd_xz);
            if center_clear < 0.18 {
                r_seek += 0.45 * (local_yaw_rate.min(2.5) / 2.5);
                r_seek += 0.75 * self.hound.last_front_open_delta.clamp(-0.3, 0.5);
            } else if center_clear > 0.28 {
                r_seek += 0.55 * fwd_speed.clamp(0.0, 3.5);
            }
            if horiz_spd < 0.55 {
                r_seek -= 0.75 * self.hound.stuck_level;
            }
        }

        // 3D Vertical Parkour & Ledge-Climb Reward (only when actively moving toward elevated target!)
        let elev_need = self.target_pos.y - c_pos.y;
        let fwd_step_h = obs[61].max(obs[64]).max(obs[67]);
        let mut r_climb = 0.0_f32;
        if !is_hold_cmd && upright && elev_need > 0.40 && dist < 8.5 {
            r_climb += 2.6 * (c_pos.y - prev_c_pos.y).clamp(-0.15, 0.55);
            if dist < 5.5 {
                r_climb += 0.50 * c_vel.y.clamp(0.0, 6.0);
            }
            if feet_down >= 1.0 && delta_ground_y > 0.15 {
                r_climb += 4.0 * delta_ground_y.clamp(0.0, 1.5);
            }
        }

        // Flat-back tall predatory posture (0.95m clearance ALWAYS!)
        let flat_w = ((up_y - 0.65) / 0.35).clamp(0.0, 1.0);
        let h_err = (clearance - 0.95) / 0.22;
        let r_height = if upright {
            0.40 * flat_w * (-h_err * h_err).exp()
        } else {
            0.0
        };
        let r_flat = if up_y > 0.45 && !self.was_knocked_down {
            -0.95 * (lg.x * lg.x + lg.z * lg.z) - 0.70 * (lg.z - 0.18).max(0.0)
        } else {
            0.0
        };
        let r_over_height = if upright
            && feet_down >= 1.0
            && clearance > 1.32
            && elev_need <= 0.35
            && fwd_step_h < 0.22
        {
            -0.60 * (clearance - 1.32)
        } else {
            0.0
        };
        let cur_a = self.hound.prev_action;
        let roll_sq =
            cur_a[0] * cur_a[0] + cur_a[3] * cur_a[3] + cur_a[6] * cur_a[6] + cur_a[9] * cur_a[9];
        let r_hip_tuck = if up_y > 0.75 && !self.was_knocked_down {
            -0.04 * roll_sq
        } else {
            0.0
        };
        let r_lazy = if !is_hold_cmd
            && upright
            && !self.was_knocked_down
            && !wall_blocked
            && dist > 3.5
            && vel_toward < 0.40 * cmd_spd
        {
            -0.30
        } else {
            0.0
        };
        let r_posture = r_height + r_flat + r_over_height + r_hip_tuck + r_lazy;

        // True 4-feet-airborne predator leap/vault (only in sprint regime!)
        let is_horiz_leap = is_sprint_cmd && dist > 2.0 && dist < 11.0 && vel_toward > 3.2;
        let is_vert_vault =
            !is_hold_cmd && (elev_need > 0.40 || fwd_step_h > 0.28) && c_vel.y > 1.5;
        let r_pounce = if feet_down < 0.5
            && up_y > 0.72
            && lg.z.abs() < 0.55
            && (is_horiz_leap || is_vert_vault)
        {
            0.45
        } else {
            0.0
        };

        let mut da_sq = 0.0_f32;
        for i in 0..HOUND_ACT_DIM {
            let d = self.hound.prev_action[i] - prev_act[i];
            da_sq += d * d;
        }
        let mut jv_sq = 0.0_f32;
        for i in 21..33 {
            jv_sq += obs[i] * obs[i];
        }
        // Strong anti-flail damping during Hold/Stand so legs stay statue-still!
        let r_smooth = if is_hold_cmd {
            -0.18 * (da_sq / HOUND_ACT_DIM as f32) - 0.06 * (jv_sq / HOUND_ACT_DIM as f32)
        } else if !is_sprint_cmd {
            -0.025 * (da_sq / HOUND_ACT_DIM as f32)
        } else {
            -0.012 * (da_sq / HOUND_ACT_DIM as f32)
        };

        let mut reward = r_self_right
            + r_vel
            + r_progress
            + r_facing
            + r_anti_crab
            + r_seek
            + r_climb
            + r_posture
            + r_air_time
            + r_pounce
            + r_smooth;

        let mut reached = 0u32;
        if !is_hold_cmd && dist < 2.4 && (c_pos.y - self.target_pos.y).abs() < 1.05 && up_y > 0.2 {
            reward += if is_sprint_cmd { 18.0 } else { 12.0 };
            reached = 1;
            self.episode_targets_reached += 1;
            self.spawn_random_target();
        }

        let early_crash =
            !self.is_recovery_episode && self.curriculum.stage == 0 && self.fallen_steps >= 12;
        let invalid = !c_pos.is_finite() || c_pos.y < -40.0 || c_pos.length() > 120.0;
        let done = invalid || self.step_count >= self.max_steps || early_crash;
        if invalid || early_crash {
            reward -= 4.0;
        }

        self.episode_return += reward;
        self.episode_dist_closed += delta_dist;
        self.episode_vel_sum += vel_toward;

        (
            obs,
            EnvStepResult {
                reward,
                done,
                upright,
                recovered_flip,
                vel_toward,
                dist_closed: delta_dist,
                targets_reached: reached,
            },
        )
    }
}
