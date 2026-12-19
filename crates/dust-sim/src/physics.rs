use glam::{Quat, Vec3};
use rapier3d::na::{Isometry3, Point3, Quaternion, UnitQuaternion, Vector3};
use rapier3d::prelude::*;

pub const SIM_DT: f32 = 1.0 / 60.0;

// Collision groups so agent limbs never self-collide while hitting terrain, structures, and bullets.
pub const GROUP_TERRAIN: Group = Group::GROUP_1;
pub const GROUP_STRUCTURE: Group = Group::GROUP_2;
pub const GROUP_PLAYER: Group = Group::GROUP_3;
pub const GROUP_AGENT: Group = Group::GROUP_4;

pub const WORLD_SOLID_GROUPS: Group =
    Group::from_bits_truncate(GROUP_TERRAIN.bits() | GROUP_STRUCTURE.bits());

#[inline]
pub fn to_na_vec(v: Vec3) -> Vector3<f32> {
    Vector3::new(v.x, v.y, v.z)
}

#[inline]
pub fn to_na_point(v: Vec3) -> Point3<f32> {
    Point3::new(v.x, v.y, v.z)
}

#[inline]
pub fn from_na_vec(v: &Vector3<f32>) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

#[inline]
pub fn from_na_point(p: &Point3<f32>) -> Vec3 {
    Vec3::new(p.x, p.y, p.z)
}

#[inline]
pub fn to_na_quat(q: Quat) -> UnitQuaternion<f32> {
    UnitQuaternion::new_normalize(Quaternion::new(q.w, q.x, q.y, q.z))
}

#[inline]
pub fn from_na_quat(q: &UnitQuaternion<f32>) -> Quat {
    let c = q.coords;
    Quat::from_xyzw(c.x, c.y, c.z, c.w).normalize()
}

#[inline]
pub fn to_na_iso(pos: Vec3, rot: Quat) -> Isometry3<f32> {
    Isometry3::from_parts(to_na_vec(pos).into(), to_na_quat(rot))
}

#[inline]
pub fn from_na_iso(iso: &Isometry3<f32>) -> (Vec3, Quat) {
    (
        from_na_vec(&iso.translation.vector),
        from_na_quat(&iso.rotation),
    )
}

pub struct RayHit {
    pub collider: ColliderHandle,
    pub rigid_body: Option<RigidBodyHandle>,
    pub toi: f32,
    pub point: Vec3,
    pub normal: Vec3,
}

/// Self-contained Rapier3D physics state.
pub struct PhysicsWorld {
    pub gravity: Vector3<f32>,
    pub integration_parameters: IntegrationParameters,
    pub physics_pipeline: PhysicsPipeline,
    pub island_manager: IslandManager,
    pub broad_phase: DefaultBroadPhase,
    pub narrow_phase: NarrowPhase,
    pub rigid_body_set: RigidBodySet,
    pub collider_set: ColliderSet,
    pub impulse_joint_set: ImpulseJointSet,
    pub multibody_joint_set: MultibodyJointSet,
    pub ccd_solver: CCDSolver,
    pub query_pipeline: QueryPipeline,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

/// Internal Rapier3D substeps per 60Hz game tick (120Hz solver) so high-torque
/// articulated legs never tunnel through thin terrain heightfield triangles.
const PHYSICS_SUBSTEPS: usize = 2;

impl PhysicsWorld {
    pub fn new() -> Self {
        let mut integration_parameters = IntegrationParameters::default();
        integration_parameters.dt = SIM_DT / PHYSICS_SUBSTEPS as f32;
        integration_parameters.num_solver_iterations = std::num::NonZeroUsize::new(8).unwrap();

        Self {
            gravity: vector![0.0, -9.81, 0.0],
            integration_parameters,
            physics_pipeline: PhysicsPipeline::new(),
            island_manager: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            rigid_body_set: RigidBodySet::new(),
            collider_set: ColliderSet::new(),
            impulse_joint_set: ImpulseJointSet::new(),
            multibody_joint_set: MultibodyJointSet::new(),
            ccd_solver: CCDSolver::new(),
            query_pipeline: QueryPipeline::new(),
        }
    }

    pub fn step(&mut self) {
        for sub in 0..PHYSICS_SUBSTEPS {
            let qp = if sub + 1 == PHYSICS_SUBSTEPS {
                Some(&mut self.query_pipeline)
            } else {
                None
            };
            self.physics_pipeline.step(
                &self.gravity,
                &self.integration_parameters,
                &mut self.island_manager,
                &mut self.broad_phase,
                &mut self.narrow_phase,
                &mut self.rigid_body_set,
                &mut self.collider_set,
                &mut self.impulse_joint_set,
                &mut self.multibody_joint_set,
                &mut self.ccd_solver,
                qp,
                &(),
                &(),
            );
        }
    }

    pub fn update_query_pipeline(&mut self) {
        self.query_pipeline.update(&self.collider_set);
    }

    pub fn cast_ray(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_toi: f32,
        groups: InteractionGroups,
        exclude_collider: Option<ColliderHandle>,
    ) -> Option<RayHit> {
        let dir_n = dir.normalize_or_zero();
        if dir_n.length_squared() < 1e-6 {
            return None;
        }
        let ray = Ray::new(to_na_point(origin), to_na_vec(dir_n));
        let mut filter = QueryFilter::default().groups(groups);
        if let Some(ex) = exclude_collider {
            filter = filter.exclude_collider(ex);
        }
        let (handle, hit) = self.query_pipeline.cast_ray_and_get_normal(
            &self.rigid_body_set,
            &self.collider_set,
            &ray,
            max_toi,
            true,
            filter,
        )?;
        let point = origin + dir_n * hit.time_of_impact;
        let rigid_body = self.collider_set.get(handle).and_then(|c| c.parent());
        Some(RayHit {
            collider: handle,
            rigid_body,
            toi: hit.time_of_impact,
            point,
            normal: from_na_vec(&hit.normal),
        })
    }

    pub fn apply_impulse_at_point(&mut self, handle: RigidBodyHandle, impulse: Vec3, point: Vec3) {
        if let Some(rb) = self.rigid_body_set.get_mut(handle) {
            rb.wake_up(true);
            rb.apply_impulse_at_point(to_na_vec(impulse), to_na_point(point), true);
        }
    }

    pub fn body_pose(&self, handle: RigidBodyHandle) -> (Vec3, Quat) {
        if let Some(rb) = self.rigid_body_set.get(handle) {
            from_na_iso(rb.position())
        } else {
            (Vec3::ZERO, Quat::IDENTITY)
        }
    }
}
