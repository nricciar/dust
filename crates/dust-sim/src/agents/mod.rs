pub mod hound;

use glam::{Quat, Vec3};
use rapier3d::prelude::ColliderHandle;

use crate::physics::PhysicsWorld;

#[derive(Clone, Copy, Debug)]
pub enum PartShape {
    Box(Vec3),          // half-extents
    CapsuleZ(f32, f32), // half_length along local Z, radius
}

#[derive(Clone, Copy, Debug)]
pub struct RenderPart {
    pub position: Vec3,
    pub rotation: Quat,
    pub shape: PartShape,
    pub color: [f32; 3],
    pub emissive: f32,
    pub metallic: f32,
    pub roughness: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct HoundVfxState {
    pub chassis_pos: Vec3,
    pub chassis_vel: Vec3,
    pub visor_pos: Vec3,
    pub visor_dir: Vec3,
    pub visor_color: [f32; 3],
    pub visor_intensity: f32,
    pub hp_frac: f32,
    pub alive: bool,
    pub severed_sockets: [Option<Vec3>; 4],
    pub grounded_feet: [Option<Vec3>; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct DebugLine {
    pub start: Vec3,
    pub end: Vec3,
    pub color: [f32; 3],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BulletHitOutcome {
    pub hit: bool,
    pub severed_leg_pos: Option<Vec3>,
    pub killed: bool,
}

/// Extensible interface for physically-simulated, RL-driven machines.
/// Future morphologies (thruster drones, 6-legged titans, etc.) implement this trait.
pub trait AgentBody {
    fn obs_dim(&self) -> usize;
    fn action_dim(&self) -> usize;
    fn observe(&mut self, physics: &PhysicsWorld, target_pos: Vec3) -> Vec<f32>;
    fn apply_action(&mut self, physics: &mut PhysicsWorld, action: &[f32]);
    fn apply_bullet_hit(
        &mut self,
        physics: &mut PhysicsWorld,
        collider: ColliderHandle,
        hit_point: Vec3,
        impulse: Vec3,
        damage: f32,
    ) -> BulletHitOutcome;
    fn is_dead(&self) -> bool;
    fn chassis_pos(&self, physics: &PhysicsWorld) -> Vec3;
    fn render_parts(&self, physics: &PhysicsWorld, out: &mut Vec<RenderPart>);
    fn debug_lines(&self, physics: &PhysicsWorld, target_pos: Vec3, out: &mut Vec<DebugLine>);
}
