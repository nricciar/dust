pub mod behavior;
pub mod pack_env;
pub mod perception;
pub mod tactics;
pub mod territory;

use glam::Vec3;

pub use behavior::{BehaviorMode, HoundBrain};
pub use pack_env::{PackEnvConfig, PackEvalSummary, PackStepResult, PackTacticsEnv};
pub use perception::{NoiseEvent, NoiseKind, PackAlert, PerceptionConfig, TargetBelief};
pub use tactics::{
    PackmateView, TACTICS_ACT_DIM, TACTICS_MAX_PACKMATES, TACTICS_OBS_DIM, TacticalObsContext,
    build_tactics_obs, decode_tactics_action, heuristic_tactical_command, mirror_tactics_act,
    mirror_tactics_obs,
};
pub use territory::Territory;

/// Command interface between Layer 2/3 (Behavior & Pack Tactics) and Layer 1 (Motor Locomotion).
/// Minimal, gap-free 1-scalar speed conditioning (`desired_speed`) avoids OOD conflicts
/// and preserves 100% of athletic sprint, 3-leg limp, kip-up, and parkour climb performance!
#[derive(Clone, Copy, Debug)]
pub struct LocomotionCommand {
    /// World-space waypoint to move toward (or direction to face when `desired_speed == 0.0`).
    pub waypoint: Vec3,
    /// Continuous normalized desired speed in `[0.0, 1.0]`:
    /// - `0.0`: planted calm stand / hold ground facing `waypoint`
    /// - `0.35..0.55`: calm patrol trot / cautious investigate
    /// - `0.65..0.85`: brisk flanking / search trot
    /// - `1.0`: full apex sprint / climb / pounce / 3-leg relentless charge
    pub desired_speed: f32,
}

impl LocomotionCommand {
    pub fn full_sprint(target: Vec3) -> Self {
        Self {
            waypoint: target,
            desired_speed: 1.0,
        }
    }

    pub fn hold_looking_at(anchor: Vec3, look_at: Option<Vec3>) -> Self {
        let wp = look_at.unwrap_or(anchor + Vec3::NEG_Z * 14.0);
        Self {
            waypoint: wp,
            desired_speed: 0.0,
        }
    }

    pub fn patrol(waypoint: Vec3) -> Self {
        Self {
            waypoint,
            desired_speed: 0.42,
        }
    }
}
