use std::fs;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::norm::RunningNorm;
use crate::ppo::ActorCritic;

/// Portable policy checkpoint saved by `dust-train` and hot-reloaded by `dust-client`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PolicyCheckpoint {
    pub version: u32,
    pub agent_kind: String,
    pub obs_dim: usize,
    pub act_dim: usize,
    pub total_steps: u64,
    pub iteration: u64,
    pub curriculum_stage: u32,
    pub mean_return: f32,
    pub obs_norm: RunningNorm,
    pub actor_critic: ActorCritic,
}

impl PolicyCheckpoint {
    pub const CURRENT_VERSION: u32 = 1;

    /// Atomic write-then-rename so the live 3D client never reads a partial file.
    pub fn save_atomic(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp_path = path.with_extension("json.tmp");
        let data =
            serde_json::to_vec(self).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(&tmp_path, data)?;
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let ckpt: Self = serde_json::from_slice(&bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(ckpt)
    }

    /// Run deterministic inference on a raw observation vector.
    pub fn infer(&self, raw_obs: &[f32]) -> Vec<f32> {
        let norm_obs = self.obs_norm.normalize_vec(raw_obs);
        self.actor_critic.act_deterministic(&norm_obs)
    }
}
