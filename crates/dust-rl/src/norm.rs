use serde::{Deserialize, Serialize};

/// Online Welford mean/variance normalizer for RL observation vectors.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunningNorm {
    pub mean: Vec<f64>,
    pub m2: Vec<f64>,
    pub count: f64,
    pub clip: f32,
}

impl RunningNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            mean: vec![0.0; dim],
            m2: vec![1.0; dim],
            count: 1e-4,
            clip: 10.0,
        }
    }

    pub fn dim(&self) -> usize {
        self.mean.len()
    }

    pub fn update(&mut self, obs: &[f32]) {
        debug_assert_eq!(obs.len(), self.mean.len());
        self.count += 1.0;
        let inv_n = 1.0 / self.count;
        for i in 0..obs.len() {
            let x = obs[i] as f64;
            if !x.is_finite() {
                continue;
            }
            let delta = x - self.mean[i];
            self.mean[i] += delta * inv_n;
            let delta2 = x - self.mean[i];
            self.m2[i] += delta * delta2;
        }
    }

    pub fn update_batch(&mut self, batch: &[Vec<f32>]) {
        for obs in batch {
            self.update(obs);
        }
    }

    pub fn normalize(&self, obs: &[f32], out: &mut [f32]) {
        debug_assert_eq!(obs.len(), self.mean.len());
        debug_assert_eq!(out.len(), self.mean.len());
        let denom_count = self.count.max(1.0);
        for i in 0..obs.len() {
            let var = (self.m2[i] / denom_count).max(1e-6);
            let std = var.sqrt() as f32;
            let x = if obs[i].is_finite() { obs[i] } else { 0.0 };
            let z = (x - self.mean[i] as f32) / std;
            out[i] = z.clamp(-self.clip, self.clip);
        }
    }

    pub fn normalize_vec(&self, obs: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; obs.len()];
        self.normalize(obs, &mut out);
        out
    }
}
