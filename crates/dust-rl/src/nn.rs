use rand::Rng;
use serde::{Deserialize, Serialize};

/// Sample a standard normal value N(0, 1) using Box-Muller transform.
pub fn sample_normal(rng: &mut impl Rng) -> f32 {
    let u1: f32 = rng.gen_range(1e-7_f32..1.0_f32);
    let u2: f32 = rng.gen_range(0.0_f32..std::f32::consts::TAU);
    (-2.0 * u1.ln()).sqrt() * u2.cos()
}

/// Dense linear layer with row-major weights `[out_dim][in_dim]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Linear {
    /// Orthogonal initialization (CleanRL / PPO standard).
    pub fn new_orthogonal(in_dim: usize, out_dim: usize, gain: f32, rng: &mut impl Rng) -> Self {
        let rows = out_dim;
        let cols = in_dim;
        let m = rows.max(cols);
        let n = rows.min(cols);

        // Generate m x n random normal matrix and Gram-Schmidt orthonormalize its n columns.
        let mut q = vec![0.0_f32; m * n];
        for v in &mut q {
            *v = sample_normal(rng);
        }

        // Modified Gram-Schmidt over columns 0..n
        for j in 0..n {
            for k in 0..j {
                let mut dot = 0.0_f32;
                for i in 0..m {
                    dot += q[i * n + k] * q[i * n + j];
                }
                for i in 0..m {
                    q[i * n + j] -= dot * q[i * n + k];
                }
            }
            let mut norm_sq = 0.0_f32;
            for i in 0..m {
                let v = q[i * n + j];
                norm_sq += v * v;
            }
            let inv_norm = if norm_sq > 1e-12 {
                1.0 / norm_sq.sqrt()
            } else {
                1.0
            };
            for i in 0..m {
                q[i * n + j] *= inv_norm;
            }
        }

        let mut weights = vec![0.0_f32; rows * cols];
        if rows >= cols {
            // q is rows x cols
            for r in 0..rows {
                for c in 0..cols {
                    weights[r * cols + c] = q[r * cols + c] * gain;
                }
            }
        } else {
            // q is cols x rows -> transpose into rows x cols
            for r in 0..rows {
                for c in 0..cols {
                    weights[r * cols + c] = q[c * rows + r] * gain;
                }
            }
        }

        Self {
            in_dim,
            out_dim,
            weights,
            bias: vec![0.0; out_dim],
        }
    }

    #[inline]
    pub fn forward(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);
        for r in 0..self.out_dim {
            let row = &self.weights[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = self.bias[r];
            for c in 0..self.in_dim {
                acc += row[c] * input[c];
            }
            output[r] = acc;
        }
    }

    /// Accumulates gradients into `grad_w` and `grad_b`, and writes `d_input`.
    #[inline]
    pub fn backward(
        &self,
        input: &[f32],
        d_output: &[f32],
        grad_w: &mut [f32],
        grad_b: &mut [f32],
        d_input: &mut [f32],
    ) {
        d_input.fill(0.0);
        for r in 0..self.out_dim {
            let dy = d_output[r];
            grad_b[r] += dy;
            let row_offset = r * self.in_dim;
            let w_row = &self.weights[row_offset..row_offset + self.in_dim];
            let gw_row = &mut grad_w[row_offset..row_offset + self.in_dim];
            for c in 0..self.in_dim {
                gw_row[c] += dy * input[c];
                d_input[c] += dy * w_row[c];
            }
        }
    }

    pub fn param_count(&self) -> usize {
        self.weights.len() + self.bias.len()
    }
}

/// Multi-layer perceptron with Tanh hidden activations and linear output head.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mlp {
    pub layers: Vec<Linear>,
}

/// Cached activations for a single forward pass of `Mlp`.
#[derive(Clone, Debug)]
pub struct MlpCache {
    /// Post-activation inputs to each layer (`activations[0]` is network input,
    /// `activations[layers.len()]` is final linear output).
    pub activations: Vec<Vec<f32>>,
}

/// Gradient storage mirroring an `Mlp`.
#[derive(Clone, Debug)]
pub struct MlpGrads {
    pub weights: Vec<Vec<f32>>,
    pub biases: Vec<Vec<f32>>,
}

impl MlpGrads {
    pub fn zeros_like(mlp: &Mlp) -> Self {
        Self {
            weights: mlp
                .layers
                .iter()
                .map(|l| vec![0.0; l.weights.len()])
                .collect(),
            biases: mlp.layers.iter().map(|l| vec![0.0; l.bias.len()]).collect(),
        }
    }

    pub fn zero(&mut self) {
        for w in &mut self.weights {
            w.fill(0.0);
        }
        for b in &mut self.biases {
            b.fill(0.0);
        }
    }

    pub fn scale(&mut self, s: f32) {
        for w in &mut self.weights {
            for v in w.iter_mut() {
                *v *= s;
            }
        }
        for b in &mut self.biases {
            for v in b.iter_mut() {
                *v *= s;
            }
        }
    }

    pub fn norm_sq(&self) -> f32 {
        let mut acc = 0.0_f32;
        for w in &self.weights {
            for &v in w {
                acc += v * v;
            }
        }
        for b in &self.biases {
            for &v in b {
                acc += v * v;
            }
        }
        acc
    }
}

impl Mlp {
    /// Create an MLP from `dims` (e.g. `&[66, 128, 128, 12]`).
    /// Hidden layers use gain `sqrt(2)`; final output layer uses `out_gain`.
    pub fn new(dims: &[usize], out_gain: f32, rng: &mut impl Rng) -> Self {
        assert!(dims.len() >= 2);
        let num_layers = dims.len() - 1;
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let gain = if i + 1 == num_layers {
                out_gain
            } else {
                std::f32::consts::SQRT_2
            };
            layers.push(Linear::new_orthogonal(dims[i], dims[i + 1], gain, rng));
        }
        Self { layers }
    }

    pub fn in_dim(&self) -> usize {
        self.layers.first().map(|l| l.in_dim).unwrap_or(0)
    }

    pub fn out_dim(&self) -> usize {
        self.layers.last().map(|l| l.out_dim).unwrap_or(0)
    }

    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        let mut cur = input.to_vec();
        let num_layers = self.layers.len();
        for (idx, layer) in self.layers.iter().enumerate() {
            let mut next = vec![0.0_f32; layer.out_dim];
            layer.forward(&cur, &mut next);
            if idx + 1 < num_layers {
                for v in &mut next {
                    *v = v.tanh();
                }
            }
            cur = next;
        }
        cur
    }

    pub fn forward_cached(&self, input: &[f32]) -> MlpCache {
        let num_layers = self.layers.len();
        let mut activations = Vec::with_capacity(num_layers + 1);
        activations.push(input.to_vec());
        for (idx, layer) in self.layers.iter().enumerate() {
            let mut next = vec![0.0_f32; layer.out_dim];
            layer.forward(&activations[idx], &mut next);
            if idx + 1 < num_layers {
                for v in &mut next {
                    *v = v.tanh();
                }
            }
            activations.push(next);
        }
        MlpCache { activations }
    }

    /// Accumulates gradients into `grads` given `d_output` at the linear output layer.
    pub fn backward(&self, cache: &MlpCache, d_output: &[f32], grads: &mut MlpGrads) {
        let num_layers = self.layers.len();
        let mut d_cur = d_output.to_vec();
        for idx in (0..num_layers).rev() {
            let layer = &self.layers[idx];
            let mut d_prev = vec![0.0_f32; layer.in_dim];
            layer.backward(
                &cache.activations[idx],
                &d_cur,
                &mut grads.weights[idx],
                &mut grads.biases[idx],
                &mut d_prev,
            );
            if idx > 0 {
                // Derivative of tanh(z) is 1 - a^2 where a = activations[idx]
                let act = &cache.activations[idx];
                for i in 0..d_prev.len() {
                    let a = act[i];
                    d_prev[i] *= 1.0 - a * a;
                }
            }
            d_cur = d_prev;
        }
    }

    pub fn param_count(&self) -> usize {
        self.layers.iter().map(|l| l.param_count()).sum()
    }
}

/// Adam optimizer state for a flat set of parameter arrays.
#[derive(Clone, Debug)]
pub struct AdamState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: u64,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
}

impl AdamState {
    pub fn new(total_params: usize) -> Self {
        Self {
            m: vec![0.0; total_params],
            v: vec![0.0; total_params],
            step: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-5,
        }
    }

    pub fn apply(
        &mut self,
        params: &mut [&mut [f32]],
        grads: &[&[f32]],
        lr: f32,
        max_grad_norm: f32,
    ) {
        self.step += 1;

        let mut norm_sq = 0.0_f32;
        for g in grads {
            for &val in *g {
                norm_sq += val * val;
            }
        }
        let grad_norm = norm_sq.sqrt();
        let clip_scale = if grad_norm > max_grad_norm && grad_norm > 1e-12 {
            max_grad_norm / grad_norm
        } else {
            1.0
        };

        let b1 = self.beta1;
        let b2 = self.beta2;
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);

        let mut offset = 0;
        for (p_slice, g_slice) in params.iter_mut().zip(grads.iter()) {
            for i in 0..p_slice.len() {
                let g = g_slice[i] * clip_scale;
                let idx = offset + i;
                self.m[idx] = b1 * self.m[idx] + (1.0 - b1) * g;
                self.v[idx] = b2 * self.v[idx] + (1.0 - b2) * g * g;
                let m_hat = self.m[idx] / bc1;
                let v_hat = self.v[idx] / bc2;
                p_slice[i] -= lr * m_hat / (v_hat.sqrt() + self.eps);
            }
            offset += p_slice.len();
        }
    }
}
