use rand::Rng;
use rand::seq::SliceRandom;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::nn::{AdamState, Mlp, MlpGrads, sample_normal};

const HALF_LOG_2PI: f32 = 0.918_938_5;

/// Continuous diagonal-Gaussian Actor-Critic network.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActorCritic {
    pub actor: Mlp,
    pub critic: Mlp,
    pub log_std: Vec<f32>,
}

impl ActorCritic {
    pub fn new(obs_dim: usize, act_dim: usize, hidden: &[usize], rng: &mut impl Rng) -> Self {
        let mut actor_dims = Vec::with_capacity(hidden.len() + 2);
        actor_dims.push(obs_dim);
        actor_dims.extend_from_slice(hidden);
        actor_dims.push(act_dim);

        let mut critic_dims = Vec::with_capacity(hidden.len() + 2);
        critic_dims.push(obs_dim);
        critic_dims.extend_from_slice(hidden);
        critic_dims.push(1);

        Self {
            actor: Mlp::new(&actor_dims, 0.01, rng),
            critic: Mlp::new(&critic_dims, 1.0, rng),
            log_std: vec![-0.45; act_dim],
        }
    }

    pub fn obs_dim(&self) -> usize {
        self.actor.in_dim()
    }

    pub fn act_dim(&self) -> usize {
        self.actor.out_dim()
    }

    pub fn param_count(&self) -> usize {
        self.actor.param_count() + self.critic.param_count() + self.log_std.len()
    }

    /// Stochastic action sampling during rollouts: returns `(raw_action, log_prob, value)`.
    pub fn sample_action(&self, norm_obs: &[f32], rng: &mut impl Rng) -> (Vec<f32>, f32, f32) {
        let mean = self.actor.forward(norm_obs);
        let value = self.critic.forward(norm_obs)[0];
        let mut action = vec![0.0_f32; mean.len()];
        let mut log_prob = 0.0_f32;

        for i in 0..mean.len() {
            let ls = self.log_std[i].clamp(-2.2, -0.25);
            let std = ls.exp();
            let eps = sample_normal(rng);
            let a = mean[i] + std * eps;
            action[i] = a;
            log_prob += -0.5 * eps * eps - ls - HALF_LOG_2PI;
        }
        (action, log_prob, value)
    }

    /// Deterministic policy action (mean clamped to [-1, 1]) for live gameplay.
    pub fn act_deterministic(&self, norm_obs: &[f32]) -> Vec<f32> {
        self.actor
            .forward(norm_obs)
            .into_iter()
            .map(|v| v.clamp(-1.0, 1.0))
            .collect()
    }

    pub fn value(&self, norm_obs: &[f32]) -> f32 {
        self.critic.forward(norm_obs)[0]
    }
}

/// On-policy rollout storage for `num_envs` parallel environments over `horizon` steps.
pub struct RolloutBuffer {
    pub num_envs: usize,
    pub horizon: usize,
    pub obs_dim: usize,
    pub act_dim: usize,
    pub obs: Vec<Vec<f32>>,
    pub actions: Vec<Vec<f32>>,
    pub log_probs: Vec<f32>,
    pub rewards: Vec<f32>,
    pub dones: Vec<bool>,
    pub values: Vec<f32>,
    pub advantages: Vec<f32>,
    pub returns: Vec<f32>,
}

impl RolloutBuffer {
    pub fn new(num_envs: usize, horizon: usize, obs_dim: usize, act_dim: usize) -> Self {
        let total = num_envs * horizon;
        Self {
            num_envs,
            horizon,
            obs_dim,
            act_dim,
            obs: vec![vec![0.0; obs_dim]; total],
            actions: vec![vec![0.0; act_dim]; total],
            log_probs: vec![0.0; total],
            rewards: vec![0.0; total],
            dones: vec![false; total],
            values: vec![0.0; total],
            advantages: vec![0.0; total],
            returns: vec![0.0; total],
        }
    }

    #[inline]
    pub fn idx(&self, step: usize, env: usize) -> usize {
        step * self.num_envs + env
    }

    pub fn set_step(
        &mut self,
        step: usize,
        env: usize,
        obs: Vec<f32>,
        action: Vec<f32>,
        log_prob: f32,
        reward: f32,
        done: bool,
        value: f32,
    ) {
        let i = self.idx(step, env);
        self.obs[i] = obs;
        self.actions[i] = action;
        self.log_probs[i] = log_prob;
        self.rewards[i] = reward;
        self.dones[i] = done;
        self.values[i] = value;
    }

    /// Compute Generalized Advantage Estimation (GAE) across all parallel environments.
    pub fn compute_gae(&mut self, last_values: &[f32], gamma: f32, gae_lambda: f32) {
        debug_assert_eq!(last_values.len(), self.num_envs);
        for env in 0..self.num_envs {
            let mut last_gae = 0.0_f32;
            for step in (0..self.horizon).rev() {
                let i = self.idx(step, env);
                let next_non_terminal = if self.dones[i] { 0.0 } else { 1.0 };
                let next_val = if step + 1 == self.horizon {
                    last_values[env]
                } else {
                    self.values[self.idx(step + 1, env)]
                };
                let delta = self.rewards[i] + gamma * next_val * next_non_terminal - self.values[i];
                last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae;
                self.advantages[i] = last_gae;
                self.returns[i] = last_gae + self.values[i];
            }
        }
    }

    pub fn total_transitions(&self) -> usize {
        self.num_envs * self.horizon
    }
}

/// Optional left-right mirror symmetry regularizer (SIGGRAPH 2018 Yu et al.)
/// Encourages symmetric, non-goofy gaits and transfers left/right recovery skills automatically.
#[derive(Clone, Copy)]
pub struct SymmetryHook {
    pub mirror_obs: fn(&[f32], &mut [f32]),
    pub mirror_act: fn(&[f32], &mut [f32]),
    pub coef: f32,
}

#[derive(Clone, Debug)]
pub struct PpoConfig {
    pub learning_rate: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_eps: f32,
    pub value_coef: f32,
    pub entropy_coef: f32,
    pub max_grad_norm: f32,
    pub epochs: usize,
    pub minibatch_size: usize,
    pub target_kl: Option<f32>,
    pub symmetry: Option<SymmetryHook>,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            learning_rate: 3e-4,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_eps: 0.2,
            value_coef: 0.5,
            entropy_coef: 0.005,
            max_grad_norm: 0.5,
            epochs: 6,
            minibatch_size: 256,
            target_kl: Some(0.03),
            symmetry: None,
        }
    }
}

impl std::fmt::Debug for SymmetryHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SymmetryHook")
            .field("coef", &self.coef)
            .finish()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct UpdateMetrics {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    pub approx_kl: f32,
    pub clip_frac: f32,
}

pub struct PpoOptimizer {
    pub config: PpoConfig,
    actor_adam: AdamState,
    critic_adam: AdamState,
    actor_grads: MlpGrads,
    critic_grads: MlpGrads,
    log_std_grads: Vec<f32>,
}

impl PpoOptimizer {
    pub fn new(ac: &ActorCritic, config: PpoConfig) -> Self {
        let actor_params = ac.actor.param_count() + ac.log_std.len();
        let critic_params = ac.critic.param_count();
        Self {
            config,
            actor_adam: AdamState::new(actor_params),
            critic_adam: AdamState::new(critic_params),
            actor_grads: MlpGrads::zeros_like(&ac.actor),
            critic_grads: MlpGrads::zeros_like(&ac.critic),
            log_std_grads: vec![0.0; ac.log_std.len()],
        }
    }

    pub fn update(
        &mut self,
        ac: &mut ActorCritic,
        buffer: &RolloutBuffer,
        lr_scale: f32,
        rng: &mut impl Rng,
    ) -> UpdateMetrics {
        let n = buffer.total_transitions();
        let mut indices: Vec<usize> = (0..n).collect();
        let mb_size = self.config.minibatch_size.min(n).max(1);
        let act_dim = ac.act_dim();
        let lr = self.config.learning_rate * lr_scale;

        let mut total_pg = 0.0_f32;
        let mut total_vf = 0.0_f32;
        let mut total_ent = 0.0_f32;
        let mut total_kl = 0.0_f32;
        let mut total_clip = 0.0_f32;
        let mut batch_count = 0usize;

        'epochs: for _epoch in 0..self.config.epochs {
            indices.shuffle(rng);

            for chunk in indices.chunks(mb_size) {
                let b_len = chunk.len() as f32;
                let inv_b = 1.0 / b_len;

                // Normalize advantages within minibatch
                let mut adv_mean = 0.0_f32;
                for &idx in chunk {
                    adv_mean += buffer.advantages[idx];
                }
                adv_mean *= inv_b;

                let mut adv_var = 0.0_f32;
                for &idx in chunk {
                    let d = buffer.advantages[idx] - adv_mean;
                    adv_var += d * d;
                }
                let adv_std = (adv_var * inv_b).sqrt() + 1e-8;

                let clip_eps = self.config.clip_eps;
                let value_coef = self.config.value_coef;
                let entropy_coef = self.config.entropy_coef;
                let symmetry = self.config.symmetry;
                let ac_ref: &ActorCritic = ac;

                let (
                    mut mb_actor_grads,
                    mut mb_critic_grads,
                    mut mb_log_std_grads,
                    mb_pg,
                    mb_vf,
                    mb_ent,
                    mb_kl,
                    mb_clip,
                ) = chunk
                    .par_iter()
                    .fold(
                        || {
                            (
                                MlpGrads::zeros_like(&ac_ref.actor),
                                MlpGrads::zeros_like(&ac_ref.critic),
                                vec![0.0_f32; act_dim],
                                0.0_f32,
                                0.0_f32,
                                0.0_f32,
                                0.0_f32,
                                0.0_f32,
                            )
                        },
                        |(
                            mut ag,
                            mut cg,
                            mut lsg,
                            mut pg,
                            mut vf,
                            mut ent_acc,
                            mut kl_acc,
                            mut clip_acc,
                        ),
                         &idx| {
                            let obs = &buffer.obs[idx];
                            let act = &buffer.actions[idx];
                            let old_lp = buffer.log_probs[idx];
                            let ret = buffer.returns[idx];
                            let adv = (buffer.advantages[idx] - adv_mean) / adv_std;

                            let actor_cache = ac_ref.actor.forward_cached(obs);
                            let mean = actor_cache.activations.last().unwrap();

                            let critic_cache = ac_ref.critic.forward_cached(obs);
                            let val = critic_cache.activations.last().unwrap()[0];

                            let mut new_lp = 0.0_f32;
                            let mut ent = 0.0_f32;
                            for j in 0..act_dim {
                                let ls = ac_ref.log_std[j].clamp(-2.2, -0.25);
                                let std = ls.exp();
                                let z = (act[j] - mean[j]) / std;
                                new_lp += -0.5 * z * z - ls - HALF_LOG_2PI;
                                ent += ls + HALF_LOG_2PI + 0.5;
                            }

                            let log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0);
                            let ratio = log_ratio.exp();
                            kl_acc += (ratio - 1.0) - log_ratio;

                            let clip_lo = 1.0 - clip_eps;
                            let clip_hi = 1.0 + clip_eps;
                            let surr1 = ratio * adv;
                            let surr2 = ratio.clamp(clip_lo, clip_hi) * adv;

                            let clipped =
                                (ratio < clip_lo && adv < 0.0) || (ratio > clip_hi && adv > 0.0);
                            if clipped {
                                clip_acc += 1.0;
                            }

                            let vf_diff = val - ret;
                            pg += -surr1.min(surr2);
                            vf += 0.5 * vf_diff * vf_diff;
                            ent_acc += ent;

                            let d_lp = if clipped { 0.0 } else { -ratio * adv } * inv_b;
                            let ent_w = -entropy_coef * inv_b;

                            let mut d_mean = vec![0.0_f32; act_dim];
                            for j in 0..act_dim {
                                let ls = ac_ref.log_std[j].clamp(-2.2, -0.25);
                                let inv_var = (-2.0 * ls).exp();
                                let diff = act[j] - mean[j];
                                d_mean[j] = d_lp * diff * inv_var;
                                let d_lp_d_ls = diff * diff * inv_var - 1.0;
                                if ac_ref.log_std[j] > -2.2 && ac_ref.log_std[j] < -0.25 {
                                    lsg[j] += d_lp * d_lp_d_ls + ent_w;
                                }
                            }

                            if let Some(sym) = symmetry {
                                let mut obs_m = vec![0.0_f32; obs.len()];
                                (sym.mirror_obs)(obs, &mut obs_m);
                                let cache_m = ac_ref.actor.forward_cached(&obs_m);
                                let mean_m = cache_m.activations.last().unwrap();

                                let mut expected_m = vec![0.0_f32; act_dim];
                                (sym.mirror_act)(mean, &mut expected_m);

                                let mut mirrored_back = vec![0.0_f32; act_dim];
                                (sym.mirror_act)(mean_m, &mut mirrored_back);

                                let w = sym.coef * inv_b / (act_dim as f32);
                                let mut d_mean_m = vec![0.0_f32; act_dim];
                                for j in 0..act_dim {
                                    d_mean_m[j] = w * (mean_m[j] - expected_m[j]);
                                    d_mean[j] += w * (mean[j] - mirrored_back[j]);
                                }
                                ac_ref.actor.backward(&cache_m, &d_mean_m, &mut ag);
                            }

                            ac_ref.actor.backward(&actor_cache, &d_mean, &mut ag);
                            let d_val = [value_coef * vf_diff * inv_b];
                            ac_ref.critic.backward(&critic_cache, &d_val, &mut cg);

                            (ag, cg, lsg, pg, vf, ent_acc, kl_acc, clip_acc)
                        },
                    )
                    .reduce(
                        || {
                            (
                                MlpGrads::zeros_like(&ac_ref.actor),
                                MlpGrads::zeros_like(&ac_ref.critic),
                                vec![0.0_f32; act_dim],
                                0.0_f32,
                                0.0_f32,
                                0.0_f32,
                                0.0_f32,
                                0.0_f32,
                            )
                        },
                        |(mut ag1, mut cg1, mut ls1, pg1, vf1, e1, kl1, c1),
                         (ag2, cg2, ls2, pg2, vf2, e2, kl2, c2)| {
                            for l in 0..ag1.weights.len() {
                                for i in 0..ag1.weights[l].len() {
                                    ag1.weights[l][i] += ag2.weights[l][i];
                                }
                                for i in 0..ag1.biases[l].len() {
                                    ag1.biases[l][i] += ag2.biases[l][i];
                                }
                            }
                            for l in 0..cg1.weights.len() {
                                for i in 0..cg1.weights[l].len() {
                                    cg1.weights[l][i] += cg2.weights[l][i];
                                }
                                for i in 0..cg1.biases[l].len() {
                                    cg1.biases[l][i] += cg2.biases[l][i];
                                }
                            }
                            for j in 0..ls1.len() {
                                ls1[j] += ls2[j];
                            }
                            (
                                ag1,
                                cg1,
                                ls1,
                                pg1 + pg2,
                                vf1 + vf2,
                                e1 + e2,
                                kl1 + kl2,
                                c1 + c2,
                            )
                        },
                    );

                std::mem::swap(&mut self.actor_grads, &mut mb_actor_grads);
                std::mem::swap(&mut self.critic_grads, &mut mb_critic_grads);
                std::mem::swap(&mut self.log_std_grads, &mut mb_log_std_grads);

                // Apply separate Adam + gradient clipping to Actor and Critic
                // so large value-function errors never throttle policy gradients!
                let mut actor_params: Vec<&mut [f32]> = Vec::new();
                let mut actor_grads_slices: Vec<&[f32]> = Vec::new();
                for (l_idx, layer) in ac.actor.layers.iter_mut().enumerate() {
                    actor_params.push(layer.weights.as_mut_slice());
                    actor_params.push(layer.bias.as_mut_slice());
                    actor_grads_slices.push(self.actor_grads.weights[l_idx].as_slice());
                    actor_grads_slices.push(self.actor_grads.biases[l_idx].as_slice());
                }
                actor_params.push(ac.log_std.as_mut_slice());
                actor_grads_slices.push(self.log_std_grads.as_slice());
                self.actor_adam.apply(
                    &mut actor_params,
                    &actor_grads_slices,
                    lr,
                    self.config.max_grad_norm,
                );

                let mut critic_params: Vec<&mut [f32]> = Vec::new();
                let mut critic_grads_slices: Vec<&[f32]> = Vec::new();
                for (l_idx, layer) in ac.critic.layers.iter_mut().enumerate() {
                    critic_params.push(layer.weights.as_mut_slice());
                    critic_params.push(layer.bias.as_mut_slice());
                    critic_grads_slices.push(self.critic_grads.weights[l_idx].as_slice());
                    critic_grads_slices.push(self.critic_grads.biases[l_idx].as_slice());
                }
                self.critic_adam.apply(
                    &mut critic_params,
                    &critic_grads_slices,
                    lr * 2.0,
                    self.config.max_grad_norm,
                );

                for ls in &mut ac.log_std {
                    *ls = ls.clamp(-2.2, -0.25);
                }

                total_pg += mb_pg * inv_b;
                total_vf += mb_vf * inv_b;
                total_ent += mb_ent * inv_b;
                total_kl += mb_kl * inv_b;
                total_clip += mb_clip * inv_b;
                batch_count += 1;

                if let Some(target_kl) = self.config.target_kl {
                    if mb_kl * inv_b > target_kl * 1.5 {
                        break 'epochs;
                    }
                }
            }
        }

        let inv_batches = 1.0 / (batch_count.max(1) as f32);
        UpdateMetrics {
            policy_loss: total_pg * inv_batches,
            value_loss: total_vf * inv_batches,
            entropy: total_ent * inv_batches,
            approx_kl: total_kl * inv_batches,
            clip_frac: total_clip * inv_batches,
        }
    }
}
