pub mod checkpoint;
pub mod gpu;
pub mod nn;
pub mod norm;
pub mod ppo;

pub use checkpoint::PolicyCheckpoint;
pub use gpu::{GpuContext, GpuPpoTrainer};
pub use nn::{AdamState, Linear, Mlp, MlpCache, MlpGrads};
pub use norm::RunningNorm;
pub use ppo::{ActorCritic, PpoConfig, PpoOptimizer, RolloutBuffer, SymmetryHook, UpdateMetrics};

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn mlp_analytical_gradients_match_finite_differences() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut mlp = Mlp::new(&[5, 8, 6, 3], 0.5, &mut rng);
        let input: Vec<f32> = (0..5).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let target: Vec<f32> = (0..3).map(|_| rng.gen_range(-1.0..1.0)).collect();

        let loss_fn = |m: &Mlp| -> f32 {
            let out = m.forward(&input);
            out.iter()
                .zip(target.iter())
                .map(|(y, t)| 0.5 * (y - t).powi(2))
                .sum()
        };

        let cache = mlp.forward_cached(&input);
        let out = cache.activations.last().unwrap();
        let d_out: Vec<f32> = out.iter().zip(target.iter()).map(|(y, t)| y - t).collect();
        let mut grads = MlpGrads::zeros_like(&mlp);
        mlp.backward(&cache, &d_out, &mut grads);

        let eps = 1e-3_f32;
        for l in 0..mlp.layers.len() {
            for i in 0..mlp.layers[l].weights.len() {
                let orig = mlp.layers[l].weights[i];
                mlp.layers[l].weights[i] = orig + eps;
                let lp = loss_fn(&mlp);
                mlp.layers[l].weights[i] = orig - eps;
                let lm = loss_fn(&mlp);
                mlp.layers[l].weights[i] = orig;

                let num_grad = (lp - lm) / (2.0 * eps);
                let ana_grad = grads.weights[l][i];
                assert!(
                    (num_grad - ana_grad).abs() < 2e-3,
                    "weight grad mismatch layer {l} idx {i}: num={num_grad}, ana={ana_grad}"
                );
            }
            for i in 0..mlp.layers[l].bias.len() {
                let orig = mlp.layers[l].bias[i];
                mlp.layers[l].bias[i] = orig + eps;
                let lp = loss_fn(&mlp);
                mlp.layers[l].bias[i] = orig - eps;
                let lm = loss_fn(&mlp);
                mlp.layers[l].bias[i] = orig;

                let num_grad = (lp - lm) / (2.0 * eps);
                let ana_grad = grads.biases[l][i];
                assert!(
                    (num_grad - ana_grad).abs() < 2e-3,
                    "bias grad mismatch layer {l} idx {i}: num={num_grad}, ana={ana_grad}"
                );
            }
        }
    }

    #[test]
    fn running_norm_tracks_mean_and_variance() {
        let mut norm = RunningNorm::new(2);
        for i in 0..200 {
            let x = if i % 2 == 0 { 10.0 } else { 20.0 };
            norm.update(&[x, -5.0]);
        }
        assert!((norm.mean[0] - 15.0).abs() < 0.2);
        let z = norm.normalize_vec(&[20.0, -5.0]);
        assert!((z[0] - 1.0).abs() < 0.15);
        assert!(z[1].abs() < 0.05);
    }

    #[test]
    fn ppo_learns_simple_continuous_target_tracking() {
        // Quick smoke test: 1D point moves toward 0 using continuous action [-1, 1]
        let mut rng = StdRng::seed_from_u64(7);
        let mut ac = ActorCritic::new(2, 1, &[32, 32], &mut rng);
        let mut opt = PpoOptimizer::new(
            &ac,
            PpoConfig {
                learning_rate: 3e-3,
                epochs: 4,
                minibatch_size: 64,
                ..Default::default()
            },
        );
        let num_envs = 8;
        let horizon = 32;
        let mut buf = RolloutBuffer::new(num_envs, horizon, 2, 1);

        let mut pos = vec![0.0_f32; num_envs];
        let mut vel = vec![0.0_f32; num_envs];
        for e in 0..num_envs {
            pos[e] = rng.gen_range(-2.0..2.0);
        }

        let mut first_ret = 0.0;
        let mut last_ret = 0.0;

        for iter in 0..35 {
            let mut ep_sum = 0.0;
            for step in 0..horizon {
                for e in 0..num_envs {
                    let obs = vec![pos[e], vel[e]];
                    let (act, lp, val) = ac.sample_action(&obs, &mut rng);
                    let a = act[0].clamp(-1.0, 1.0);
                    vel[e] = (vel[e] + a * 0.25) * 0.85;
                    pos[e] += vel[e] * 0.25;
                    let reward = -pos[e].abs();
                    ep_sum += reward;
                    let done = step == horizon - 1;
                    if done {
                        pos[e] = rng.gen_range(-2.0..2.0);
                        vel[e] = 0.0;
                    }
                    buf.set_step(step, e, obs, act, lp, reward, done, val);
                }
            }
            let last_vals = vec![0.0; num_envs];
            buf.compute_gae(&last_vals, 0.99, 0.95);
            opt.update(&mut ac, &buf, 1.0, &mut rng);

            let mean_r = ep_sum / (num_envs * horizon) as f32;
            if iter == 0 {
                first_ret = mean_r;
            }
            last_ret = mean_r;
        }
        assert!(
            last_ret > first_ret + 0.25,
            "PPO should improve reward: first={first_ret:.3}, last={last_ret:.3}"
        );
    }

    #[test]
    fn checkpoint_round_trip() {
        let mut rng = StdRng::seed_from_u64(123);
        let ac = ActorCritic::new(4, 2, &[16], &mut rng);
        let norm = RunningNorm::new(4);
        let ckpt = PolicyCheckpoint {
            version: PolicyCheckpoint::CURRENT_VERSION,
            agent_kind: "hound".into(),
            obs_dim: 4,
            act_dim: 2,
            total_steps: 1000,
            iteration: 5,
            curriculum_stage: 1,
            mean_return: 12.5,
            obs_norm: norm,
            actor_critic: ac,
        };
        let path = std::env::temp_dir().join("dust_rl_test_ckpt.json");
        ckpt.save_atomic(&path).unwrap();
        let loaded = PolicyCheckpoint::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.total_steps, 1000);
        assert_eq!(loaded.obs_dim, 4);
        assert_eq!(loaded.act_dim, 2);
        let out1 = ckpt.infer(&[0.1, -0.2, 0.3, 0.4]);
        let out2 = loaded.infer(&[0.1, -0.2, 0.3, 0.4]);
        assert_eq!(out1, out2);
    }
}
