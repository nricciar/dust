use std::path::PathBuf;
use std::time::Instant;

use dust_rl::{
    ActorCritic, PolicyCheckpoint, PpoConfig, PpoOptimizer, RolloutBuffer, RunningNorm,
    SymmetryHook,
};
use dust_sim::{
    CurriculumParams, HOUND_ACT_DIM, HOUND_OBS_DIM, HoundEnv, SpawnOrientation, mirror_hound_act,
    mirror_hound_obs,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rayon::prelude::*;

struct TrainArgs {
    num_envs: usize,
    iters: usize,
    steps_per_env: usize,
    hidden_width: usize,
    out_path: PathBuf,
    resume_path: Option<PathBuf>,
    start_stage: Option<u32>,
    seed: u64,
    save_every: usize,
    sym_coef: f32,
}

impl Default for TrainArgs {
    fn default() -> Self {
        Self {
            num_envs: 64,
            iters: 400,
            steps_per_env: 256,
            hidden_width: 160,
            out_path: PathBuf::from("models/hound_latest.json"),
            resume_path: None,
            start_stage: None,
            seed: 42,
            save_every: 10,
            sym_coef: 0.0,
        }
    }
}

fn parse_args() -> TrainArgs {
    let mut args = TrainArgs::default();
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--envs" => {
                if let Some(v) = it.next() {
                    args.num_envs = v.parse().expect("invalid --envs");
                }
            }
            "--iters" => {
                if let Some(v) = it.next() {
                    args.iters = v.parse().expect("invalid --iters");
                }
            }
            "--steps-per-env" => {
                if let Some(v) = it.next() {
                    args.steps_per_env = v.parse().expect("invalid --steps-per-env");
                }
            }
            "--hidden" => {
                if let Some(v) = it.next() {
                    args.hidden_width = v.parse().expect("invalid --hidden");
                }
            }
            "--sym" => {
                if let Some(v) = it.next() {
                    args.sym_coef = v.parse().expect("invalid --sym");
                }
            }
            "--out" => {
                if let Some(v) = it.next() {
                    args.out_path = PathBuf::from(v);
                }
            }
            "--resume" => {
                if let Some(v) = it.next() {
                    args.resume_path = Some(PathBuf::from(v));
                }
            }
            "--stage" => {
                if let Some(v) = it.next() {
                    args.start_stage = Some(v.parse().expect("invalid --stage"));
                }
            }
            "--seed" => {
                if let Some(v) = it.next() {
                    args.seed = v.parse().expect("invalid --seed");
                }
            }
            "--save-every" => {
                if let Some(v) = it.next() {
                    args.save_every = v.parse().expect("invalid --save-every");
                }
            }
            "-h" | "--help" => {
                println!(
                    "dust-train — Pure-Rust Parallel PPO Trainer for 12-DOF Hound\n\
                     Options:\n\
                       --envs <N>            Parallel physics worlds (default: 64)\n\
                       --iters <N>           PPO iterations (default: 400)\n\
                       --steps-per-env <N>   Rollout horizon per env (default: 256)\n\
                       --hidden <N>          First hidden layer width (default: 256 -> [256, 128])\n\
                       --sym <F32>           Left-right mirror symmetry loss weight (default: 0.30)\n\
                       --out <PATH>          Output checkpoint path (default: models/hound_latest.json)\n\
                       --resume <PATH>       Resume from existing checkpoint\n\
                       --stage <0|1|2>       Force starting curriculum stage\n\
                       --save-every <N>      Save & evaluate every N iterations (default: 10)\n\
                       --seed <U64>          Random seed (default: 42)"
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("Unknown argument: {other} (use --help)");
                std::process::exit(1);
            }
        }
    }
    args
}

struct WorkerSlot {
    env: HoundEnv,
    obs: Vec<f32>,
    rng: StdRng,
}

#[derive(Default)]
struct EpisodeStat {
    ret: f32,
    upright_frac: f32,
    mean_vel: f32,
    dist_closed: f32,
    targets: u32,
    flips: u32,
}

struct EvalReport {
    vel_4leg: f32,
    catches_4leg: u32,
    vel_3leg: f32,
    flip_success_pct: f32,
    flip_avg_sec: f32,
}

/// Comprehensive 4-seed deterministic benchmark (exact gameplay inference on consistent real-world terrain):
/// 1) 4-leg pursuit on rocky terrain + buildings/ledges
/// 2) 3-leg battle-damaged hobble across all 4 missing-leg configs
/// 3) Self-righting kip-up recovery from DroppedOnBack & DroppedOnSide!
fn evaluate_deterministic(ac: &ActorCritic, obs_norm: &RunningNorm) -> EvalReport {
    let eval_cfg = CurriculumParams {
        stage: 2,
        terrain_roughness: 0.75,
        structures_per_chunk: 4,
        enable_parkour_landmarks: true,
        target_speed: 0.0,
        poke_probability: 0.0,
        sever_leg_prob: 0.0,
        random_orient_prob: 0.0,
    };

    let run_pursuit = |sever_leg: Option<usize>, seed: u64| -> (f32, u32) {
        let mut env = HoundEnv::new(seed, eval_cfg);
        let mut obs = env.reset_with_orientation(eval_cfg, SpawnOrientation::Upright, sever_leg);
        let mut vel_sum = 0.0_f32;
        let mut hits = 0u32;
        for _ in 0..220 {
            let n_obs = obs_norm.normalize_vec(&obs);
            let act = ac.act_deterministic(&n_obs);
            let (next_obs, res) = env.step(&act);
            vel_sum += res.vel_toward;
            hits += res.targets_reached;
            obs = next_obs;
            if res.done {
                break;
            }
        }
        (vel_sum / env.step_count.max(1) as f32, hits)
    };

    let run_flip = |orient: SpawnOrientation, seed: u64| -> (bool, f32) {
        let mut env = HoundEnv::new(seed, eval_cfg);
        let mut obs = env.reset_with_orientation(eval_cfg, orient, None);
        for step in 1..=140 {
            let n_obs = obs_norm.normalize_vec(&obs);
            let act = ac.act_deterministic(&n_obs);
            let (next_obs, res) = env.step(&act);
            obs = next_obs;
            if res.recovered_flip {
                return (true, step as f32 * 0.05); // 20Hz = 0.05s/step
            }
        }
        (false, 7.0)
    };

    let seeds = [9001u64, 9002, 9003, 9004];
    let res4: Vec<(f32, u32)> = seeds.par_iter().map(|&s| run_pursuit(None, s)).collect();
    let res3: Vec<(f32, u32)> = seeds
        .par_iter()
        .enumerate()
        .map(|(i, &s)| run_pursuit(Some(i % 4), s + 100))
        .collect();
    let flip_tests = [
        (SpawnOrientation::DroppedOnBack, 9201u64),
        (SpawnOrientation::DroppedOnBack, 9202u64),
        (SpawnOrientation::DroppedOnSide, 9203u64),
        (SpawnOrientation::DroppedOnSide, 9204u64),
    ];
    let res_flip: Vec<(bool, f32)> = flip_tests
        .par_iter()
        .map(|&(o, s)| run_flip(o, s))
        .collect();

    let vel_4leg = res4.iter().map(|r| r.0).sum::<f32>() / seeds.len() as f32;
    let catches_4leg = res4.iter().map(|r| r.1).sum::<u32>();
    let vel_3leg = res3.iter().map(|r| r.0).sum::<f32>() / seeds.len() as f32;
    let flip_ok = res_flip.iter().filter(|r| r.0).count();
    let flip_success_pct = (flip_ok as f32 / flip_tests.len() as f32) * 100.0;
    let flip_avg_sec = if flip_ok > 0 {
        res_flip.iter().filter(|r| r.0).map(|r| r.1).sum::<f32>() / flip_ok as f32
    } else {
        7.0
    };

    EvalReport {
        vel_4leg,
        catches_4leg,
        vel_3leg,
        flip_success_pct,
        flip_avg_sec,
    }
}

fn main() {
    let args = parse_args();
    let mut main_rng = StdRng::seed_from_u64(args.seed);

    let (mut ac, mut obs_norm, mut total_steps, start_iter, mut stage) =
        if let Some(ref resume) = args.resume_path {
            let ckpt = PolicyCheckpoint::load(resume).expect("failed to load resume checkpoint");
            assert_eq!(ckpt.obs_dim, HOUND_OBS_DIM, "obs_dim mismatch");
            assert_eq!(ckpt.act_dim, HOUND_ACT_DIM, "act_dim mismatch");
            println!(
                "[dust-train] Resumed from {} (iter={}, steps={}, stage={}, mean_ret={:.1})",
                resume.display(),
                ckpt.iteration,
                ckpt.total_steps,
                ckpt.curriculum_stage,
                ckpt.mean_return
            );
            let mut ac = ckpt.actor_critic;
            for ls in &mut ac.log_std {
                *ls = ls.clamp(-2.2, -0.35);
            }
            (
                ac,
                ckpt.obs_norm,
                ckpt.total_steps,
                ckpt.iteration,
                args.start_stage.unwrap_or(ckpt.curriculum_stage),
            )
        } else {
            let h2 = (args.hidden_width / 2).max(128);
            let mut ac = ActorCritic::new(
                HOUND_OBS_DIM,
                HOUND_ACT_DIM,
                &[args.hidden_width, h2],
                &mut main_rng,
            );
            for leg in 0..4 {
                ac.log_std[leg * 3] = -1.20;
                ac.log_std[leg * 3 + 1] = -0.65;
                ac.log_std[leg * 3 + 2] = -0.65;
            }
            let norm = RunningNorm::new(HOUND_OBS_DIM);
            (ac, norm, 0u64, 0u64, args.start_stage.unwrap_or(0))
        };

    let mut curriculum = CurriculumParams::for_stage(stage);

    println!(
        "[dust-train] 12-DOF Spot/Leaper Pure-Rust PPO | threads={} | envs={} | horizon={} | obs={} | params={} | sym={:.2} | out={}",
        rayon::current_num_threads(),
        args.num_envs,
        args.steps_per_env,
        HOUND_OBS_DIM,
        ac.param_count(),
        args.sym_coef,
        args.out_path.display()
    );
    println!(
        "{:>5} | {:>9} | {:>6} | {:>3} | {:>7} | {:>5} | {:>6} | {:>6} | {:>4} | {:>4} | {:>6}",
        "iter", "steps", "sps", "stg", "ep_ret", "up%", "vel", "closed", "hits", "kip", "kl"
    );
    println!("{}", "-".repeat(92));

    let mut workers: Vec<WorkerSlot> = (0..args.num_envs)
        .into_par_iter()
        .map(|i| {
            let worker_seed = args
                .seed
                .wrapping_add((i as u64 + 1).wrapping_mul(0x9E37_79B9));
            let mut env = HoundEnv::new(worker_seed, curriculum);
            let obs = env.reset(curriculum);
            WorkerSlot {
                env,
                obs,
                rng: StdRng::seed_from_u64(worker_seed ^ 0x55AA_55AA),
            }
        })
        .collect();

    let symmetry = (args.sym_coef > 0.0).then_some(SymmetryHook {
        mirror_obs: mirror_hound_obs,
        mirror_act: mirror_hound_act,
        coef: args.sym_coef,
    });

    let is_resuming = args.resume_path.is_some();
    let ppo_cfg = PpoConfig {
        learning_rate: if is_resuming { 1.0e-4 } else { 3.5e-4 },
        gamma: 0.99,
        gae_lambda: 0.95,
        clip_eps: 0.2,
        value_coef: 0.5,
        entropy_coef: 0.0004,
        max_grad_norm: 0.5,
        epochs: if is_resuming { 3 } else { 4 },
        minibatch_size: 512,
        target_kl: Some(if is_resuming { 0.015 } else { 0.025 }),
        symmetry,
    };
    let mut optimizer = PpoOptimizer::new(&ac, ppo_cfg);
    let mut buffer = RolloutBuffer::new(
        args.num_envs,
        args.steps_per_env,
        HOUND_OBS_DIM,
        HOUND_ACT_DIM,
    );

    let mut stage_iters = 0usize;
    let mut last_mean_ret = 0.0_f32;
    let mut last_mean_vel = 0.0_f32;
    let best_path = args.out_path.with_file_name("hound_best.json");
    let mut best_eval_score = if best_path.exists() {
        PolicyCheckpoint::load(&best_path)
            .ok()
            .filter(|c| c.obs_dim == HOUND_OBS_DIM && c.act_dim == HOUND_ACT_DIM)
            .map(|c| {
                let ev = evaluate_deterministic(&c.actor_critic, &c.obs_norm);
                let s = ev.vel_4leg
                    + 0.75 * ev.vel_3leg
                    + 1.6 * (ev.flip_success_pct / 100.0)
                    + 0.25 * ev.catches_4leg as f32;
                println!(
                    "[dust-train] Existing best baseline ({}): 4-leg={:.2} m/s (hits={}) | 3-leg={:.2} m/s | flip-up={:.0}% ({:.1}s)",
                    best_path.display(),
                    ev.vel_4leg,
                    ev.catches_4leg,
                    ev.vel_3leg,
                    ev.flip_success_pct,
                    ev.flip_avg_sec
                );
                s
            })
            .unwrap_or(f32::NEG_INFINITY)
    } else {
        f32::NEG_INFINITY
    };

    for iter_offset in 1..=args.iters {
        let iter_num = start_iter + iter_offset as u64;
        stage_iters += 1;
        let t0 = Instant::now();

        let mut completed_eps: Vec<EpisodeStat> = Vec::new();
        let mut step_vel_sum = 0.0_f32;

        for step in 0..args.steps_per_env {
            for w in &workers {
                obs_norm.update(&w.obs);
            }

            let step_results: Vec<(
                Vec<f32>,
                Vec<f32>,
                f32,
                f32,
                f32,
                bool,
                f32,
                Option<EpisodeStat>,
            )> = workers
                .par_iter_mut()
                .map(|w| {
                    let norm_obs = obs_norm.normalize_vec(&w.obs);
                    let (raw_act, log_prob, value) = ac.sample_action(&norm_obs, &mut w.rng);
                    let clipped_act: Vec<f32> =
                        raw_act.iter().map(|a| a.clamp(-1.0, 1.0)).collect();
                    let (next_obs, res) = w.env.step(&clipped_act);

                    let ep_stat = if res.done {
                        let steps_taken = w.env.step_count.max(1) as f32;
                        let stat = EpisodeStat {
                            ret: w.env.episode_return,
                            upright_frac: w.env.episode_upright_steps as f32 / steps_taken,
                            mean_vel: w.env.episode_vel_sum / steps_taken,
                            dist_closed: w.env.episode_dist_closed,
                            targets: w.env.episode_targets_reached,
                            flips: w.env.episode_flips_recovered,
                        };
                        w.obs = w.env.reset(curriculum);
                        Some(stat)
                    } else {
                        w.obs = next_obs;
                        None
                    };

                    (
                        norm_obs,
                        raw_act,
                        log_prob,
                        res.reward,
                        res.vel_toward,
                        res.done,
                        value,
                        ep_stat,
                    )
                })
                .collect();

            for (env_idx, (n_obs, act, lp, rew, vel, done, val, ep_stat)) in
                step_results.into_iter().enumerate()
            {
                step_vel_sum += vel;
                buffer.set_step(step, env_idx, n_obs, act, lp, rew, done, val);
                if let Some(st) = ep_stat {
                    completed_eps.push(st);
                }
            }
        }

        let last_values: Vec<f32> = workers
            .par_iter()
            .map(|w| {
                let n_obs = obs_norm.normalize_vec(&w.obs);
                ac.value(&n_obs)
            })
            .collect();

        buffer.compute_gae(
            &last_values,
            optimizer.config.gamma,
            optimizer.config.gae_lambda,
        );

        let progress = iter_offset as f32 / args.iters.max(1) as f32;
        let lr_scale = (1.0 - 0.55 * progress).max(0.30);
        let metrics = optimizer.update(&mut ac, &buffer, lr_scale, &mut main_rng);

        let batch_steps = (args.num_envs * args.steps_per_env) as u64;
        total_steps += batch_steps;
        let elapsed = t0.elapsed().as_secs_f32().max(1e-4);
        let sps = batch_steps as f32 / elapsed;
        let step_vel_mean = step_vel_sum / batch_steps as f32;

        let (mean_ret, mean_up, mean_vel, mean_closed, total_hits, total_flips) =
            if !completed_eps.is_empty() {
                let n = completed_eps.len() as f32;
                let r: f32 = completed_eps.iter().map(|e| e.ret).sum::<f32>() / n;
                let u: f32 = completed_eps.iter().map(|e| e.upright_frac).sum::<f32>() / n;
                let v: f32 = completed_eps.iter().map(|e| e.mean_vel).sum::<f32>() / n;
                let c: f32 = completed_eps.iter().map(|e| e.dist_closed).sum::<f32>() / n;
                let h: u32 = completed_eps.iter().map(|e| e.targets).sum();
                let f: u32 = completed_eps.iter().map(|e| e.flips).sum();
                last_mean_ret = r;
                last_mean_vel = v;
                (r, u * 100.0, v, c, h, f)
            } else {
                (last_mean_ret, 0.0, step_vel_mean, 0.0, 0, 0)
            };

        println!(
            "{:>5} | {:>9} | {:>6.0} | {:>3} | {:>7.1} | {:>4.0}% | {:>6.2} | {:>6.2} | {:>4} | {:>4} | {:>6.4}",
            iter_num,
            total_steps,
            sps,
            stage,
            mean_ret,
            mean_up,
            mean_vel,
            mean_closed,
            total_hits,
            total_flips,
            metrics.approx_kl
        );

        // Smooth 4-stage auto-curriculum promotion
        if stage == 0 && ((last_mean_vel >= 1.65 && stage_iters >= 35) || stage_iters >= 100) {
            stage = 1;
            stage_iters = 0;
            curriculum = CurriculumParams::for_stage(stage);
            println!(
                "  >>> Promoted to Stage 1 (rocky terrain + buildings + stepped ledges + moving prey!)"
            );
        } else if stage == 1 && ((last_mean_vel >= 1.50 && stage_iters >= 50) || stage_iters >= 140)
        {
            stage = 2;
            stage_iters = 0;
            curriculum = CurriculumParams::for_stage(stage);
            println!(
                "  >>> Promoted to Stage 2 (+25% random-orientation flip drops + 25% 3-leg drills!)"
            );
        } else if stage == 2 && ((last_mean_vel >= 1.25 && stage_iters >= 60) || stage_iters >= 160)
        {
            stage = 3;
            stage_iters = 0;
            curriculum = CurriculumParams::for_stage(stage);
            println!(
                "  >>> Promoted to Stage 3 (full wasteland parkour + agile prey + gunfire + 32% 3-leg + 32% air-drops!)"
            );
        }

        // Periodic checkpoint + full 4-seed gameplay & self-righting evaluation
        if iter_offset % args.save_every == 0 || iter_offset == args.iters {
            let ev = evaluate_deterministic(&ac, &obs_norm);
            let eval_score = ev.vel_4leg
                + 0.75 * ev.vel_3leg
                + 1.6 * (ev.flip_success_pct / 100.0)
                + 0.25 * ev.catches_4leg as f32;
            let is_best = eval_score > best_eval_score;
            if is_best {
                best_eval_score = eval_score;
            }
            println!(
                "  [EVAL 4-seed] 4-leg={:.2} m/s (hits={}) | 3-leg={:.2} m/s | flip-up={:.0}% ({:.1}s){}",
                ev.vel_4leg,
                ev.catches_4leg,
                ev.vel_3leg,
                ev.flip_success_pct,
                ev.flip_avg_sec,
                if is_best { "  ★ NEW BEST" } else { "" }
            );

            let ckpt = PolicyCheckpoint {
                version: PolicyCheckpoint::CURRENT_VERSION,
                agent_kind: "hound".to_string(),
                obs_dim: HOUND_OBS_DIM,
                act_dim: HOUND_ACT_DIM,
                total_steps,
                iteration: iter_num,
                curriculum_stage: stage,
                mean_return: mean_ret,
                obs_norm: obs_norm.clone(),
                actor_critic: ac.clone(),
            };
            if let Err(e) = ckpt.save_atomic(&args.out_path) {
                eprintln!("[dust-train] Warning: failed to save checkpoint: {e}");
            }
            if is_best {
                let _ = ckpt.save_atomic(&best_path);
            }
        }
    }

    println!(
        "[dust-train] Training complete! Latest: {} | Best: {}",
        args.out_path.display(),
        best_path.display()
    );
}
