use std::path::{Path, PathBuf};
use std::time::Instant;

use dust_rl::{
    ActorCritic, PolicyCheckpoint, PpoConfig, PpoOptimizer, RolloutBuffer, RunningNorm,
    SymmetryHook,
};
use dust_sim::{
    PackEnvConfig, PackEvalSummary, PackTacticsEnv, TACTICS_ACT_DIM, TACTICS_OBS_DIM,
    mirror_tactics_act, mirror_tactics_obs,
};
use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};
use rayon::prelude::*;

struct TacticsTrainArgs {
    num_arenas: usize,
    iters: usize,
    steps_per_env: usize,
    hidden_width: usize,
    out_path: PathBuf,
    resume_path: Option<PathBuf>,
    eval_path: Option<PathBuf>,
    start_stage: Option<u32>,
    seed: u64,
    save_every: usize,
    sym_coef: f32,
}

impl Default for TacticsTrainArgs {
    fn default() -> Self {
        Self {
            num_arenas: 192,
            iters: 250,
            steps_per_env: 128,
            hidden_width: 128,
            out_path: PathBuf::from("models/hound_tactics.json"),
            resume_path: None,
            eval_path: None,
            start_stage: None,
            seed: 42,
            save_every: 15,
            sym_coef: 0.25,
        }
    }
}

fn parse_args() -> TacticsTrainArgs {
    let mut args = TacticsTrainArgs::default();
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--envs" | "--arenas" => {
                if let Some(v) = it.next() {
                    args.num_arenas = v.parse().expect("invalid --arenas");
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
            "--eval" => {
                if let Some(v) = it.next() {
                    args.eval_path = Some(PathBuf::from(v));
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
                    "tactics_train — Multi-Agent Pack Tactics PPO Trainer (Layer 2, 4 Hz)\n\
                     Trains parameter-shared emergent flanking, bait-and-switch, and pack search!\n\n\
                     Options:\n\
                       --arenas <N>          Parallel multi-hound pack arenas (default: 192)\n\
                       --iters <N>           PPO iterations (default: 250)\n\
                       --steps-per-env <N>   4 Hz steps per rollout (default: 128 = 32s)\n\
                       --hidden <N>          Hidden width (default: 128 -> [128, 128])\n\
                       --sym <F32>           Left-right mirror symmetry loss weight (default: 0.25)\n\
                       --out <PATH>          Output checkpoint (default: models/hound_tactics.json)\n\
                       --resume <PATH>       Resume from existing tactics checkpoint\n\
                       --eval <PATH>         Evaluate checkpoint vs straight-line rush baseline\n\
                       --stage <0|1|2>       Force starting tactical curriculum stage\n\
                       --save-every <N>      Evaluate & save every N iterations (default: 15)\n\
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

/// Assign a balanced pack-size distribution across arenas (15% solo, 30% duo, 35% trio, 20% quad).
fn pack_size_for_arena(idx: usize, total: usize) -> usize {
    let frac = idx as f32 / total.max(1) as f32;
    if frac < 0.15 {
        1
    } else if frac < 0.45 {
        2
    } else if frac < 0.80 {
        3
    } else {
        4
    }
}

/// Naive straight-line full-sprint rush baseline (target-facing frame: straight at target = (0, -1)).
fn naive_rush_action(_obs: &[f32]) -> Vec<f32> {
    vec![0.0, -1.0, 1.0, -1.0, 0.0]
}

fn eval_policy_pack_size(
    ckpt: Option<&PolicyCheckpoint>,
    pack_size: usize,
    stage: u32,
    episodes: usize,
    base_seed: u64,
) -> PackEvalSummary {
    let results: Vec<(bool, u32, u32, f32, usize)> = (0..episodes)
        .into_par_iter()
        .map(|e| {
            let cfg = PackEnvConfig::for_stage(pack_size, stage);
            let mut env = PackTacticsEnv::new(base_seed + e as u64 * 131, cfg);
            let mut obs_all = env.reset(cfg);
            let mut won = false;
            let mut surv = 0usize;
            for _ in 0..cfg.max_steps {
                let acts: Vec<Vec<f32>> = obs_all
                    .iter()
                    .map(|o| match ckpt {
                        Some(c) => c.infer(o),
                        None => naive_rush_action(o),
                    })
                    .collect();
                let (next_obs, res) = env.step(&acts);
                obs_all = next_obs;
                if res.episode_done {
                    won = res.pack_won;
                    surv = res.surviving_hounds;
                    break;
                }
            }
            (
                won,
                env.ep_hits,
                env.ep_flank_hits,
                surv as f32 / pack_size as f32,
                env.step_count,
            )
        })
        .collect();

    let n = results.len().max(1) as f32;
    let wins = results.iter().filter(|r| r.0).count() as f32;
    let total_hits: u32 = results.iter().map(|r| r.1).sum();
    let flank_hits: u32 = results.iter().map(|r| r.2).sum();
    let surv_sum: f32 = results.iter().map(|r| r.3).sum();
    let steps_sum: usize = results.iter().map(|r| r.4).sum();

    PackEvalSummary {
        episodes: results.len() as u32,
        win_rate_pct: (wins / n) * 100.0,
        flank_hit_pct: if total_hits > 0 {
            (flank_hits as f32 / total_hits as f32) * 100.0
        } else {
            0.0
        },
        survival_pct: (surv_sum / n) * 100.0,
        avg_steps: steps_sum as f32 / n,
        total_hits,
        flank_hits,
    }
}

fn run_eval_benchmark(path: &Path) {
    let ckpt = PolicyCheckpoint::load(path).expect("failed to load tactics checkpoint");
    assert_eq!(ckpt.obs_dim, TACTICS_OBS_DIM, "tactics obs_dim mismatch");
    assert_eq!(ckpt.act_dim, TACTICS_ACT_DIM, "tactics act_dim mismatch");
    println!(
        "=== PACK TACTICS BENCHMARK: {} (iter={}, steps={}, stage={}) ===",
        path.display(),
        ckpt.iteration,
        ckpt.total_steps,
        ckpt.curriculum_stage
    );
    println!(
        "{:<10} | {:>10} | {:>10} | {:>10} | {:>12} | {:>12}",
        "Pack Size", "RL Win%", "Base Win%", "RL Flank%", "Base Flank%", "RL Surv%"
    );
    println!("{}", "-".repeat(78));
    for pack_size in 1..=4 {
        let rl = eval_policy_pack_size(
            Some(&ckpt),
            pack_size,
            2,
            64,
            50_000 + pack_size as u64 * 997,
        );
        let base = eval_policy_pack_size(None, pack_size, 2, 64, 50_000 + pack_size as u64 * 997);
        println!(
            "{:<10} | {:>9.1}% | {:>9.1}% | {:>9.1}% | {:>11.1}% | {:>9.1}%",
            format!("{pack_size}v1"),
            rl.win_rate_pct,
            base.win_rate_pct,
            rl.flank_hit_pct,
            base.flank_hit_pct,
            rl.survival_pct
        );
    }
}

fn main() {
    let args = parse_args();
    if let Some(ref eval_p) = args.eval_path {
        run_eval_benchmark(eval_p);
        return;
    }

    let mut main_rng = StdRng::seed_from_u64(args.seed);

    let (mut ac, mut obs_norm, mut total_steps, start_iter, mut stage) =
        if let Some(ref resume) = args.resume_path {
            let ckpt = PolicyCheckpoint::load(resume).expect("failed to load resume checkpoint");
            assert_eq!(ckpt.obs_dim, TACTICS_OBS_DIM, "tactics obs_dim mismatch");
            assert_eq!(ckpt.act_dim, TACTICS_ACT_DIM, "tactics act_dim mismatch");
            println!(
                "[tactics_train] Resumed {} (iter={}, steps={}, stage={})",
                resume.display(),
                ckpt.iteration,
                ckpt.total_steps,
                ckpt.curriculum_stage
            );
            (
                ckpt.actor_critic,
                ckpt.obs_norm,
                ckpt.total_steps,
                ckpt.iteration,
                args.start_stage.unwrap_or(ckpt.curriculum_stage),
            )
        } else {
            let mut ac = ActorCritic::new(
                TACTICS_OBS_DIM,
                TACTICS_ACT_DIM,
                &[args.hidden_width, args.hidden_width],
                &mut main_rng,
            );
            for ls in &mut ac.log_std {
                *ls = -0.55;
            }
            let norm = RunningNorm::new(TACTICS_OBS_DIM);
            (ac, norm, 0u64, 0u64, args.start_stage.unwrap_or(0))
        };

    // Build parallel pack arenas + flat trajectory slot mapping
    let mut arenas: Vec<PackTacticsEnv> = Vec::with_capacity(args.num_arenas);
    let mut arena_offsets: Vec<(usize, usize)> = Vec::with_capacity(args.num_arenas);
    let mut total_trajs = 0usize;
    for a in 0..args.num_arenas {
        let psize = pack_size_for_arena(a, args.num_arenas);
        let cfg = PackEnvConfig::for_stage(psize, stage);
        arenas.push(PackTacticsEnv::new(args.seed + 1000 + a as u64 * 37, cfg));
        arena_offsets.push((total_trajs, psize));
        total_trajs += psize;
    }

    let mut cur_obs_arenas: Vec<Vec<Vec<f32>>> = arenas.iter().map(|e| e.observe_all()).collect();
    let mut worker_rngs: Vec<StdRng> = (0..args.num_arenas)
        .map(|i| StdRng::seed_from_u64(args.seed ^ (0x5EED_CAFE + i as u64 * 997)))
        .collect();

    let symmetry = if args.sym_coef > 0.0 {
        Some(SymmetryHook {
            mirror_obs: mirror_tactics_obs,
            mirror_act: mirror_tactics_act,
            coef: args.sym_coef,
        })
    } else {
        None
    };

    let total_batch = total_trajs * args.steps_per_env;
    let ppo_cfg = PpoConfig {
        learning_rate: 6.0e-4,
        gamma: 0.99,
        gae_lambda: 0.95,
        clip_eps: 0.2,
        value_coef: 0.5,
        entropy_coef: 0.005,
        max_grad_norm: 0.5,
        epochs: 4,
        minibatch_size: (total_batch / 12).clamp(512, 2048),
        target_kl: Some(0.025),
        symmetry,
    };

    let mut ppo = PpoOptimizer::new(&ac, ppo_cfg);
    let mut rollout = RolloutBuffer::new(
        total_trajs,
        args.steps_per_env,
        TACTICS_OBS_DIM,
        TACTICS_ACT_DIM,
    );

    let best_path = args.out_path.with_file_name("hound_tactics_best.json");
    let mut best_score = f32::NEG_INFINITY;

    println!(
        "[tactics_train] arenas={} | pack_trajs={} | horizon={} | params={} | out={}",
        args.num_arenas,
        total_trajs,
        args.steps_per_env,
        ac.param_count(),
        args.out_path.display()
    );
    println!(
        "{:>5} | {:>9} | {:>7} | {:>3} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6}",
        "iter", "steps", "sps", "stg", "win%", "flnk%", "surv%", "ret", "kl"
    );
    println!("{}", "-".repeat(78));

    let mut stage_iters = 0usize;

    for iter_offset in 1..=args.iters {
        let iter_num = start_iter + iter_offset as u64;
        stage_iters += 1;
        let t0 = Instant::now();

        let mut ep_count = 0u32;
        let mut ep_wins = 0u32;
        let mut ep_hits = 0u32;
        let mut ep_flanks = 0u32;
        let mut ep_surv_sum = 0.0_f32;
        let mut ep_ret_sum = 0.0_f32;

        // Collect `steps_per_env` synchronized 4 Hz multi-agent pack transitions in parallel!
        for step in 0..args.steps_per_env {
            let live_obs: Vec<Vec<f32>> = cur_obs_arenas
                .iter()
                .flat_map(|a| a.iter())
                .filter(|o| o[0] > 0.0) // Exclude dead-hound zero padding from RunningNorm!
                .cloned()
                .collect();
            if !live_obs.is_empty() {
                obs_norm.update_batch(&live_obs);
            }

            let step_results: Vec<(
                Vec<(Vec<f32>, Vec<f32>, f32, f32, f32, bool)>,
                Vec<Vec<f32>>,
                Option<(bool, u32, u32, f32)>,
            )> = arenas
                .par_iter_mut()
                .zip(cur_obs_arenas.par_iter())
                .zip(worker_rngs.par_iter_mut())
                .map(|((env, obs_pack), rng)| {
                    let psize = env.cfg.pack_size;
                    let mut norm_pack = Vec::with_capacity(psize);
                    let mut acts = Vec::with_capacity(psize);
                    let mut logps = Vec::with_capacity(psize);
                    let mut vals = Vec::with_capacity(psize);

                    for o in obs_pack {
                        let no = obs_norm.normalize_vec(o);
                        let (a, lp, v) = ac.sample_action(&no, rng);
                        norm_pack.push(no);
                        acts.push(a);
                        logps.push(lp);
                        vals.push(v);
                    }

                    let (mut next_obs, res) = env.step(&acts);
                    let mut finished = None;
                    if res.episode_done {
                        finished = Some((
                            res.pack_won,
                            env.ep_hits,
                            env.ep_flank_hits,
                            res.surviving_hounds as f32 / psize as f32,
                        ));
                        let new_cfg = PackEnvConfig::for_stage(psize, stage);
                        next_obs = env.reset(new_cfg);
                    }

                    let mut records = Vec::with_capacity(psize);
                    for i in 0..psize {
                        records.push((
                            norm_pack[i].clone(),
                            acts[i].clone(),
                            logps[i],
                            vals[i],
                            res.rewards[i],
                            res.dones[i],
                        ));
                    }
                    (records, next_obs, finished)
                })
                .collect();

            for (a_idx, (records, next_obs, finished)) in step_results.into_iter().enumerate() {
                let (base_slot, _psize) = arena_offsets[a_idx];
                for (i, (no, act, lp, val, rew, done)) in records.into_iter().enumerate() {
                    ep_ret_sum += rew;
                    rollout.set_step(step, base_slot + i, no, act, lp, rew, done, val);
                }
                cur_obs_arenas[a_idx] = next_obs;
                if let Some((won, hits, flanks, surv)) = finished {
                    ep_count += 1;
                    if won {
                        ep_wins += 1;
                    }
                    ep_hits += hits;
                    ep_flanks += flanks;
                    ep_surv_sum += surv;
                }
            }
        }

        // Bootstrap final values
        let mut last_values = vec![0.0_f32; total_trajs];
        for (a_idx, obs_pack) in cur_obs_arenas.iter().enumerate() {
            let (base_slot, _) = arena_offsets[a_idx];
            for (i, o) in obs_pack.iter().enumerate() {
                let no = obs_norm.normalize_vec(o);
                last_values[base_slot + i] = ac.value(&no);
            }
        }
        rollout.compute_gae(&last_values, ppo.config.gamma, ppo.config.gae_lambda);

        let lr_scale =
            (1.0 - (iter_offset as f32 / (args.iters.max(1) as f32 * 1.15))).clamp(0.15, 1.0);
        let stats = ppo.update(&mut ac, &rollout, lr_scale, &mut main_rng);
        let batch_steps = total_batch as u64;
        total_steps += batch_steps;
        let sps = batch_steps as f32 / t0.elapsed().as_secs_f32().max(1e-4);

        let win_pct = if ep_count > 0 {
            (ep_wins as f32 / ep_count as f32) * 100.0
        } else {
            0.0
        };
        let flank_pct = if ep_hits > 0 {
            (ep_flanks as f32 / ep_hits as f32) * 100.0
        } else {
            0.0
        };
        let surv_pct = if ep_count > 0 {
            (ep_surv_sum / ep_count as f32) * 100.0
        } else {
            0.0
        };
        let mean_step_ret = ep_ret_sum / batch_steps as f32;

        println!(
            "{:>5} | {:>9} | {:>7.0} | {:>3} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>+6.2} | {:>6.4}",
            iter_num,
            total_steps,
            sps,
            stage,
            win_pct,
            flank_pct,
            surv_pct,
            mean_step_ret * 64.0,
            stats.approx_kl
        );

        // Smooth 3-stage tactical curriculum (Stationary/Slow -> Kiting Rifleman -> Agile Cover FPS Player)
        if stage == 0 && ((win_pct >= 72.0 && stage_iters >= 25) || stage_iters >= 70) {
            stage = 1;
            stage_iters = 0;
            println!("  >>> Promoted to Stage 1 (kiting rifleman + reduced spread shaping!)");
        } else if stage == 1 && ((win_pct >= 68.0 && stage_iters >= 35) || stage_iters >= 90) {
            stage = 2;
            stage_iters = 0;
            println!(
                "  >>> Promoted to Stage 2 (agile cover-using FPS player + pure combat win optimization!)"
            );
        }

        if iter_offset % args.save_every == 0 || iter_offset == args.iters {
            let ckpt = PolicyCheckpoint {
                version: PolicyCheckpoint::CURRENT_VERSION,
                agent_kind: "hound_tactics".to_string(),
                obs_dim: TACTICS_OBS_DIM,
                act_dim: TACTICS_ACT_DIM,
                total_steps,
                iteration: iter_num,
                curriculum_stage: stage,
                mean_return: mean_step_ret * 64.0,
                obs_norm: obs_norm.clone(),
                actor_critic: ac.clone(),
            };
            let ev2 = eval_policy_pack_size(Some(&ckpt), 2, 2, 32, main_rng.next_u64());
            let ev3 = eval_policy_pack_size(Some(&ckpt), 3, 2, 32, main_rng.next_u64());
            let score = 0.5 * (ev2.win_rate_pct + ev3.win_rate_pct)
                + 0.35 * (ev2.flank_hit_pct + ev3.flank_hit_pct) * 0.5
                + 0.25 * (ev2.survival_pct + ev3.survival_pct) * 0.5;
            let is_best = score > best_score;
            if is_best {
                best_score = score;
            }
            println!(
                "  [EVAL Stage-2] 2v1: win={:.0}% flank={:.0}% surv={:.0}% | 3v1: win={:.0}% flank={:.0}% surv={:.0}%{}",
                ev2.win_rate_pct,
                ev2.flank_hit_pct,
                ev2.survival_pct,
                ev3.win_rate_pct,
                ev3.flank_hit_pct,
                ev3.survival_pct,
                if is_best { "  ★ NEW BEST" } else { "" }
            );
            if let Err(e) = ckpt.save_atomic(&args.out_path) {
                eprintln!("[tactics_train] Warning: failed to save checkpoint: {e}");
            }
            if is_best {
                let _ = ckpt.save_atomic(&best_path);
            }
        }
    }

    println!(
        "[tactics_train] Training complete! Latest: {} | Best: {}",
        args.out_path.display(),
        best_path.display()
    );
}
