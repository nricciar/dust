# Project DUST

## Workspace Layout

- `crates/dust-sim`: Headless deterministic 60 Hz simulation (chunked Simplex terrain with rocky terracing, `StructureLayer` ready for future base building, procedural parkour ledges & ruined buildings, Rapier3D physics, kinematic FPS controller + assault rifle, and the 9-body, 12-DOF direct universal-hip **Hound** + `HoundEnv` with leg severing and random-orientation recovery drops).
- `crates/dust-rl`: Pure-Rust PPO trainer on both CPU and **cross-GPU Vulkan (`wgpu` WGSL compute shaders)** — batched orthogonal-init MLP forward/backward, GAE, separate Actor/Critic gradient clipping & Adam, Chan's parallel Welford normalizer, and atomic JSON checkpoints.
- `crates/dust-gpu-train`: **Massively-parallel Vulkan (`wgpu`) GPU RL trainer** running 512–8,192 articulated Hounds simultaneously on AMD & NVIDIA GPUs via a custom WGSL split-impulse XPBD physics & parkour solver with physics domain randomization and periodic live **Rapier3D (`dust-sim`) sim-to-sim transfer evaluation** saving `models/hound_best.json`.
- `crates/dust-train`: Multi-threaded CPU Rapier3D RL trainer (`rayon`) for exact in-engine training or short Rapier3D fine-tuning (`--resume`).
- `crates/dust-client`: Custom `wgpu` + `winit` 3D FPS & live AI sandbox client with atmospheric sky/fog, viewmodel assault rifle, bullet knockback, physical leg dismemberment, `F3` AI raycast vision overlay, and `F5` live policy hot-reload.

## Quick Start

### 1. Train the Hound on GPU

**Laptop / integrated GPU (e.g. AMD Radeon 890M):**
```bash
cargo run --release -p dust-gpu-train -- --envs 512 --steps-per-env 64 --minibatch 2048 --iters 300 --out models/hound_latest.json
```

**Desktop GPU (e.g. NVIDIA RTX 5090 — 50M–150M+ steps):**
```bash
cargo run --release -p dust-gpu-train -- \
  --envs 4096 --steps-per-env 64 --minibatch 8192 --hidden 256 \
  --iters 500 --save-every 25 --out models/hound_latest.json
```

**Optional Rapier3D fine-tune polish pass (CPU `dust-train` resuming GPU checkpoint):**
```bash
cargo run --release -p dust-train -- \
  --resume models/hound_best.json --stage 2 --envs 64 --iters 40 --out models/hound_latest.json
```

### 2. Play the 3D FPS Sandbox
```bash
cargo run --release -p dust-client
```

### Controls
| Key | Action |
|---|---|
| `WASD` / `Shift` / `Space` | Move / Sprint / Jump |
| `Mouse` / `LMB` / `RMB` / `R` | Look / Fire Assault Rifle / ADS / Reload |
| `F3` | Toggle 3D AI Vision Overlay (live obstacle raycasts, height probes & target lock) |
| `F5` | Hot-reload `models/hound_latest.json` live while playing |
| `F6` | Cycle AI mode (`Trained Policy` → `Random Flail` → `Frozen`) |
| `G` | Spawn another ARC Hound nearby |
| `K` | Physically sever a random leg off the nearest Hound (test 3-leg limping!) |
| `F` | Flip the nearest Hound onto its back/side (test learned kip-up self-righting!) |
| `N` | Regenerate procedural world with a new random seed |
| `Esc` | Release mouse cursor (press again to quit) |
