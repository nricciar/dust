# Project DUST

## Workspace Layout

- `crates/dust-sim`: Headless deterministic 60 Hz simulation (chunked Simplex terrain with rocky terracing, `StructureLayer` ready for future base building, procedural parkour ledges & ruined buildings, Rapier3D physics, kinematic FPS controller + assault rifle, the 9-body, 12-DOF **Hound** with 85-D apex motor locomotion + leg severing & 3-leg kip-up recovery, and the 3-layer **Pack AI** stack: grounded local vision/hearing/pack-comms perception, territory patrolling, `Patrol / Investigate / Combat / Search` FSM, and a fast 4 Hz 2.5D multi-hound tactical RL arena).
- `crates/dust-rl`: Pure-Rust PPO trainer on both CPU and **cross-GPU Vulkan (`wgpu` WGSL compute shaders)** — batched orthogonal-init MLP forward/backward, GAE, separate Actor/Critic gradient clipping & Adam, Chan's parallel Welford normalizer, and atomic JSON checkpoints.
- `crates/dust-gpu-train`: **Massively-parallel Vulkan (`wgpu`) GPU RL trainer** running 512–8,192 articulated Hounds simultaneously on AMD & NVIDIA GPUs via a custom WGSL split-impulse XPBD physics & parkour solver with 4-leg & 3-leg kip-up drills and live **Rapier3D (`dust-sim`) sim-to-sim transfer evaluation**.
- `crates/dust-train`: Multi-threaded CPU RL trainers (`rayon`): `dust-train` for exact Rapier3D fine-tuning and `tactics_train` for **Layer 2 Multi-Agent Pack Tactics PPO** (emergent flanking, bait-and-switch, cover approach, and pack search → `models/hound_tactics.json`).
- `crates/dust-client`: Custom `wgpu` + `winit` 3D FPS & live AI sandbox client with atmospheric sky/fog, viewmodel assault rifle, bullet knockback, physical leg dismemberment, mode-tinted Hound visors, `F3` AI vision/FOV/pack overlay, `P` 3-Hound patrol pack spawning, and `F5` live hot-reload for both locomotion & tactics policies.

## Quick Start

### 1. Train Layer 1 — Command-Conditioned Locomotion (GPU)

**Laptop / integrated GPU (e.g. AMD Radeon 890M):**
```bash
cargo run --release -p dust-gpu-train -- --envs 512 --steps-per-env 64 --minibatch 2048 --iters 300 --out models/hound_loco.json
```

**Desktop GPU (e.g. NVIDIA RTX 5090 — 50M–150M+ steps):**
```bash
cargo run --release -p dust-gpu-train -- \
  --envs 4096 --steps-per-env 64 --minibatch 8192 --hidden 256 \
  --iters 500 --save-every 25 --out models/hound_loco.json
```

### 2. Train Layer 2 — Multi-Agent Pack Tactics (CPU)
```bash
cargo run --release -p dust-train --bin tactics_train -- \
  --arenas 192 --iters 250 --out models/hound_tactics.json
```

Benchmark trained pack tactics against a naive straight-line rush baseline:
```bash
cargo run --release -p dust-train --bin tactics_train -- --eval models/hound_tactics_best.json
```

### 3. Play the 3D FPS Sandbox
```bash
cargo run --release -p dust-client
```

### Controls
| Key | Action |
|---|---|
| `WASD` / `Shift` / `Space` | Move / Sprint / Jump |
| `Mouse` / `LMB` / `RMB` / `R` | Look / Fire Assault Rifle / ADS / Reload |
| `F3` | Toggle 3D AI Vision & Pack Overlay (obstacle raycasts, height probes, FOV cones, waypoints & pack links) |
| `F5` | Hot-reload both `models/hound_loco.json` and `models/hound_tactics.json` live while playing |
| `F6` | Cycle AI mode (`Trained Policy` → `Random Flail` → `Frozen`) |
| `G` | Spawn a solo Hound where you are aiming |
| `P` | Spawn a 3-Hound Patrol Pack at your crosshair (auto-assigns BuildingGuard or Zone territory) |
| `K` | Physically sever a random leg off the nearest Hound (test 3-leg limping!) |
| `F` | Flip the nearest Hound onto its back/side (test learned kip-up self-righting!) |
| `N` | Regenerate procedural world with a new random seed |
| `Esc` | Release mouse cursor (press again to quit) |
