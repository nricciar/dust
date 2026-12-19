mod hud;
mod render;

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use dust_rl::PolicyCheckpoint;
use dust_sim::{
    AgentBody, HOUND_ACT_DIM, HOUND_ACTION_REPEAT, HOUND_OBS_DIM, PlayerInput, SIM_DT, SimWorld,
    TACTICS_ACT_DIM, TACTICS_OBS_DIM, WorldConfig,
};
use glam::Vec3;
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::hud::AiControlMode;
use crate::render::Renderer;

const DEFAULT_LOCO_PATH: &str = "models/hound_loco.json";
const FALLBACK_LOCO_PATH: &str = "models/hound_latest.json";
const DEFAULT_TACTICS_PATH: &str = "models/hound_tactics.json";
const TACTICS_REPEAT: u64 = 15; // 4 Hz tactical brain over 60 Hz simulation

struct DustApp {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    sim: SimWorld,
    world_seed: u32,

    policy: Option<PolicyCheckpoint>,
    model_path: PathBuf,
    tactics_policy: Option<PolicyCheckpoint>,
    tactics_path: PathBuf,
    ai_mode: AiControlMode,
    show_debug_rays: bool,

    keys: HashSet<KeyCode>,
    mouse_left: bool,
    mouse_right: bool,
    cursor_captured: bool,
    yaw: f32,
    pitch: f32,

    last_frame: Instant,
    accumulator: f32,
    fps_timer: Instant,
    fps_frames: u32,
    fps: f32,

    cached_actions: Vec<Vec<f32>>,
    rng: StdRng,
}

impl DustApp {
    fn new(model_path: PathBuf, tactics_path: PathBuf, seed: u32) -> Self {
        let mut cfg = WorldConfig::default();
        cfg.seed = seed;
        let sim = SimWorld::new(cfg);
        let policy = Self::try_load_loco(&model_path);
        let tactics_policy = Self::try_load_tactics(&tactics_path);

        Self {
            window: None,
            renderer: None,
            sim,
            world_seed: seed,
            policy,
            model_path,
            tactics_policy,
            tactics_path,
            ai_mode: AiControlMode::Trained,
            show_debug_rays: false,
            keys: HashSet::new(),
            mouse_left: false,
            mouse_right: false,
            cursor_captured: false,
            yaw: 0.0,
            pitch: -0.06,
            last_frame: Instant::now(),
            accumulator: 0.0,
            fps_timer: Instant::now(),
            fps_frames: 0,
            fps: 60.0,
            cached_actions: Vec::new(),
            rng: StdRng::seed_from_u64(0xD057_BEEF),
        }
    }

    fn try_load_loco(path: &PathBuf) -> Option<PolicyCheckpoint> {
        let candidates = if path == &PathBuf::from(DEFAULT_LOCO_PATH) {
            vec![path.clone(), PathBuf::from(FALLBACK_LOCO_PATH)]
        } else {
            vec![path.clone()]
        };

        for p in candidates {
            if let Ok(ckpt) = PolicyCheckpoint::load(&p) {
                if ckpt.obs_dim != HOUND_OBS_DIM || ckpt.act_dim != HOUND_ACT_DIM {
                    eprintln!(
                        "[dust-client] Loco checkpoint {} has obs_dim={} (expected {}), skipping incompatible model.",
                        p.display(),
                        ckpt.obs_dim,
                        HOUND_OBS_DIM
                    );
                    continue;
                }
                println!(
                    "[dust-client] Loaded Layer 1 locomotion policy {} (iter={}, steps={}, stage={}, mean_ret={:.1})",
                    p.display(),
                    ckpt.iteration,
                    ckpt.total_steps,
                    ckpt.curriculum_stage,
                    ckpt.mean_return
                );
                return Some(ckpt);
            }
        }
        println!(
            "[dust-client] No {HOUND_OBS_DIM}-D locomotion model found at {} yet — running in Untrained/Flail mode. Train with `dust-gpu-train` and press F5 to hot-reload!",
            path.display()
        );
        None
    }

    fn try_load_tactics(path: &PathBuf) -> Option<PolicyCheckpoint> {
        match PolicyCheckpoint::load(path) {
            Ok(ckpt) => {
                if ckpt.obs_dim != TACTICS_OBS_DIM || ckpt.act_dim != TACTICS_ACT_DIM {
                    eprintln!(
                        "[dust-client] Tactics checkpoint {} has obs_dim={} (expected {}), using heuristic pack tactics.",
                        path.display(),
                        ckpt.obs_dim,
                        TACTICS_OBS_DIM
                    );
                    return None;
                }
                println!(
                    "[dust-client] Loaded Layer 2 pack tactics policy {} (iter={}, steps={}, stage={})",
                    path.display(),
                    ckpt.iteration,
                    ckpt.total_steps,
                    ckpt.curriculum_stage
                );
                Some(ckpt)
            }
            Err(_) => {
                println!(
                    "[dust-client] No pack tactics model at {} yet — using built-in heuristic pack tactics. Run `cargo run --release --bin tactics_train` and press F5!",
                    path.display()
                );
                None
            }
        }
    }

    fn set_cursor_capture(&mut self, capture: bool) {
        let Some(ref win) = self.window else { return };
        if capture {
            let ok = win
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| win.set_cursor_grab(CursorGrabMode::Confined))
                .is_ok();
            win.set_cursor_visible(!ok);
            self.cursor_captured = ok;
        } else {
            let _ = win.set_cursor_grab(CursorGrabMode::None);
            win.set_cursor_visible(true);
            self.cursor_captured = false;
        }
    }

    fn update_title(&self) {
        let Some(ref win) = self.window else { return };
        let ai_label = match self.ai_mode {
            AiControlMode::Trained => {
                if let Some(ref p) = self.policy {
                    format!("RL iter={} stg={}", p.iteration, p.curriculum_stage)
                } else {
                    "RL (no ckpt -> flail)".to_string()
                }
            }
            AiControlMode::RandomFlail => "RANDOM FLAIL".to_string(),
            AiControlMode::Frozen => "FROZEN".to_string(),
        };
        let rays = if self.show_debug_rays { "ON" } else { "OFF" };
        let lead_stats = self
            .sim
            .hounds
            .first()
            .map(|h| {
                let (_, _, v, _) = h.chassis_state(&self.sim.physics);
                format!(
                    "{:.1}m/s {}legs",
                    Vec3::new(v.x, 0.0, v.z).length(),
                    h.intact_leg_count()
                )
            })
            .unwrap_or_default();
        let tactics_label = if let Some(ref tp) = self.tactics_policy {
            format!("RL(i{})", tp.iteration)
        } else {
            "Heuristic".to_string()
        };
        let mut mode_counts = [0usize; 4];
        for (h, b) in self.sim.hounds.iter().zip(self.sim.brains.iter()) {
            if !h.is_dead() {
                let idx = match b.mode {
                    dust_sim::BehaviorMode::Patrol { .. } => 0,
                    dust_sim::BehaviorMode::Investigate { .. } => 1,
                    dust_sim::BehaviorMode::Combat => 2,
                    dust_sim::BehaviorMode::Search { .. } => 3,
                };
                mode_counts[idx] += 1;
            }
        }
        let title = format!(
            "DUST | {:.0} FPS | Hounds: {} ({}) [P:{} I:{} C:{} S:{}] | Loco: {} | Tactics: {} | Rays(F3):{} Reload(F5) Pack(P) Spawn(G)",
            self.fps,
            self.sim.hounds.len(),
            lead_stats,
            mode_counts[0],
            mode_counts[1],
            mode_counts[2],
            mode_counts[3],
            ai_label,
            tactics_label,
            rays
        );
        win.set_title(&title);
    }

    fn build_player_input(&self) -> PlayerInput {
        let fwd = (self.keys.contains(&KeyCode::KeyW) as i32
            - self.keys.contains(&KeyCode::KeyS) as i32) as f32;
        let right = (self.keys.contains(&KeyCode::KeyD) as i32
            - self.keys.contains(&KeyCode::KeyA) as i32) as f32;

        PlayerInput {
            move_forward: fwd,
            move_right: right,
            sprint: self.keys.contains(&KeyCode::ShiftLeft),
            jump: self.keys.contains(&KeyCode::Space),
            fire: self.mouse_left && self.cursor_captured,
            ads: self.mouse_right && self.cursor_captured,
            reload: self.keys.contains(&KeyCode::KeyR),
            yaw: self.yaw,
            pitch: self.pitch,
        }
    }

    fn step_simulation(&mut self) {
        // 1. Layer 2 Pack Tactics tick at 4 Hz (every 15 physics ticks)
        if self.sim.tick % TACTICS_REPEAT == 0 {
            if let Some(ref tactics_ckpt) = self.tactics_policy {
                let tac_obs = self.sim.observe_tactics();
                if !tac_obs.is_empty() {
                    let tac_acts: Vec<(usize, Vec<f32>)> = tac_obs
                        .iter()
                        .map(|(idx, obs)| (*idx, tactics_ckpt.infer(obs)))
                        .collect();
                    self.sim.apply_tactics_actions(&tac_acts);
                }
            } else {
                self.sim.apply_heuristic_tactics();
            }
        }

        // 2. Layer 1 Locomotion policy tick at 20 Hz (every 3 physics ticks)
        if self.sim.tick % (HOUND_ACTION_REPEAT as u64) == 0
            || self.cached_actions.len() != self.sim.hounds.len()
        {
            let observations = self.sim.observe_hounds();
            self.cached_actions.clear();

            for obs in &observations {
                let act = match self.ai_mode {
                    AiControlMode::Trained => {
                        if let Some(ref ckpt) = self.policy {
                            ckpt.infer(obs)
                        } else {
                            // Playful sinusoidal + random puppy flail when no checkpoint exists
                            let t = self.sim.tick as f32 * 0.08;
                            (0..HOUND_ACT_DIM)
                                .map(|j| {
                                    (t + j as f32 * 0.9).sin() * 0.55
                                        + self.rng.gen_range(-0.25..0.25)
                                })
                                .collect()
                        }
                    }
                    AiControlMode::RandomFlail => (0..HOUND_ACT_DIM)
                        .map(|_| self.rng.gen_range(-0.9..0.9))
                        .collect(),
                    AiControlMode::Frozen => vec![0.0; HOUND_ACT_DIM],
                };
                self.cached_actions.push(act);
            }
            self.sim.apply_hound_actions(&self.cached_actions);
        }

        let input = self.build_player_input();
        self.sim.step(&input);
    }

    fn regenerate_world(&mut self) {
        self.world_seed = self.rng.next_u32();
        let mut cfg = WorldConfig::default();
        cfg.seed = self.world_seed;
        self.sim = SimWorld::new(cfg);
        self.cached_actions.clear();
        if let Some(ref mut r) = self.renderer {
            r.rebuild_terrain(&self.sim.world);
        }
        println!(
            "[dust-client] Regenerated procedural world with seed {}",
            self.world_seed
        );
    }
}

impl ApplicationHandler for DustApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Project DUST — Custom Rust Engine + RL Sandbox")
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let renderer = Renderer::new(window.clone(), &self.sim.world);

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.set_cursor_capture(true);
        self.update_title();

        println!("\n=== PROJECT DUST CONTROLS ===");
        println!("  WASD / Shift / Space : Move / Sprint / Jump");
        println!("  Mouse / LMB / RMB / R: Look / Fire Assault Rifle / ADS / Reload");
        println!("  F3                   : Toggle 3D AI Vision Overlay (Raycast Feelers)");
        println!(
            "  F5                   : Hot-reload Loco ({}) & Tactics ({})",
            self.model_path.display(),
            self.tactics_path.display()
        );
        println!("  F6                   : Cycle AI mode (Trained -> Random Flail -> Frozen)");
        println!("  G                    : Spawn a solo Hound where you are aiming");
        println!("  P                    : Spawn a 3-Hound Patrol Pack at your crosshair");
        println!("  K                    : Sever a leg on nearest Hound (test 3-leg hobble)");
        println!("  F                    : Flip/launch nearest Hound onto its back (test kip-up!)");
        println!("  N                    : Regenerate procedural world (new seed)");
        println!("  Esc                  : Release mouse (press Esc again to quit)");
        println!("=============================\n");
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if self.cursor_captured {
                let sens = if self.mouse_right { 0.0014 } else { 0.0022 };
                self.yaw -= dx as f32 * sens;
                self.pitch = (self.pitch - dy as f32 * sens).clamp(-1.46, 1.46);
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(ref mut r) = self.renderer {
                    r.resize(size.width, size.height);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => {
                        if pressed && !self.cursor_captured {
                            self.set_cursor_capture(true);
                        }
                        self.mouse_left = pressed;
                    }
                    MouseButton::Right => self.mouse_right = pressed,
                    _ => {}
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else {
                    return;
                };
                if event.state == ElementState::Pressed {
                    self.keys.insert(code);
                    if !event.repeat {
                        match code {
                            KeyCode::Escape => {
                                if self.cursor_captured {
                                    self.set_cursor_capture(false);
                                } else {
                                    event_loop.exit();
                                }
                            }
                            KeyCode::F3 => {
                                self.show_debug_rays = !self.show_debug_rays;
                                self.update_title();
                            }
                            KeyCode::F5 => {
                                self.policy = Self::try_load_loco(&self.model_path);
                                self.tactics_policy = Self::try_load_tactics(&self.tactics_path);
                                self.ai_mode = AiControlMode::Trained;
                                self.update_title();
                            }
                            KeyCode::F6 => {
                                self.ai_mode = match self.ai_mode {
                                    AiControlMode::Trained => AiControlMode::RandomFlail,
                                    AiControlMode::RandomFlail => AiControlMode::Frozen,
                                    AiControlMode::Frozen => AiControlMode::Trained,
                                };
                                self.update_title();
                            }
                            KeyCode::KeyG => {
                                self.sim.player.yaw = self.yaw;
                                self.sim.player.pitch = self.pitch;
                                match self.sim.spawn_hound_at_aim() {
                                    Ok(pos) => {
                                        println!(
                                            "[dust-client] Spawned Hound at ({:.1}, {:.1}, {:.1})! Total active: {}",
                                            pos.x,
                                            pos.y,
                                            pos.z,
                                            self.sim.hounds.len()
                                        );
                                        self.update_title();
                                    }
                                    Err(reason) => {
                                        println!("[dust-client] Cannot spawn Hound: {reason}");
                                    }
                                }
                            }
                            KeyCode::KeyP => {
                                self.sim.player.yaw = self.yaw;
                                self.sim.player.pitch = self.pitch;
                                match self.sim.spawn_hound_pack_at_aim(3) {
                                    Ok(pos) => {
                                        println!(
                                            "[dust-client] Spawned 3-Hound Patrol Pack at ({:.1}, {:.1}, {:.1})! Total active: {}",
                                            pos.x,
                                            pos.y,
                                            pos.z,
                                            self.sim.hounds.len()
                                        );
                                        self.update_title();
                                    }
                                    Err(reason) => {
                                        println!("[dust-client] Cannot spawn Pack: {reason}");
                                    }
                                }
                            }
                            KeyCode::KeyK => {
                                if self.sim.sever_nearest_hound_leg() {
                                    println!("[dust-client] Severed a leg on nearest Hound!");
                                }
                                self.update_title();
                            }
                            KeyCode::KeyF => {
                                if self.sim.flip_nearest_hound() {
                                    println!(
                                        "[dust-client] Flipped nearest Hound onto its side/back!"
                                    );
                                }
                            }
                            KeyCode::KeyN => {
                                self.regenerate_world();
                                self.update_title();
                            }
                            _ => {}
                        }
                    }
                } else {
                    self.keys.remove(&code);
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let frame_dt = (now - self.last_frame).as_secs_f32().min(0.1);
                self.last_frame = now;

                self.accumulator += frame_dt;
                let mut steps = 0;
                while self.accumulator >= SIM_DT && steps < 4 {
                    self.step_simulation();
                    self.accumulator -= SIM_DT;
                    steps += 1;
                }

                let impacts = self.sim.drain_impact_events();
                let snap = self.sim.snapshot(self.show_debug_rays);
                let has_policy = self.policy.is_some();
                if let Some(ref mut r) = self.renderer {
                    match r.render(
                        &snap,
                        frame_dt,
                        &impacts,
                        &self.sim.world.sampler,
                        self.ai_mode,
                        has_policy,
                    ) {
                        Ok(()) => {}
                        Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                            if let Some(ref win) = self.window {
                                let sz = win.inner_size();
                                r.resize(sz.width, sz.height);
                            }
                        }
                        Err(e) => eprintln!("[dust-client] render error: {e:?}"),
                    }
                }

                self.fps_frames += 1;
                let fps_elapsed = self.fps_timer.elapsed().as_secs_f32();
                if fps_elapsed >= 0.5 {
                    self.fps = self.fps_frames as f32 / fps_elapsed;
                    self.fps_frames = 0;
                    self.fps_timer = Instant::now();
                    self.update_title();
                }

                if let Some(ref win) = self.window {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(ref win) = self.window {
            win.request_redraw();
        }
    }
}

fn main() {
    let mut model_path = PathBuf::from(DEFAULT_LOCO_PATH);
    let mut tactics_path = PathBuf::from(DEFAULT_TACTICS_PATH);
    let mut seed = 1337u32;

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--model" | "--loco" => {
                if let Some(p) = it.next() {
                    model_path = PathBuf::from(p);
                }
            }
            "--tactics" => {
                if let Some(p) = it.next() {
                    tactics_path = PathBuf::from(p);
                }
            }
            "--seed" => {
                if let Some(s) = it.next() {
                    seed = s.parse().expect("invalid --seed");
                }
            }
            _ => {}
        }
    }

    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = DustApp::new(model_path, tactics_path, seed);
    event_loop.run_app(&mut app).expect("event loop error");
}
