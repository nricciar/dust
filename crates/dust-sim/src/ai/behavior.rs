use glam::Vec3;
use rand::Rng;

use crate::ai::LocomotionCommand;
use crate::ai::perception::{PerceptionConfig, TargetBelief};
use crate::ai::territory::Territory;
use crate::world::ProceduralWorld;

/// High-level behavior state for an AI Hound (Layer 3 deterministic FSM).
/// No flee state — robotic Hounds commit aggressively without self-preservation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BehaviorMode {
    /// Default roaming / guarding assigned `Territory`.
    Patrol {
        waypoint: Vec3,
        pause_timer: f32,
        look_yaw: f32,
    },
    /// Cautious check of a heard sound or partial visual glimpse.
    Investigate {
        stimulus_pos: Vec3,
        timer: f32,
        arrived: bool,
    },
    /// Confirmed engagement — Layer 2 Pack Tactics drives flanking, baiting, and pouncing.
    Combat,
    /// Lost LOS during Combat — intercept predicted trajectory & sweep cover before giving up.
    Search {
        last_pos: Vec3,
        last_vel: Vec3,
        timer: f32,
        sweep_angle: f32,
    },
}

impl BehaviorMode {
    pub fn short_label(&self) -> &'static str {
        match self {
            Self::Patrol { .. } => "PATROL",
            Self::Investigate { .. } => "INVESTIGATE",
            Self::Combat => "COMBAT",
            Self::Search { .. } => "SEARCH",
        }
    }

    pub fn is_tactical(&self) -> bool {
        matches!(self, Self::Combat | Self::Search { .. })
    }
}

/// Complete Layer 3 + Layer 2 runtime brain paired 1:1 with each `HoundRig` in `SimWorld`.
#[derive(Clone, Debug)]
pub struct HoundBrain {
    pub pack_id: u32,
    pub slot_in_pack: u32,
    pub territory: Territory,
    pub perception_cfg: PerceptionConfig,
    pub belief: TargetBelief,
    pub mode: BehaviorMode,
    pub current_cmd: LocomotionCommand,
    /// Learned continuous pack coordination signal `[-1, 1]` output by Layer 2 tactics.
    pub pack_ping: f32,
    /// Seconds before entering Search after losing LOS during Combat.
    pub los_grace_secs: f32,
    /// Seconds spent searching before giving up and returning to Patrol.
    pub give_up_secs: f32,
    /// Seconds spent investigating a stimulus before giving up.
    pub investigate_timeout_secs: f32,
    /// Internal simulation clock for territory sector coverage tracking.
    pub sim_time: f32,
    /// Cached flag indicating whether this Hound is currently inside the player's frontal aim cone.
    pub in_player_aim_cone: bool,
    /// Low-pass smoothed horizontal steering direction from Layer 2 to prevent 4 Hz waypoint jitter.
    pub smoothed_tactical_dir: Vec3,
}

impl HoundBrain {
    pub fn new(
        pack_id: u32,
        slot_in_pack: u32,
        territory: Territory,
        spawn_pos: Vec3,
        world: &ProceduralWorld,
        rng: &mut impl Rng,
    ) -> Self {
        let mut territory = territory;
        let first_wp = territory.next_patrol_point(spawn_pos, world, 0.0, rng);
        let init_cmd = LocomotionCommand::patrol(first_wp);
        Self {
            pack_id,
            slot_in_pack,
            territory,
            perception_cfg: PerceptionConfig::default(),
            belief: TargetBelief::default(),
            mode: BehaviorMode::Patrol {
                waypoint: first_wp,
                pause_timer: 0.0,
                look_yaw: 0.0,
            },
            current_cmd: init_cmd,
            pack_ping: 0.0,
            los_grace_secs: 2.2,
            give_up_secs: 16.0,
            investigate_timeout_secs: 9.0,
            sim_time: 0.0,
            in_player_aim_cone: false,
            smoothed_tactical_dir: Vec3::ZERO,
        }
    }

    /// Advance the Layer 3 Behavior Mode FSM based on updated `self.belief`.
    /// Sets `self.current_cmd` directly for `Patrol` and `Investigate`; for `Combat` and `Search`,
    /// Layer 2 (RL policy or heuristic fallback) overwrites `self.current_cmd` on the 4 Hz tactical tick.
    pub fn step_fsm(
        &mut self,
        chassis_pos: Vec3,
        world: &ProceduralWorld,
        dt: f32,
        rng: &mut impl Rng,
    ) {
        self.sim_time += dt;
        self.territory.mark_visited(chassis_pos, self.sim_time);

        // 1. High-priority promotion to Combat on confirmed detection or bullet hit
        if self.belief.suspicion >= 1.0
            && (self.belief.has_los || self.belief.time_since_seen < self.los_grace_secs)
        {
            if !matches!(self.mode, BehaviorMode::Combat) {
                self.mode = BehaviorMode::Combat;
            }
            return;
        }

        match self.mode {
            BehaviorMode::Patrol {
                mut waypoint,
                mut pause_timer,
                mut look_yaw,
            } => {
                // Heard something or caught a fleeting glimpse -> Investigate!
                if let Some(noise_pos) = self.belief.last_heard_pos {
                    self.mode = BehaviorMode::Investigate {
                        stimulus_pos: noise_pos,
                        timer: 0.0,
                        arrived: false,
                    };
                    self.current_cmd = LocomotionCommand {
                        waypoint: noise_pos,
                        desired_speed: 0.55,
                    };
                    return;
                }
                if self.belief.suspicion >= 0.35 && self.belief.has_known_target {
                    let pos = self.belief.last_seen_pos;
                    self.mode = BehaviorMode::Investigate {
                        stimulus_pos: pos,
                        timer: 0.0,
                        arrived: false,
                    };
                    self.current_cmd = LocomotionCommand {
                        waypoint: pos,
                        desired_speed: 0.55,
                    };
                    return;
                }

                let dist_xz =
                    Vec3::new(waypoint.x - chassis_pos.x, 0.0, waypoint.z - chassis_pos.z).length();
                if pause_timer > 0.0 {
                    pause_timer = (pause_timer - dt).max(0.0);
                    let look_dir = Vec3::new(-look_yaw.sin(), 0.0, -look_yaw.cos());
                    let look_pt = chassis_pos + look_dir * 14.0;
                    self.current_cmd =
                        LocomotionCommand::hold_looking_at(chassis_pos, Some(look_pt));
                    if pause_timer <= 0.0 {
                        waypoint = self.territory.next_patrol_point(
                            chassis_pos,
                            world,
                            self.sim_time,
                            rng,
                        );
                        self.current_cmd = LocomotionCommand::patrol(waypoint);
                    }
                } else if dist_xz < 2.6 {
                    pause_timer = rng.gen_range(1.4..3.0);
                    look_yaw = rng.gen_range(0.0..std::f32::consts::TAU);
                    let look_dir = Vec3::new(-look_yaw.sin(), 0.0, -look_yaw.cos());
                    self.current_cmd = LocomotionCommand::hold_looking_at(
                        chassis_pos,
                        Some(chassis_pos + look_dir * 14.0),
                    );
                } else {
                    self.current_cmd = LocomotionCommand::patrol(waypoint);
                }

                self.mode = BehaviorMode::Patrol {
                    waypoint,
                    pause_timer,
                    look_yaw,
                };
            }

            BehaviorMode::Investigate {
                mut stimulus_pos,
                mut timer,
                mut arrived,
            } => {
                timer += dt;
                if let Some(noise_pos) = self.belief.last_heard_pos {
                    stimulus_pos = noise_pos;
                    arrived = false;
                    timer = timer.min(2.0);
                }

                let dist_xz = Vec3::new(
                    stimulus_pos.x - chassis_pos.x,
                    0.0,
                    stimulus_pos.z - chassis_pos.z,
                )
                .length();
                if dist_xz < 2.6 {
                    arrived = true;
                }

                if timer >= self.investigate_timeout_secs
                    || (arrived && timer >= 3.5 && self.belief.suspicion < 0.25)
                {
                    // Nothing found -> return cleanly to Patrol in home territory
                    let wp =
                        self.territory
                            .next_patrol_point(chassis_pos, world, self.sim_time, rng);
                    self.mode = BehaviorMode::Patrol {
                        waypoint: wp,
                        pause_timer: 0.0,
                        look_yaw: 0.0,
                    };
                    self.current_cmd = LocomotionCommand::patrol(wp);
                    self.pack_ping = 0.0;
                    return;
                }

                if arrived {
                    // Calm planted scan at stimulus point
                    let scan_ang = self.sim_time * 0.8 + self.slot_in_pack as f32 * 1.5;
                    let look_pt =
                        chassis_pos + Vec3::new(scan_ang.cos(), 0.0, scan_ang.sin()) * 14.0;
                    self.current_cmd =
                        LocomotionCommand::hold_looking_at(chassis_pos, Some(look_pt));
                } else {
                    self.current_cmd = LocomotionCommand {
                        waypoint: stimulus_pos,
                        desired_speed: 0.55,
                    };
                }

                self.mode = BehaviorMode::Investigate {
                    stimulus_pos,
                    timer,
                    arrived,
                };
            }

            BehaviorMode::Combat => {
                if !self.belief.has_los && self.belief.time_since_seen >= self.los_grace_secs {
                    // Lost sight -> transition to Search mode, fanning packmates out by slot!
                    let sweep_sign = if self.slot_in_pack % 2 == 0 {
                        1.0_f32
                    } else {
                        -1.0_f32
                    };
                    let sweep_angle = sweep_sign * (0.45 + 0.35 * (self.slot_in_pack / 2) as f32);
                    self.mode = BehaviorMode::Search {
                        last_pos: self.belief.last_seen_pos,
                        last_vel: self.belief.last_seen_vel,
                        timer: 0.0,
                        sweep_angle,
                    };
                }
            }

            BehaviorMode::Search {
                mut last_pos,
                mut last_vel,
                mut timer,
                sweep_angle,
            } => {
                timer += dt;
                // Fresh sound during search updates last_pos and refreshes search clock
                if let Some(noise_pos) = self.belief.last_heard_pos {
                    last_pos = noise_pos;
                    last_vel = Vec3::ZERO;
                    timer = (timer - 4.0).max(0.0);
                    self.belief.last_seen_pos = noise_pos;
                }

                if timer >= self.give_up_secs {
                    // Give up -> reset belief and return to Patrol
                    self.belief.suspicion = 0.0;
                    self.belief.has_known_target = false;
                    self.pack_ping = 0.0;
                    let wp =
                        self.territory
                            .next_patrol_point(chassis_pos, world, self.sim_time, rng);
                    self.mode = BehaviorMode::Patrol {
                        waypoint: wp,
                        pause_timer: 0.0,
                        look_yaw: 0.0,
                    };
                    self.current_cmd = LocomotionCommand::patrol(wp);
                    return;
                }

                self.mode = BehaviorMode::Search {
                    last_pos,
                    last_vel,
                    timer,
                    sweep_angle,
                };
            }
        }
    }
}
