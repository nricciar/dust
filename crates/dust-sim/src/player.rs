use glam::{Quat, Vec3};
use rapier3d::control::{CharacterAutostep, CharacterLength, KinematicCharacterController};
use rapier3d::prelude::*;

use crate::physics::{
    GROUP_AGENT, GROUP_PLAYER, GROUP_STRUCTURE, GROUP_TERRAIN, PhysicsWorld, WORLD_SOLID_GROUPS,
    to_na_iso, to_na_vec,
};

pub const PLAYER_RADIUS: f32 = 0.36;
pub const PLAYER_HALF_HEIGHT: f32 = 0.56; // Total capsule height = 2*(0.56 + 0.36) = 1.84m
pub const PLAYER_EYE_OFFSET: f32 = 0.72;

#[derive(Clone, Copy, Debug, Default)]
pub struct PlayerInput {
    pub move_forward: f32, // -1..1
    pub move_right: f32,   // -1..1
    pub sprint: bool,
    pub jump: bool,
    pub fire: bool,
    pub ads: bool,
    pub reload: bool,
    pub yaw: f32,
    pub pitch: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ShotResult {
    pub origin: Vec3,
    pub end: Vec3,
    pub hit_normal: Option<Vec3>,
    pub hit_collider: Option<ColliderHandle>,
    pub hit_body: Option<RigidBodyHandle>,
    pub impulse: Vec3,
    pub damage: f32,
}

pub struct Player {
    pub position: Vec3,
    pub velocity: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub grounded: bool,
    pub coyote_timer: f32,
    pub collider: ColliderHandle,
    pub body: RigidBodyHandle,
    pub hp: f32,
    pub max_hp: f32,

    // Assault rifle state
    pub ammo: u32,
    pub mag_size: u32,
    pub fire_cooldown: f32,
    pub reload_timer: f32,
    pub recoil_kick: f32,
    pub muzzle_flash_timer: f32,
    pub ads_blend: f32,
    pub walk_bob_phase: f32,
    pub hitmarker_timer: f32,
    pub damage_flash_timer: f32,
}

impl Player {
    pub fn spawn(physics: &mut PhysicsWorld, position: Vec3) -> Self {
        let rb = RigidBodyBuilder::kinematic_position_based()
            .position(to_na_iso(position, Quat::IDENTITY))
            .build();
        let body = physics.rigid_body_set.insert(rb);

        let col = ColliderBuilder::capsule_y(PLAYER_HALF_HEIGHT, PLAYER_RADIUS)
            .collision_groups(InteractionGroups::new(
                GROUP_PLAYER,
                GROUP_TERRAIN | GROUP_STRUCTURE | GROUP_AGENT,
            ))
            .build();
        let collider =
            physics
                .collider_set
                .insert_with_parent(col, body, &mut physics.rigid_body_set);

        Self {
            position,
            velocity: Vec3::ZERO,
            yaw: 0.0,
            pitch: -0.05,
            grounded: false,
            coyote_timer: 0.0,
            collider,
            body,
            hp: 100.0,
            max_hp: 100.0,
            ammo: 30,
            mag_size: 30,
            fire_cooldown: 0.0,
            reload_timer: 0.0,
            recoil_kick: 0.0,
            muzzle_flash_timer: 0.0,
            ads_blend: 0.0,
            walk_bob_phase: 0.0,
            hitmarker_timer: 0.0,
            damage_flash_timer: 0.0,
        }
    }

    pub fn eye_position(&self) -> Vec3 {
        let bob = if self.grounded {
            (self.walk_bob_phase * 2.0).sin() * 0.035 * (1.0 - self.ads_blend * 0.7)
        } else {
            0.0
        };
        self.position + Vec3::new(0.0, PLAYER_EYE_OFFSET + bob, 0.0)
    }

    pub fn look_direction(&self) -> Vec3 {
        let pitch_effective = (self.pitch + self.recoil_kick * 0.045).clamp(-1.48, 1.48);
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = pitch_effective.sin_cos();
        Vec3::new(-sy * cp, sp, -cy * cp).normalize()
    }

    pub fn forward_xz(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(-sy, 0.0, -cy).normalize()
    }

    pub fn right_xz(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(cy, 0.0, -sy).normalize()
    }

    pub fn step(
        &mut self,
        input: &PlayerInput,
        physics: &mut PhysicsWorld,
        dt: f32,
        world_half_extent: f32,
    ) -> Option<ShotResult> {
        self.yaw = input.yaw;
        self.pitch = input.pitch.clamp(-1.48, 1.48);

        let wish_dir = (self.forward_xz() * input.move_forward
            + self.right_xz() * input.move_right)
            .normalize_or_zero();
        let target_speed = if input.ads {
            3.0
        } else if input.sprint && input.move_forward > 0.1 {
            7.2
        } else {
            4.6
        };

        let target_vel_xz = wish_dir * target_speed;
        let accel = if self.grounded { 14.0 } else { 4.0 };
        let blend = (accel * dt).min(1.0);
        self.velocity.x += (target_vel_xz.x - self.velocity.x) * blend;
        self.velocity.z += (target_vel_xz.z - self.velocity.z) * blend;

        if self.grounded {
            self.coyote_timer = 0.12;
        } else {
            self.coyote_timer = (self.coyote_timer - dt).max(0.0);
        }

        if input.jump && self.coyote_timer > 0.0 {
            self.velocity.y = 6.8;
            self.grounded = false;
            self.coyote_timer = 0.0;
        }

        // Gravity
        self.velocity.y -= 18.5 * dt;
        self.velocity.y = self.velocity.y.max(-32.0);

        let desired = self.velocity * dt;

        let mut controller = KinematicCharacterController::default();
        controller.offset = CharacterLength::Absolute(0.03);
        controller.max_slope_climb_angle = 50.0_f32.to_radians();
        controller.min_slope_slide_angle = 55.0_f32.to_radians();
        controller.autostep = Some(CharacterAutostep {
            max_height: CharacterLength::Absolute(0.45),
            min_width: CharacterLength::Absolute(0.25),
            include_dynamic_bodies: false,
        });
        controller.snap_to_ground = if self.velocity.y <= 0.0 {
            Some(CharacterLength::Absolute(0.28))
        } else {
            None
        };

        let shape = Capsule::new_y(PLAYER_HALF_HEIGHT, PLAYER_RADIUS);
        let char_pos = to_na_iso(self.position, Quat::IDENTITY);
        let filter = QueryFilter::default()
            .groups(InteractionGroups::new(GROUP_PLAYER, WORLD_SOLID_GROUPS))
            .exclude_collider(self.collider);

        let movement = controller.move_shape(
            dt,
            &physics.rigid_body_set,
            &physics.collider_set,
            &physics.query_pipeline,
            &shape,
            &char_pos,
            to_na_vec(desired),
            filter,
            |_| {},
        );

        self.position.x += movement.translation.x;
        self.position.y += movement.translation.y;
        self.position.z += movement.translation.z;
        self.grounded = movement.grounded;

        if self.grounded && self.velocity.y < 0.0 {
            self.velocity.y = -0.5;
        }

        // Clamp within world basin bounds
        let bound = world_half_extent - 2.5;
        self.position.x = self.position.x.clamp(-bound, bound);
        self.position.z = self.position.z.clamp(-bound, bound);

        if let Some(rb) = physics.rigid_body_set.get_mut(self.body) {
            rb.set_next_kinematic_position(to_na_iso(self.position, Quat::IDENTITY));
        }

        let horiz_speed = Vec3::new(self.velocity.x, 0.0, self.velocity.z).length();
        if self.grounded && horiz_speed > 0.4 {
            self.walk_bob_phase += dt * horiz_speed * 1.15;
        }

        // Timers
        self.fire_cooldown = (self.fire_cooldown - dt).max(0.0);
        self.muzzle_flash_timer = (self.muzzle_flash_timer - dt).max(0.0);
        self.hitmarker_timer = (self.hitmarker_timer - dt).max(0.0);
        self.damage_flash_timer = (self.damage_flash_timer - dt).max(0.0);
        self.recoil_kick = (self.recoil_kick - dt * 6.5).max(0.0);

        let ads_target = if input.ads { 1.0 } else { 0.0 };
        self.ads_blend += (ads_target - self.ads_blend) * (dt * 12.0).min(1.0);

        if self.reload_timer > 0.0 {
            self.reload_timer -= dt;
            if self.reload_timer <= 0.0 {
                self.reload_timer = 0.0;
                self.ammo = self.mag_size;
            }
        } else if input.reload && self.ammo < self.mag_size {
            self.reload_timer = 1.5;
        }

        // Firing assault rifle (~600 RPM -> 0.10s between shots)
        if input.fire && self.fire_cooldown <= 0.0 && self.reload_timer <= 0.0 {
            if self.ammo == 0 {
                self.reload_timer = 1.5;
                return None;
            }
            self.ammo -= 1;
            self.fire_cooldown = 0.10;
            self.muzzle_flash_timer = 0.045;
            self.recoil_kick = (self.recoil_kick + 0.42).min(1.8);

            let eye = self.eye_position();
            let dir = self.look_direction();
            let max_range = 140.0;
            let shot_groups =
                InteractionGroups::new(GROUP_PLAYER, GROUP_TERRAIN | GROUP_STRUCTURE | GROUP_AGENT);
            let hit = physics.cast_ray(eye, dir, max_range, shot_groups, Some(self.collider));

            let (end, hit_normal, hit_collider, hit_body) = if let Some(h) = hit {
                (h.point, Some(h.normal), Some(h.collider), h.rigid_body)
            } else {
                (eye + dir * max_range, None, None, None)
            };

            // Punchy assault-rifle stagger impulse (8.5 N*s per 600-RPM round: visibly rocks & staggers
            // an armored 17.5kg hound without cannonball-flipping it on a single bullet!)
            let impulse = dir * 8.5 + Vec3::new(0.0, 1.5, 0.0);
            return Some(ShotResult {
                origin: eye + self.right_xz() * (0.16 * (1.0 - self.ads_blend)) - Vec3::Y * 0.12
                    + dir * 0.45,
                end,
                hit_normal,
                hit_collider,
                hit_body,
                impulse,
                damage: 24.0,
            });
        }

        None
    }
}
