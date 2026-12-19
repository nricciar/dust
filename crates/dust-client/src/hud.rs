use dust_sim::SimSnapshot;

use crate::render::mesh::HudVertex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiControlMode {
    Trained,
    RandomFlail,
    Frozen,
}

fn push_quad(out: &mut Vec<HudVertex>, x0: f32, y0: f32, x1: f32, y1: f32, color: [f32; 4]) {
    out.extend_from_slice(&[
        HudVertex {
            pos: [x0, y0],
            color,
        },
        HudVertex {
            pos: [x1, y0],
            color,
        },
        HudVertex {
            pos: [x1, y1],
            color,
        },
        HudVertex {
            pos: [x0, y0],
            color,
        },
        HudVertex {
            pos: [x1, y1],
            color,
        },
        HudVertex {
            pos: [x0, y1],
            color,
        },
    ]);
}

/// Build clean screen-space HUD quads (crosshair, hitmarker, damage flash, HP, ammo, AI badge).
pub fn build_hud_vertices(
    snap: &SimSnapshot,
    aspect: f32,
    ai_mode: AiControlMode,
    has_policy: bool,
) -> Vec<HudVertex> {
    let mut verts = Vec::with_capacity(256);
    let inv_aspect = 1.0 / aspect.max(0.5);

    // 1. Subtle red damage vignette border when a Hound strikes the player
    if snap.damage_flash > 0.01 {
        let a = snap.damage_flash * 0.38;
        let c = [0.95, 0.12, 0.08, a];
        push_quad(&mut verts, -1.0, 0.88, 1.0, 1.0, c);
        push_quad(&mut verts, -1.0, -1.0, 1.0, -0.88, c);
        push_quad(&mut verts, -1.0, -0.88, -0.92, 0.88, c);
        push_quad(&mut verts, 0.92, -0.88, 1.0, 0.88, c);
    }

    // 2. Dynamic Crosshair (tightens in ADS, blooms on recoil)
    let gap = (0.012 + snap.recoil_kick * 0.018) * (1.0 - snap.ads_blend * 0.55);
    let len = 0.018 * (1.0 - snap.ads_blend * 0.35);
    let thick = 0.0028;
    let ch_col = [0.96, 0.96, 0.92, 0.88];

    // Left / Right ticks
    push_quad(
        &mut verts,
        -(gap + len) * inv_aspect,
        -thick,
        -gap * inv_aspect,
        thick,
        ch_col,
    );
    push_quad(
        &mut verts,
        gap * inv_aspect,
        -thick,
        (gap + len) * inv_aspect,
        thick,
        ch_col,
    );
    // Top / Bottom ticks
    push_quad(
        &mut verts,
        -thick * inv_aspect,
        gap,
        thick * inv_aspect,
        gap + len,
        ch_col,
    );
    push_quad(
        &mut verts,
        -thick * inv_aspect,
        -(gap + len),
        thick * inv_aspect,
        -gap,
        ch_col,
    );
    // Center dot
    push_quad(
        &mut verts,
        -0.0025 * inv_aspect,
        -0.0025,
        0.0025 * inv_aspect,
        0.0025,
        [1.0, 0.45, 0.2, 0.9],
    );

    // 3. Crisp Hitmarker X when bullets land on a hound
    if snap.hitmarker > 0.01 {
        let hm_col = [1.0, 0.22, 0.12, snap.hitmarker];
        let d0 = 0.012;
        let d1 = 0.032;
        let t = 0.0038;
        for &(sx, sy) in &[(-1.0_f32, 1.0_f32), (1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
            let p0x = sx * d0 * inv_aspect;
            let p0y = sy * d0;
            let p1x = sx * d1 * inv_aspect;
            let p1y = sy * d1;
            let nx = -sy * t * inv_aspect;
            let ny = sx * t;
            verts.extend_from_slice(&[
                HudVertex {
                    pos: [p0x - nx, p0y - ny],
                    color: hm_col,
                },
                HudVertex {
                    pos: [p0x + nx, p0y + ny],
                    color: hm_col,
                },
                HudVertex {
                    pos: [p1x + nx, p1y + ny],
                    color: hm_col,
                },
                HudVertex {
                    pos: [p0x - nx, p0y - ny],
                    color: hm_col,
                },
                HudVertex {
                    pos: [p1x + nx, p1y + ny],
                    color: hm_col,
                },
                HudVertex {
                    pos: [p1x - nx, p1y - ny],
                    color: hm_col,
                },
            ]);
        }
    }

    // 4. Bottom-Left Player Health Bar
    let hp_frac = (snap.player_hp / snap.player_max_hp).clamp(0.0, 1.0);
    let bx0 = -0.94;
    let by0 = -0.92;
    let bw = 0.34;
    let bh = 0.034;
    push_quad(
        &mut verts,
        bx0 - 0.006,
        by0 - 0.008,
        bx0 + bw + 0.006,
        by0 + bh + 0.008,
        [0.06, 0.07, 0.09, 0.72],
    );
    let hp_col = if hp_frac > 0.35 {
        [0.24, 0.78, 0.42, 0.92]
    } else {
        [0.92, 0.22, 0.16, 0.95]
    };
    push_quad(&mut verts, bx0, by0, bx0 + bw * hp_frac, by0 + bh, hp_col);

    // 5. Bottom-Right Assault Rifle Magazine & Reload Bar
    let ax1 = 0.94;
    let aw = 0.36;
    let ax0 = ax1 - aw;
    let ay0 = -0.92;
    let ah = 0.034;
    push_quad(
        &mut verts,
        ax0 - 0.006,
        ay0 - 0.008,
        ax1 + 0.006,
        ay0 + ah + 0.008,
        [0.06, 0.07, 0.09, 0.72],
    );

    if snap.reloading {
        let prog = 1.0 - snap.reload_frac;
        push_quad(
            &mut verts,
            ax0,
            ay0,
            ax0 + aw * prog,
            ay0 + ah,
            [0.95, 0.65, 0.18, 0.92],
        );
    } else {
        let mag = snap.mag_size.max(1) as usize;
        let seg_w = aw / mag as f32;
        for i in 0..mag {
            let sx0 = ax0 + i as f32 * seg_w + 0.0015;
            let sx1 = ax0 + (i + 1) as f32 * seg_w - 0.0015;
            let col = if (i as u32) < snap.ammo {
                [0.92, 0.72, 0.28, 0.92]
            } else {
                [0.25, 0.22, 0.18, 0.45]
            };
            push_quad(&mut verts, sx0, ay0, sx1, ay0 + ah, col);
        }
    }

    // 6. Top-Left AI Mode Status Indicator Pill
    let pill_col = match ai_mode {
        AiControlMode::Trained if has_policy => [0.22, 0.85, 0.48, 0.92],
        AiControlMode::Trained => [0.95, 0.62, 0.15, 0.92],
        AiControlMode::RandomFlail => [0.95, 0.45, 0.18, 0.92],
        AiControlMode::Frozen => [0.55, 0.60, 0.68, 0.85],
    };
    push_quad(
        &mut verts,
        -0.95,
        0.89,
        -0.91,
        0.94,
        [0.06, 0.07, 0.09, 0.75],
    );
    push_quad(&mut verts, -0.945, 0.897, -0.915, 0.933, pill_col);

    // 7. Pack Alert State Indicator Pill (Red = Combat, Orange = Search, Yellow = Investigate, Teal = Patrol)
    if snap.alive_hounds > 0 {
        let alert_col = if snap.mode_counts[2] > 0 {
            [0.96, 0.18, 0.12, 0.94] // Combat
        } else if snap.mode_counts[3] > 0 {
            [0.98, 0.50, 0.10, 0.94] // Search
        } else if snap.mode_counts[1] > 0 {
            [0.98, 0.84, 0.16, 0.94] // Investigate
        } else {
            [0.18, 0.82, 0.86, 0.88] // Patrol
        };
        push_quad(
            &mut verts,
            -0.90,
            0.89,
            -0.86,
            0.94,
            [0.06, 0.07, 0.09, 0.75],
        );
        push_quad(&mut verts, -0.895, 0.897, -0.865, 0.933, alert_col);
    }

    verts
}
