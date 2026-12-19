// ============================================================================
// Project DUST — Custom wgpu Shaders (SDR Filmic PBR, PCF Shadows, Point Lights,
// Procedural Desert Micro-Detail, Mie Atmosphere, & Billboard Particle VFX)
// ============================================================================

const PI: f32 = 3.14159265359;

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,   // xyz = world pos, w = elapsed_time
    camera_right: vec4<f32>, // xyz = camera world right
    camera_up: vec4<f32>,    // xyz = camera world up
    sun_dir: vec4<f32>,      // xyz = toward sun, w = shadow_texel_size (1/2048)
    fog_color: vec4<f32>,    // rgb = base dusty horizon color, w = fog_density
};

struct PointLight {
    pos_radius: vec4<f32>,      // xyz = world pos, w = radius
    color_intensity: vec4<f32>, // rgb = linear color, w = intensity
};

struct LightUniform {
    light_count: vec4<u32>, // x = active point light count (0..24)
    lights: array<PointLight, 24>,
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;

@group(1) @binding(0)
var<uniform> light_data: LightUniform;

@group(1) @binding(1)
var shadow_map: texture_depth_2d;

@group(1) @binding(2)
var shadow_sampler: sampler_comparison;

// ============================================================================
// Shared Math, Procedural Noise, ACES Tonemapping & PBR Helpers
// ============================================================================
fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn hash21(p_in: vec2<f32>) -> f32 {
    var p = fract(p_in * vec2<f32>(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

fn vnoise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i + vec2<f32>(0.0, 0.0));
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    for (var i = 0; i < 3; i = i + 1) {
        val += amp * vnoise2(p);
        p = p * 2.03 + vec2<f32>(17.1, 31.7);
        amp *= 0.5;
    }
    return val;
}

/// Narkowicz ACES filmic tonemap (smooth highlight rolloff straight into standard SDR sRGB).
fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn distribution_ggx(ndoth: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom + 0.0001);
}

fn geometry_smith(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    let gv = ndotv / (ndotv * (1.0 - k) + k + 0.0001);
    let gl = ndotl / (ndotl * (1.0 - k) + k + 0.0001);
    return gv * gl;
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn eval_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0001) {
        return vec3<f32>(0.0);
    }
    let ndotv = max(dot(n, v), 0.001);
    let h = normalize(v + l);
    let ndoth = max(dot(n, h), 0.0);
    let hdov = max(dot(h, v), 0.0);

    let d = distribution_ggx(ndoth, roughness);
    let g = geometry_smith(ndotv, ndotl, roughness);
    let f = fresnel_schlick(hdov, f0);

    let spec = (d * g * f) / (4.0 * ndotv * ndotl + 0.001);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    return (kd * albedo / PI + spec) * ndotl;
}

/// 9-tap hardware-comparison PCF soft directional sun shadow (uniform control flow).
fn sample_shadow(world_pos: vec3<f32>, normal: vec3<f32>, ndotl: f32) -> f32 {
    let bias_scale = mix(0.055, 0.015, clamp(ndotl, 0.0, 1.0));
    let biased_pos = world_pos + normal * bias_scale;
    let lp = cam.light_view_proj * vec4<f32>(biased_pos, 1.0);
    let ndc = lp.xyz / lp.w;

    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z;

    let in_bounds = uv.x >= 0.008 && uv.x <= 0.992 && uv.y >= 0.008 && uv.y <= 0.992 && depth >= 0.0 && depth <= 1.0;
    let clamped_uv = clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998));
    let texel = cam.sun_dir.w;

    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let off = vec2<f32>(f32(dx), f32(dy)) * texel * 1.35;
            sum += textureSampleCompare(shadow_map, shadow_sampler, clamped_uv + off, depth - 0.00018);
        }
    }
    let raw_shadow = sum / 9.0;

    if (!in_bounds) {
        return 1.0;
    }
    let edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5)) * 2.0;
    let fade = smoothstep(0.82, 0.98, edge);
    return mix(raw_shadow, 1.0, fade);
}

/// Atmospheric desert fog with warm Mie sun-scatter glow and gentle valley haze.
fn apply_desert_fog(color: vec3<f32>, world_pos: vec3<f32>, dist: f32) -> vec3<f32> {
    let ray_dir = (world_pos - cam.camera_pos.xyz) / max(dist, 0.001);
    let sun = normalize(cam.sun_dir.xyz);
    let sun_dot = max(dot(ray_dir, sun), 0.0);

    // Base horizon dust + warm golden Mie forward scattering toward the sun
    let mie = vec3<f32>(1.10, 0.68, 0.34) * pow(sun_dot, 5.5) * 0.55;
    let fog_col = cam.fog_color.xyz + mie;

    let height_boost = 1.0 + clamp((-world_pos.y + 1.5) * 0.07, 0.0, 0.45);
    let d = dist * cam.fog_color.w * height_boost;
    let fog_factor = clamp(1.0 - exp(-d * d * 0.85 - d * 0.22), 0.0, 0.93);
    return mix(color, fog_col, fog_factor);
}

fn eval_sky_radiance(ray_dir: vec3<f32>) -> vec3<f32> {
    let h = clamp(ray_dir.y, -0.2, 1.0);
    let horizon = cam.fog_color.xyz * 1.08;
    let mid_sky = vec3<f32>(0.42, 0.48, 0.60);
    let zenith = vec3<f32>(0.11, 0.17, 0.30);

    var sky = mix(horizon, mid_sky, smoothstep(-0.02, 0.25, h));
    sky = mix(sky, zenith, smoothstep(0.20, 0.85, h));

    // Subtle high-altitude drifting desert dust/cirrus wisps
    if (ray_dir.y > 0.02) {
        let cloud_uv = ray_dir.xz / (ray_dir.y + 0.18) * 1.45 + vec2<f32>(cam.camera_pos.w * 0.012, cam.camera_pos.w * 0.006);
        let wisps = smoothstep(0.46, 0.82, fbm2(cloud_uv));
        let horizon_fade = smoothstep(0.02, 0.22, ray_dir.y) * (1.0 - smoothstep(0.55, 0.95, ray_dir.y));
        sky = mix(sky, vec3<f32>(0.92, 0.75, 0.58), wisps * horizon_fade * 0.22);
    }

    // Broad warm Mie atmospheric corona + intense solar disk
    let sun = normalize(cam.sun_dir.xyz);
    let sun_dot = max(dot(ray_dir, sun), 0.0);
    sky += vec3<f32>(1.15, 0.68, 0.32) * pow(sun_dot, 7.0) * 0.42;
    sky += vec3<f32>(1.65, 1.15, 0.72) * pow(sun_dot, 64.0) * 0.65;
    sky += vec3<f32>(4.2, 3.2, 2.2) * smoothstep(0.9986, 0.9996, sun_dot);
    return sky;
}

// ---- Full PBR + Shadows + Point Lights + Procedural Surface Detail ----
fn shade_surface(
    world_pos: vec3<f32>,
    raw_normal: vec3<f32>,
    base_color: vec3<f32>,
    emissive: f32,
    metallic_in: f32,
    roughness_in: f32,
    is_part: f32,
) -> vec3<f32> {
    var n = normalize(raw_normal);
    let sun = normalize(cam.sun_dir.xyz);
    let to_cam = cam.camera_pos.xyz - world_pos;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 0.0001);

    var albedo = base_color;
    var metallic = clamp(metallic_in, 0.0, 1.0);
    var roughness = clamp(roughness_in, 0.08, 0.98);

    // Procedural world-space surface micro-detail (fades with distance to avoid shimmer)
    let detail_fade = 1.0 - smoothstep(16.0, 68.0, dist);
    if (detail_fade > 0.01) {
        if (is_part < 0.5) {
            // Desert terrain: wind-sculpted sand ripples on flats + craggy rock grain on slopes
            let wind_axis = normalize(vec2<f32>(3.6, 1.8));
            let warp = fbm2(world_pos.xz * 0.32);
            let ripple_phase = dot(world_pos.xz, wind_axis) * 6.8 + warp * 4.2;
            let ripple = sin(ripple_phase);
            let d_ripple = cos(ripple_phase);
            let sand_mask = smoothstep(0.76, 0.94, n.y);

            let fine_grain = vnoise2(world_pos.xz * 4.8) - 0.5;
            let rock_strata = fbm2(vec2<f32>(world_pos.x * 0.8 + world_pos.z * 0.8, world_pos.y * 2.4)) - 0.5;

            let ripple_grad = vec3<f32>(wind_axis.x, 0.0, wind_axis.y) * (d_ripple * 0.13 * sand_mask * detail_fade);
            let rock_grad = vec3<f32>(rock_strata * 0.22, 0.0, -rock_strata * 0.22) * ((1.0 - sand_mask) * detail_fade);
            n = normalize(n + ripple_grad + rock_grad);

            let color_mod = (ripple * 0.032 * sand_mask + fine_grain * 0.075 + rock_strata * 0.11 * (1.0 - sand_mask)) * detail_fade;
            albedo = clamp(albedo * (1.0 + color_mod), vec3<f32>(0.02), vec3<f32>(1.0));
            roughness = clamp(roughness + fine_grain * 0.08 - sand_mask * 0.04 * (ripple * 0.5 + 0.5), 0.65, 0.98);
        } else if (metallic < 0.35) {
            // Weathered concrete / rocky ruins: triplanar grit noise
            let w = abs(n);
            let wn = w / max(w.x + w.y + w.z, 0.001);
            let g_xy = fbm2(world_pos.xy * 1.4);
            let g_xz = fbm2(world_pos.xz * 1.4);
            let g_yz = fbm2(world_pos.yz * 1.4);
            let grit = (g_yz * wn.x + g_xz * wn.y + g_xy * wn.z) - 0.5;
            let fine = vnoise2((world_pos.xz + world_pos.xy) * 6.5) - 0.5;
            albedo = clamp(albedo * (1.0 + (grit * 0.20 + fine * 0.07) * detail_fade), vec3<f32>(0.02), vec3<f32>(1.0));
            roughness = clamp(roughness + grit * 0.12 * detail_fade, 0.35, 0.96);
        } else {
            // Metallic Hound armor & assault rifle: subtle brushed grain & desert dust wear
            let metal_noise = vnoise2(world_pos.xz * 7.5 + world_pos.y * 9.0) - 0.5;
            let dust_top = smoothstep(0.55, 0.95, n.y) * 0.12;
            albedo = mix(albedo, vec3<f32>(0.62, 0.48, 0.36), dust_top * (1.0 - emissive));
            roughness = clamp(roughness + metal_noise * 0.06 * detail_fade + dust_top * 0.35, 0.16, 0.92);
        }
    }

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let ndotl_sun = max(dot(n, sun), 0.0);
    let shadow = sample_shadow(world_pos, n, ndotl_sun);

    // 1. Directional Desert Sun (Cook-Torrance GGX + PCF Soft Shadows)
    let sun_radiance = vec3<f32>(2.85, 2.22, 1.62);
    var lit = eval_brdf(n, v, sun, albedo, metallic, roughness, f0) * sun_radiance * shadow;

    // 2. Hemisphere Sky + Warm Desert Sand Bounce Ambient + Analytical Specular IBL
    let hemi_t = n.y * 0.5 + 0.5;
    let sky_amb = vec3<f32>(0.26, 0.33, 0.46);
    let ground_bounce = vec3<f32>(0.34, 0.22, 0.14);
    let amb_irradiance = mix(ground_bounce, sky_amb, hemi_t);

    let ndotv = max(dot(n, v), 0.001);
    let f_env = fresnel_schlick(ndotv, f0);
    let kd_env = (vec3<f32>(1.0) - f_env) * (1.0 - metallic);
    lit += kd_env * albedo * amb_irradiance;

    // Fake environment reflection (sky/horizon/ground bounce along reflection vector)
    let refl = reflect(-v, n);
    let refl_t = refl.y * 0.5 + 0.5;
    var env_spec = mix(vec3<f32>(0.42, 0.29, 0.19), vec3<f32>(0.55, 0.64, 0.80), smoothstep(0.35, 0.78, refl_t));
    env_spec += vec3<f32>(1.2, 0.82, 0.48) * pow(max(dot(refl, sun), 0.0), mix(18.0, 4.0, roughness)) * shadow * 0.45;
    lit += env_spec * f_env * (1.0 - roughness * 0.72) * 0.55;

    // 3. Dynamic Point Lights (muzzle flash, Hound visors, burning Hounds, sparking sockets)
    let count = min(light_data.light_count.x, 24u);
    for (var i = 0u; i < count; i = i + 1u) {
        let pl = light_data.lights[i];
        let to_l = pl.pos_radius.xyz - world_pos;
        let d2 = dot(to_l, to_l);
        let radius = pl.pos_radius.w;
        if (d2 < radius * radius) {
            let d = sqrt(max(d2, 0.0001));
            let l = to_l / d;
            let ratio = d / radius;
            let r2 = ratio * ratio;
            let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
            let atten = (window * window) / (d2 + 0.38);
            let radiance = pl.color_intensity.rgb * (pl.color_intensity.w * atten);
            lit += eval_brdf(n, v, l, albedo, metallic, roughness, f0) * radiance;
        }
    }

    // 4. Emissive accents (Hound visors, severed sockets, tritium sight, muzzle flash)
    lit += base_color * emissive * 2.15;

    // 5. Desert Atmosphere Fog + Filmic ACES Tonemap (SDR)
    let fogged = apply_desert_fog(lit, world_pos, dist);
    return aces_tonemap(fogged);
}

// ============================================================================
// 0. Directional Sun Shadow Depth Passes (Vertex-Only)
// ============================================================================
struct TerrainVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

struct PartVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct InstanceIn {
    @location(2) pos_emissive: vec4<f32>, // xyz = world pos, w = emissive
    @location(3) rot_quat: vec4<f32>,     // xyzw unit quaternion
    @location(4) scale: vec4<f32>,        // xyz = scale, w = metallic
    @location(5) color: vec4<f32>,        // rgb = albedo, a = roughness
};

@vertex
fn vs_shadow_terrain(in: TerrainVertIn) -> @builtin(position) vec4<f32> {
    return cam.light_view_proj * vec4<f32>(in.pos, 1.0);
}

@vertex
fn vs_shadow_instanced(v: PartVertIn, inst: InstanceIn) -> @builtin(position) vec4<f32> {
    let world_pos = inst.pos_emissive.xyz + quat_rot(inst.rot_quat, v.pos * inst.scale.xyz);
    return cam.light_view_proj * vec4<f32>(world_pos, 1.0);
}

// ============================================================================
// 1. Fullscreen Procedural Wasteland Sky Pass
// ============================================================================
struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 3.0,  1.0),
    );
    var out: SkyOut;
    out.clip_pos = vec4<f32>(pos[vid], 0.9999, 1.0);
    out.ndc = pos[vid];
    return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let far_clip = vec4<f32>(in.ndc.x, in.ndc.y, 1.0, 1.0);
    let world_h = cam.inv_view_proj * far_clip;
    let ray_dir = normalize(world_h.xyz / world_h.w - cam.camera_pos.xyz);
    let sky = eval_sky_radiance(ray_dir);
    return vec4<f32>(aces_tonemap(sky), 1.0);
}

// ============================================================================
// 2. Terrain & Instanced Dynamic Parts Lit Passes
// ============================================================================
struct LitVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_norm: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) mat: vec4<f32>, // x = emissive, y = metallic, z = roughness, w = is_part
};

@vertex
fn vs_terrain(in: TerrainVertIn) -> LitVertOut {
    var out: LitVertOut;
    out.clip_pos = cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.world_norm = in.normal;
    out.color = in.color;
    out.mat = vec4<f32>(0.0, 0.0, 0.90, 0.0);
    return out;
}

@vertex
fn vs_instanced(v: PartVertIn, inst: InstanceIn) -> LitVertOut {
    let scaled_pos = v.pos * inst.scale.xyz;
    let world_pos = inst.pos_emissive.xyz + quat_rot(inst.rot_quat, scaled_pos);
    let safe_scale = max(abs(inst.scale.xyz), vec3<f32>(0.001));
    let world_norm = normalize(quat_rot(inst.rot_quat, v.normal / safe_scale));

    var out: LitVertOut;
    out.clip_pos = cam.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_norm = world_norm;
    out.color = inst.color.rgb;
    out.mat = vec4<f32>(inst.pos_emissive.w, inst.scale.w, inst.color.a, 1.0);
    return out;
}

@fragment
fn fs_lit(in: LitVertOut) -> @location(0) vec4<f32> {
    let col = shade_surface(
        in.world_pos,
        in.world_norm,
        in.color,
        in.mat.x,
        in.mat.y,
        in.mat.z,
        in.mat.w,
    );
    return vec4<f32>(col, 1.0);
}

// ============================================================================
// 3. Soft Billboard Particle Passes (Sand Wisps, Dust, Smoke, Fire, Sparks, Halos)
// ============================================================================
struct ParticleQuadIn {
    @location(0) corner: vec2<f32>,
};

struct ParticleInstIn {
    @location(1) pos_size: vec4<f32>, // xyz = world pos, w = half-size
    @location(2) vel_rot: vec4<f32>,  // xyz = velocity, w = roll rad
    @location(3) color: vec4<f32>,    // rgb = linear color, a = alpha
    @location(4) params: vec4<f32>,   // x = style, y = age_frac, z = stretch, w = seed
};

struct ParticleVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>, // [-1, 1]
    @location(1) world_pos: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) params: vec4<f32>,
};

@vertex
fn vs_particle(v: ParticleQuadIn, inst: ParticleInstIn) -> ParticleVertOut {
    let center = inst.pos_size.xyz;
    let size = inst.pos_size.w;
    let style = inst.params.x;
    let stretch = inst.params.z;

    let cam_r = cam.camera_right.xyz;
    let cam_u = cam.camera_up.xyz;

    var axis_x: vec3<f32>;
    var axis_y: vec3<f32>;

    if (style > 2.5 && style < 3.5) {
        // Style 3: Velocity-stretched spark streak
        let vel = inst.vel_rot.xyz;
        let spd = length(vel);
        let vr = dot(vel, cam_r);
        let vu = dot(vel, cam_u);
        let proj_len = sqrt(vr * vr + vu * vu);
        if (proj_len > 0.08) {
            let dir_r = vr / proj_len;
            let dir_u = vu / proj_len;
            let along = cam_r * dir_r + cam_u * dir_u;
            let across = -cam_r * dir_u + cam_u * dir_r;
            let streak_len = size * (1.8 + min(spd, 14.0) * 0.42 * stretch);
            axis_x = along * streak_len;
            axis_y = across * (size * 0.65);
        } else {
            axis_x = cam_r * size;
            axis_y = cam_u * size;
        }
    } else if (style > 0.5 && style < 1.5) {
        // Style 1: Wind-aligned wafting desert sand ribbon
        let c = cos(inst.vel_rot.w);
        let s = sin(inst.vel_rot.w);
        let r = cam_r * c - cam_u * s;
        let u = cam_r * s + cam_u * c;
        axis_x = r * (size * max(stretch, 1.5));
        axis_y = u * (size * 0.55);
    } else {
        // Styles 0 (smoke/dust), 2 (flame), 4 (glow halo / mote)
        let c = cos(inst.vel_rot.w);
        let s = sin(inst.vel_rot.w);
        axis_x = (cam_r * c - cam_u * s) * size;
        axis_y = (cam_r * s + cam_u * c) * size;
    }

    let world_pos = center + axis_x * v.corner.x + axis_y * v.corner.y;
    var out: ParticleVertOut;
    out.clip_pos = cam.view_proj * vec4<f32>(world_pos, 1.0);
    out.local_uv = v.corner;
    out.world_pos = world_pos;
    out.color = inst.color;
    out.params = inst.params;
    return out;
}

fn eval_particle_point_lights(world_pos: vec3<f32>) -> vec3<f32> {
    var acc = vec3<f32>(0.0);
    let count = min(light_data.light_count.x, 24u);
    for (var i = 0u; i < count; i = i + 1u) {
        let pl = light_data.lights[i];
        let to_l = pl.pos_radius.xyz - world_pos;
        let d2 = dot(to_l, to_l);
        let r = pl.pos_radius.w;
        if (d2 < r * r) {
            let ratio = sqrt(max(d2, 0.0001)) / r;
            let r2 = ratio * ratio;
            let win = clamp(1.0 - r2 * r2, 0.0, 1.0);
            let atten = (win * win) / (d2 + 0.55);
            acc += pl.color_intensity.rgb * (pl.color_intensity.w * atten * 0.55);
        }
    }
    return acc;
}

@fragment
fn fs_particle_alpha(in: ParticleVertOut) -> @location(0) vec4<f32> {
    let uv = in.local_uv;
    let r2 = dot(uv, uv);
    if (r2 >= 1.0) {
        discard;
    }
    let style = in.params.x;
    let seed = in.params.w;
    let dist = length(in.world_pos - cam.camera_pos.xyz);
    let ray_dir = (in.world_pos - cam.camera_pos.xyz) / max(dist, 0.001);
    let sun = normalize(cam.sun_dir.xyz);
    let sun_dot = max(dot(ray_dir, sun), 0.0);

    var mask = 0.0;
    var lit_col = in.color.rgb;

    if (style < 0.5) {
        // Style 0: Volumetric billowing smoke / dust cloud
        let edge = 1.0 - smoothstep(0.18, 1.0, r2);
        let n = fbm2(uv * 2.1 + vec2<f32>(seed * 0.37, seed * 0.71 + in.params.y * 0.9));
        mask = edge * smoothstep(0.22, 0.78, n * 0.75 + (1.0 - r2) * 0.55);

        // Top-down sunlight + desert bounce + dynamic point lights (fire illuminates smoke!)
        let top_lit = clamp(uv.y * 0.45 + 0.62, 0.25, 1.0);
        let sun_tint = vec3<f32>(1.15, 0.92, 0.72) * top_lit + vec3<f32>(0.24, 0.26, 0.32);
        let pt = eval_particle_point_lights(in.world_pos);
        lit_col = in.color.rgb * (sun_tint + pt);
    } else if (style < 1.5) {
        // Style 1: Wafting desert sand ribbon with Mie golden backlight
        let radial = pow(1.0 - r2, 1.6);
        let drift = vec2<f32>(cam.camera_pos.w * 0.22, 0.0);
        let wisp = fbm2(vec2<f32>(uv.x * 1.35, uv.y * 2.4) + vec2<f32>(seed * 0.53, seed * 0.29) - drift);
        mask = radial * smoothstep(0.28, 0.85, wisp * 0.85 + 0.25);

        let backlight = vec3<f32>(1.35, 0.88, 0.48) * pow(sun_dot, 3.5) * 0.75;
        lit_col = in.color.rgb * (vec3<f32>(1.05, 0.90, 0.76) + backlight);
    } else {
        // Style 4 (alpha): Sunlit airborne desert dust mote
        mask = exp(-r2 * 4.5) * (1.0 - r2);
        let glint = 1.0 + pow(sun_dot, 4.0) * 1.45;
        lit_col = in.color.rgb * glint;
    }

    let alpha = mask * in.color.a;
    if (alpha <= 0.003) {
        discard;
    }
    let fogged = apply_desert_fog(lit_col, in.world_pos, dist);
    return vec4<f32>(aces_tonemap(fogged), alpha);
}

@fragment
fn fs_particle_add(in: ParticleVertOut) -> @location(0) vec4<f32> {
    let uv = in.local_uv;
    let r2 = dot(uv, uv);
    if (r2 >= 1.0) {
        discard;
    }
    let style = in.params.x;
    let seed = in.params.w;

    var intensity = 0.0;
    var col = in.color.rgb;

    if (style > 1.5 && style < 2.5) {
        // Style 2: Turbulent flickering fire flame tongue
        let n = fbm2(uv * vec2<f32>(2.4, 1.8) + vec2<f32>(seed * 0.61, -cam.camera_pos.w * 3.8));
        // Taper top of flame slightly
        let taper_x = uv.x * (1.0 + max(uv.y, 0.0) * 0.75);
        let shaped_r2 = taper_x * taper_x + (uv.y * 0.92) * (uv.y * 0.92);
        let body = clamp(1.0 - shaped_r2, 0.0, 1.0);
        intensity = body * body * smoothstep(0.18, 0.82, n * 0.75 + body * 0.65);
        // White-hot core inside flame
        let core = pow(clamp(1.0 - r2 * 2.2, 0.0, 1.0), 2.5);
        col = mix(in.color.rgb, vec3<f32>(1.4, 1.25, 0.85), core * 0.65);
    } else if (style > 2.5 && style < 3.5) {
        // Style 3: Razor-sharp velocity-stretched spark streak
        let core = exp(-(uv.x * uv.x * 2.2 + uv.y * uv.y * 14.0));
        let glow = exp(-r2 * 4.5) * 0.35;
        intensity = core + glow;
        col = mix(in.color.rgb, vec3<f32>(1.5, 1.4, 1.2), clamp(core * 0.7, 0.0, 1.0));
    } else {
        // Style 4: Soft radial bloom/halo glow (Hound visors, muzzle flash)
        let inner = exp(-r2 * 9.0);
        let outer = exp(-r2 * 2.8) * 0.45 * (1.0 - r2);
        intensity = inner * 0.65 + outer;
    }

    let alpha = clamp(intensity * in.color.a, 0.0, 1.0);
    if (alpha <= 0.003) {
        discard;
    }
    return vec4<f32>(aces_tonemap(col), alpha);
}

// ============================================================================
// 4. 3D Line Pass (Tracers & F3 AI Raycast Sensors)
// ============================================================================
struct LineVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec3<f32>,
};

struct LineVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_line(in: LineVertIn) -> LineVertOut {
    var out: LineVertOut;
    out.clip_pos = cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_line(in: LineVertOut) -> @location(0) vec4<f32> {
    return vec4<f32>(aces_tonemap(in.color * 1.35), 1.0);
}

// ============================================================================
// 5. 2D Screen-Space HUD Pass (NDC coordinates)
// ============================================================================
struct HudVertIn {
    @location(0) pos: vec2<f32>,
    @location(1) color: vec4<f32>,
};

struct HudVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_hud(in: HudVertIn) -> HudVertOut {
    var out: HudVertOut;
    out.clip_pos = vec4<f32>(in.pos, 0.0, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_hud(in: HudVertOut) -> @location(0) vec4<f32> {
    return in.color;
}
