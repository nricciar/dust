// ============================================================================
// Project DUST — Custom wgpu Shaders (Sky, Terrain, Instanced Parts, Lines, HUD)
// ============================================================================

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    fog_color: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;

// ---- Shared Atmospheric Lighting & Fog ----
fn shade_surface(world_pos: vec3<f32>, normal: vec3<f32>, base_color: vec3<f32>, emissive: f32) -> vec3<f32> {
    let n = normalize(normal);
    let sun = normalize(cam.sun_dir.xyz);
    let view_dir = normalize(cam.camera_pos.xyz - world_pos);

    // Warm golden-rust sun + dusty slate hemisphere ambient + subtle rim
    let ndotl = max(dot(n, sun), 0.0);
    let wrap_diff = max(dot(n, sun) * 0.5 + 0.5, 0.0);
    let hemi_t = n.y * 0.5 + 0.5;
    let sky_amb = vec3<f32>(0.24, 0.28, 0.36);
    let ground_amb = vec3<f32>(0.22, 0.15, 0.11);
    let ambient = mix(ground_amb, sky_amb, hemi_t);

    let sun_color = vec3<f32>(1.25, 0.95, 0.72);
    let half_vec = normalize(sun + view_dir);
    let spec = pow(max(dot(n, half_vec), 0.0), 28.0) * 0.18;

    var lit = base_color * (ambient + sun_color * (ndotl * 0.85 + wrap_diff * 0.15)) + vec3<f32>(spec);
    lit += base_color * emissive * 1.65;

    // Exponential dusty wasteland fog
    let dist = length(cam.camera_pos.xyz - world_pos);
    let fog_density = cam.fog_color.w;
    let fog_factor = 1.0 - exp(-dist * dist * fog_density * fog_density);
    let final_col = mix(lit, cam.fog_color.xyz, clamp(fog_factor, 0.0, 0.92));
    return final_col;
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

    let h = clamp(ray_dir.y, -0.2, 1.0);
    let horizon = cam.fog_color.xyz;
    let mid_sky = vec3<f32>(0.42, 0.44, 0.50);
    let zenith = vec3<f32>(0.13, 0.17, 0.25);

    var sky = mix(horizon, mid_sky, smoothstep(-0.02, 0.26, h));
    sky = mix(sky, zenith, smoothstep(0.22, 0.85, h));

    // Sun glow + crisp solar disk
    let sun = normalize(cam.sun_dir.xyz);
    let sun_dot = max(dot(ray_dir, sun), 0.0);
    sky += vec3<f32>(1.0, 0.68, 0.36) * pow(sun_dot, 10.0) * 0.35;
    sky += vec3<f32>(1.4, 1.1, 0.8) * smoothstep(0.9985, 0.9996, sun_dot);

    return vec4<f32>(sky, 1.0);
}

// ============================================================================
// 2. Terrain Mesh Pass
// ============================================================================
struct TerrainVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

struct LitVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_norm: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) emissive: f32,
};

@vertex
fn vs_terrain(in: TerrainVertIn) -> LitVertOut {
    var out: LitVertOut;
    out.clip_pos = cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.world_norm = in.normal;
    out.color = in.color;
    out.emissive = 0.0;
    return out;
}

@fragment
fn fs_lit(in: LitVertOut) -> @location(0) vec4<f32> {
    let col = shade_surface(in.world_pos, in.world_norm, in.color, in.emissive);
    return vec4<f32>(col, 1.0);
}

// ============================================================================
// 3. Instanced Dynamic Parts Pass (Hounds, Ruins, Boulders, Sparks, Rifle)
// ============================================================================
struct PartVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct InstanceIn {
    @location(2) pos_emissive: vec4<f32>, // xyz = world pos, w = emissive
    @location(3) rot_quat: vec4<f32>,     // xyzw unit quaternion
    @location(4) scale: vec4<f32>,        // xyz = scale
    @location(5) color: vec4<f32>,        // rgb = albedo
};

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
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
    out.emissive = inst.pos_emissive.w;
    return out;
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
    return vec4<f32>(in.color, 1.0);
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
