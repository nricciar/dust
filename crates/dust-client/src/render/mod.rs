pub mod mesh;
pub mod particles;

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use dust_sim::{ImpactVfxEvent, PartShape, ProceduralWorld, SimSnapshot, TerrainSampler};
use glam::{Mat4, Quat, Vec3};
use wgpu::util::DeviceExt;
use winit::window::Window;

use crate::hud::{AiControlMode, build_hud_vertices};
use crate::render::mesh::{
    HudVertex, InstanceRaw, LineVertex, PartVertex, TerrainVertex, build_terrain_mesh,
    build_unit_box_mesh, build_unit_strut_z_mesh,
};
use crate::render::particles::{
    ParticleInstance, ParticleQuadVertex, ParticleSystem, build_particle_quad_mesh,
};

const SHADOW_MAP_SIZE: u32 = 2048;
const SHADOW_HALF_EXTENT: f32 = 48.0;
const MAX_POINT_LIGHTS: usize = 24;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],   // xyz = world pos, w = elapsed_time
    camera_right: [f32; 4], // xyz = world right
    camera_up: [f32; 4],    // xyz = world up
    sun_dir: [f32; 4],      // xyz = toward sun, w = shadow_texel_size
    fog_color: [f32; 4],    // rgb = base dusty horizon color, w = fog_density
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PointLightRaw {
    pos_radius: [f32; 4],
    color_intensity: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LightUniform {
    light_count: [u32; 4],
    lights: [PointLightRaw; MAX_POINT_LIGHTS],
}

impl Default for LightUniform {
    fn default() -> Self {
        Self {
            light_count: [0; 4],
            lights: [PointLightRaw {
                pos_radius: [0.0; 4],
                color_intensity: [0.0; 4],
            }; MAX_POINT_LIGHTS],
        }
    }
}

/// Compute a texel-snapped orthographic directional-sun projection centered slightly ahead of the camera
/// so crisp 2048x2048 PCF shadows follow the player smoothly with zero swimming or shimmer.
pub(crate) fn compute_sun_light_view_proj(cam_pos: Vec3, cam_dir: Vec3, sun_dir: Vec3) -> Mat4 {
    let sun = sun_dir.normalize();
    let flat_fwd = Vec3::new(cam_dir.x, 0.0, cam_dir.z).normalize_or_zero();
    let focus = cam_pos + flat_fwd * 14.0;

    let light_basis = Mat4::look_to_rh(Vec3::ZERO, -sun, Vec3::Y);
    let mut ls = light_basis.transform_point3(focus);
    let texel_world = (2.0 * SHADOW_HALF_EXTENT) / SHADOW_MAP_SIZE as f32;
    ls.x = (ls.x / texel_world).floor() * texel_world;
    ls.y = (ls.y / texel_world).floor() * texel_world;
    let snapped_focus = light_basis.inverse().transform_point3(ls);

    let light_view = Mat4::look_to_rh(snapped_focus + sun * 55.0, -sun, Vec3::Y);
    let light_proj = Mat4::orthographic_rh(
        -SHADOW_HALF_EXTENT,
        SHADOW_HALF_EXTENT,
        -SHADOW_HALF_EXTENT,
        SHADOW_HALF_EXTENT,
        2.0,
        145.0,
    );
    light_proj * light_view
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    depth_view: wgpu::TextureView,
    shadow_view: wgpu::TextureView,

    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    light_buffer: wgpu::Buffer,
    lighting_bind_group: wgpu::BindGroup,

    shadow_terrain_pipeline: wgpu::RenderPipeline,
    shadow_instanced_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    terrain_pipeline: wgpu::RenderPipeline,
    instanced_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    particle_alpha_pipeline: wgpu::RenderPipeline,
    particle_add_pipeline: wgpu::RenderPipeline,
    hud_pipeline: wgpu::RenderPipeline,

    terrain_vb: wgpu::Buffer,
    terrain_ib: wgpu::Buffer,
    terrain_index_count: u32,

    box_vb: wgpu::Buffer,
    box_ib: wgpu::Buffer,
    box_index_count: u32,

    strut_vb: wgpu::Buffer,
    strut_ib: wgpu::Buffer,
    strut_index_count: u32,

    particle_quad_vb: wgpu::Buffer,
    particle_quad_ib: wgpu::Buffer,
    particles: ParticleSystem,
}

impl Renderer {
    pub fn new(window: Arc<Window>, world: &ProceduralWorld) -> Self {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });

        let surface = instance
            .create_surface(window)
            .expect("failed to create wgpu surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("no compatible GPU adapter found");

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("dust-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("failed to create wgpu device");

        // Keep standard SDR sRGB swapchain for rock-solid Linux Wayland/X11 compatibility
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let depth_view = Self::create_depth_view(&device, width, height);

        // 2048x2048 Directional Sun Shadow Map + hardware comparison sampler for smooth PCF
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sun-shadow-map"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sun-shadow-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let sun_dir = Vec3::new(0.58, 0.42, -0.69).normalize();
        let camera_uniform = CameraUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, 2.0, 10.0, 0.0],
            camera_right: [1.0, 0.0, 0.0, 0.0],
            camera_up: [0.0, 1.0, 0.0, 0.0],
            sun_dir: [
                sun_dir.x,
                sun_dir.y,
                sun_dir.z,
                1.0 / SHADOW_MAP_SIZE as f32,
            ],
            fog_color: [0.68, 0.50, 0.37, 0.0090],
        };
        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera-uniform"),
            contents: bytemuck::bytes_of(&camera_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let light_uniform = LightUniform::default();
        let light_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("light-uniform"),
            contents: bytemuck::bytes_of(&light_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // Group 0: Camera & Sun Uniform (safe to bind during shadow pass!)
        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera-bg"),
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        // Group 1: Dynamic Point Lights + Sun Shadow Map + Comparison Sampler
        let lighting_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lighting-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let lighting_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lighting-bg"),
            layout: &lighting_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: light_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dust-shaders"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });

        let cam_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cam-pipeline-layout"),
            bind_group_layouts: &[&camera_bgl],
            push_constant_ranges: &[],
        });
        let lit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lit-pipeline-layout"),
            bind_group_layouts: &[&camera_bgl, &lighting_bgl],
            push_constant_ranges: &[],
        });
        let hud_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hud-pipeline-layout"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });

        let terrain_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<TerrainVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3],
        };
        let part_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<PartVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
        };
        let instance_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceRaw>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                2 => Float32x4,
                3 => Float32x4,
                4 => Float32x4,
                5 => Float32x4
            ],
        };

        // 0a. Shadow Map Terrain Pipeline (depth-only)
        let shadow_terrain_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("shadow-terrain-pipeline"),
                layout: Some(&cam_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_shadow_terrain"),
                    buffers: &[terrain_vbl.clone()],
                    compilation_options: Default::default(),
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 1,
                        slope_scale: 1.5,
                        clamp: 0.0,
                    },
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        // 0b. Shadow Map Instanced Parts Pipeline (depth-only)
        let shadow_instanced_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("shadow-instanced-pipeline"),
                layout: Some(&cam_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_shadow_instanced"),
                    buffers: &[part_vbl.clone(), instance_vbl.clone()],
                    compilation_options: Default::default(),
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 1,
                        slope_scale: 1.5,
                        clamp: 0.0,
                    },
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        // 1. Sky Pipeline
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky-pipeline"),
            layout: Some(&cam_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sky"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 2. Terrain Pipeline (PBR + PCF Shadows + Point Lights)
        let terrain_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain-pipeline"),
            layout: Some(&lit_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_terrain"),
                buffers: &[terrain_vbl],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_lit"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 3. Instanced Parts Pipeline (Hounds, Structures, Rifle)
        let instanced_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("instanced-pipeline"),
            layout: Some(&lit_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_instanced"),
                buffers: &[part_vbl, instance_vbl],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_lit"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 4. 3D Line Pipeline (Tracers + F3 Debug Rays)
        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("line-pipeline"),
            layout: Some(&cam_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_line"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<LineVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_line"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 5a & 5b. Soft Billboard Particle Pipelines (Alpha-Blended Sand/Dust/Smoke + Additive Fire/Sparks/Halos)
        let particle_quad_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ParticleQuadVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x2],
        };
        let particle_inst_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ParticleInstance>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                1 => Float32x4,
                2 => Float32x4,
                3 => Float32x4,
                4 => Float32x4
            ],
        };

        let particle_alpha_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("particle-alpha-pipeline"),
                layout: Some(&lit_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_particle"),
                    buffers: &[particle_quad_vbl.clone(), particle_inst_vbl.clone()],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_particle_alpha"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Max,
            },
        };
        let particle_add_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("particle-add-pipeline"),
                layout: Some(&lit_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_particle"),
                    buffers: &[particle_quad_vbl, particle_inst_vbl],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_particle_add"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(additive_blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        // 6. 2D HUD Pipeline
        let hud_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hud-pipeline"),
            layout: Some(&hud_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_hud"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<HudVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_hud"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let (t_verts, t_inds) = build_terrain_mesh(world);
        let terrain_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain-vb"),
            contents: bytemuck::cast_slice(&t_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let terrain_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain-ib"),
            contents: bytemuck::cast_slice(&t_inds),
            usage: wgpu::BufferUsages::INDEX,
        });

        let (b_verts, b_inds) = build_unit_box_mesh();
        let box_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("box-vb"),
            contents: bytemuck::cast_slice(&b_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let box_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("box-ib"),
            contents: bytemuck::cast_slice(&b_inds),
            usage: wgpu::BufferUsages::INDEX,
        });

        let (s_verts, s_inds) = build_unit_strut_z_mesh();
        let strut_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strut-vb"),
            contents: bytemuck::cast_slice(&s_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let strut_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("strut-ib"),
            contents: bytemuck::cast_slice(&s_inds),
            usage: wgpu::BufferUsages::INDEX,
        });

        let (pq_verts, pq_inds) = build_particle_quad_mesh();
        let particle_quad_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particle-quad-vb"),
            contents: bytemuck::cast_slice(&pq_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let particle_quad_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particle-quad-ib"),
            contents: bytemuck::cast_slice(&pq_inds),
            usage: wgpu::BufferUsages::INDEX,
        });

        Self {
            surface,
            device,
            queue,
            config,
            depth_view,
            shadow_view,
            camera_buffer,
            camera_bind_group,
            light_buffer,
            lighting_bind_group,
            shadow_terrain_pipeline,
            shadow_instanced_pipeline,
            sky_pipeline,
            terrain_pipeline,
            instanced_pipeline,
            line_pipeline,
            particle_alpha_pipeline,
            particle_add_pipeline,
            hud_pipeline,
            terrain_vb,
            terrain_ib,
            terrain_index_count: t_inds.len() as u32,
            box_vb,
            box_ib,
            box_index_count: b_inds.len() as u32,
            strut_vb,
            strut_ib,
            strut_index_count: s_inds.len() as u32,
            particle_quad_vb,
            particle_quad_ib,
            particles: ParticleSystem::new(world.config.seed as u64 ^ 0x5A1D_0001),
        }
    }

    fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth-tex"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        tex.create_view(&wgpu::TextureViewDescriptor::default())
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth_view = Self::create_depth_view(&self.device, width, height);
    }

    pub fn rebuild_terrain(&mut self, world: &ProceduralWorld) {
        let (t_verts, t_inds) = build_terrain_mesh(world);
        self.terrain_vb = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("terrain-vb"),
                contents: bytemuck::cast_slice(&t_verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
        self.terrain_ib = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("terrain-ib"),
                contents: bytemuck::cast_slice(&t_inds),
                usage: wgpu::BufferUsages::INDEX,
            });
        self.terrain_index_count = t_inds.len() as u32;
        self.particles.reset_for_new_world();
    }

    /// Build the first-person assault rifle viewmodel instances and return the muzzle tip world pos.
    fn append_rifle_viewmodel(
        snap: &SimSnapshot,
        cam_rot: Quat,
        out: &mut Vec<InstanceRaw>,
    ) -> Vec3 {
        let ads = snap.ads_blend;
        let bob_x = snap.walk_bob_phase.cos() * 0.010 * (1.0 - ads * 0.75);
        let bob_y = (snap.walk_bob_phase * 2.0).sin().abs() * 0.010 * (1.0 - ads * 0.75);
        let kick_z = snap.recoil_kick * 0.055;
        let kick_pitch = snap.recoil_kick * 0.065;
        let reload_roll = if snap.reloading {
            (snap.reload_frac * std::f32::consts::PI).sin() * 0.65
        } else {
            0.0
        };
        let reload_drop = if snap.reloading {
            (snap.reload_frac * std::f32::consts::PI).sin() * 0.12
        } else {
            0.0
        };

        let base_offset = Vec3::new(
            0.22 * (1.0 - ads) + bob_x,
            -0.21 + 0.065 * ads - bob_y - reload_drop,
            -0.44 + 0.08 * ads + kick_z,
        );
        let gun_rot =
            cam_rot * Quat::from_euler(glam::EulerRot::YXZ, 0.0, kick_pitch, -reload_roll);
        let gun_pos = snap.camera_pos + cam_rot * base_offset;

        let mut push_piece = |local_pos: Vec3,
                              half_ext: Vec3,
                              extra_rot: Quat,
                              color: [f32; 3],
                              emissive: f32,
                              metallic: f32,
                              roughness: f32| {
            let p = gun_pos + gun_rot * local_pos;
            let r = (gun_rot * extra_rot).normalize();
            out.push(InstanceRaw {
                pos_emissive: [p.x, p.y, p.z, emissive],
                rot_quat: [r.x, r.y, r.z, r.w],
                scale: [half_ext.x, half_ext.y, half_ext.z, metallic],
                color: [color[0], color[1], color[2], roughness],
            });
        };

        // Main steel receiver
        push_piece(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.032, 0.042, 0.16),
            Quat::IDENTITY,
            [0.16, 0.17, 0.19],
            0.0,
            0.84,
            0.30,
        );
        // Dust-weathered handguard (Rust AK wood/rust polymer vibe)
        push_piece(
            Vec3::new(0.0, -0.004, -0.21),
            Vec3::new(0.028, 0.034, 0.11),
            Quat::IDENTITY,
            [0.46, 0.25, 0.13],
            0.0,
            0.10,
            0.66,
        );
        // Barrel & gas tube
        push_piece(
            Vec3::new(0.0, 0.008, -0.37),
            Vec3::new(0.013, 0.013, 0.13),
            Quat::IDENTITY,
            [0.12, 0.13, 0.14],
            0.0,
            0.88,
            0.26,
        );
        push_piece(
            Vec3::new(0.0, 0.032, -0.24),
            Vec3::new(0.011, 0.011, 0.09),
            Quat::IDENTITY,
            [0.18, 0.18, 0.20],
            0.0,
            0.84,
            0.32,
        );
        // Curved banana magazine
        push_piece(
            Vec3::new(0.0, -0.105, -0.08),
            Vec3::new(0.019, 0.082, 0.034),
            Quat::from_rotation_x(-0.22),
            [0.34, 0.20, 0.12],
            0.0,
            0.25,
            0.62,
        );
        // Front iron sight + glowing tritium dot
        push_piece(
            Vec3::new(0.0, 0.036, -0.45),
            Vec3::new(0.006, 0.022, 0.008),
            Quat::IDENTITY,
            [0.12, 0.12, 0.13],
            0.0,
            0.85,
            0.30,
        );
        push_piece(
            Vec3::new(0.0, 0.056, -0.45),
            Vec3::new(0.005, 0.005, 0.006),
            Quat::IDENTITY,
            [0.25, 0.95, 0.45],
            1.4,
            0.10,
            0.15,
        );
        // Rear iron sight ears
        push_piece(
            Vec3::new(-0.018, 0.048, 0.07),
            Vec3::new(0.005, 0.014, 0.010),
            Quat::IDENTITY,
            [0.14, 0.14, 0.15],
            0.0,
            0.85,
            0.30,
        );
        push_piece(
            Vec3::new(0.018, 0.048, 0.07),
            Vec3::new(0.005, 0.014, 0.010),
            Quat::IDENTITY,
            [0.14, 0.14, 0.15],
            0.0,
            0.85,
            0.30,
        );

        let muzzle_tip = gun_pos + gun_rot * Vec3::new(0.0, 0.01, -0.54);
        if snap.muzzle_flash {
            push_piece(
                Vec3::new(0.0, 0.01, -0.53),
                Vec3::new(0.055, 0.055, 0.085),
                Quat::from_rotation_z(snap.walk_bob_phase * 7.0 + 0.4),
                [1.0, 0.80, 0.34],
                2.8,
                0.0,
                0.2,
            );
        }
        muzzle_tip
    }

    fn build_point_lights(snap: &SimSnapshot, cam_rot: Quat, time: f32) -> LightUniform {
        let mut uniform = LightUniform::default();
        let mut idx = 0usize;

        // 1. Muzzle flash blasts warm golden light onto walls, sand, and lunging Hounds!
        if snap.muzzle_flash && idx < MAX_POINT_LIGHTS {
            let light_pos = snap.camera_pos + cam_rot * Vec3::new(0.16, -0.14, -1.05);
            uniform.lights[idx] = PointLightRaw {
                pos_radius: [light_pos.x, light_pos.y, light_pos.z, 13.0],
                color_intensity: [1.0, 0.74, 0.36, 7.5],
            };
            idx += 1;
        }

        // Collect Hound lights (burning fire, sparking severed sockets, colored scanner visors)
        let mut candidates: Vec<(f32, PointLightRaw)> =
            Vec::with_capacity(snap.hound_vfx.len() * 3);
        for (hi, h) in snap.hound_vfx.iter().enumerate() {
            let severed_count = h.severed_sockets.iter().filter(|s| s.is_some()).count();
            let dist_sq = (h.chassis_pos - snap.camera_pos).length_squared();
            let phase = hi as f32 * 2.17;

            // Burning / critically damaged Hound casts warm flickering firelight
            let burning = (h.alive && (h.hp_frac < 0.52 || severed_count >= 2))
                || (!h.alive && severed_count >= 1);
            if burning {
                let flicker = 0.78
                    + 0.16 * (time * 17.0 + phase).sin()
                    + 0.10 * (time * 31.0 + phase * 1.7).cos();
                let strength = if h.alive {
                    ((0.55 - h.hp_frac) / 0.55)
                        .max(severed_count as f32 * 0.35)
                        .clamp(0.35, 1.0)
                } else {
                    0.45
                };
                let fire_pos = h.chassis_pos + Vec3::Y * 0.32;
                candidates.push((
                    dist_sq * 0.65, // prioritize dramatic firelight!
                    PointLightRaw {
                        pos_radius: [fire_pos.x, fire_pos.y, fire_pos.z, 7.5 + strength * 2.5],
                        color_intensity: [1.0, 0.44, 0.10, (3.2 + strength * 2.8) * flicker],
                    },
                ));
            }

            // Living Hound visor casts a colored scanner pool onto ground & nearby ruins
            if h.alive && h.visor_intensity > 0.05 {
                let lp = h.visor_pos + h.visor_dir * 0.25;
                candidates.push((
                    dist_sq,
                    PointLightRaw {
                        pos_radius: [lp.x, lp.y, lp.z, 5.5],
                        color_intensity: [
                            h.visor_color[0],
                            h.visor_color[1],
                            h.visor_color[2],
                            1.85 * h.visor_intensity,
                        ],
                    },
                ));
            }

            // Severed leg socket emits sharp intermittent electrical/ember glow
            if h.alive {
                for (si, sock) in h.severed_sockets.iter().enumerate() {
                    if let Some(sp) = sock {
                        let pulse =
                            ((time * 13.0 + phase + si as f32 * 1.9).sin() * 0.5 + 0.5).powi(3);
                        if pulse > 0.25 {
                            candidates.push((
                                dist_sq * 1.15,
                                PointLightRaw {
                                    pos_radius: [sp.x, sp.y, sp.z, 4.2],
                                    color_intensity: [1.0, 0.58, 0.22, 2.4 * pulse],
                                },
                            ));
                        }
                    }
                }
            }
        }

        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for (_, pl) in candidates {
            if idx >= MAX_POINT_LIGHTS {
                break;
            }
            uniform.lights[idx] = pl;
            idx += 1;
        }
        uniform.light_count = [idx as u32, 0, 0, 0];
        uniform
    }

    pub fn render(
        &mut self,
        snap: &SimSnapshot,
        dt: f32,
        impacts: &[ImpactVfxEvent],
        sampler: &TerrainSampler,
        ai_mode: AiControlMode,
        has_policy: bool,
    ) -> Result<(), wgpu::SurfaceError> {
        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        let view = Mat4::look_to_rh(snap.camera_pos, snap.camera_dir, Vec3::Y);
        let proj = Mat4::perspective_rh(snap.camera_fov_deg.to_radians(), aspect, 0.06, 260.0);
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();
        let cam_rot = Quat::from_mat4(&view.inverse()).normalize();
        let cam_right = cam_rot * Vec3::X;
        let cam_up = cam_rot * Vec3::Y;

        let sun_dir = Vec3::new(0.58, 0.42, -0.69).normalize();
        let light_view_proj =
            compute_sun_light_view_proj(snap.camera_pos, snap.camera_dir, sun_dir);

        // Update particles first so elapsed_time advances smoothly for sky, flicker, & sand
        let (alpha_particles, add_particles) = self
            .particles
            .update_and_build(dt, snap, cam_rot, impacts, sampler);
        let time = self.particles.elapsed_time();

        let camera_uniform = CameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            camera_pos: [
                snap.camera_pos.x,
                snap.camera_pos.y,
                snap.camera_pos.z,
                time,
            ],
            camera_right: [cam_right.x, cam_right.y, cam_right.z, 0.0],
            camera_up: [cam_up.x, cam_up.y, cam_up.z, 0.0],
            sun_dir: [
                sun_dir.x,
                sun_dir.y,
                sun_dir.z,
                1.0 / SHADOW_MAP_SIZE as f32,
            ],
            fog_color: [0.68, 0.50, 0.37, 0.0090],
        };
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&camera_uniform));

        let light_uniform = Self::build_point_lights(snap, cam_rot, time);
        self.queue
            .write_buffer(&self.light_buffer, 0, bytemuck::bytes_of(&light_uniform));

        // Partition render parts into box instances and strut/capsule instances
        let mut box_instances = Vec::with_capacity(snap.parts.len() + 12);
        let mut strut_instances = Vec::with_capacity(64);
        for part in &snap.parts {
            match part.shape {
                PartShape::Box(he) => {
                    box_instances.push(InstanceRaw {
                        pos_emissive: [
                            part.position.x,
                            part.position.y,
                            part.position.z,
                            part.emissive,
                        ],
                        rot_quat: [
                            part.rotation.x,
                            part.rotation.y,
                            part.rotation.z,
                            part.rotation.w,
                        ],
                        scale: [he.x, he.y, he.z, part.metallic],
                        color: [part.color[0], part.color[1], part.color[2], part.roughness],
                    });
                }
                PartShape::CapsuleZ(half_len, radius) => {
                    strut_instances.push(InstanceRaw {
                        pos_emissive: [
                            part.position.x,
                            part.position.y,
                            part.position.z,
                            part.emissive,
                        ],
                        rot_quat: [
                            part.rotation.x,
                            part.rotation.y,
                            part.rotation.z,
                            part.rotation.w,
                        ],
                        scale: [radius, radius, half_len + radius * 0.55, part.metallic],
                        color: [part.color[0], part.color[1], part.color[2], part.roughness],
                    });
                }
            }
        }

        // First-person assault rifle viewmodel + optional soft additive muzzle halo
        let mut rifle_instances = Vec::with_capacity(12);
        let muzzle_tip = Self::append_rifle_viewmodel(snap, cam_rot, &mut rifle_instances);
        let muzzle_halo = snap.muzzle_flash.then(|| ParticleInstance {
            pos_size: [muzzle_tip.x, muzzle_tip.y, muzzle_tip.z, 0.24],
            vel_rot: [0.0, 0.0, 0.0, snap.walk_bob_phase * 5.0],
            color: [1.35, 0.92, 0.42, 0.85],
            params: [4.0, 0.0, 0.0, 0.0],
        });

        let box_inst_buf = (!box_instances.is_empty()).then(|| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("box-inst"),
                    contents: bytemuck::cast_slice(&box_instances),
                    usage: wgpu::BufferUsages::VERTEX,
                })
        });
        let strut_inst_buf = (!strut_instances.is_empty()).then(|| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("strut-inst"),
                    contents: bytemuck::cast_slice(&strut_instances),
                    usage: wgpu::BufferUsages::VERTEX,
                })
        });
        let rifle_inst_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rifle-inst"),
                contents: bytemuck::cast_slice(&rifle_instances),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let alpha_part_buf = (!alpha_particles.is_empty()).then(|| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("particle-alpha-inst"),
                    contents: bytemuck::cast_slice(&alpha_particles),
                    usage: wgpu::BufferUsages::VERTEX,
                })
        });
        let add_part_buf = (!add_particles.is_empty()).then(|| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("particle-add-inst"),
                    contents: bytemuck::cast_slice(&add_particles),
                    usage: wgpu::BufferUsages::VERTEX,
                })
        });
        let muzzle_halo_buf = muzzle_halo.as_ref().map(|h| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("muzzle-halo-inst"),
                    contents: bytemuck::bytes_of(h),
                    usage: wgpu::BufferUsages::VERTEX,
                })
        });

        // 3D Lines (bullet tracers + F3 AI vision debug rays)
        let mut line_verts = Vec::with_capacity((snap.tracers.len() + snap.debug_lines.len()) * 2);
        for t in &snap.tracers {
            let fade = (t.ttl / t.max_ttl).clamp(0.0, 1.0);
            let col = if t.hit_agent {
                [1.0, 0.55 * fade + 0.25, 0.15]
            } else {
                [1.0, 0.88, 0.55 * fade + 0.2]
            };
            line_verts.push(LineVertex {
                pos: t.start.to_array(),
                color: col,
            });
            line_verts.push(LineVertex {
                pos: t.end.to_array(),
                color: col,
            });
        }
        for l in &snap.debug_lines {
            line_verts.push(LineVertex {
                pos: l.start.to_array(),
                color: l.color,
            });
            line_verts.push(LineVertex {
                pos: l.end.to_array(),
                color: l.color,
            });
        }
        let line_buf = (!line_verts.is_empty()).then(|| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("line-vb"),
                    contents: bytemuck::cast_slice(&line_verts),
                    usage: wgpu::BufferUsages::VERTEX,
                })
        });

        // 2D HUD
        let hud_verts = build_hud_vertices(snap, aspect, ai_mode, has_policy);
        let hud_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hud-vb"),
                contents: bytemuck::cast_slice(&hud_verts),
                usage: wgpu::BufferUsages::VERTEX,
            });

        let frame = self.surface.get_current_texture()?;
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dust-encoder"),
            });

        // Pass 0: Directional Sun Shadow Map (2048x2048 depth-only)
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow-pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            rpass.set_bind_group(0, &self.camera_bind_group, &[]);

            if self.terrain_index_count > 0 {
                rpass.set_pipeline(&self.shadow_terrain_pipeline);
                rpass.set_vertex_buffer(0, self.terrain_vb.slice(..));
                rpass.set_index_buffer(self.terrain_ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.terrain_index_count, 0, 0..1);
            }

            rpass.set_pipeline(&self.shadow_instanced_pipeline);
            if let Some(ref buf) = box_inst_buf {
                rpass.set_vertex_buffer(0, self.box_vb.slice(..));
                rpass.set_vertex_buffer(1, buf.slice(..));
                rpass.set_index_buffer(self.box_ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.box_index_count, 0, 0..box_instances.len() as u32);
            }
            if let Some(ref buf) = strut_inst_buf {
                rpass.set_vertex_buffer(0, self.strut_vb.slice(..));
                rpass.set_vertex_buffer(1, buf.slice(..));
                rpass.set_index_buffer(self.strut_ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(
                    0..self.strut_index_count,
                    0,
                    0..strut_instances.len() as u32,
                );
            }
        }

        // Pass 1: Sky + Procedural PBR Terrain + World Parts + Hounds + Tracers + Particles
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("world-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.55,
                            g: 0.42,
                            b: 0.34,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            rpass.set_bind_group(0, &self.camera_bind_group, &[]);

            // Sky
            rpass.set_pipeline(&self.sky_pipeline);
            rpass.draw(0..3, 0..1);

            // Bind dynamic point lights + sun shadow map for lit world & smoke passes
            rpass.set_bind_group(1, &self.lighting_bind_group, &[]);

            // Terrain
            if self.terrain_index_count > 0 {
                rpass.set_pipeline(&self.terrain_pipeline);
                rpass.set_vertex_buffer(0, self.terrain_vb.slice(..));
                rpass.set_index_buffer(self.terrain_ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.terrain_index_count, 0, 0..1);
            }

            // Instanced Boxes & Leg Struts
            rpass.set_pipeline(&self.instanced_pipeline);
            if let Some(ref buf) = box_inst_buf {
                rpass.set_vertex_buffer(0, self.box_vb.slice(..));
                rpass.set_vertex_buffer(1, buf.slice(..));
                rpass.set_index_buffer(self.box_ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.box_index_count, 0, 0..box_instances.len() as u32);
            }
            if let Some(ref buf) = strut_inst_buf {
                rpass.set_vertex_buffer(0, self.strut_vb.slice(..));
                rpass.set_vertex_buffer(1, buf.slice(..));
                rpass.set_index_buffer(self.strut_ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(
                    0..self.strut_index_count,
                    0,
                    0..strut_instances.len() as u32,
                );
            }

            // 3D Tracers & AI Vision Rays
            if let Some(ref buf) = line_buf {
                rpass.set_pipeline(&self.line_pipeline);
                rpass.set_vertex_buffer(0, buf.slice(..));
                rpass.draw(0..line_verts.len() as u32, 0..1);
            }

            // Alpha-blended billboard particles (wafting desert sand, dust motes, smoke, dust puffs)
            if let Some(ref buf) = alpha_part_buf {
                rpass.set_pipeline(&self.particle_alpha_pipeline);
                rpass.set_bind_group(1, &self.lighting_bind_group, &[]);
                rpass.set_vertex_buffer(0, self.particle_quad_vb.slice(..));
                rpass.set_vertex_buffer(1, buf.slice(..));
                rpass.set_index_buffer(self.particle_quad_ib.slice(..), wgpu::IndexFormat::Uint16);
                rpass.draw_indexed(0..6, 0, 0..alpha_particles.len() as u32);
            }

            // Additive billboard particles (fire flames, embers, spark streaks, visor glow halos)
            if let Some(ref buf) = add_part_buf {
                rpass.set_pipeline(&self.particle_add_pipeline);
                rpass.set_bind_group(1, &self.lighting_bind_group, &[]);
                rpass.set_vertex_buffer(0, self.particle_quad_vb.slice(..));
                rpass.set_vertex_buffer(1, buf.slice(..));
                rpass.set_index_buffer(self.particle_quad_ib.slice(..), wgpu::IndexFormat::Uint16);
                rpass.draw_indexed(0..6, 0, 0..add_particles.len() as u32);
            }
        }

        // Pass 2: First-Person Assault Rifle Viewmodel (depth-cleared so rifle never clips)
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("viewmodel-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_bind_group(0, &self.camera_bind_group, &[]);
            rpass.set_bind_group(1, &self.lighting_bind_group, &[]);
            rpass.set_pipeline(&self.instanced_pipeline);
            rpass.set_vertex_buffer(0, self.box_vb.slice(..));
            rpass.set_vertex_buffer(1, rifle_inst_buf.slice(..));
            rpass.set_index_buffer(self.box_ib.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..self.box_index_count, 0, 0..rifle_instances.len() as u32);

            if let Some(ref buf) = muzzle_halo_buf {
                rpass.set_pipeline(&self.particle_add_pipeline);
                rpass.set_vertex_buffer(0, self.particle_quad_vb.slice(..));
                rpass.set_vertex_buffer(1, buf.slice(..));
                rpass.set_index_buffer(self.particle_quad_ib.slice(..), wgpu::IndexFormat::Uint16);
                rpass.draw_indexed(0..6, 0, 0..1);
            }
        }

        // Pass 3: 2D HUD Overlay
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hud-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.hud_pipeline);
            rpass.set_vertex_buffer(0, hud_buf.slice(..));
            rpass.draw(0..hud_verts.len() as u32, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sun_shadow_matrix_is_finite_and_projects_origin_in_bounds() {
        let sun = Vec3::new(0.58, 0.42, -0.69).normalize();
        let vp = compute_sun_light_view_proj(Vec3::new(0.0, 2.0, 12.0), Vec3::NEG_Z, sun);
        let clip = vp * Vec3::new(0.0, 1.0, 0.0).extend(1.0);
        let ndc = clip.truncate() / clip.w;
        assert!(ndc.x.is_finite() && ndc.y.is_finite() && ndc.z.is_finite());
        assert!(ndc.x.abs() < 1.0 && ndc.y.abs() < 1.0);
        assert!(
            (0.0..=1.0).contains(&ndc.z),
            "shadow depth ndc.z={} out of [0,1]",
            ndc.z
        );
    }

    #[test]
    fn wgsl_shaders_and_all_render_pipelines_execute_cleanly_headless() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
        else {
            eprintln!("[test] No GPU adapter in sandbox; skipping hardware shader compile");
            return;
        };
        println!(
            "[test] Validating WGSL + Shadow/PBR/Particle pipelines on adapter: {}",
            adapter.get_info().name
        );
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
                .expect("headless wgpu device");

        let format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dust-shaders-test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });

        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-color"),
            size: wgpu::Extent3d {
                width: 128,
                height: 128,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = Renderer::create_depth_view(&device, 128, 128);

        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-shadow"),
            size: wgpu::Extent3d {
                width: 256,
                height: 256,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test-cam"),
            contents: bytemuck::bytes_of(&CameraUniform {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                camera_pos: [0.0, 2.0, 10.0, 1.0],
                camera_right: [1.0, 0.0, 0.0, 0.0],
                camera_up: [0.0, 1.0, 0.0, 0.0],
                sun_dir: [0.58, 0.42, -0.69, 1.0 / 256.0],
                fog_color: [0.68, 0.50, 0.37, 0.009],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let light_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test-light"),
            contents: bytemuck::bytes_of(&LightUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let lighting_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cam_buf.as_entire_binding(),
            }],
        });
        let lit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &lighting_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: light_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        let cam_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&camera_bgl],
            push_constant_ranges: &[],
        });
        let lit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&camera_bgl, &lighting_bgl],
            push_constant_ranges: &[],
        });

        let shadow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&cam_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow_instanced"),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<PartVertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                    },
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<InstanceRaw>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4],
                    },
                ],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let lit_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&lit_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_instanced"),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<PartVertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                    },
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<InstanceRaw>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4],
                    },
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_lit"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let part_alpha_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&lit_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_particle"),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<ParticleQuadVertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x2],
                    },
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<ParticleInstance>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4],
                    },
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_particle_alpha"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let part_add_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&lit_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_particle"),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<ParticleQuadVertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x2],
                    },
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<ParticleInstance>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4],
                    },
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_particle_add"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let (b_verts, b_inds) = build_unit_box_mesh();
        let box_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&b_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let box_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&b_inds),
            usage: wgpu::BufferUsages::INDEX,
        });
        let box_inst = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&InstanceRaw {
                pos_emissive: [0.0, 1.0, 0.0, 0.0],
                rot_quat: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0, 0.5],
                color: [0.6, 0.5, 0.4, 0.5],
            }),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let (pq_v, pq_i) = build_particle_quad_mesh();
        let pq_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&pq_v),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let pq_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&pq_i),
            usage: wgpu::BufferUsages::INDEX,
        });
        let p_inst = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&ParticleInstance {
                pos_size: [0.0, 1.0, 0.0, 0.5],
                vel_rot: [1.0, 0.5, 0.0, 0.0],
                color: [1.0, 0.6, 0.2, 0.8],
                params: [2.0, 0.3, 1.0, 1.0],
            }),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test-shadow-pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_bind_group(0, &cam_bg, &[]);
            rp.set_pipeline(&shadow_pipe);
            rp.set_vertex_buffer(0, box_vb.slice(..));
            rp.set_vertex_buffer(1, box_inst.slice(..));
            rp.set_index_buffer(box_ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..b_inds.len() as u32, 0, 0..1);
        }
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test-world-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_bind_group(0, &cam_bg, &[]);
            rp.set_bind_group(1, &lit_bg, &[]);
            rp.set_pipeline(&lit_pipe);
            rp.set_vertex_buffer(0, box_vb.slice(..));
            rp.set_vertex_buffer(1, box_inst.slice(..));
            rp.set_index_buffer(box_ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..b_inds.len() as u32, 0, 0..1);

            rp.set_pipeline(&part_alpha_pipe);
            rp.set_vertex_buffer(0, pq_vb.slice(..));
            rp.set_vertex_buffer(1, p_inst.slice(..));
            rp.set_index_buffer(pq_ib.slice(..), wgpu::IndexFormat::Uint16);
            rp.draw_indexed(0..6, 0, 0..1);

            rp.set_pipeline(&part_add_pipe);
            rp.draw_indexed(0..6, 0, 0..1);
        }
        queue.submit(std::iter::once(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
    }
}
