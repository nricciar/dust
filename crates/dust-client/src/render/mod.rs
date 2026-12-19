pub mod mesh;

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use dust_sim::{PartShape, ProceduralWorld, SimSnapshot};
use glam::{Mat4, Quat, Vec3};
use wgpu::util::DeviceExt;
use winit::window::Window;

use crate::hud::{AiControlMode, build_hud_vertices};
use crate::render::mesh::{
    HudVertex, InstanceRaw, LineVertex, PartVertex, TerrainVertex, build_terrain_mesh,
    build_unit_box_mesh, build_unit_strut_z_mesh,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir: [f32; 4],
    fog_color: [f32; 4],
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    depth_view: wgpu::TextureView,

    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,

    sky_pipeline: wgpu::RenderPipeline,
    terrain_pipeline: wgpu::RenderPipeline,
    instanced_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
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

        let camera_uniform = CameraUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, 2.0, 10.0, 1.0],
            sun_dir: Vec3::new(0.58, 0.48, -0.66)
                .normalize()
                .extend(0.0)
                .to_array(),
            fog_color: [0.68, 0.52, 0.40, 0.0095],
        };
        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera-uniform"),
            contents: bytemuck::bytes_of(&camera_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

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

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dust-shaders"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });

        let cam_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cam-pipeline-layout"),
            bind_group_layouts: &[&camera_bgl],
            push_constant_ranges: &[],
        });

        let hud_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hud-pipeline-layout"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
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

        // 2. Terrain Pipeline
        let terrain_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain-pipeline"),
            layout: Some(&cam_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_terrain"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<TerrainVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3],
                }],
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

        // 3. Instanced Parts Pipeline
        let instanced_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("instanced-pipeline"),
            layout: Some(&cam_pipeline_layout),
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
                        attributes: &wgpu::vertex_attr_array![
                            2 => Float32x4,
                            3 => Float32x4,
                            4 => Float32x4,
                            5 => Float32x4
                        ],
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

        // 5. 2D HUD Pipeline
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

        Self {
            surface,
            device,
            queue,
            config,
            depth_view,
            camera_buffer,
            camera_bind_group,
            sky_pipeline,
            terrain_pipeline,
            instanced_pipeline,
            line_pipeline,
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
    }

    /// Build the first-person assault rifle viewmodel instances in world space around the camera.
    fn append_rifle_viewmodel(snap: &SimSnapshot, cam_rot: Quat, out: &mut Vec<InstanceRaw>) {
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

        let mut push_piece =
            |local_pos: Vec3, half_ext: Vec3, extra_rot: Quat, color: [f32; 3], emissive: f32| {
                let p = gun_pos + gun_rot * local_pos;
                let r = (gun_rot * extra_rot).normalize();
                out.push(InstanceRaw {
                    pos_emissive: [p.x, p.y, p.z, emissive],
                    rot_quat: [r.x, r.y, r.z, r.w],
                    scale: [half_ext.x, half_ext.y, half_ext.z, 1.0],
                    color: [color[0], color[1], color[2], 1.0],
                });
            };

        // Main steel receiver
        push_piece(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.032, 0.042, 0.16),
            Quat::IDENTITY,
            [0.16, 0.17, 0.19],
            0.0,
        );
        // Dust-weathered handguard (Rust AK wood/rust polymer vibe)
        push_piece(
            Vec3::new(0.0, -0.004, -0.21),
            Vec3::new(0.028, 0.034, 0.11),
            Quat::IDENTITY,
            [0.46, 0.25, 0.13],
            0.0,
        );
        // Barrel & gas tube
        push_piece(
            Vec3::new(0.0, 0.008, -0.37),
            Vec3::new(0.013, 0.013, 0.13),
            Quat::IDENTITY,
            [0.12, 0.13, 0.14],
            0.0,
        );
        push_piece(
            Vec3::new(0.0, 0.032, -0.24),
            Vec3::new(0.011, 0.011, 0.09),
            Quat::IDENTITY,
            [0.18, 0.18, 0.20],
            0.0,
        );
        // Curved banana magazine
        push_piece(
            Vec3::new(0.0, -0.105, -0.08),
            Vec3::new(0.019, 0.082, 0.034),
            Quat::from_rotation_x(-0.22),
            [0.34, 0.20, 0.12],
            0.0,
        );
        // Front iron sight + glowing tritium dot
        push_piece(
            Vec3::new(0.0, 0.036, -0.45),
            Vec3::new(0.006, 0.022, 0.008),
            Quat::IDENTITY,
            [0.12, 0.12, 0.13],
            0.0,
        );
        push_piece(
            Vec3::new(0.0, 0.056, -0.45),
            Vec3::new(0.005, 0.005, 0.006),
            Quat::IDENTITY,
            [0.25, 0.95, 0.45],
            1.2,
        );
        // Rear iron sight ears
        push_piece(
            Vec3::new(-0.018, 0.048, 0.07),
            Vec3::new(0.005, 0.014, 0.010),
            Quat::IDENTITY,
            [0.14, 0.14, 0.15],
            0.0,
        );
        push_piece(
            Vec3::new(0.018, 0.048, 0.07),
            Vec3::new(0.005, 0.014, 0.010),
            Quat::IDENTITY,
            [0.14, 0.14, 0.15],
            0.0,
        );

        // Muzzle flash burst!
        if snap.muzzle_flash {
            push_piece(
                Vec3::new(0.0, 0.01, -0.53),
                Vec3::new(0.065, 0.065, 0.09),
                Quat::from_rotation_z(snap.walk_bob_phase * 7.0 + 0.4),
                [1.0, 0.78, 0.30],
                2.5,
            );
        }
    }

    pub fn render(
        &mut self,
        snap: &SimSnapshot,
        ai_mode: AiControlMode,
        has_policy: bool,
    ) -> Result<(), wgpu::SurfaceError> {
        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        let view = Mat4::look_to_rh(snap.camera_pos, snap.camera_dir, Vec3::Y);
        let proj = Mat4::perspective_rh(snap.camera_fov_deg.to_radians(), aspect, 0.06, 260.0);
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();
        let cam_rot = Quat::from_mat4(&view.inverse()).normalize();

        let camera_uniform = CameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            camera_pos: [snap.camera_pos.x, snap.camera_pos.y, snap.camera_pos.z, 1.0],
            sun_dir: Vec3::new(0.58, 0.46, -0.66)
                .normalize()
                .extend(0.0)
                .to_array(),
            fog_color: [0.68, 0.52, 0.40, 0.0095],
        };
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&camera_uniform));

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
                        scale: [he.x, he.y, he.z, 1.0],
                        color: [part.color[0], part.color[1], part.color[2], 1.0],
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
                        scale: [radius, radius, half_len + radius * 0.55, 1.0],
                        color: [part.color[0], part.color[1], part.color[2], 1.0],
                    });
                }
            }
        }

        // First-person assault rifle viewmodel rendered in its own depth-cleared pass so it never clips
        let mut rifle_instances = Vec::with_capacity(12);
        Self::append_rifle_viewmodel(snap, cam_rot, &mut rifle_instances);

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

        // Pass 1: Sky + Procedural Terrain + World Parts + Hounds + Tracers/Debug Rays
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
        }

        // Pass 2: First-Person Assault Rifle Viewmodel (depth-cleared so rifle never clips into terrain)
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
            rpass.set_pipeline(&self.instanced_pipeline);
            rpass.set_vertex_buffer(0, self.box_vb.slice(..));
            rpass.set_vertex_buffer(1, rifle_inst_buf.slice(..));
            rpass.set_index_buffer(self.box_ib.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..self.box_index_count, 0, 0..rifle_instances.len() as u32);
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
    #[test]
    fn wgsl_shaders_compile_cleanly() {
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
            "[test] Validating WGSL on adapter: {}",
            adapter.get_info().name
        );
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
                .expect("headless wgpu device");

        let _shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dust-shaders-test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });
    }
}
