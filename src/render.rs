//! Offscreen wgpu renderer: draws one frame per call, converts it to YUV 4:2:0 on
//! the GPU, and reads the planes back (1.5 bytes/pixel).

use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};
use std::sync::mpsc;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Params {
    pub resolution: [f32; 2],
    pub radius: f32,
    pub bar_length: f32,
    pub bg_color: [f32; 4],
    pub color_a: [f32; 4],
    pub color_b: [f32; 4],
    pub bar_count: u32,
    pub mirror: u32,
    pub bass: f32,
    pub pulse: f32,
    pub image_aspect: f32,
    pub bar_gap: f32,
    pub ring_width: f32,
    pub glow: f32,
    /// Seconds since start (twinkle, sway).
    pub time: f32,
    /// Accumulated particle drift distance in pixels (speeds up with bass).
    pub travel: f32,
    /// Particle grid cell size in pixels; 0 disables particles.
    pub particle_cell: f32,
    pub particle_brightness: f32,
}

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Number of readback buffers in flight, so the GPU renders ahead while we copy out.
const IN_FLIGHT: usize = 3;

struct Slot {
    buffer: wgpu::Buffer,
    pending: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    params_buf: wgpu::Buffer,
    bars_buf: wgpu::Buffer,
    target_view: wgpu::TextureView,
    yuv_pipeline: wgpu::ComputePipeline,
    yuv_bind_group: wgpu::BindGroup,
    yuv_buf: wgpu::Buffer,
    frame_bytes: u64,
    width: u32,
    height: u32,
    slots: Vec<Slot>,
    next_slot: usize,
    pub adapter_info: wgpu::AdapterInfo,
}

impl Renderer {
    pub fn new(
        width: u32,
        height: u32,
        bar_count: usize,
        image: &image::RgbaImage,
        background: &image::RgbaImage,
    ) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .context("no GPU adapter found")?;
        let adapter_info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("audioviz"),
            ..Default::default()
        }))
        .context("failed to create GPU device")?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("visualizer"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bars_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bars"),
            size: (bar_count.max(1) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let img_view = upload_texture(&device, &queue, "cover", image);
        // Background: a pre-scaled image the size of the frame, or 1x1 of the solid colour.
        let bg_view = upload_texture(&device, &queue, "background", background);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl"),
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
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bars_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&img_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&bg_view) },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("layout"),
            bind_group_layouts: &[Some(&bgl)],
            ..Default::default()
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("visualizer"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("target"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let target_view = target.create_view(&Default::default());

        // ---- RGBA -> YUV420 compute pass ----
        let frame_bytes = (width as u64 * height as u64 * 3) / 2;
        let yuv_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("yuv"),
            size: frame_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let dims_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dims"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&dims_buf, 0, bytemuck::cast_slice(&[width, height, 0u32, 0u32]));
        let yuv_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("yuv"),
            source: wgpu::ShaderSource::Wgsl(include_str!("yuv.wgsl").into()),
        });
        let yuv_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("yuv"),
            layout: None,
            module: &yuv_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let yuv_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("yuv"),
            layout: &yuv_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&target_view) },
                wgpu::BindGroupEntry { binding: 1, resource: yuv_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dims_buf.as_entire_binding() },
            ],
        });

        let slots = (0..IN_FLIGHT)
            .map(|i| Slot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("readback{i}")),
                    size: frame_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                pending: None,
            })
            .collect();

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group,
            params_buf,
            bars_buf,
            target_view,
            yuv_pipeline,
            yuv_bind_group,
            yuv_buf,
            frame_bytes,
            width,
            height,
            slots,
            next_slot: 0,
            adapter_info,
        })
    }

    /// Render a frame. If this reuses a readback buffer that still holds an older frame,
    /// that older frame's pixels are passed to `sink` first (frames come out in order).
    pub fn render(
        &mut self,
        params: &Params,
        bars: &[f32],
        sink: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let idx = self.next_slot;
        self.next_slot = (self.next_slot + 1) % IN_FLIGHT;
        self.drain_slot(idx, sink)?;

        self.queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(params));
        self.queue.write_buffer(&self.bars_buf, 0, bytemuck::cast_slice(bars));

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("frame"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        let slot = &mut self.slots[idx];
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.yuv_pipeline);
            pass.set_bind_group(0, &self.yuv_bind_group, &[]);
            pass.dispatch_workgroups((self.width / 4).div_ceil(16), self.height.div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(&self.yuv_buf, 0, &slot.buffer, 0, self.frame_bytes);
        self.queue.submit([enc.finish()]);

        let (tx, rx) = mpsc::channel();
        slot.buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        slot.pending = Some(rx);
        Ok(())
    }

    /// Flush all frames still in flight, in order.
    pub fn finish(&mut self, sink: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()> {
        for _ in 0..IN_FLIGHT {
            let idx = self.next_slot;
            self.next_slot = (self.next_slot + 1) % IN_FLIGHT;
            self.drain_slot(idx, sink)?;
        }
        Ok(())
    }

    fn drain_slot(&mut self, idx: usize, sink: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()> {
        let Some(rx) = self.slots[idx].pending.take() else { return Ok(()) };
        loop {
            match rx.try_recv() {
                Ok(r) => {
                    r.map_err(|e| anyhow!("buffer map failed: {e}"))?;
                    break;
                }
                Err(mpsc::TryRecvError::Empty) => {
                    self.device
                        .poll(wgpu::PollType::wait_indefinitely())
                        .map_err(|e| anyhow!("GPU poll failed: {e}"))?;
                }
                Err(mpsc::TryRecvError::Disconnected) => return Err(anyhow!("map callback dropped")),
            }
        }
        let buffer = &self.slots[idx].buffer;
        {
            let data = buffer
                .slice(..)
                .get_mapped_range()
                .map_err(|e| anyhow!("map range failed: {e:?}"))?;
            sink(&data)?;
        }
        buffer.unmap();
        Ok(())
    }
}

fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    image: &image::RgbaImage,
) -> wgpu::TextureView {
    let (w, h) = image.dimensions();
    let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        image.as_raw(),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * w), rows_per_image: Some(h) },
        size,
    );
    tex.create_view(&Default::default())
}
