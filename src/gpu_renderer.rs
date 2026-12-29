use std::{ffi::c_void, ptr::NonNull, sync::mpsc, time::Instant};

use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};
use futures_executor::block_on;
use raw_window_handle::{
    RawDisplayHandle, RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle,
};
use wayland_client::{Connection, Proxy, protocol::wl_surface};
use wgpu::util::DeviceExt;

use crate::{
    keyframe::{
        KeyframeCachePlan, KeyframePlan, gpu_keyframe_transform, gpu_transform_contains_full_frame,
        keyframe_cache_capacity, keyframe_pair_at_progress, keyframe_render_size,
        pair_contains_full_frame, pair_covers, uniform_keyframe_progresses,
    },
    mandelbrot::{
        CrtSettings, FilmGrainSettings, MandelbrotParams, PixelStyle, RenderOptions,
        ScreenDistortionSettings, scaled_dimensions,
    },
};

// GPU profiling maps each sample synchronously; keep this small and opt-in.
const GPU_PROFILE_FRAME_LIMIT: u32 = 16;
const GPU_PROFILE_QUERY_BYTES: u64 = wgpu::QUERY_SIZE as u64;
const GPU_KEYFRAME_COVERAGE_RETRY_LIMIT: usize = 18;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    resolution: [f32; 2],
    center: [f32; 2],
    view_width: f32,
    max_iterations: u32,
    hue_offset: f32,
    brightness: f32,
    palette_phase: f32,
    palette_mode: u32,
    adaptive_aa: u32,
    output_mode: u32,
    _padding: u32,
    _output_padding: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlitUniforms {
    output_resolution: [f32; 2],
    source_resolution: [f32; 2],
    pixel_size: u32,
    fxaa_enabled: u32,
    film_grain_strength: f32,
    film_grain_size: u32,
    film_grain_color: f32,
    film_grain_random_seed: u32,
    rounded_pixels: u32,
    fps_tenths: u32,
    morph_enabled: u32,
    progress: f32,
    _morph_padding: [u32; 2],
    current_view: [f32; 4],
    lower_view: [f32; 4],
    upper_view: [f32; 4],
    crt_settings: [f32; 4],
    distortion_strength: f32,
    distortion_time: f32,
    distortion_seed: u32,
    _distortion_padding: u32,
    palette_mode: u32,
    hue_offset: f32,
    brightness: f32,
    palette_phase: f32,
    source_mode: u32,
    _palette_padding: [u32; 3],
}

#[derive(Clone)]
pub(crate) struct GpuKeyframeMorph {
    pub plan: KeyframePlan,
}

pub(crate) struct GpuFrameRequest {
    pub generation: u64,
    pub size: (u32, u32),
    pub resolution_scale: f64,
    pub params: MandelbrotParams,
    pub fps_tenths: Option<u32>,
    pub keyframe_morph: Option<GpuKeyframeMorph>,
    pub distortion_time: f64,
}

pub(crate) struct GpuFrameResult {
    pub presented: bool,
    pub render_size: (u32, u32),
    pub keyframes_ready: usize,
    pub keyframe_fallback: bool,
    pub host_timing: Option<GpuHostFrameTiming>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GpuHostFrameTiming {
    pub surface_acquire_ms: f64,
    pub encoder_ms: f64,
    pub queue_submit_ms: f64,
    pub queue_present_ms: f64,
    pub frame_host_ms: f64,
}

impl BlitUniforms {
    fn new(
        output_resolution: (u32, u32),
        source_resolution: (u32, u32),
        render_options: RenderOptions,
        distortion_time: f64,
        fps_tenths: Option<u32>,
    ) -> Self {
        let film_grain = render_options.film_grain.unwrap_or_default();
        let crt = render_options.crt.unwrap_or_default();
        let screen_distortion = render_options.screen_distortion.unwrap_or_default();
        Self {
            output_resolution: [output_resolution.0 as f32, output_resolution.1 as f32],
            source_resolution: [source_resolution.0 as f32, source_resolution.1 as f32],
            pixel_size: render_options.pixel_style.size,
            fxaa_enabled: u32::from(render_options.fxaa),
            film_grain_strength: film_grain.strength,
            film_grain_size: film_grain.size,
            film_grain_color: film_grain.color,
            film_grain_random_seed: film_grain.random_seed,
            rounded_pixels: u32::from(render_options.pixel_style.rounded),
            fps_tenths: fps_tenths.unwrap_or(u32::MAX),
            morph_enabled: 0,
            progress: 0.0,
            _morph_padding: [0; 2],
            current_view: [0.0; 4],
            lower_view: [0.0; 4],
            upper_view: [0.0; 4],
            crt_settings: [crt.scanlines, crt.vignette, 0.0, 0.0],
            distortion_strength: screen_distortion.strength,
            distortion_time: distortion_time as f32,
            distortion_seed: screen_distortion.random_seed,
            _distortion_padding: 0,
            palette_mode: 0,
            hue_offset: 0.0,
            brightness: 0.0,
            palette_phase: 0.0,
            source_mode: 0,
            _palette_padding: [0; 3],
        }
    }

    /// Apply the frame palette used by the blit shader's escape-data coloring.
    fn set_palette(&mut self, params: &MandelbrotParams) {
        let (hue_offset, brightness, palette_mode) = params.color_scheme.gpu_palette();
        self.palette_mode = palette_mode;
        self.hue_offset = hue_offset;
        self.brightness = brightness;
        self.palette_phase = params.palette_phase as f32;
    }
}

/// The fractal pass output depends on exactly these view parameters; palette
/// fields live in the blit pass, so palette-only frames can skip it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct FractalViewKey {
    center: [u32; 2],
    view_width: u32,
    max_iterations: u32,
    adaptive_aa: u32,
    render_size: (u32, u32),
    pixel_style: PixelStyle,
}

impl FractalViewKey {
    fn new(
        params: &MandelbrotParams,
        render_size: (u32, u32),
        output_size: (u32, u32),
        pixel_style: PixelStyle,
    ) -> Self {
        Self {
            center: [
                ((params.center_real + params.center_real_low) as f32).to_bits(),
                ((params.center_imaginary + params.center_imaginary_low) as f32).to_bits(),
            ],
            view_width: (params.view_width as f32).to_bits(),
            max_iterations: params.max_iterations,
            adaptive_aa: u32::from(render_size != output_size && pixel_style.size == 1),
            render_size,
            pixel_style,
        }
    }
}

struct GpuKeyframe {
    params: MandelbrotParams,
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    _uniform_buffer: wgpu::Buffer,
}

struct GpuKeyframeCache {
    generation: u64,
    segment_index: u64,
    output_size: (u32, u32),
    render_size: (u32, u32),
    pixel_style: PixelStyle,
    keyframes: Vec<GpuKeyframe>,
    progresses: Vec<f64>,
}

struct GpuTimestampProfiler {
    query_set: wgpu::QuerySet,
    resolve_buffer: wgpu::Buffer,
    readback_buffer: wgpu::Buffer,
    profile_frames: u32,
    cache_span_recorded: bool,
}

impl GpuTimestampProfiler {
    fn new(device: &wgpu::Device) -> Self {
        let buffer_size = GPU_PROFILE_QUERY_BYTES * 4;
        Self {
            query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("GPU performance profile timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 4,
            }),
            resolve_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GPU performance timestamp resolve buffer"),
                size: buffer_size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GPU performance timestamp readback buffer"),
                size: buffer_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            profile_frames: 0,
            cache_span_recorded: false,
        }
    }

    fn should_profile_frame(&self) -> bool {
        self.profile_frames < GPU_PROFILE_FRAME_LIMIT
    }

    fn read_values(&mut self, device: &wgpu::Device, byte_len: u64) -> Result<Vec<u64>> {
        let slice = self.readback_buffer.slice(..byte_len);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        receiver
            .recv()
            .context("GPU timestamp readback callback was dropped")??;

        let mapped = slice
            .get_mapped_range()
            .context("reading mapped GPU timestamp data")?;
        let values = mapped
            .as_chunks::<{ GPU_PROFILE_QUERY_BYTES as usize }>()
            .0
            .iter()
            .map(|bytes| u64::from_ne_bytes(*bytes))
            .collect();
        drop(mapped);
        self.readback_buffer.unmap();
        Ok(values)
    }
}

fn timestamp_delta_ms(start: u64, end: u64, timestamp_period_ns: f32) -> f64 {
    f64::from(timestamp_period_ns) * end.saturating_sub(start) as f64 / 1_000_000.0
}

pub(crate) struct GpuContext {
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    timestamp_profile_enabled: bool,
    host_profile_enabled: bool,
    shader: wgpu::ShaderModule,
    bind_group_layout: wgpu::BindGroupLayout,
    blit_shader: wgpu::ShaderModule,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    // Drop the instance last, after its device, adapter, and all app-owned surfaces.
    _instance: wgpu::Instance,
}

pub(crate) struct GpuOutput {
    // This must be dropped before its SCTK LayerSurface; the caller declares it first.
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    resolution_scale: f64,
    render_size: (u32, u32),
    // Escape data for the shallow direct path: per-pixel sub-sample smooth
    // iterations in f32, with the palette applied by the blit pass.
    fractal_texture: wgpu::Texture,
    fractal_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    fractal_pipeline: wgpu::RenderPipeline,
    fractal_data_pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,
    fractal_bind_group: wgpu::BindGroup,
    blit_bind_group: wgpu::BindGroup,
    keyframe_pair_bind_group: Option<(usize, usize, wgpu::BindGroup)>,
    blit_uniform_buffer: wgpu::Buffer,
    uniform_buffer: wgpu::Buffer,
    // View parameters of the last direct fractal render; a matching key lets
    // palette-only and distortion-only frames skip the fractal pass.
    fractal_view_key: Option<FractalViewKey>,
    fractal_frames_rendered: u64,
    fractal_frames_skipped: u64,
    fxaa_enabled: bool,
    pixel_style: PixelStyle,
    film_grain: Option<FilmGrainSettings>,
    crt: Option<CrtSettings>,
    screen_distortion: Option<ScreenDistortionSettings>,
    keyframe_cache: Option<GpuKeyframeCache>,
    keyframe_uncovered_segment: Option<(u64, u64)>,
    timestamp_profiler: Option<GpuTimestampProfiler>,
    host_profile_enabled: bool,
    // 1x1 placeholder bound to the blit's unused texture binding; the direct
    // path binds the escape data there, and the color paths bind this dummy.
    _dummy_texture: wgpu::Texture,
    dummy_view: wgpu::TextureView,
}

struct AdapterSelection {
    power_preference: wgpu::PowerPreference,
    required_features: wgpu::Features,
    label: &'static str,
}

impl GpuContext {
    /// Create a low-power Vulkan device that can present to the first Wayland surface.
    pub(crate) fn new(
        connection: &Connection,
        wl_surface: &wl_surface::WlSurface,
        width: u32,
        height: u32,
        render_options: RenderOptions,
    ) -> Result<(Self, GpuOutput)> {
        Self::new_with_options(
            connection,
            wl_surface,
            width,
            height,
            render_options,
            AdapterSelection {
                power_preference: wgpu::PowerPreference::LowPower,
                required_features: wgpu::Features::empty(),
                label: "GPU renderer selected",
            },
        )
    }

    /// Create a presenting Vulkan device that can also run the deep-zoom
    /// compute path, so deep frames can go straight to the surface. The f64
    /// path requires `SHADER_F64`; the scaled-f32 prototype (`scaled_f32`)
    /// contains no f64 types and runs without it.
    #[cfg(feature = "gpu-deep-zoom-prototype")]
    pub(crate) fn new_deep(
        connection: &Connection,
        wl_surface: &wl_surface::WlSurface,
        width: u32,
        height: u32,
        render_options: RenderOptions,
        scaled_f32: bool,
    ) -> Result<(Self, GpuOutput)> {
        Self::new_with_options(
            connection,
            wl_surface,
            width,
            height,
            render_options,
            AdapterSelection {
                power_preference: wgpu::PowerPreference::HighPerformance,
                required_features: if scaled_f32 {
                    wgpu::Features::empty()
                } else {
                    wgpu::Features::SHADER_F64
                },
                label: "deep GPU presentation selected",
            },
        )
    }

    fn new_with_options(
        connection: &Connection,
        wl_surface: &wl_surface::WlSurface,
        width: u32,
        height: u32,
        render_options: RenderOptions,
        selection: AdapterSelection,
    ) -> Result<(Self, GpuOutput)> {
        let AdapterSelection {
            power_preference,
            required_features: required_device_features,
            label: selection_label,
        } = selection;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let surface = create_surface(&instance, connection, wl_surface)?;
        let request_adapter = |power_preference| {
            block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
        };
        let first = request_adapter(power_preference)
            .context("no Vulkan adapter can present to the Wayland layer surface")?;
        let adapter = if first.features().contains(required_device_features) {
            first
        } else {
            let other = match power_preference {
                wgpu::PowerPreference::LowPower => wgpu::PowerPreference::HighPerformance,
                _ => wgpu::PowerPreference::LowPower,
            };
            let fallback = request_adapter(other)
                .context("no presenting Vulkan adapter supports the required features")?;
            if !fallback.features().contains(required_device_features) {
                return Err(anyhow!(
                    "presenting Vulkan adapters do not support the required deep-zoom shader f64"
                ));
            }
            fallback
        };
        let info = adapter.get_info();
        eprintln!(
            "mandelbrot-screensaver: {selection_label} {} ({:?}, {:?})",
            info.name, info.backend, info.device_type
        );
        // This diagnostic blocks while reading a small number of GPU timestamps;
        // it must not be used for end-to-end FPS measurements.
        let timestamp_profile_requested = std::env::var_os("SSAVER_GPU_PROFILE").is_some();
        let timestamp_profile_enabled = timestamp_profile_requested
            && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        if timestamp_profile_requested && !timestamp_profile_enabled {
            eprintln!(
                "mandelbrot-screensaver: GPU timestamp profiling requested but TIMESTAMP_QUERY is unsupported"
            );
        }
        let host_profile_enabled = std::env::var_os("SSAVER_GPU_HOST_PROFILE").is_some();
        let required_features = required_device_features
            | if timestamp_profile_enabled {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            };
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("mandelbrot-screensaver GPU device"),
            required_features,
            ..Default::default()
        }))
        .context("creating wgpu device")?;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Mandelbrot WGSL shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("resolution upscale WGSL shader"),
            source: wgpu::ShaderSource::Wgsl(BLIT_SHADER.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Mandelbrot uniforms layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let blit_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("resolution upscale texture layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        let context = Self {
            _instance: instance,
            adapter,
            device,
            queue,
            timestamp_profile_enabled,
            host_profile_enabled,
            shader,
            bind_group_layout,
            blit_shader,
            blit_bind_group_layout,
        };
        let output = context.create_output_from_surface(surface, width, height, render_options)?;
        Ok((context, output))
    }

    #[cfg(feature = "gpu-deep-zoom-prototype")]
    pub(crate) fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.adapter.get_info()
    }

    pub(crate) fn create_output(
        &self,
        connection: &Connection,
        wl_surface: &wl_surface::WlSurface,
        width: u32,
        height: u32,
        render_options: RenderOptions,
    ) -> Result<GpuOutput> {
        let surface = create_surface(&self._instance, connection, wl_surface)?;
        self.create_output_from_surface(surface, width, height, render_options)
    }

    fn create_output_from_surface(
        &self,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
        render_options: RenderOptions,
    ) -> Result<GpuOutput> {
        if !self.adapter.is_surface_supported(&surface) {
            return Err(anyhow!("GPU adapter cannot present to this output"));
        }
        let capabilities = surface.get_capabilities(&self.adapter);
        if capabilities.formats.is_empty() {
            return Err(anyhow!("Wayland surface has no GPU-supported formats"));
        }
        let mut config = surface
            .get_default_config(&self.adapter, width.max(1), height.max(1))
            .ok_or_else(|| anyhow!("no GPU surface configuration for output"))?;
        config.present_mode = wgpu::PresentMode::Fifo;
        config.desired_maximum_frame_latency = 1;

        let render_size = scaled_dimensions(width, height, render_options.resolution_scale)?;
        let uniforms = Uniforms::from_params(
            render_size.0,
            render_size.1,
            MandelbrotParams::default(),
            render_size != (config.width, config.height) && render_options.pixel_style.size == 1,
            1,
        );
        let uniform_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Mandelbrot frame parameters"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let fractal_bind_group = self.create_fractal_bind_group(&uniform_buffer);
        let fractal_pipeline = create_pipeline(
            &self.device,
            &self.shader,
            &self.bind_group_layout,
            "Mandelbrot keyframe color pipeline",
            "vertex_main",
            "fragment_main",
            &[wgpu::TextureFormat::Rgba8Unorm],
        );
        let fractal_data_pipeline = create_pipeline(
            &self.device,
            &self.shader,
            &self.bind_group_layout,
            "Mandelbrot escape-data pipeline",
            "vertex_main",
            "fragment_main",
            &[wgpu::TextureFormat::Rgba32Float],
        );
        let blit_pipeline = create_pipeline(
            &self.device,
            &self.blit_shader,
            &self.blit_bind_group_layout,
            "Mandelbrot native-resolution upscale pipeline",
            "blit_vertex",
            "blit_main",
            &[config.format],
        );
        let (fractal_texture, fractal_view, sampler) =
            self.create_render_target(render_size.0, render_size.1, wgpu::TextureFormat::Rgba32Float);
        let blit_uniforms = BlitUniforms::new(
            (config.width, config.height),
            render_size,
            render_options,
            0.0,
            None,
        );
        let blit_uniform_buffer =
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Screen distortion, CRT, film grain, FXAA, and output parameters"),
                    contents: bytemuck::bytes_of(&blit_uniforms),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
        let (dummy_texture, dummy_view, _) =
            self.create_render_target(1, 1, wgpu::TextureFormat::Rgba8Unorm);
        let blit_bind_group = self.create_blit_bind_group(
            &dummy_view,
            &dummy_view,
            &sampler,
            &blit_uniform_buffer,
            &fractal_view,
        );
        surface.configure(&self.device, &config);
        Ok(GpuOutput {
            surface,
            config,
            resolution_scale: render_options.resolution_scale,
            render_size,
            fractal_texture,
            fractal_view,
            sampler,
            fractal_pipeline,
            fractal_data_pipeline,
            blit_pipeline,
            fractal_bind_group,
            blit_bind_group,
            keyframe_pair_bind_group: None,
            blit_uniform_buffer,
            uniform_buffer,
            fractal_view_key: None,
            fractal_frames_rendered: 0,
            fractal_frames_skipped: 0,
            fxaa_enabled: render_options.fxaa,
            pixel_style: render_options.pixel_style,
            film_grain: render_options.film_grain,
            crt: render_options.crt,
            screen_distortion: render_options.screen_distortion,
            keyframe_cache: None,
            keyframe_uncovered_segment: None,
            timestamp_profiler: self
                .timestamp_profile_enabled
                .then(|| GpuTimestampProfiler::new(&self.device)),
            host_profile_enabled: self.host_profile_enabled,
            _dummy_texture: dummy_texture,
            dummy_view,
        })
    }

    fn create_render_target(
        &self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> (wgpu::Texture, wgpu::TextureView, wgpu::Sampler) {
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scaled Mandelbrot render target"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            texture_binding_view_dimension: None,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bilinear resolution-scale sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        (texture, view, sampler)
    }

    fn create_blit_bind_group(
        &self,
        lower_view: &wgpu::TextureView,
        upper_view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        uniform_buffer: &wgpu::Buffer,
        escape_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scaled Mandelbrot blit resources"),
            layout: &self.blit_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(lower_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(upper_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(escape_view),
                },
            ],
        })
    }

    fn create_fractal_bind_group(&self, uniform_buffer: &wgpu::Buffer) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Mandelbrot frame parameters"),
            layout: &self.bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        })
    }

    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub(crate) fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
}

fn create_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    bind_group_layout: &wgpu::BindGroupLayout,
    label: &'static str,
    vertex_entry: &'static str,
    fragment_entry: &'static str,
    target_formats: &[wgpu::TextureFormat],
) -> wgpu::RenderPipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bind_group_layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vertex_entry),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment_entry),
            compilation_options: Default::default(),
            targets: &target_formats
                .iter()
                .map(|format| Some(wgpu::ColorTargetState {
                    format: *format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }))
                .collect::<Vec<_>>(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
pub(crate) struct DeepPresentFrame<'a> {
    pub output_size: (u32, u32),
    pub source_size: (u32, u32),
    pub texture: &'a wgpu::Texture,
    pub morph: Option<DeepMorph<'a>>,
    pub fps_tenths: Option<u32>,
    pub distortion_time: f64,
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
pub(crate) struct DeepMorph<'a> {
    pub upper_texture: &'a wgpu::Texture,
    pub lower_transform: [f32; 4],
    pub upper_transform: [f32; 4],
    pub interpolation: f32,
}

impl GpuOutput {
    pub(crate) const fn render_size(&self) -> (u32, u32) {
        self.render_size
    }

    /// Upscale and post-process a deep GPU texture before Wayland presentation.
    #[cfg(feature = "gpu-deep-zoom-prototype")]
    pub(crate) fn present_texture(
        &mut self,
        context: &GpuContext,
        render_options: RenderOptions,
        frame: DeepPresentFrame<'_>,
        before_present: impl FnOnce(),
    ) -> Result<bool> {
        let DeepPresentFrame {
            output_size,
            source_size,
            texture,
            morph,
            fps_tenths,
            distortion_time,
        } = frame;
        if (texture.width(), texture.height()) != source_size {
            return Err(anyhow!(
                "deep GPU texture dimensions do not match the frame"
            ));
        }
        if let Some(morph) = &morph
            && (morph.upper_texture.width(), morph.upper_texture.height()) != source_size
        {
            return Err(anyhow!("deep GPU morph textures do not match the frame"));
        }
        self.resize(
            context,
            output_size.0,
            output_size.1,
            render_options.resolution_scale,
        )?;
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let upper_view = morph.as_ref().map(|morph| {
            morph
                .upper_texture
                .create_view(&wgpu::TextureViewDescriptor::default())
        });
        let direct_bind_group = context.create_blit_bind_group(
            &view,
            upper_view.as_ref().unwrap_or(&view),
            &self.sampler,
            &self.blit_uniform_buffer,
            &self.dummy_view,
        );

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(false);
            }
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(context.device(), &self.config);
                return Ok(false);
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err(anyhow!("wgpu rejected the deep surface frame"));
            }
        };

        let mut blit_uniforms = BlitUniforms::new(
            (self.config.width, self.config.height),
            source_size,
            render_options,
            distortion_time,
            fps_tenths,
        );
        if let Some(morph) = morph {
            blit_uniforms.morph_enabled = 2;
            blit_uniforms.progress = morph.interpolation;
            blit_uniforms.lower_view = morph.lower_transform;
            blit_uniforms.upper_view = morph.upper_transform;
        }
        context.queue().write_buffer(
            &self.blit_uniform_buffer,
            0,
            bytemuck::bytes_of(&blit_uniforms),
        );
        before_present();
        let surface_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder =
            context
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("deep GPU blit encoder"),
                });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("deep GPU upscale pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &surface_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.blit_pipeline);
            pass.set_bind_group(0, &direct_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        context.queue().submit([encoder.finish()]);
        context.queue().present(frame);
        Ok(true)
    }

    pub(crate) fn resize(
        &mut self,
        context: &GpuContext,
        width: u32,
        height: u32,
        resolution_scale: f64,
    ) -> Result<()> {
        let native_size = (width.max(1), height.max(1));
        let render_size = scaled_dimensions(native_size.0, native_size.1, resolution_scale)?;
        if keyframe_cache_geometry_changed(
            (self.config.width, self.config.height),
            native_size,
            self.render_size,
            render_size,
            self.resolution_scale,
            resolution_scale,
        ) {
            self.keyframe_pair_bind_group = None;
            self.keyframe_cache = None;
            self.keyframe_uncovered_segment = None;
        }
        if (self.config.width, self.config.height) != native_size {
            self.config.width = native_size.0;
            self.config.height = native_size.1;
            self.surface.configure(context.device(), &self.config);
        }
        if self.render_size != render_size {
            let (texture, view, sampler) = context.create_render_target(
                render_size.0,
                render_size.1,
                wgpu::TextureFormat::Rgba32Float,
            );
            self.blit_bind_group = context.create_blit_bind_group(
                &self.dummy_view,
                &self.dummy_view,
                &sampler,
                &self.blit_uniform_buffer,
                &view,
            );
            self.fractal_texture = texture;
            self.fractal_view = view;
            self.sampler = sampler;
            self.render_size = render_size;
            // The new render target has no valid escape data yet.
            self.fractal_view_key = None;
        }
        self.resolution_scale = resolution_scale;
        Ok(())
    }

    /// Render and present one frame. `before_present` queues the Wayland frame callback after
    /// acquisition succeeds and before wgpu commits the surface.
    pub(crate) fn render(
        &mut self,
        context: &GpuContext,
        request: GpuFrameRequest,
        before_present: impl FnOnce(),
    ) -> Result<GpuFrameResult> {
        let GpuFrameRequest {
            generation,
            size,
            resolution_scale,
            params,
            fps_tenths,
            keyframe_morph,
            distortion_time,
        } = request;
        let (width, height) = size;
        self.resize(context, width, height, resolution_scale)?;

        if let Some(morph) = keyframe_morph.as_ref()
            && self.keyframe_uncovered_segment != Some((generation, morph.plan.segment_index))
            && !self.ensure_keyframe_cache(context, generation, &morph.plan)?
        {
            self.keyframe_uncovered_segment = Some((generation, morph.plan.segment_index));
            eprintln!(
                "mandelbrot-screensaver: GPU output cannot fit or cover keyframes for this segment; rendering it directly"
            );
        }

        let keyframe_pair = keyframe_morph.as_ref().and_then(|morph| {
            let cache = self.keyframe_cache.as_ref()?;
            let aspect = f64::from(cache.render_size.1) / f64::from(cache.render_size.0);
            keyframe_pair_at_progress(morph.plan.progress, &cache.progresses).filter(|pair| {
                let lower = cache.keyframes[pair.lower].params;
                let upper = cache.keyframes[pair.upper].params;
                let geometric_coverage = if morph.plan.uses_coverage_safe_keyframes() {
                    pair_contains_full_frame(lower, upper, params, aspect)
                } else {
                    pair_covers(lower, upper, params, aspect)
                };
                geometric_coverage
                    && (gpu_transform_contains_full_frame(gpu_keyframe_transform(
                        params, lower, aspect,
                    )) || gpu_transform_contains_full_frame(gpu_keyframe_transform(
                        params, upper, aspect,
                    )))
            })
        });
        let keyframe_fallback = keyframe_morph.is_some() && keyframe_pair.is_none();
        if let Some(pair) = keyframe_pair {
            self.ensure_keyframe_pair_bind_group(context, pair.lower, pair.upper);
        }
        let keyframes_ready = if keyframe_morph.is_some() && !keyframe_fallback {
            self.keyframe_cache
                .as_ref()
                .map_or(0, |cache| cache.keyframes.len())
        } else {
            0
        };
        let render_size = keyframe_pair.map_or(self.render_size, |_| {
            self.keyframe_cache
                .as_ref()
                .expect("GPU keyframe cache was prepared")
                .render_size
        });

        let frame_host_started = self.host_profile_enabled.then(Instant::now);
        let surface_acquire_started = self.host_profile_enabled.then(Instant::now);
        let current_texture = self.surface.get_current_texture();
        let surface_acquire_ms =
            surface_acquire_started.map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0);
        let frame = match current_texture {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(GpuFrameResult {
                    presented: false,
                    render_size,
                    keyframes_ready,
                    keyframe_fallback,
                    host_timing: frame_host_started.map(|started| GpuHostFrameTiming {
                        surface_acquire_ms,
                        frame_host_ms: started.elapsed().as_secs_f64() * 1000.0,
                        ..GpuHostFrameTiming::default()
                    }),
                });
            }
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(context.device(), &self.config);
                return Ok(GpuFrameResult {
                    presented: false,
                    render_size,
                    keyframes_ready,
                    keyframe_fallback,
                    host_timing: frame_host_started.map(|started| GpuHostFrameTiming {
                        surface_acquire_ms,
                        frame_host_ms: started.elapsed().as_secs_f64() * 1000.0,
                        ..GpuHostFrameTiming::default()
                    }),
                });
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err(anyhow!("wgpu rejected the surface frame"));
            }
        };

        let direct_render = keyframe_pair.is_none();
        let view_key = FractalViewKey::new(
            &params,
            self.render_size,
            (self.config.width, self.config.height),
            self.pixel_style,
        );
        // Palette and distortion updates do not change the fractal pass input;
        // when the view parameters match the last direct render, the cached
        // escape data is still valid and only the blit needs to re-run.
        let skip_fractal = direct_render && self.fractal_view_key == Some(view_key);
        let profile_timestamps = self
            .timestamp_profiler
            .as_ref()
            .is_some_and(GpuTimestampProfiler::should_profile_frame);
        if direct_render && !skip_fractal {
            let uniforms = Uniforms::from_params(
                self.render_size.0,
                self.render_size.1,
                params,
                self.render_size != (self.config.width, self.config.height)
                    && self.pixel_style.size == 1,
                1,
            );
            context
                .queue()
                .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        }
        let mut blit_uniforms = BlitUniforms::new(
            (self.config.width, self.config.height),
            render_size,
            RenderOptions {
                resolution_scale: self.resolution_scale,
                fxaa: self.fxaa_enabled,
                pixel_style: self.pixel_style,
                film_grain: self.film_grain,
                crt: self.crt,
                screen_distortion: self.screen_distortion,
            },
            distortion_time,
            fps_tenths,
        );
        if direct_render {
            // The offscreen texture holds escape data; the blit applies color.
            blit_uniforms.source_mode = 1;
            blit_uniforms.set_palette(&params);
        }
        if let Some(pair) = keyframe_pair {
            let morph = keyframe_morph
                .as_ref()
                .expect("keyframe request was checked");
            let cache = self
                .keyframe_cache
                .as_ref()
                .expect("GPU keyframe cache was prepared");
            // Relative transforms preserve sub-ULP centers and let the host
            // validate the actual f32 coordinates used by the shader.
            blit_uniforms.morph_enabled = 2;
            blit_uniforms.progress = pair.interpolation;
            let aspect = f64::from(cache.render_size.1) / f64::from(cache.render_size.0);
            blit_uniforms.lower_view =
                gpu_keyframe_transform(params, cache.keyframes[pair.lower].params, aspect);
            blit_uniforms.upper_view =
                gpu_keyframe_transform(params, cache.keyframes[pair.upper].params, aspect);
            debug_assert_eq!(cache.segment_index, morph.plan.segment_index);
        }
        context.queue().write_buffer(
            &self.blit_uniform_buffer,
            0,
            bytemuck::bytes_of(&blit_uniforms),
        );
        before_present();
        let surface_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let encoder_started = self.host_profile_enabled.then(Instant::now);
        let mut encoder =
            context
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Mandelbrot frame encoder"),
                });
        if direct_render && !skip_fractal {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scaled Mandelbrot render pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.fractal_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: if profile_timestamps {
                    self.timestamp_profiler.as_ref().map(|profiler| {
                        wgpu::RenderPassTimestampWrites {
                            query_set: &profiler.query_set,
                            beginning_of_pass_write_index: Some(0),
                            end_of_pass_write_index: Some(1),
                        }
                    })
                } else {
                    None
                },
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.fractal_data_pipeline);
            pass.set_bind_group(0, &self.fractal_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("native-resolution upscale pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &surface_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: if profile_timestamps {
                    self.timestamp_profiler.as_ref().map(|profiler| {
                        wgpu::RenderPassTimestampWrites {
                            query_set: &profiler.query_set,
                            beginning_of_pass_write_index: Some(2),
                            end_of_pass_write_index: Some(3),
                        }
                    })
                } else {
                    None
                },
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.blit_pipeline);
            let bind_group = if keyframe_pair.is_some() {
                &self
                    .keyframe_pair_bind_group
                    .as_ref()
                    .expect("keyframe texture pair was prepared")
                    .2
            } else {
                &self.blit_bind_group
            };
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        let profile_query_bytes = if profile_timestamps {
            let profiler = self
                .timestamp_profiler
                .as_ref()
                .expect("GPU timestamp profiling was enabled");
            let (query_range, byte_len) = if direct_render && !skip_fractal {
                (0..4, GPU_PROFILE_QUERY_BYTES * 4)
            } else {
                (2..4, GPU_PROFILE_QUERY_BYTES * 2)
            };
            encoder.resolve_query_set(
                &profiler.query_set,
                query_range,
                &profiler.resolve_buffer,
                0,
            );
            encoder.copy_buffer_to_buffer(
                &profiler.resolve_buffer,
                0,
                &profiler.readback_buffer,
                0,
                byte_len,
            );
            Some(byte_len)
        } else {
            None
        };
        let command_buffer = encoder.finish();
        let encoder_ms =
            encoder_started.map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0);
        let queue_submit_started = self.host_profile_enabled.then(Instant::now);
        context.queue().submit([command_buffer]);
        let queue_submit_ms =
            queue_submit_started.map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0);
        let queue_present_started = self.host_profile_enabled.then(Instant::now);
        context.queue().present(frame);
        let queue_present_ms =
            queue_present_started.map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0);
        let host_timing = frame_host_started.map(|started| GpuHostFrameTiming {
            surface_acquire_ms,
            encoder_ms,
            queue_submit_ms,
            queue_present_ms,
            frame_host_ms: started.elapsed().as_secs_f64() * 1000.0,
        });
        if let Some(byte_len) = profile_query_bytes {
            let profiler = self
                .timestamp_profiler
                .as_mut()
                .expect("GPU timestamp profiling was enabled");
            let values = profiler.read_values(context.device(), byte_len)?;
            let timestamp_period_ns = context.queue().get_timestamp_period();
            let (fractal_ms, blit_ms) = if direct_render && !skip_fractal {
                (
                    Some(timestamp_delta_ms(
                        values[0],
                        values[1],
                        timestamp_period_ns,
                    )),
                    timestamp_delta_ms(values[2], values[3], timestamp_period_ns),
                )
            } else {
                (
                    None,
                    timestamp_delta_ms(values[0], values[1], timestamp_period_ns),
                )
            };
            let fractal_label =
                fractal_ms.map_or_else(|| "n/a".to_owned(), |elapsed| format!("{elapsed:.3}"));
            eprintln!(
                "mandelbrot-screensaver: GPU timestamp output={}x{} sample={} path={} fractal_ms={} final_blit_ms={blit_ms:.3}",
                self.config.width,
                self.config.height,
                profiler.profile_frames + 1,
                if keyframe_pair.is_some() {
                    "keyframe"
                } else {
                    "direct"
                },
                fractal_label,
            );
            profiler.profile_frames += 1;
        }
        if direct_render {
            if skip_fractal {
                self.fractal_frames_skipped += 1;
            } else {
                self.fractal_frames_rendered += 1;
                self.fractal_view_key = Some(view_key);
            }
            if std::env::var_os("SSAVER_BENCHMARK").is_some()
                && (self.fractal_frames_rendered + self.fractal_frames_skipped) % 60 == 0
            {
                eprintln!(
                    "mandelbrot-screensaver: GPU shallow frames rendered={} fractal_pass_skipped={}",
                    self.fractal_frames_rendered, self.fractal_frames_skipped
                );
            }
        }
        Ok(GpuFrameResult {
            presented: true,
            render_size,
            keyframes_ready,
            keyframe_fallback,
            host_timing,
        })
    }

    fn ensure_keyframe_cache(
        &mut self,
        context: &GpuContext,
        generation: u64,
        plan: &KeyframePlan,
    ) -> Result<bool> {
        let output_size = (self.config.width, self.config.height);
        let render_size =
            keyframe_render_size(output_size, self.resolution_scale, self.pixel_style)?;
        let cache_matches = self.keyframe_cache.as_ref().is_some_and(|cache| {
            cache.generation == generation
                && cache.segment_index == plan.segment_index
                && cache.output_size == output_size
                && cache.render_size == render_size
                && cache.pixel_style == self.pixel_style
        });
        if cache_matches {
            return Ok(true);
        }

        self.keyframe_pair_bind_group = None;
        self.keyframe_cache = None;
        let aspect = f64::from(render_size.1) / f64::from(render_size.0);
        let Some(cache_plan) = gpu_keyframe_views(plan, render_size, aspect)? else {
            return Ok(false);
        };
        let frame_bytes = cache_plan.frame_bytes;
        let progresses = cache_plan.progresses;
        let views = cache_plan.views;
        let keyframe_count = views.len();
        let started = std::time::Instant::now();
        let mut keyframes = Vec::with_capacity(keyframe_count);
        let adaptive_aa = render_size != output_size && self.pixel_style.size == 1;
        let profile_cache_span = self
            .timestamp_profiler
            .as_ref()
            .is_some_and(|profiler| !profiler.cache_span_recorded);
        for (index, params) in views.into_iter().enumerate() {
            // Keyframes keep baked colors so the morph path matches master;
            // only the direct path stores escape data.
            let uniforms = Uniforms::from_params(render_size.0, render_size.1, params, adaptive_aa, 0);
            let uniform_buffer =
                context
                    .device()
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("GPU keyframe parameters"),
                        contents: bytemuck::bytes_of(&uniforms),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
            let bind_group = context.create_fractal_bind_group(&uniform_buffer);
            let (texture, view, _) =
                context.create_render_target(render_size.0, render_size.1, wgpu::TextureFormat::Rgba8Unorm);
            let mut encoder =
                context
                    .device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("GPU keyframe encoder"),
                    });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("GPU keyframe render pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: if profile_cache_span
                        && (index == 0 || index + 1 == keyframe_count)
                    {
                        self.timestamp_profiler.as_ref().map(|profiler| {
                            wgpu::RenderPassTimestampWrites {
                                query_set: &profiler.query_set,
                                beginning_of_pass_write_index: (index == 0).then_some(0),
                                end_of_pass_write_index: (index + 1 == keyframe_count).then_some(1),
                            }
                        })
                    } else {
                        None
                    },
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.fractal_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
            context.queue().submit([encoder.finish()]);
            keyframes.push(GpuKeyframe {
                params,
                _texture: texture,
                view,
                _uniform_buffer: uniform_buffer,
            });
        }
        if profile_cache_span {
            let profiler = self
                .timestamp_profiler
                .as_mut()
                .expect("GPU timestamp profiling was enabled");
            let mut encoder =
                context
                    .device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("GPU keyframe cache timestamp resolve encoder"),
                    });
            encoder.resolve_query_set(&profiler.query_set, 0..2, &profiler.resolve_buffer, 0);
            encoder.copy_buffer_to_buffer(
                &profiler.resolve_buffer,
                0,
                &profiler.readback_buffer,
                0,
                GPU_PROFILE_QUERY_BYTES * 2,
            );
            context.queue().submit([encoder.finish()]);
            let values = profiler.read_values(context.device(), GPU_PROFILE_QUERY_BYTES * 2)?;
            let cache_gpu_span_ms =
                timestamp_delta_ms(values[0], values[1], context.queue().get_timestamp_period());
            eprintln!(
                "mandelbrot-screensaver: GPU timestamp output={}x{} cache_gpu_span_ms={cache_gpu_span_ms:.3} frames={keyframe_count}",
                output_size.0, output_size.1
            );
            profiler.cache_span_recorded = true;
        }
        let benchmark = std::env::var_os("SSAVER_BENCHMARK").is_some();
        let wait_for_gpu = std::env::var_os("SSAVER_BENCHMARK_GPU_SYNC").is_some();
        if benchmark || wait_for_gpu {
            let host_prepare_submit = started.elapsed();
            if wait_for_gpu {
                // This diagnostic deliberately blocks until keyframe GPU work
                // completes. Keep it separate from ordinary FPS measurements.
                context.device().poll(wgpu::PollType::wait_indefinitely())?;
                let completed_wall = started.elapsed();
                eprintln!(
                    "mandelbrot-screensaver: GPU keyframe cache segment={} frames={} size={}x{} bytes={} host_prepare_submit_ms={:.1} completed_wall_ms={:.1}",
                    plan.segment_index,
                    keyframe_count,
                    render_size.0,
                    render_size.1,
                    frame_bytes * keyframe_count,
                    host_prepare_submit.as_secs_f64() * 1000.0,
                    completed_wall.as_secs_f64() * 1000.0,
                );
            } else {
                eprintln!(
                    "mandelbrot-screensaver: GPU keyframe cache segment={} frames={} size={}x{} bytes={} host_prepare_submit_ms={:.1} completion=not_waited",
                    plan.segment_index,
                    keyframe_count,
                    render_size.0,
                    render_size.1,
                    frame_bytes * keyframe_count,
                    host_prepare_submit.as_secs_f64() * 1000.0,
                );
            }
        }
        self.keyframe_cache = Some(GpuKeyframeCache {
            generation,
            segment_index: plan.segment_index,
            output_size,
            render_size,
            pixel_style: self.pixel_style,
            keyframes,
            progresses,
        });
        Ok(true)
    }

    fn ensure_keyframe_pair_bind_group(
        &mut self,
        context: &GpuContext,
        lower: usize,
        upper: usize,
    ) {
        if self
            .keyframe_pair_bind_group
            .as_ref()
            .is_some_and(|(cached_lower, cached_upper, _)| {
                *cached_lower == lower && *cached_upper == upper
            })
        {
            return;
        }
        let bind_group = {
            let cache = self
                .keyframe_cache
                .as_ref()
                .expect("GPU keyframe cache was prepared");
            context.create_blit_bind_group(
                &cache.keyframes[lower].view,
                &cache.keyframes[upper].view,
                &self.sampler,
                &self.blit_uniform_buffer,
                &self.dummy_view,
            )
        };
        self.keyframe_pair_bind_group = Some((lower, upper, bind_group));
    }
}

impl Uniforms {
    fn from_params(
        width: u32,
        height: u32,
        params: MandelbrotParams,
        adaptive_aa: bool,
        output_mode: u32,
    ) -> Self {
        let (hue_offset, brightness, palette_mode) = params.color_scheme.gpu_palette();
        Self {
            resolution: [width as f32, height as f32],
            center: [
                (params.center_real + params.center_real_low) as f32,
                (params.center_imaginary + params.center_imaginary_low) as f32,
            ],
            view_width: params.view_width as f32,
            max_iterations: params.max_iterations,
            hue_offset,
            brightness,
            palette_phase: params.palette_phase as f32,
            palette_mode,
            adaptive_aa: u32::from(adaptive_aa),
            output_mode,
            _padding: 0,
            _output_padding: 0,
        }
    }
}

fn keyframe_cache_geometry_changed(
    current_output: (u32, u32),
    next_output: (u32, u32),
    current_render: (u32, u32),
    next_render: (u32, u32),
    current_scale: f64,
    next_scale: f64,
) -> bool {
    current_output != next_output || current_render != next_render || current_scale != next_scale
}

fn gpu_keyframe_views(
    plan: &KeyframePlan,
    render_size: (u32, u32),
    aspect: f64,
) -> Result<Option<KeyframeCachePlan>> {
    if plan.uses_coverage_safe_keyframes() {
        let Some((frame_bytes, max_count)) = keyframe_cache_capacity(render_size, usize::MAX)?
        else {
            return Ok(None);
        };
        let Some((progresses, views)) = plan.coverage_safe_views(aspect, max_count)? else {
            return Ok(None);
        };
        return Ok(Some(KeyframeCachePlan {
            frame_bytes,
            progresses,
            views,
        }));
    }

    let Some((frame_bytes, max_count)) =
        keyframe_cache_capacity(render_size, GPU_KEYFRAME_COVERAGE_RETRY_LIMIT)?
    else {
        return Ok(None);
    };
    let first_count = plan.requested_count().min(max_count);
    for keyframe_count in first_count..=max_count {
        if let Some(views) = plan.covered_views(keyframe_count, aspect)? {
            return Ok(Some(KeyframeCachePlan {
                frame_bytes,
                progresses: uniform_keyframe_progresses(keyframe_count),
                views,
            }));
        }
    }
    Ok(None)
}

fn create_surface(
    instance: &wgpu::Instance,
    connection: &Connection,
    wl_surface: &wl_surface::WlSurface,
) -> Result<wgpu::Surface<'static>> {
    let display = NonNull::new(connection.display().id().as_ptr().cast::<c_void>())
        .context("obtaining wl_display handle")?;
    let surface = NonNull::new(wl_surface.id().as_ptr().cast::<c_void>())
        .context("obtaining wl_surface handle")?;
    let target = wgpu::SurfaceTargetUnsafe::RawHandle {
        raw_display_handle: Some(RawDisplayHandle::Wayland(WaylandDisplayHandle::new(
            display,
        ))),
        raw_window_handle: RawWindowHandle::Wayland(WaylandWindowHandle::new(surface)),
    };
    // SAFETY: the app keeps Connection and SCTK LayerSurface alive longer than this GPU surface.
    unsafe { instance.create_surface_unsafe(target) }
        .context("creating wgpu surface from Wayland layer surface")
}

const SHADER: &str = r#"
struct Params {
    resolution: vec2<f32>,
    center: vec2<f32>,
    view_width: f32,
    max_iterations: u32,
    hue_offset: f32,
    brightness: f32,
    palette_phase: f32,
    palette_mode: u32,
    adaptive_aa: u32,
    output_mode: u32,
    _padding: u32,
};

struct FractalSample {
    smooth_iteration: f32,
    distance: f32,
    escaped: u32,
};

@group(0) @binding(0) var<uniform> params: Params;

@vertex
fn vertex_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    return vec4<f32>(positions[index], 0.0, 1.0);
}

fn complex_at(pixel: vec2<f32>) -> vec2<f32> {
    let uv = pixel / params.resolution;
    let aspect = params.resolution.y / params.resolution.x;
    return params.center + vec2<f32>(
        (uv.x - 0.5) * params.view_width,
        (0.5 - uv.y) * params.view_width * aspect
    );
}

// Points inside the main cardioid or the period-2 bulb can never escape, so
// the orbit loop would spend max_iterations iterations before returning the
// interior sample. evaluate() seeds the iteration counter from this check so
// the loop body keeps master's exact arithmetic. The margin keeps f32 rounding
// from firing the check on points that only lie near the boundary: the check
// fires only when the computed value is at least this far below the boundary,
// and the worst-case f32 rounding error of the test is far smaller than the
// margin (measured 1.1e-7 against a 1e-6 margin).
const EARLY_OUT_MARGIN: f32 = 1.0e-6;

fn analytic_interior(c: vec2<f32>) -> bool {
    let x = c.x - 0.25;
    let q = x * x + c.y * c.y;
    return q * (q + x) < 0.25 * c.y * c.y - EARLY_OUT_MARGIN
        || (c.x + 1.0) * (c.x + 1.0) + c.y * c.y < 0.0625 - EARLY_OUT_MARGIN;
}

fn evaluate(c: vec2<f32>, estimate_distance: bool) -> FractalSample {
    var z = vec2<f32>(0.0, 0.0);
    var derivative = vec2<f32>(0.0, 0.0);
    // Analytic early-out: interior pixels start at the iteration limit, so the
    // loop's existing exit check fires immediately and the orbit tail returns
    // the interior sample without iterating. The loop body stays byte-for-byte
    // master's so its compiled arithmetic is unchanged on every adapter.
    var iteration = select(0u, params.max_iterations, analytic_interior(c));
    loop {
        if iteration >= params.max_iterations || dot(z, z) > 4.0 {
            break;
        }
        if estimate_distance {
            derivative = vec2<f32>(
                2.0 * (z.x * derivative.x - z.y * derivative.y) + 1.0,
                2.0 * (z.x * derivative.y + z.y * derivative.x)
            );
        }
        z = vec2<f32>(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;
        iteration += 1u;
    }
    // The final permitted update may itself escape, so test the orbit value.
    if dot(z, z) <= 4.0 {
        return FractalSample(-1.0, 1.0e30, 0u);
    }
    let magnitude = length(z);
    let smooth_iteration = max(0.0, f32(iteration) + 1.0 - log(log(magnitude)) / log(2.0));
    var distance = 1.0e30;
    if estimate_distance {
        let derivative_magnitude = length(derivative);
        if derivative_magnitude > 1.0e-20 {
            distance = magnitude * log(magnitude) / derivative_magnitude;
        }
    }
    return FractalSample(smooth_iteration, distance, 1u);
}

fn color_for(smooth_iteration: f32) -> vec3<f32> {
    if smooth_iteration < 0.0 {
        return vec3<f32>(0.0);
    }
    if params.palette_mode != 0u {
        let escape = 1.0 - exp(-smooth_iteration / 24.0);
        let pulse = 1.0 + 0.2 * sin(params.palette_phase);
        let shade = clamp(pulse * escape, 0.0, 1.0);
        switch params.palette_mode {
            case 1u: { return vec3<f32>(shade); }
            case 2u: { return vec3<f32>(shade, shade * 0.62, shade * 0.10); }
            case 3u: { return vec3<f32>(shade * 0.12, shade, shade * 0.20); }
            default: { return vec3<f32>(shade); }
        }
    }
    let phase = smooth_iteration * 0.055 + params.hue_offset + params.palette_phase;
    let red = params.brightness * 0.5 * (1.0 + cos(phase));
    let green = params.brightness * 0.5 * (1.0 + cos(phase + 2.094395));
    let blue = params.brightness * 0.5 * (1.0 + cos(phase + 4.18879));
    return vec3<f32>(red, green, blue);
}

@fragment
fn fragment_main(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let center_position = complex_at(pixel.xy);
    // The center evaluation keeps master's exact call: any change to this call
    // site perturbs its compiled orbit arithmetic on some adapters (verified
    // by gpu_shallow_pipeline_matches_master_output). The distance-estimate
    // orbit only runs when the center orbit suggests the pixel can actually be
    // near-boundary — an escaped pixel with low smooth iteration left the
    // neighborhood quickly and its distance cannot beat the pixel radius — so
    // most escaped pixels skip the second orbit.
    let center = evaluate(center_position, false);
    var center_distance = 1.0e30;
    if params.adaptive_aa != 0u && center.escaped != 0u && center.smooth_iteration > 4.0 {
        center_distance = evaluate(center_position, true).distance;
    }
    let edge_value = select(1.0, 0.0, center.escaped != 0u);
    let local_variation = fwidth(edge_value);
    if params.adaptive_aa == 0u {
        // Single sample per pixel.
        if params.output_mode != 0u {
            return vec4<f32>(center.smooth_iteration, center.smooth_iteration, center.smooth_iteration, -2.0);
        }
        return vec4<f32>(color_for(center.smooth_iteration), 1.0);
    }

    let pixel_width = params.view_width / params.resolution.x;
    let pixel_radius = pixel_width * 0.70710678;
    let near_boundary = center.escaped != 0u && center_distance <= pixel_radius;
    if !near_boundary && local_variation == 0.0 {
        if params.output_mode != 0u {
            return vec4<f32>(center.smooth_iteration, center.smooth_iteration, center.smooth_iteration, -2.0);
        }
        return vec4<f32>(color_for(center.smooth_iteration), 1.0);
    }

    let offsets = array<vec2<f32>, 4>(
        vec2<f32>(-0.25, -0.25),
        vec2<f32>( 0.25, -0.25),
        vec2<f32>(-0.25,  0.25),
        vec2<f32>( 0.25,  0.25)
    );
    if params.output_mode != 0u {
        // Escape-data mode: store every adaptive-AA sub-sample so the blit
        // pass can average color_for over them exactly. The -2.0 sentinel in
        // the fourth channel marks non-AA pixels (sub-sample smooth iterations
        // are -1.0 or non-negative, never -2.0).
        var samples = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
        for (var index = 0u; index < 4u; index += 1u) {
            let sample = evaluate(complex_at(pixel.xy + offsets[index]), false);
            samples[index] = sample.smooth_iteration;
        }
        return vec4<f32>(samples[0], samples[1], samples[2], samples[3]);
    }
    var color = vec3<f32>(0.0);
    for (var index = 0u; index < 4u; index += 1u) {
        let sample = evaluate(complex_at(pixel.xy + offsets[index]), false);
        color += color_for(sample.smooth_iteration);
    }
    return vec4<f32>(color * 0.25, 1.0);
}
"#;

const BLIT_SHADER: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
};

@group(0) @binding(0) var source_texture: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;
// Escape data for the shallow direct path; not filterable on all adapters,
// so it gets its own non-filtered binding and is read with textureLoad only.
@group(0) @binding(4) var escape_texture: texture_2d<f32>;
struct BlitParams {
    output_resolution: vec2<f32>,
    source_resolution: vec2<f32>,
    pixel_size: u32,
    fxaa_enabled: u32,
    film_grain_strength: f32,
    film_grain_size: u32,
    film_grain_color: f32,
    film_grain_random_seed: u32,
    rounded_pixels: u32,
    fps_tenths: u32,
    morph_enabled: u32,
    progress: f32,
    _morph_padding: vec2<u32>,
    current_view: vec4<f32>,
    lower_view: vec4<f32>,
    upper_view: vec4<f32>,
    crt_settings: vec4<f32>,
    distortion_strength: f32,
    distortion_time: f32,
    distortion_seed: u32,
    _distortion_padding: u32,
    palette_mode: u32,
    hue_offset: f32,
    brightness: f32,
    palette_phase: f32,
    source_mode: u32,
};
@group(0) @binding(2) var<uniform> params: BlitParams;
@group(0) @binding(3) var upper_texture: texture_2d<f32>;

const FPS_FONT: array<u32, 75> = array<u32, 75>(
    7u, 5u, 5u, 5u, 7u,
    2u, 6u, 2u, 2u, 7u,
    7u, 1u, 7u, 4u, 7u,
    7u, 1u, 7u, 1u, 7u,
    5u, 5u, 7u, 1u, 1u,
    7u, 4u, 7u, 1u, 7u,
    7u, 4u, 7u, 5u, 7u,
    7u, 1u, 2u, 2u, 2u,
    7u, 5u, 7u, 5u, 7u,
    7u, 5u, 7u, 1u, 7u,
    7u, 4u, 6u, 4u, 4u,
    6u, 5u, 6u, 4u, 4u,
    7u, 4u, 7u, 1u, 7u,
    0u, 0u, 0u, 0u, 2u,
    0u, 0u, 0u, 0u, 0u
);

fn fps_glyph_index(character: u32) -> u32 {
    switch character {
        case 48u: { return 0u; }
        case 49u: { return 1u; }
        case 50u: { return 2u; }
        case 51u: { return 3u; }
        case 52u: { return 4u; }
        case 53u: { return 5u; }
        case 54u: { return 6u; }
        case 55u: { return 7u; }
        case 56u: { return 8u; }
        case 57u: { return 9u; }
        case 70u: { return 10u; }
        case 80u: { return 11u; }
        case 83u: { return 12u; }
        case 46u: { return 13u; }
        default: { return 14u; }
    }
}

fn fps_character(index: u32, whole: u32, fraction: u32) -> u32 {
    switch index {
        case 0u: { return 70u; }
        case 1u: { return 80u; }
        case 2u: { return 83u; }
        case 3u: { return 32u; }
        case 4u: {
            let hundreds = whole / 100u;
            return select(32u, 48u + hundreds, hundreds > 0u);
        }
        case 5u: {
            let tens = (whole / 10u) % 10u;
            return select(32u, 48u + tens, whole >= 100u || tens > 0u);
        }
        case 6u: { return 48u + whole % 10u; }
        case 7u: { return 46u; }
        default: { return 48u + fraction; }
    }
}

fn fps_overlay_color(position: vec2<f32>, base: vec3<f32>) -> vec3<f32> {
    if params.fps_tenths == 0xffffffffu {
        return base;
    }

    let scale = f32(clamp(u32(params.output_resolution.y / 480.0), 2u, 4u));
    let panel_width = 40.0 * scale;
    let panel_height = 9.0 * scale;
    let margin = 2.0 * scale;
    let left = max(0.0, params.output_resolution.x - panel_width - margin);
    let top = margin;
    let local = position - vec2<f32>(left, top);
    if local.x < 0.0 || local.x >= panel_width || local.y < 0.0 || local.y >= panel_height {
        return base;
    }

    let text_x = local.x - 2.0 * scale;
    let text_y = local.y - 2.0 * scale;
    if text_x >= 0.0 && text_x < 36.0 * scale && text_y >= 0.0 && text_y < 5.0 * scale {
        let cell_x = u32(text_x / scale);
        let column = cell_x % 4u;
        if column < 3u {
            let character_index = cell_x / 4u;
            let whole = min(params.fps_tenths / 10u, 999u);
            let fraction = params.fps_tenths % 10u;
            let character = fps_character(character_index, whole, fraction);
            let row = u32(text_y / scale);
            let glyph_row = FPS_FONT[fps_glyph_index(character) * 5u + row];
            if (glyph_row & (1u << (2u - column))) != 0u {
                return vec3<f32>(1.0, 1.0, 1.0);
            }
        }
    }
    return vec3<f32>(0.047, 0.055, 0.071);
}

@vertex
fn blit_vertex(@builtin(vertex_index) index: u32) -> VertexOutput {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    var output: VertexOutput;
    output.position = vec4<f32>(positions[index], 0.0, 1.0);
    return output;
}

fn luma(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.299, 0.587, 0.114));
}

fn rounded_coverage(position: vec2<f32>, cell_start: vec2<f32>, cell_size: vec2<f32>) -> f32 {
    let radius = min(cell_size.x, cell_size.y) * 0.22;
    let q = abs(position - cell_start - cell_size * 0.5) - (cell_size * 0.5 - vec2<f32>(radius));
    let distance = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
    return 1.0 - smoothstep(-0.5, 0.5, distance);
}

// Palette coloring for the shallow direct path, which stores escape data in
// the offscreen texture instead of final color. This mirrors color_for in the
// fractal shader exactly so recolored frames match a full re-render.
//
// FMA-contraction caveat (review finding 2): color_for is compiled in two
// separate modules — this blit shader and the fractal shader's color mode.
// An adapter may contract FMA differently per module, so the compiled
// color_for here can differ from the fractal module's by a few ULPs. After
// 8-bit quantization that only matters at rounding boundaries. The ignored
// GPU harness measures max abs diff 1 on non-effects cases (RADV / Navi 31);
// that residual reflects the combined structural diffs — quantize->filter
// ordering, per-module FMA contraction, and bilinear rounding — not FMA
// alone. The direct path is therefore not structurally bitwise against
// master's bake-then-filter pipeline; see escape_color_at for the ordering
// note.
fn color_for(smooth_iteration: f32) -> vec3<f32> {
    if smooth_iteration < 0.0 {
        return vec3<f32>(0.0);
    }
    if params.palette_mode != 0u {
        let escape = 1.0 - exp(-smooth_iteration / 24.0);
        let pulse = 1.0 + 0.2 * sin(params.palette_phase);
        let shade = clamp(pulse * escape, 0.0, 1.0);
        switch params.palette_mode {
            case 1u: { return vec3<f32>(shade); }
            case 2u: { return vec3<f32>(shade, shade * 0.62, shade * 0.10); }
            case 3u: { return vec3<f32>(shade * 0.12, shade, shade * 0.20); }
            default: { return vec3<f32>(shade); }
        }
    }
    let phase = smooth_iteration * 0.055 + params.hue_offset + params.palette_phase;
    let red = params.brightness * 0.5 * (1.0 + cos(phase));
    let green = params.brightness * 0.5 * (1.0 + cos(phase + 2.094395));
    let blue = params.brightness * 0.5 * (1.0 + cos(phase + 4.18879));
    return vec3<f32>(red, green, blue);
}

// Reconstruct one internal-resolution pixel color from cached escape data.
// Non-AA pixels carry the sentinel -2.0 in the fourth channel; AA pixels carry
// the four sub-sample smooth iterations that the fractal pass averaged.
//
// Ordering note (review finding 2): the master path baked these colors into
// an Rgba8 texture and let the blit hardware-filter the quantized values
// (quantize -> filter). This path filters f32 colors and quantizes once at
// the end (filter -> quantize). The two orders differ by at most one 8-bit
// step on rounding boundaries; that structural diff is expected and bounded,
// not a regression. Quantizing each texel here before the bilinear would
// match master's order, but measured worse on the 1:1 path because WGSL
// `round` (ties away from zero) disagrees with the Rgba8 unorm conversion's
// rounding at exact halves, so the simpler filter->quantize order is kept.
fn escape_color_at(coord: vec2<i32>) -> vec3<f32> {
    let data = textureLoad(escape_texture, coord, 0);
    if data.w == -2.0 {
        return color_for(data.x);
    }
    var color = vec3<f32>(0.0);
    color += color_for(data.x);
    color += color_for(data.y);
    color += color_for(data.z);
    color += color_for(data.w);
    return color * 0.25;
}

fn escape_base_color(position: vec2<f32>) -> vec3<f32> {
    if params.pixel_size > 1u {
        let block_size = f32(params.pixel_size);
        let cell_start = floor(position / block_size) * block_size;
        let cell_size = min(vec2<f32>(block_size), params.output_resolution - cell_start);
        let cell_center = cell_start + cell_size * 0.5;
        let source_position = cell_center * params.source_resolution / params.output_resolution;
        let maximum = vec2<i32>(params.source_resolution) - vec2<i32>(1);
        let source_coord = clamp(vec2<i32>(floor(source_position)), vec2<i32>(0), maximum);
        var color = escape_color_at(source_coord);
        if params.rounded_pixels != 0u {
            color *= rounded_coverage(position, cell_start, cell_size);
        }
        return color;
    }
    // Bilinear reconstruction over the internal-resolution escape data,
    // mirroring the hardware linear filter's texel coordinates. The two taps
    // clamp independently, exactly like the hardware Linear + ClampToEdge
    // filter: a texel coordinate below zero or past the last texel center
    // clamps both taps to the same edge texel, so edge pixels reproduce the
    // edge texel. Deriving the upper tap from the already-clamped lower tap
    // (`clamp(lower + 1)`) instead blends the edge texel with its neighbor at
    // the original fraction whenever the coordinate is negative — row 0 and
    // column 0 of every upscale, and of 1:1 renders whose f32 texel
    // coordinate lands 1 ULP below zero on some adapters (measured: uv.y *
    // source_resolution.y rounding below 0.5 at render heights 3, 6, 7, 180).
    let uv = position / params.output_resolution;
    let texel = uv * params.source_resolution - vec2<f32>(0.5);
    let base = floor(texel);
    let fraction = texel - base;
    let maximum = vec2<i32>(params.source_resolution) - vec2<i32>(1);
    let lower = clamp(vec2<i32>(base), vec2<i32>(0), maximum);
    let upper = clamp(vec2<i32>(base) + vec2<i32>(1), vec2<i32>(0), maximum);
    let top = mix(
        escape_color_at(lower),
        escape_color_at(vec2<i32>(upper.x, lower.y)),
        vec3<f32>(fraction.x)
    );
    let bottom = mix(
        escape_color_at(vec2<i32>(lower.x, upper.y)),
        escape_color_at(upper),
        vec3<f32>(fraction.x)
    );
    return mix(top, bottom, vec3<f32>(fraction.y));
}

fn base_color(position: vec2<f32>) -> vec3<f32> {
    if params.source_mode != 0u {
        return escape_base_color(position);
    }
    if params.pixel_size > 1u {
        let block_size = f32(params.pixel_size);
        let cell_start = floor(position / block_size) * block_size;
        let cell_size = min(vec2<f32>(block_size), params.output_resolution - cell_start);
        let cell_center = cell_start + cell_size * 0.5;
        let source_position = cell_center * params.source_resolution / params.output_resolution;
        let maximum = vec2<i32>(params.source_resolution) - vec2<i32>(1);
        let source_coord = clamp(vec2<i32>(floor(source_position)), vec2<i32>(0), maximum);
        var color = textureLoad(source_texture, source_coord, 0).rgb;
        if params.rounded_pixels != 0u {
            color *= rounded_coverage(position, cell_start, cell_size);
        }
        return color;
    }
    return textureSample(source_texture, source_sampler, position / params.output_resolution).rgb;
}

fn morph_color(position: vec2<f32>) -> vec3<f32> {
    var sample_position = position;
    var cell_start = vec2<f32>(0.0);
    var cell_size = params.output_resolution;
    if params.pixel_size > 1u {
        let block_size = f32(params.pixel_size);
        cell_start = floor(position / block_size) * block_size;
        cell_size = min(vec2<f32>(block_size), params.output_resolution - cell_start);
        sample_position = cell_start + cell_size * 0.5;
    }

    let aspect = params.output_resolution.y / params.output_resolution.x;
    let real = params.current_view.x
        + (sample_position.x / params.output_resolution.x - 0.5) * params.current_view.z;
    let imaginary = params.current_view.y
        + (0.5 - sample_position.y / params.output_resolution.y)
            * params.current_view.z * aspect;
    var lower_uv = vec2<f32>(
        0.5 + (real - params.lower_view.x) / params.lower_view.z,
        0.5 - (imaginary - params.lower_view.y) / (params.lower_view.z * aspect)
    );
    var upper_uv = vec2<f32>(
        0.5 + (real - params.upper_view.x) / params.upper_view.z,
        0.5 - (imaginary - params.upper_view.y) / (params.upper_view.z * aspect)
    );
    if params.morph_enabled == 2u {
        // Deep centers are sub-ULP in absolute f32 coordinates. The host
        // computes the relative UV offsets and width ratios in f64 first.
        let centered_uv = sample_position / params.output_resolution - vec2<f32>(0.5);
        lower_uv = vec2<f32>(0.5) + params.lower_view.xy + centered_uv * params.lower_view.z;
        upper_uv = vec2<f32>(0.5) + params.upper_view.xy + centered_uv * params.upper_view.z;
    }
    let lower_inside = all(lower_uv >= vec2<f32>(0.0)) && all(lower_uv <= vec2<f32>(1.0));
    let upper_inside = all(upper_uv >= vec2<f32>(0.0)) && all(upper_uv <= vec2<f32>(1.0));

    var color = vec3<f32>(0.0);
    if lower_inside && upper_inside {
        let edge_distance = max(
            min(min(upper_uv.x, upper_uv.y), min(1.0 - upper_uv.x, 1.0 - upper_uv.y)),
            0.0
        );
        let edge_fade = clamp(edge_distance / 0.008, 0.0, 1.0);
        let amount = params.progress * edge_fade;
        color = mix(
            textureSample(source_texture, source_sampler, lower_uv).rgb,
            textureSample(upper_texture, source_sampler, upper_uv).rgb,
            amount
        );
    } else if lower_inside {
        color = textureSample(source_texture, source_sampler, lower_uv).rgb;
    } else if upper_inside {
        color = textureSample(upper_texture, source_sampler, upper_uv).rgb;
    }

    if params.pixel_size > 1u {
        if params.rounded_pixels != 0u {
            color *= rounded_coverage(position, cell_start, cell_size);
        }
    }
    return color;
}

fn rendered_color(position: vec2<f32>) -> vec3<f32> {
    if params.morph_enabled != 0u {
        return morph_color(position);
    }
    return base_color(position);
}

fn distortion_hash(seed: u32, key: u32) -> u32 {
    var hash = seed ^ (key * 0x9E3779B9u);
    hash = hash ^ (hash >> 16u);
    hash = hash * 0x7FEB352Du;
    hash = hash ^ (hash >> 15u);
    hash = hash * 0x846CA68Bu;
    return hash ^ (hash >> 16u);
}

fn distortion_random(seed: u32, key: u32) -> f32 {
    return f32(distortion_hash(seed, key) >> 8u) / 16777215.0;
}

fn distortion_burst(event_seed: u32) -> f32 {
    let event_index = u32(floor(params.distortion_time / 5.0));
    let phase = params.distortion_time - f32(event_index) * 5.0;
    let event_start = 0.75 + distortion_random(event_seed, 0x68BC21EBu) * 0.25;
    let age = phase - event_start;
    if age < 0.0 || age >= 0.55 {
        return 0.0;
    }
    let envelope = sin(3.14159265 * age / 0.55);
    return envelope * envelope;
}

fn distorted_color(screen_position: vec2<f32>) -> vec3<f32> {
    if params.distortion_strength == 0.0 {
        return rendered_color(screen_position);
    }

    let screen_uv = screen_position / params.output_resolution;
    let event_index = u32(floor(params.distortion_time / 5.0));
    let event_seed = distortion_hash(
        params.distortion_seed,
        event_index ^ 0xA511E9B3u
    );
    let burst = distortion_burst(event_seed);
    let strength = params.distortion_strength;
    let band = u32(floor(screen_uv.y * 24.0));
    let time_step = u32(floor(params.distortion_time * 12.0));
    var tear = 0.0;
    if distortion_random(event_seed, band ^ (time_step * 7u)) > 1.0 - 0.3 * burst {
        let noise = distortion_random(event_seed, band * 3u + time_step);
        tear = (noise - 0.5) * 0.06 * strength * burst;
    }
    let wave = sin(screen_uv.y * 40.0 + params.distortion_time * 18.0)
        * (0.0015 * strength + 0.0105 * strength * burst);
    let roll = 0.08 * strength * burst
        + sin(screen_uv.y * 300.0 + params.distortion_time * 40.0)
            * 0.002 * strength * burst;
    let source_uv = clamp(
        screen_uv + vec2<f32>(wave + tear, roll),
        vec2<f32>(0.0),
        vec2<f32>(1.0)
    );
    let sample_position = clamp(
        source_uv * params.output_resolution,
        vec2<f32>(0.5),
        params.output_resolution - vec2<f32>(0.5)
    );
    var color = rendered_color(sample_position);
    let split_pixels = round(0.004 * strength * burst * params.output_resolution.x);
    if split_pixels >= 1.0 {
        let split = vec2<f32>(split_pixels, 0.0);
        color.r = rendered_color(clamp(
            sample_position + split,
            vec2<f32>(0.5),
            params.output_resolution - vec2<f32>(0.5)
        )).r;
        color.b = rendered_color(clamp(
            sample_position - split,
            vec2<f32>(0.5),
            params.output_resolution - vec2<f32>(0.5)
        )).b;
    }
    return color;
}

fn sample_output(position: vec2<f32>) -> vec3<f32> {
    let half_pixel = vec2<f32>(0.5);
    let sample_position = clamp(position, half_pixel, params.output_resolution - half_pixel);
    if params.pixel_size <= 1u {
        return distorted_color(sample_position);
    }
    let pixel_position = sample_position - half_pixel;
    let maximum = vec2<i32>(params.output_resolution) - vec2<i32>(1);
    let pixel0 = clamp(vec2<i32>(floor(pixel_position)), vec2<i32>(0), maximum);
    let pixel1 = min(pixel0 + vec2<i32>(1), maximum);
    let fraction = fract(pixel_position);
    let top = mix(
        distorted_color(vec2<f32>(pixel0) + half_pixel),
        distorted_color(vec2<f32>(f32(pixel1.x), f32(pixel0.y)) + half_pixel),
        fraction.x
    );
    let bottom = mix(
        distorted_color(vec2<f32>(f32(pixel0.x), f32(pixel1.y)) + half_pixel),
        distorted_color(vec2<f32>(pixel1) + half_pixel),
        fraction.x
    );
    return mix(top, bottom, fraction.y);
}

fn fxaa_color(position: vec2<f32>) -> vec3<f32> {
    let rgb_m = sample_output(position);
    let rgb_nw = sample_output(position + vec2<f32>(-1.0, -1.0));
    let rgb_ne = sample_output(position + vec2<f32>( 1.0, -1.0));
    let rgb_sw = sample_output(position + vec2<f32>(-1.0,  1.0));
    let rgb_se = sample_output(position + vec2<f32>( 1.0,  1.0));
    let luma_m = luma(rgb_m);
    let luma_nw = luma(rgb_nw);
    let luma_ne = luma(rgb_ne);
    let luma_sw = luma(rgb_sw);
    let luma_se = luma(rgb_se);
    let luma_min = min(luma_m, min(min(luma_nw, luma_ne), min(luma_sw, luma_se)));
    let luma_max = max(luma_m, max(max(luma_nw, luma_ne), max(luma_sw, luma_se)));
    if luma_max - luma_min < max(0.0625, luma_max * 0.125) {
        return rgb_m;
    }

    var direction = vec2<f32>(
        -((luma_nw + luma_ne) - (luma_sw + luma_se)),
        (luma_nw + luma_sw) - (luma_ne + luma_se)
    );
    let direction_reduce = max(
        (luma_nw + luma_ne + luma_sw + luma_se) * 0.25 * 0.125,
        1.0 / 128.0
    );
    let reciprocal = 1.0 / (min(abs(direction.x), abs(direction.y)) + direction_reduce);
    direction = clamp(direction * reciprocal, vec2<f32>(-8.0), vec2<f32>(8.0));

    let rgb_a = 0.5 * (
        sample_output(position + direction * (1.0 / 3.0 - 0.5)) +
        sample_output(position + direction * (2.0 / 3.0 - 0.5))
    );
    let rgb_b = rgb_a * 0.5 + 0.25 * (
        sample_output(position + direction * -0.5) +
        sample_output(position + direction * 0.5)
    );
    let luma_b = luma(rgb_b);
    if luma_b < luma_min || luma_b > luma_max {
        return rgb_a;
    }
    return rgb_b;
}

fn film_grain_hash(x: u32, y: u32) -> u32 {
    var hash = params.film_grain_random_seed
        ^ (x * 0x9E3779B9u)
        ^ (y * 0x85EBCA6Bu);
    hash = hash ^ (hash >> 16u);
    hash = hash * 0x7FEB352Du;
    hash = hash ^ (hash >> 15u);
    hash = hash * 0x846CA68Bu;
    hash = hash ^ (hash >> 16u);
    return hash;
}

fn film_grain_channel_noise(random_bits: u32, channel: u32) -> f32 {
    let value = (random_bits >> (channel * 8u)) & 0xffu;
    return (f32(value) / 255.0) * 2.0 - 1.0;
}

fn apply_film_grain(color: vec3<f32>, position: vec2<f32>) -> vec3<f32> {
    if params.film_grain_strength == 0.0 {
        return color;
    }
    let grain_cell = vec2<u32>(position) / (params.film_grain_size + 1u);
    let random_bits = film_grain_hash(grain_cell.x, grain_cell.y);
    let monochrome = film_grain_channel_noise(random_bits, 3u);
    let color_amount = params.film_grain_color;
    var result = color;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let colored = film_grain_channel_noise(random_bits, channel);
        let noise = mix(monochrome, colored, color_amount);
        result[channel] = clamp(
            result[channel] + noise * params.film_grain_strength / 255.0,
            0.0,
            1.0
        );
    }
    return result;
}

fn apply_crt(color: vec3<f32>, position: vec2<f32>) -> vec3<f32> {
    var factor = 1.0;
    let row = u32(position.y);
    if row % 2u == 1u {
        factor *= 1.0 - params.crt_settings.x;
    } else if row % 4u == 2u {
        factor *= 1.0 - params.crt_settings.x * params.crt_settings.x;
    }
    let uv = position / params.output_resolution * 2.0 - vec2<f32>(1.0);
    let vignette = clamp(dot(uv, uv), 0.0, 1.0);
    factor *= 1.0 - params.crt_settings.y * vignette;
    return color * factor;
}

@fragment
fn blit_main(input: VertexOutput) -> @location(0) vec4<f32> {
    var color = distorted_color(input.position.xy);
    if params.fxaa_enabled != 0u {
        color = fxaa_color(input.position.xy);
    }
    color = apply_crt(color, input.position.xy);
    color = apply_film_grain(color, input.position.xy);
    return vec4<f32>(fps_overlay_color(input.position.xy, color), 1.0);
}
"#;

#[cfg(all(test, feature = "gpu-deep-zoom-prototype"))]
mod tests {
    use std::time::Duration;

    use super::{gpu_keyframe_views, keyframe_cache_geometry_changed, timestamp_delta_ms};
    use crate::animation::{AnimationConfig, AnimationMode};
    use crate::keyframe::{KeyframePair, KeyframePlan, keyframe_cache_capacity, keyframe_pair_at};
    use crate::mandelbrot::{
        ColorScheme, CrtSettings, FilmGrainSettings, MandelbrotParams, PixelStyle, RenderOptions,
        ScreenDistortionSettings,
    };
    use crate::traversal::{WaypointCandidate, WaypointRoute};

    // ---- Shallow GPU shader replicas (f32, mirroring the WGSL exactly) ----
    //
    // These replicate the WGSL `evaluate()` arithmetic operation-for-operation
    // so unit tests can verify the analytic early-out and the single-pass
    // distance estimate without a GPU adapter.

    const EARLY_OUT_MARGIN_F32: f32 = 1.0e-6;

    #[derive(Clone, Copy, PartialEq, Debug)]
    struct ShaderSample {
        smooth_iteration: f32,
        distance: f32,
        escaped: u32,
    }

    const INTERIOR_SAMPLE: ShaderSample = ShaderSample {
        smooth_iteration: -1.0,
        distance: 1.0e30,
        escaped: 0,
    };

    /// Mirrors the WGSL analytic early-out check in `evaluate()`.
    fn shader_analytic_interior(c: [f32; 2]) -> bool {
        let x = c[0] - 0.25;
        let q = x * x + c[1] * c[1];
        q * (q + x) < 0.25 * c[1] * c[1] - EARLY_OUT_MARGIN_F32
            || (c[0] + 1.0) * (c[0] + 1.0) + c[1] * c[1] < 0.0625 - EARLY_OUT_MARGIN_F32
    }

    /// Mirrors the WGSL iteration loop without the early-out (master's form).
    fn shader_evaluate_loop(
        c: [f32; 2],
        max_iterations: u32,
        estimate_distance: bool,
    ) -> ShaderSample {
        let mut z = [0.0f32; 2];
        let mut derivative = [0.0f32; 2];
        let mut iteration = 0u32;
        loop {
            if iteration >= max_iterations || z[0] * z[0] + z[1] * z[1] > 4.0 {
                break;
            }
            if estimate_distance {
                derivative = [
                    2.0 * (z[0] * derivative[0] - z[1] * derivative[1]) + 1.0,
                    2.0 * (z[0] * derivative[1] + z[1] * derivative[0]),
                ];
            }
            z = [
                z[0] * z[0] - z[1] * z[1] + c[0],
                2.0 * z[0] * z[1] + c[1],
            ];
            iteration += 1;
        }
        let magnitude_sq = z[0] * z[0] + z[1] * z[1];
        if magnitude_sq <= 4.0 {
            return INTERIOR_SAMPLE;
        }
        let magnitude = magnitude_sq.sqrt();
        let smooth_iteration =
            (iteration as f32 + 1.0 - magnitude.ln().ln() / 2.0f32.ln()).max(0.0);
        let mut distance = 1.0e30;
        if estimate_distance {
            let derivative_magnitude =
                (derivative[0] * derivative[0] + derivative[1] * derivative[1]).sqrt();
            if derivative_magnitude > 1.0e-20 {
                distance = magnitude * magnitude.ln() / derivative_magnitude;
            }
        }
        ShaderSample {
            smooth_iteration,
            distance,
            escaped: 1,
        }
    }

    /// Mirrors the WGSL evaluate(): the analytic early-out seeds the iteration
    /// counter so interior pixels exit the loop immediately with the interior
    /// sample; the orbit loop itself is untouched.
    fn shader_evaluate_with_earlyout(
        c: [f32; 2],
        max_iterations: u32,
        estimate_distance: bool,
    ) -> ShaderSample {
        if shader_analytic_interior(c) {
            return INTERIOR_SAMPLE;
        }
        shader_evaluate_loop(c, max_iterations, estimate_distance)
    }

    /// One pipeline case's master-vs-new comparison, for the enforced harness.
    /// `max_abs_diff` is u32 because `i32::abs_diff` yields the unsigned
    /// counterpart type on this toolchain; the harness only compares it to a
    /// small tolerance.
    struct HarnessCaseResult {
        label: &'static str,
        differing: usize,
        total: usize,
        max_abs_diff: u32,
        master_black: bool,
    }

    /// CPU replica of the WGSL `color_for`, used by the deep-dive diagnostic.
    fn harness_probe_color_for(
        smooth: f32,
        hue_offset: f32,
        brightness: f32,
        palette_phase: f32,
        palette_mode: u32,
        channel: usize,
    ) -> f32 {
        if smooth < 0.0 {
            return 0.0;
        }
        if palette_mode != 0 {
            let escape = 1.0 - (-smooth / 24.0).exp();
            let pulse = 1.0 + 0.2 * palette_phase.sin();
            let shade = (pulse * escape).clamp(0.0, 1.0);
            return match (palette_mode, channel) {
                (2, 0) => shade,
                (2, 1) => shade * 0.62,
                (2, 2) => shade * 0.10,
                (3, 0) => shade * 0.12,
                (3, 1) => shade,
                (3, 2) => shade * 0.20,
                _ => shade,
            };
        }
        let phase = smooth * 0.055 + hue_offset + palette_phase;
        let offset = [0.0f32, 2.094395, 4.18879][channel];
        brightness * 0.5 * (1.0 + (phase + offset).cos())
    }

    #[test]
    fn gpu_shader_earlyout_preserves_loop_results_on_grids() {
        let views = [
            ([-0.5, 0.0], 3.5f32, 128u32),
            ([-0.5, 0.0], 0.055, 320),
            ([-0.75, 0.001], 1.0e-3, 320),
            ([-1.0, 0.0], 0.05, 200),
            ([-1.75, 0.0], 0.5, 160),
            ([0.25, 0.0], 0.01, 128),
            ([-0.123, 0.075], 1.0e-4, 256),
            ([-0.7436438870371587, 0.13182590420533], 3.5 / 16.0, 256),
        ];
        let resolution = 96usize;
        for (center, view_width, max_iterations) in views {
            for estimate_distance in [false, true] {
                for row in 0..resolution {
                    for column in 0..resolution {
                        let c = [
                            center[0] + (column as f32 / (resolution - 1) as f32 - 0.5) * view_width,
                            center[1] + (row as f32 / (resolution - 1) as f32 - 0.5)
                                * view_width
                                * 9.0
                                / 16.0,
                        ];
                        let loop_sample = shader_evaluate_loop(c, max_iterations, estimate_distance);
                        let earlyout = shader_evaluate_with_earlyout(c, max_iterations, estimate_distance);
                        assert_eq!(
                            earlyout,
                            loop_sample,
                            "early-out changed the result at c={c:?} max_iterations={max_iterations}"
                        );
                        if shader_analytic_interior(c) {
                            assert_eq!(
                                loop_sample,
                                INTERIOR_SAMPLE,
                                "early-out fired on a point the loop escapes: c={c:?}"
                            );
                            assert_eq!(earlyout, INTERIOR_SAMPLE);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_shader_single_pass_evaluate_matches_two_pass() {
        // Master's fragment_main ran evaluate(c, false) for color and a second
        // evaluate(c, true) for the distance of every escaped pixel under
        // adaptive AA; the single-pass form would run evaluate(c, true) once.
        // The orbit is semantically identical in both modes, so smooth_iteration
        // matches bitwise and the distance matches for escaped pixels. The GPU
        // harness (gpu_shallow_pipeline_matches_master_output) showed the
        // adapter's compiled arithmetic nevertheless differs between the two
        // argument forms, so the shader keeps master's false-call color orbit
        // and guards the second orbit with smooth_iteration instead.
        let views = [
            ([-0.5, 0.0], 3.5f32, 128u32),
            ([-0.5, 0.0], 0.055, 320),
            ([-0.75, 0.001], 1.0e-3, 320),
            ([-1.0, 0.0], 0.05, 200),
            ([-0.123, 0.075], 1.0e-4, 256),
            ([-0.7436438870371587, 0.13182590420533], 3.5 / 16.0, 256),
        ];
        let resolution = 96usize;
        for (center, view_width, max_iterations) in views {
            for row in 0..resolution {
                for column in 0..resolution {
                    let c = [
                        center[0] + (column as f32 / (resolution - 1) as f32 - 0.5) * view_width,
                        center[1] + (row as f32 / (resolution - 1) as f32 - 0.5)
                            * view_width
                            * 9.0
                            / 16.0,
                    ];
                    // Master's two-pass form.
                    let master_color = shader_evaluate_with_earlyout(c, max_iterations, false);
                    let master_distance = if master_color.escaped != 0u32 {
                        shader_evaluate_with_earlyout(c, max_iterations, true).distance
                    } else {
                        1.0e30
                    };
                    // Single-pass form: the derivative-carrying evaluation.
                    let new_center = shader_evaluate_with_earlyout(c, max_iterations, true);
                    let new_distance = if new_center.escaped != 0u32 {
                        new_center.distance
                    } else {
                        1.0e30
                    };
                    assert_eq!(
                        master_color.smooth_iteration,
                        new_center.smooth_iteration,
                        "smooth_iteration differs at c={c:?}"
                    );
                    assert_eq!(master_color.escaped, new_center.escaped, "c={c:?}");
                    assert_eq!(
                        master_distance, new_distance,
                        "distance differs at c={c:?} escaped={}",
                        new_center.escaped
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_shader_distance_orbit_guard_is_conservative() {
        // The shader runs the distance-estimate orbit only for escaped pixels
        // with smooth_iteration > 4.0. Every skipped pixel must sit farther
        // from the boundary than its pixel radius, so the guard can never
        // suppress an adaptive-AA sub-sample average that master would take.
        //
        // Validated view range (review finding 3): pixel_radius is
        // 0.707 * view_width / render_width. The first six views at 96px cover
        // pixel_radius up to 0.0258 (the 3.5-wide overview view). The
        // production worst case pairs the default 3.5-wide view with a heavy
        // resolution_scale downscale: a 32px-wide render reaches pixel_radius
        // ~ 0.077, and a 24px render ~ 0.103. The last two entries exercise
        // those downscale cases at the overview view so the guard is validated
        // across the full production pixel_radius range, not just 96px.
        let views: [([f32; 2], f32, u32, usize); 8] = [
            ([-0.5, 0.0], 3.5f32, 128u32, 96),
            ([-0.5, 0.0], 0.055, 320, 96),
            ([-0.75, 0.001], 1.0e-3, 320, 96),
            ([-1.0, 0.0], 0.05, 200, 96),
            ([-0.123, 0.075], 1.0e-4, 256, 96),
            ([-0.7436438870371587, 0.13182590420533], 3.5 / 16.0, 256, 96),
            // Production worst case: 3.5-wide view downscaled to 32px and 24px.
            ([-0.5, 0.0], 3.5f32, 128, 32),
            ([-0.5, 0.0], 3.5f32, 128, 24),
        ];
        for (center, view_width, max_iterations, resolution) in views {
            let pixel_radius = view_width / resolution as f32 * std::f32::consts::FRAC_1_SQRT_2;
            for row in 0..resolution {
                for column in 0..resolution {
                    let c = [
                        center[0] + (column as f32 / (resolution - 1) as f32 - 0.5) * view_width,
                        center[1] + (row as f32 / (resolution - 1) as f32 - 0.5)
                            * view_width
                            * 9.0
                            / 16.0,
                    ];
                    let center_sample = shader_evaluate_with_earlyout(c, max_iterations, false);
                    if center_sample.escaped == 0u32 || center_sample.smooth_iteration > 4.0 {
                        continue;
                    }
                    let distance = shader_evaluate_with_earlyout(c, max_iterations, true).distance;
                    assert!(
                        distance > pixel_radius,
                        "skipped pixel within its pixel radius: c={c:?} smooth_iteration={} distance={distance} radius={pixel_radius}",
                        center_sample.smooth_iteration
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_shader_earlyout_known_interior_and_boundary_points() {
        for c in [
            [0.0, 0.0],
            [-1.0, 0.0],
            [-0.125, 0.0],
            [0.1, 0.05],
            [-1.1, 0.1],
            [-0.75 + 1.0e-5, 3.0e-6],
        ] {
            assert!(shader_analytic_interior(c), "expected interior at {c:?}");
            assert_eq!(shader_evaluate_with_earlyout(c, 128, true), INTERIOR_SAMPLE);
        }
        for c in [
            [-0.75, 0.0],
            [0.25, 0.0],
            [-1.25, 0.0],
            [1.0, 0.0],
            [0.0, 0.66],
            [-2.0, 0.0],
        ] {
            assert!(!shader_analytic_interior(c), "expected boundary/exterior at {c:?}");
        }
    }

    #[test]
    fn gpu_shader_earlyout_margin_covers_f32_rounding_error() {
        // The early-out must never fire on a point the f64 reference places on
        // or outside the boundary. Sampling the cardioid and bulb boundaries
        // with sub-ULP offsets also measures the worst f32 rounding error of
        // the test expressions; the margin must dominate it with headroom.
        let mut worst_error_near_boundary = 0.0f64;
        let mut boundary_samples = 0usize;
        let mut check = |c: [f32; 2]| {
            let (cx, cy) = (f64::from(c[0]), f64::from(c[1]));
            let reference_cardioid = {
                let x = cx - 0.25;
                let q = x * x + cy * cy;
                q * (q + x) - 0.25 * cy * cy
            };
            let reference_bulb = (cx + 1.0) * (cx + 1.0) + cy * cy - 0.0625;

            let shader_x = c[0] - 0.25f32;
            let shader_q = shader_x * shader_x + c[1] * c[1];
            let shader_cardioid = shader_q * (shader_q + shader_x) - 0.25 * c[1] * c[1];
            let shader_bulb = (c[0] + 1.0) * (c[0] + 1.0) + c[1] * c[1] - 0.0625;

            let cardioid_fired =
                shader_q * (shader_q + shader_x) < 0.25 * c[1] * c[1] - EARLY_OUT_MARGIN_F32;
            let bulb_fired =
                (c[0] + 1.0) * (c[0] + 1.0) + c[1] * c[1] < 0.0625 - EARLY_OUT_MARGIN_F32;
            if cardioid_fired || bulb_fired {
                assert!(
                    shader_analytic_interior(c),
                    "replica disagreement at {c:?}"
                );
            }
            assert!(!shader_analytic_interior(c) || cardioid_fired || bulb_fired);
            if cardioid_fired {
                assert!(
                    reference_cardioid < 0.0,
                    "cardioid early-out fired on an exterior point c={c:?}"
                );
            }
            if bulb_fired {
                assert!(
                    reference_bulb < 0.0,
                    "bulb early-out fired on an exterior point c={c:?}"
                );
            }

            if reference_cardioid.abs() < 1.0e-3 {
                boundary_samples += 1;
                worst_error_near_boundary =
                    worst_error_near_boundary.max((f64::from(shader_cardioid) - reference_cardioid).abs());
            }
            if reference_bulb.abs() < 1.0e-3 {
                boundary_samples += 1;
                worst_error_near_boundary =
                    worst_error_near_boundary.max((f64::from(shader_bulb) - reference_bulb).abs());
            }
        };
        for step in 0..1440 {
            let theta = f64::from(step) * std::f64::consts::PI / 720.0;
            let boundary = [
                theta.cos() / 2.0 - (2.0 * theta).cos() / 4.0,
                theta.sin() / 2.0 - (2.0 * theta).sin() / 4.0,
            ];
            for scale in [1.0e-7f64, 1.0e-6, 1.0e-5, 1.0e-4] {
                for direction in [-1.0f64, 0.0, 1.0] {
                    let c = [
                        (boundary[0] + direction * scale) as f32,
                        (boundary[1] + direction * scale * 0.7) as f32,
                    ];
                    check(c);
                }
            }
        }
        for step in 0..360 {
            let theta = f64::from(step) * std::f64::consts::PI / 180.0;
            for scale in [0.24999999f64, 0.25, 0.25000001, 0.24] {
                let c = [
                    (-1.0 + scale * theta.cos()) as f32,
                    (scale * theta.sin()) as f32,
                ];
                check(c);
            }
        }
        assert!(boundary_samples > 1000);
        eprintln!("gpu_shader early-out margin: worst f32 test error = {worst_error_near_boundary:?}");
        assert!(
            worst_error_near_boundary <= f64::from(EARLY_OUT_MARGIN_F32) / 2.0,
            "f32 test error {worst_error_near_boundary:?} exceeds margin/2"
        );
    }

    #[test]
    fn gpu_timestamp_delta_converts_to_milliseconds() {
        assert_eq!(timestamp_delta_ms(100, 500_100, 2.0), 1.0);
        assert_eq!(timestamp_delta_ms(500, 100, 2.0), 0.0);
    }

    #[test]
    fn gpu_keyframe_cache_retries_with_more_views_for_coverage() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let mut route = WaypointRoute::new(42, AnimationMode::Shallow, start).unwrap();
        let first = route.sample_context(Duration::ZERO).unwrap();
        let sample = route.sample_context(first.segment_duration).unwrap();
        let plan = KeyframePlan::from_waypoint_sample(
            &sample,
            MandelbrotParams::default(),
            AnimationConfig {
                mode: AnimationMode::Shallow,
                zoom_speed: 1.0,
                ..AnimationConfig::default()
            },
            Duration::ZERO,
            9,
        )
        .unwrap();

        let coverage: Vec<_> = (9..=18)
            .map(|count| plan.covered_views(count, 0.5625).unwrap().is_some())
            .collect();
        let Some(cache_plan) = gpu_keyframe_views(&plan, (2560, 1440), 0.5625).unwrap() else {
            panic!("expected a higher keyframe count to cover the segment");
        };
        let selected_count = cache_plan.views.len();
        let views = cache_plan.views;
        assert!(selected_count > 9);
        let selected_index = selected_count - 9;
        assert!(coverage[selected_index]);
        assert!(coverage[..selected_index].iter().all(|covered| !covered));
        assert_eq!(views.len(), selected_count);
    }

    #[test]
    fn gpu_keyframe_cache_obeys_memory_limit_and_pixel_style() {
        let (_, standard_count) = keyframe_cache_capacity((2560, 1440), 9).unwrap().unwrap();
        assert_eq!(standard_count, 9);
        let (_, large_display_count) = keyframe_cache_capacity((7680, 4320), 9).unwrap().unwrap();
        assert_eq!(large_display_count, 2);
        assert!(
            keyframe_cache_capacity((20_000, 20_000), 9)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            crate::keyframe::keyframe_render_size(
                (2560, 1440),
                1.0,
                PixelStyle {
                    size: 12,
                    rounded: false,
                },
            )
            .unwrap(),
            (213, 120)
        );
    }

    #[test]
    fn blit_uniforms_match_the_wgsl_uniform_block_size() {
        assert_eq!(std::mem::size_of::<super::BlitUniforms>(), 176);
        assert_eq!(std::mem::size_of::<super::Uniforms>(), 56);
    }

    #[test]
    fn film_grain_settings_reach_gpu_blit_uniforms() {
        let settings = FilmGrainSettings {
            strength: 8.0,
            size: 3,
            color: 0.7,
            random_seed: 42,
        };
        let uniforms = super::BlitUniforms::new(
            (32, 24),
            (32, 24),
            RenderOptions {
                film_grain: Some(settings),
                ..RenderOptions::default()
            },
            0.0,
            None,
        );

        assert_eq!(uniforms.film_grain_strength, settings.strength);
        assert_eq!(uniforms.film_grain_size, settings.size);
        assert_eq!(uniforms.film_grain_color, settings.color);
        assert_eq!(uniforms.film_grain_random_seed, settings.random_seed);
    }

    #[test]
    fn crt_settings_reach_gpu_blit_uniforms() {
        let settings = CrtSettings {
            scanlines: 0.35,
            vignette: 0.2,
        };
        let uniforms = super::BlitUniforms::new(
            (32, 24),
            (32, 24),
            RenderOptions {
                crt: Some(settings),
                ..RenderOptions::default()
            },
            0.0,
            None,
        );

        assert_eq!(uniforms.crt_settings, [0.35, 0.2, 0.0, 0.0]);
    }

    #[test]
    fn screen_distortion_settings_reach_gpu_blit_uniforms() {
        let settings = ScreenDistortionSettings {
            strength: 0.6,
            random_seed: 123,
        };
        let uniforms = super::BlitUniforms::new(
            (32, 24),
            (32, 24),
            RenderOptions {
                screen_distortion: Some(settings),
                ..RenderOptions::default()
            },
            1.25,
            None,
        );

        assert_eq!(uniforms.distortion_strength, settings.strength);
        assert_eq!(uniforms.distortion_time, 1.25);
        assert_eq!(uniforms.distortion_seed, settings.random_seed);
    }

    #[test]
    fn palette_settings_reach_gpu_blit_uniforms() {
        let mut uniforms = super::BlitUniforms::new(
            (32, 24),
            (32, 24),
            RenderOptions::default(),
            0.0,
            None,
        );
        assert_eq!(uniforms.source_mode, 0);
        uniforms.set_palette(&MandelbrotParams {
            color_scheme: ColorScheme::Amber,
            palette_phase: 0.7,
            ..MandelbrotParams::default()
        });
        let (hue_offset, brightness, palette_mode) = ColorScheme::Amber.gpu_palette();
        assert_eq!(uniforms.palette_mode, palette_mode);
        assert_eq!(uniforms.hue_offset, hue_offset);
        assert_eq!(uniforms.brightness, brightness);
        assert_eq!(uniforms.palette_phase, 0.7f32);
    }

    #[test]
    fn gpu_fractal_view_key_tracks_view_parameters_not_palette() {
        let base = MandelbrotParams::default();
        let pixel_style = PixelStyle::default();
        let key = super::FractalViewKey::new(&base, (1280, 720), (1280, 720), pixel_style);

        // Palette-only changes keep the key: the fractal pass input is unchanged.
        let mut palette_only = base;
        palette_only.palette_phase = 0.35;
        palette_only.color_scheme = ColorScheme::Neon;
        assert_eq!(
            key,
            super::FractalViewKey::new(&palette_only, (1280, 720), (1280, 720), pixel_style)
        );

        // Center movement above f32 resolution invalidates it.
        let mut moved = base;
        moved.center_real += 1.0e-6;
        assert_ne!(
            key,
            super::FractalViewKey::new(&moved, (1280, 720), (1280, 720), pixel_style)
        );

        // View width and iteration budget invalidate it.
        let mut wider = base;
        wider.view_width *= 1.001;
        assert_ne!(
            key,
            super::FractalViewKey::new(&wider, (1280, 720), (1280, 720), pixel_style)
        );
        let mut more_iterations = base;
        more_iterations.max_iterations += 32;
        assert_ne!(
            key,
            super::FractalViewKey::new(&more_iterations, (1280, 720), (1280, 720), pixel_style)
        );

        // Render resolution and pixel style invalidate it.
        assert_ne!(
            key,
            super::FractalViewKey::new(&base, (640, 360), (1280, 720), pixel_style)
        );
        assert_ne!(
            key,
            super::FractalViewKey::new(
                &base,
                (1280, 720),
                (1280, 720),
                PixelStyle {
                    size: 4,
                    rounded: false,
                }
            )
        );

        // Adaptive AA flips when the output size changes under a fixed render size.
        assert_ne!(
            super::FractalViewKey::new(&base, (1280, 720), (1280, 720), pixel_style),
            super::FractalViewKey::new(&base, (1280, 720), (640, 360), pixel_style)
        );
    }

    #[test]
    fn gpu_keyframe_pair_selection_handles_boundaries_and_segment_endpoints() {
        assert_eq!(
            keyframe_pair_at(0.0, 9),
            Some(KeyframePair {
                lower: 0,
                upper: 1,
                interpolation: 0.0,
            })
        );
        assert_eq!(
            keyframe_pair_at(0.3125, 9),
            Some(KeyframePair {
                lower: 2,
                upper: 3,
                interpolation: 0.5,
            })
        );
        assert_eq!(
            keyframe_pair_at(1.0, 9),
            Some(KeyframePair {
                lower: 8,
                upper: 8,
                interpolation: 0.0,
            })
        );
        assert_eq!(keyframe_pair_at(-0.5, 9), keyframe_pair_at(0.0, 9));
        assert_eq!(keyframe_pair_at(1.5, 9), keyframe_pair_at(1.0, 9));
        assert_eq!(keyframe_pair_at(0.0, 1), None);
    }

    #[test]
    fn gpu_keyframe_cache_invalidates_for_output_geometry_changes() {
        let output = (2560, 1440);
        let render = (2560, 1440);
        assert!(!keyframe_cache_geometry_changed(
            output, output, render, render, 1.0, 1.0
        ));
        assert!(keyframe_cache_geometry_changed(
            output,
            (1920, 1080),
            render,
            render,
            1.0,
            1.0
        ));
        assert!(keyframe_cache_geometry_changed(
            output,
            output,
            render,
            (1280, 720),
            1.0,
            0.5
        ));
        assert!(keyframe_cache_geometry_changed(
            output, output, render, render, 1.0, 0.75
        ));
    }

    /// The shallow fractal shader exactly as of master (fbf75ce). The
    /// offscreen harness below renders it as the reference for the new
    /// escape-data pipeline.
    const MASTER_SHADER: &str = r#"
struct Params {
    resolution: vec2<f32>,
    center: vec2<f32>,
    view_width: f32,
    max_iterations: u32,
    hue_offset: f32,
    brightness: f32,
    palette_phase: f32,
    palette_mode: u32,
    adaptive_aa: u32,
    _padding: u32,
};

struct FractalSample {
    smooth_iteration: f32,
    distance: f32,
    escaped: u32,
};

@group(0) @binding(0) var<uniform> params: Params;

@vertex
fn vertex_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    return vec4<f32>(positions[index], 0.0, 1.0);
}

fn complex_at(pixel: vec2<f32>) -> vec2<f32> {
    let uv = pixel / params.resolution;
    let aspect = params.resolution.y / params.resolution.x;
    return params.center + vec2<f32>(
        (uv.x - 0.5) * params.view_width,
        (0.5 - uv.y) * params.view_width * aspect
    );
}

fn evaluate(c: vec2<f32>, estimate_distance: bool) -> FractalSample {
    var z = vec2<f32>(0.0, 0.0);
    var derivative = vec2<f32>(0.0, 0.0);
    var iteration = 0u;
    loop {
        if iteration >= params.max_iterations || dot(z, z) > 4.0 {
            break;
        }
        if estimate_distance {
            derivative = vec2<f32>(
                2.0 * (z.x * derivative.x - z.y * derivative.y) + 1.0,
                2.0 * (z.x * derivative.y + z.y * derivative.x)
            );
        }
        z = vec2<f32>(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;
        iteration += 1u;
    }
    // The final permitted update may itself escape, so test the orbit value.
    if dot(z, z) <= 4.0 {
        return FractalSample(-1.0, 1.0e30, 0u);
    }
    let magnitude = length(z);
    let smooth_iteration = max(0.0, f32(iteration) + 1.0 - log(log(magnitude)) / log(2.0));
    var distance = 1.0e30;
    if estimate_distance {
        let derivative_magnitude = length(derivative);
        if derivative_magnitude > 1.0e-20 {
            distance = magnitude * log(magnitude) / derivative_magnitude;
        }
    }
    return FractalSample(smooth_iteration, distance, 1u);
}

fn color_for(smooth_iteration: f32) -> vec3<f32> {
    if smooth_iteration < 0.0 {
        return vec3<f32>(0.0);
    }
    if params.palette_mode != 0u {
        let escape = 1.0 - exp(-smooth_iteration / 24.0);
        let pulse = 1.0 + 0.2 * sin(params.palette_phase);
        let shade = clamp(pulse * escape, 0.0, 1.0);
        switch params.palette_mode {
            case 1u: { return vec3<f32>(shade); }
            case 2u: { return vec3<f32>(shade, shade * 0.62, shade * 0.10); }
            case 3u: { return vec3<f32>(shade * 0.12, shade, shade * 0.20); }
            default: { return vec3<f32>(shade); }
        }
    }
    let phase = smooth_iteration * 0.055 + params.hue_offset + params.palette_phase;
    let red = params.brightness * 0.5 * (1.0 + cos(phase));
    let green = params.brightness * 0.5 * (1.0 + cos(phase + 2.094395));
    let blue = params.brightness * 0.5 * (1.0 + cos(phase + 4.18879));
    return vec3<f32>(red, green, blue);
}

@fragment
fn fragment_main(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let center_position = complex_at(pixel.xy);
    let center = evaluate(center_position, false);
    var center_distance = 1.0e30;
    if params.adaptive_aa != 0u && center.escaped != 0u {
        center_distance = evaluate(center_position, true).distance;
    }
    let edge_value = select(1.0, 0.0, center.escaped != 0u);
    let local_variation = fwidth(edge_value);
    let center_color = color_for(center.smooth_iteration);
    if params.adaptive_aa == 0u {
        return vec4<f32>(center_color, 1.0);
    }

    let pixel_width = params.view_width / params.resolution.x;
    let pixel_radius = pixel_width * 0.70710678;
    let near_boundary = center.escaped != 0u && center_distance <= pixel_radius;
    if !near_boundary && local_variation == 0.0 {
        return vec4<f32>(center_color, 1.0);
    }

    let offsets = array<vec2<f32>, 4>(
        vec2<f32>(-0.25, -0.25),
        vec2<f32>( 0.25, -0.25),
        vec2<f32>(-0.25,  0.25),
        vec2<f32>( 0.25,  0.25)
    );
    var color = vec3<f32>(0.0);
    for (var index = 0u; index < 4u; index += 1u) {
        let sample = evaluate(complex_at(pixel.xy + offsets[index]), false);
        color += color_for(sample.smooth_iteration);
    }
    return vec4<f32>(color * 0.25, 1.0);
}
"#;

    #[test]
    #[ignore = "requires a Vulkan adapter; run with --ignored on GPU machines"]
    fn gpu_shallow_pipeline_matches_master_output() {
        use futures_executor::block_on;
        use wgpu::util::DeviceExt;

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("no Vulkan adapter for the offscreen comparison harness");
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("creating the offscreen comparison device");

        let make_module = |source: &str, label: &'static str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let shader = make_module(super::SHADER, "harness new shader");
        let master_shader = make_module(MASTER_SHADER, "harness master shader");
        let blit_shader = make_module(super::BLIT_SHADER, "harness blit shader");

        let fractal_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("harness fractal layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("harness blit layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let fractal_pipeline = |shader_module: &wgpu::ShaderModule, format: wgpu::TextureFormat| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("harness fractal pipeline layout"),
                bind_group_layouts: &[Some(&fractal_layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("harness fractal pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: shader_module,
                    entry_point: Some("vertex_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: shader_module,
                    entry_point: Some("fragment_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let blit_pipeline = {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("harness blit pipeline layout"),
                bind_group_layouts: &[Some(&blit_layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("harness blit pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &blit_shader,
                    entry_point: Some("blit_vertex"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &blit_shader,
                    entry_point: Some("blit_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let create_texture = |width: u32, height: u32, format: wgpu::TextureFormat| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("harness texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                texture_binding_view_dimension: None,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            (texture, view)
        };

        let render_fractal = |pipeline: &wgpu::RenderPipeline,
                              uniforms: &super::Uniforms,
                              render_size: (u32, u32),
                              format: wgpu::TextureFormat| {
            let (texture, view) = create_texture(render_size.0, render_size.1, format);
            let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("harness fractal uniforms"),
                contents: bytemuck::bytes_of(uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("harness fractal bind group"),
                layout: &fractal_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("harness fractal pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
            queue.submit([encoder.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            texture
        };

        let read_texture = |texture: &wgpu::Texture,
                           size: (u32, u32),
                           bytes_per_pixel: u32| -> Vec<u8> {
            let row_pitch = size.0 * bytes_per_pixel;
            // wgpu requires the row pitch to be a multiple of 256.
            let aligned_pitch = (row_pitch + 255) & !255;
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("harness readback"),
                size: u64::from(aligned_pitch) * u64::from(size.1),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(aligned_pitch),
                        rows_per_image: Some(size.1),
                    },
                },
                wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
            );
            queue.submit([encoder.finish()]);
            let (sender, receiver) = std::sync::mpsc::channel();
            buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            receiver.recv().unwrap().unwrap();
            let mapped = buffer
                .slice(..)
                .get_mapped_range()
                .expect("readback mapping failed");
            let mut data = Vec::with_capacity(row_pitch as usize * size.1 as usize);
            for row in 0..size.1 as usize {
                let start = row * aligned_pitch as usize;
                data.extend_from_slice(&mapped[start..start + row_pitch as usize]);
            }
            drop(mapped);
            buffer.unmap();
            data
        };

        let render_blit = |source_view: &wgpu::TextureView,
                           escape_view: &wgpu::TextureView,
                           blit_uniforms: &super::BlitUniforms,
                           output_size: (u32, u32)| -> Vec<u8> {
            let (texture, view) =
                create_texture(output_size.0, output_size.1, wgpu::TextureFormat::Rgba8Unorm);
            let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("harness blit uniforms"),
                contents: bytemuck::bytes_of(blit_uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("harness blit bind group"),
                layout: &blit_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(source_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(source_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(escape_view),
                    },
                ],
            });
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("harness blit pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&blit_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
            queue.submit([encoder.finish()]);
            read_texture(&texture, output_size, 4)
        };

        let (dummy_texture, dummy_view) = create_texture(1, 1, wgpu::TextureFormat::Rgba8Unorm);
        let _ = &dummy_texture;
        let mut results: Vec<HarnessCaseResult> = Vec::new();

        // Runs the master pipeline and the new escape-data pipeline for one
        // case and records the comparison in `results`.
        let mut run_case = |label: &'static str,
                           params: &MandelbrotParams,
                           render_size: (u32, u32),
                           output_size: (u32, u32),
                           pixel_style: PixelStyle,
                           render_options: RenderOptions| {
            let adaptive_aa = render_size != output_size && pixel_style.size == 1;
            let mut blit_options = render_options;
            blit_options.pixel_style = pixel_style;

            let master_uniforms =
                super::Uniforms::from_params(render_size.0, render_size.1, *params, adaptive_aa, 0);
            let master_color_pipeline =
                fractal_pipeline(&master_shader, wgpu::TextureFormat::Rgba8Unorm);
            let master_color = render_fractal(
                &master_color_pipeline,
                &master_uniforms,
                render_size,
                wgpu::TextureFormat::Rgba8Unorm,
            );
            let master_color_view =
                master_color.create_view(&wgpu::TextureViewDescriptor::default());
            let mut master_blit =
                super::BlitUniforms::new(output_size, render_size, blit_options, 0.0, None);
            master_blit.source_mode = 0;
            let master_output = render_blit(&master_color_view, &dummy_view, &master_blit, output_size);

            let new_uniforms =
                super::Uniforms::from_params(render_size.0, render_size.1, *params, adaptive_aa, 1);
            let new_data_pipeline = fractal_pipeline(&shader, wgpu::TextureFormat::Rgba32Float);
            let new_data = render_fractal(
                &new_data_pipeline,
                &new_uniforms,
                render_size,
                wgpu::TextureFormat::Rgba32Float,
            );
            let new_data_view = new_data.create_view(&wgpu::TextureViewDescriptor::default());
            let mut new_blit =
                super::BlitUniforms::new(output_size, render_size, blit_options, 0.0, None);
            new_blit.source_mode = 1;
            new_blit.set_palette(params);
            let new_output = render_blit(&dummy_view, &new_data_view, &new_blit, output_size);

            let master_black = !master_output.iter().any(|byte| *byte != 0);
            let differing: Vec<usize> = master_output
                .iter()
                .zip(&new_output)
                .enumerate()
                .filter(|(_, (expected, actual))| expected != actual)
                .map(|(index, _)| index)
                .collect();
            let mut max_abs_diff: u32 = 0;
            let mut max_diff_position = None;
            for (index, (expected, actual)) in master_output.iter().zip(&new_output).enumerate() {
                let diff = i32::from(*expected).abs_diff(i32::from(*actual));
                if diff > max_abs_diff {
                    max_abs_diff = diff;
                    max_diff_position = Some(index);
                }
            }
            if !differing.is_empty() {
                let unique: std::collections::BTreeSet<usize> =
                    differing.iter().map(|pos| pos / 4).collect();
                if unique.len() <= 100 {
                    eprintln!(
                        "differing pixels (render {render_size:?} -> {output_size:?}, style {pixel_style:?}): {unique:?}"
                    );
                }
                if render_size == output_size {
                    let data_pixels = read_texture(&new_data, render_size, 16);
                    for pos in differing.iter().take(6) {
                        let pixel = pos / 4;
                        let data_start = pixel * 16;
                        let channels: Vec<f32> = data_pixels[data_start..data_start + 16]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|chunk| f32::from_ne_bytes(*chunk))
                            .collect();
                        eprintln!(
                            "pixel ({}, {}): master {:?} new {:?} data {:?}",
                            pixel % output_size.0 as usize,
                            pixel / output_size.0 as usize,
                            &master_output[pixel * 4..pixel * 4 + 3],
                            &new_output[pixel * 4..pixel * 4 + 3],
                            channels
                        );
                    }
                }
                if std::env::var_os("SSAVER_HARNESS_DEEP_DIVE").is_some() {
                    // Temporary diagnostic: replay the first differing pixel
                    // through the CPU replica of both pipelines.
                    let pos = differing[0] / 4;
                    let (px, py) = (pos % output_size.0 as usize, pos / output_size.0 as usize);
                    let position = [px as f32 + 0.5, py as f32 + 0.5];
                    let texel = [
                        position[0] / output_size.0 as f32 * render_size.0 as f32 - 0.5,
                        position[1] / output_size.1 as f32 * render_size.1 as f32 - 0.5,
                    ];
                    let maximum = [render_size.0 as i32 - 1, render_size.1 as i32 - 1];
                    let base = [texel[0].floor() as i32, texel[1].floor() as i32];
                    let lower = [base[0].clamp(0, maximum[0]), base[1].clamp(0, maximum[1])];
                    // Mirror the shader's clamp fix: derive the upper tap from the
                    // unclamped base so both taps clamp independently (hardware
                    // Linear + ClampToEdge), not from the already-clamped lower.
                    let upper = [
                        (base[0] + 1).clamp(0, maximum[0]),
                        (base[1] + 1).clamp(0, maximum[1]),
                    ];
                    let fraction = [texel[0] - texel[0].floor(), texel[1] - texel[1].floor()];
                    let data_pixels = read_texture(&new_data, render_size, 16);
                    let texel_data = |coord: [i32; 2]| -> [f32; 4] {
                        let start = (coord[1] as usize * render_size.0 as usize + coord[0] as usize) * 16;
                        data_pixels[start..start + 16]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|chunk| f32::from_ne_bytes(*chunk))
                            .collect::<Vec<f32>>()
                            .try_into()
                            .unwrap()
                    };
                    let (hue_offset, brightness, palette_mode) = params.color_scheme.gpu_palette();
                    let palette_phase = params.palette_phase as f32;
                    let color_for = |smooth: f32| -> [f32; 3] {
                        [
                            harness_probe_color_for(smooth, hue_offset, brightness, palette_phase, palette_mode, 0),
                            harness_probe_color_for(smooth, hue_offset, brightness, palette_phase, palette_mode, 1),
                            harness_probe_color_for(smooth, hue_offset, brightness, palette_phase, palette_mode, 2),
                        ]
                    };
                    let texel_color = |coord: [i32; 2]| -> ([f32; 3], [f32; 4]) {
                        let data = texel_data(coord);
                        // Mirror escape_color_at over the cached escape data:
                        // non-AA pixels carry the sentinel -2.0 in the fourth
                        // channel and color from data.x; AA pixels average
                        // color_for over the four cached sub-sample iterations.
                        let color = if data[3] != -2.0 {
                            let mut sum = [0.0f32; 3];
                            for k in 0..4 {
                                let cf = color_for(data[k]);
                                for channel in 0..3 {
                                    sum[channel] += cf[channel];
                                }
                            }
                            [sum[0] * 0.25, sum[1] * 0.25, sum[2] * 0.25]
                        } else {
                            color_for(data[0])
                        };
                        (color, data)
                    };
                    let corners = [
                        lower,
                        [upper[0], lower[1]],
                        [lower[0], upper[1]],
                        upper,
                    ];
                    let mut master_q = [[0.0f32; 3]; 4];
                    let mut new_f = [[0.0f32; 3]; 4];
                    for (k, coord) in corners.iter().enumerate() {
                        let (color, data) = texel_color(*coord);
                        for channel in 0..3 {
                            master_q[k][channel] = (color[channel] * 255.0).round();
                            new_f[k][channel] = color[channel];
                        }
                        eprintln!(
                            "deep-dive texel ({}, {}) from output ({}, {}): data {:?} cpu_color {:?} aa={}",
                            coord[0], coord[1], px, py, data, color, data[3] != -2.0
                        );
                    }
                    // corners order: lower, (upper.x,lower.y), (lower.x,upper.y), upper
                    // weights: lower->(1-fx)(1-fy), (ux,ly)->fx(1-fy), (lx,uy)->(1-fx)fy, upper->fx*fy
                    let w = [
                        (1.0 - fraction[0]) * (1.0 - fraction[1]),
                        fraction[0] * (1.0 - fraction[1]),
                        (1.0 - fraction[0]) * fraction[1],
                        fraction[0] * fraction[1],
                    ];
                    let mut master_pred = [0.0f32; 3];
                    let mut new_pred = [0.0f32; 3];
                    for channel in 0..3 {
                        let mut mq = 0.0;
                        let mut nf = 0.0;
                        for k in 0..4 {
                            mq += w[k] * master_q[k][channel];
                            nf += w[k] * new_f[k][channel];
                        }
                        master_pred[channel] = mq;
                        new_pred[channel] = nf * 255.0;
                    }
                    eprintln!(
                        "deep-dive output ({}, {}): master actual {:?} cpu-pred {:?} | new actual {:?} cpu-pred {:?} | fraction {:?}",
                        px,
                        py,
                        &master_output[px * 4..px * 4 + 3],
                        master_pred.map(|v| v.round() as u8),
                        &new_output[px * 4..px * 4 + 3],
                        new_pred.map(|v| v.round() as u8),
                        fraction
                    );
                }
                eprintln!(
                    "harness mismatch: render_size={render_size:?} output={output_size:?} pixel_style={pixel_style:?}: {} of {} bytes differ, max abs diff {} at byte {:?} (pixel {:?}); first at byte {:?} (pixel {:?}): master {:?} new {:?}",
                    differing.len(),
                    master_output.len(),
                    max_abs_diff,
                    max_diff_position,
                    max_diff_position.map(|pos| (
                        (pos / 4) % output_size.0 as usize,
                        (pos / 4) / output_size.0 as usize,
                    )),
                    differing.first(),
                    differing.first().map(|pos| (
                        (pos / 4) % output_size.0 as usize,
                        (pos / 4) / output_size.0 as usize,
                    )),
                    differing.first().map(|pos| &master_output[pos / 4 * 4..pos / 4 * 4 + 4]),
                    differing.first().map(|pos| &new_output[pos / 4 * 4..pos / 4 * 4 + 4]),
                );
            }
            results.push(HarnessCaseResult {
                label,
                differing: differing.len(),
                total: master_output.len(),
                max_abs_diff,
                master_black,
            });
        };

        let overview = MandelbrotParams::default();
        let boundary = MandelbrotParams {
            center_real: -0.7436438870371587,
            center_imaginary: 0.13182590420533,
            view_width: 3.5 / 16.0,
            max_iterations: 256,
            ..MandelbrotParams::default()
        };
        let cusp = MandelbrotParams {
            center_real: -0.75,
            center_imaginary: 0.001,
            view_width: 1.0e-3,
            max_iterations: 320,
            ..MandelbrotParams::default()
        };
        let bulb = MandelbrotParams {
            center_real: -1.0,
            center_imaginary: 0.0,
            view_width: 0.05,
            max_iterations: 200,
            ..MandelbrotParams::default()
        };

        // Adaptive AA with upscaling: the internal resolution differs from the
        // output, so the fractal pass averages sub-samples and the blit upscales.
        run_case("aa-upscale overview", &overview, (160, 90), (320, 180), PixelStyle::default(), RenderOptions::default());
        run_case("aa-upscale boundary", &boundary, (160, 90), (320, 180), PixelStyle::default(), RenderOptions::default());
        run_case("aa-upscale cusp", &cusp, (160, 90), (320, 180), PixelStyle::default(), RenderOptions::default());
        run_case("aa-upscale bulb", &bulb, (160, 90), (320, 180), PixelStyle::default(), RenderOptions::default());

        // Full resolution: no upscaling and no adaptive AA.
        run_case("full-res overview", &overview, (320, 180), (320, 180), PixelStyle::default(), RenderOptions::default());
        run_case("full-res cusp", &cusp, (320, 180), (320, 180), PixelStyle::default(), RenderOptions::default());

        // Pixel-art styles: block sampling in the blit, no adaptive AA.
        run_case(
            "pixel-style4 overview",
            &overview,
            (80, 45),
            (320, 180),
            PixelStyle {
                size: 4,
                rounded: false,
            },
            RenderOptions::default(),
        );
        run_case(
            "pixel-style4-rounded boundary",
            &boundary,
            (80, 45),
            (320, 180),
            PixelStyle {
                size: 4,
                rounded: true,
            },
            RenderOptions::default(),
        );

        // Palette modes and a nonzero palette phase.
        for scheme in [
            ColorScheme::Grayscale,
            ColorScheme::Amber,
            ColorScheme::Green,
            ColorScheme::Neon,
            ColorScheme::Fire,
        ] {
            let mut params = boundary;
            params.color_scheme = scheme;
            params.palette_phase = 0.37;
            run_case(
                scheme.name(),
                &params,
                (160, 90),
                (320, 180),
                PixelStyle::default(),
                RenderOptions::default(),
            );
        }

        // Effects enabled on both sides (identical effect uniforms).
        let effects = RenderOptions {
            fxaa: true,
            film_grain: Some(FilmGrainSettings {
                strength: 8.0,
                size: 3,
                color: 0.7,
                random_seed: 42,
            }),
            crt: Some(CrtSettings {
                scanlines: 0.35,
                vignette: 0.2,
            }),
            screen_distortion: Some(ScreenDistortionSettings {
                strength: 0.6,
                random_seed: 123,
            }),
            ..RenderOptions::default()
        };
        run_case("effects overview", &overview, (160, 90), (320, 180), PixelStyle::default(), effects);
        run_case("effects cusp", &cusp, (160, 90), (320, 180), PixelStyle::default(), effects);

        // Enforce the harness: every pipeline case must render a non-black
        // master frame and stay within its per-case tolerance.
        //
        // Tolerance justification (measured on RADV / Navi 31, this harness's
        // reference adapter):
        // - Non-effects cases: max abs diff 1. The structural bound is ~4:
        //   filter->quantize vs quantize->filter ordering <= 2 (the escape
        //   path interpolates f32 colors and quantizes once, master quantizes
        //   each texel to Rgba8 before the hardware filter), the cross-module
        //   `color_for` FMA-contraction diff <= 1 at 8-bit rounding boundaries
        //   (color_for is compiled in both the fractal and blit modules), and
        //   hardware-vs-manual bilinear rounding <= 1. Tolerance 4 absorbs
        //   adapter-dependent contraction variation.
        // - Effects cases: FXAA edge detection amplifies the <=1-level input
        //   diffs at high-contrast boundaries (measured max abs 19 on the
        //   overview case; the cusp case matched bitwise). Tolerance 48 leaves
        //   headroom for adapter variation in the amplified diffs.
        eprintln!("harness pipeline-case summary:");
        let mut failures: Vec<String> = Vec::new();
        for result in &results {
            let effects_case = result.label.starts_with("effects");
            let tolerance: u32 = if effects_case { 48 } else { 4 };
            eprintln!(
                "  {:<28} {:>6}/{:<6} bytes differ, max abs {:>3} (tolerance {:>2})",
                result.label, result.differing, result.total, result.max_abs_diff, tolerance
            );
            if result.master_black {
                failures.push(format!("{}: master frame fully black", result.label));
            }
            if result.max_abs_diff > tolerance {
                failures.push(format!(
                    "{}: max abs diff {} exceeds tolerance {}",
                    result.label, result.max_abs_diff, tolerance
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "shallow GPU harness mismatches beyond tolerance:\n{}",
            failures.join("\n")
        );

        // The new shader in color mode must also match master's shader bitwise
        // (verifies the single-pass and early-out changes on a real adapter).
        for (params, render_size, adaptive_aa) in [
            (&overview, (160u32, 90u32), false),
            (&overview, (160u32, 90u32), true),
            (&overview, (320u32, 180u32), false),
            (&boundary, (320u32, 180u32), true),
            (&boundary, (160u32, 90u32), true),
            (&boundary, (160u32, 90u32), false),
            (&cusp, (160u32, 90u32), true),
            (&cusp, (320u32, 180u32), false),
            (&bulb, (160u32, 90u32), false),
        ] {
            let uniforms =
                super::Uniforms::from_params(render_size.0, render_size.1, *params, adaptive_aa, 0);
            let master_pipeline = fractal_pipeline(&master_shader, wgpu::TextureFormat::Rgba8Unorm);
            let new_pipeline = fractal_pipeline(&shader, wgpu::TextureFormat::Rgba8Unorm);
            let master_texture = render_fractal(
                &master_pipeline,
                &uniforms,
                render_size,
                wgpu::TextureFormat::Rgba8Unorm,
            );
            let new_texture = render_fractal(
                &new_pipeline,
                &uniforms,
                render_size,
                wgpu::TextureFormat::Rgba8Unorm,
            );
            let master_pixels = read_texture(&master_texture, render_size, 4);
            let new_pixels = read_texture(&new_texture, render_size, 4);
            let mismatch_count = master_pixels
                .iter()
                .zip(&new_pixels)
                .filter(|(a, b)| a != b)
                .count();
            eprintln!(
                "color-mode render_size={render_size:?} adaptive_aa={adaptive_aa}: {mismatch_count} bytes differ"
            );
            assert_eq!(
                master_pixels,
                new_pixels,
                "color-mode output differs from master at render_size={render_size:?}, adaptive_aa={adaptive_aa}"
            );
        }
    }
    #[test]
    fn wgsl_shaders_validate_without_a_gpu_adapter() {
        for shader in [super::SHADER, super::BLIT_SHADER] {
            let module = naga::front::wgsl::parse_str(shader).unwrap_or_else(|error| {
                panic!("WGSL parse error: {}", error.emit_to_string(shader))
            });
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .expect("WGSL validation failed");
        }
    }
}
