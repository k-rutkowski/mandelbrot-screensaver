#[cfg(feature = "gpu-deep-zoom-prototype")]
use std::sync::mpsc::Receiver;
use std::sync::mpsc::{self, Sender};
#[cfg(feature = "gpu-deep-zoom-prototype")]
use std::sync::{Arc, Condvar, Mutex};

use anyhow::{Context, Result, anyhow};

#[cfg(feature = "gpu-deep-zoom-prototype")]
use crate::keyframe::{
    KeyframeCachePlan, gpu_keyframe_transform, gpu_transform_contains_full_frame,
};

use crate::{
    keyframe::{
        KeyframePlan, keyframe_cache_capacity, keyframe_pair_at_progress, keyframe_render_size,
        pair_contains_full_frame, pair_covers, relative_center, uniform_keyframe_progresses,
    },
    mandelbrot::{
        CrtSettings, EscapeMap, FilmGrainSettings, MandelbrotParams, PixelStyle,
        ScreenDistortionSettings, apply_crt_bgra, apply_film_grain_bgra, apply_fxaa_bgra,
        apply_pixelation_bgra, apply_screen_distortion_bgra, cpu_render_workers,
        generate_mandelbrot_image_adaptive, scaled_dimensions, upscale_bgra_bilinear,
        upscale_bgra_bilinear_parallel,
    },
};

type Upscale = fn(&[u8], u32, u32, &mut [u8], u32, u32) -> Result<()>;

#[derive(Clone)]
pub(crate) struct RenderRequest {
    pub surface_id: u64,
    pub generation: u64,
    pub width: u32,
    pub height: u32,
    pub resolution_scale: f64,
    pub fxaa: bool,
    pub pixel_style: PixelStyle,
    pub film_grain: Option<FilmGrainSettings>,
    pub crt: Option<CrtSettings>,
    pub screen_distortion: Option<ScreenDistortionSettings>,
    pub distortion_time: f64,
    pub params: MandelbrotParams,
    pub keyframe_morph: Option<KeyframePlan>,
    pub cache_escape_map: bool,
}

pub(crate) struct RenderedFrame {
    pub surface_id: u64,
    pub generation: u64,
    pub width: u32,
    pub height: u32,
    pub keyframes_ready: usize,
    pub keyframe_fallback: bool,
    pub pixels: std::result::Result<FrameImage, String>,
}

pub(crate) enum FrameImage {
    Cpu(Vec<u8>),
    #[cfg(feature = "gpu-deep-zoom-prototype")]
    Gpu(DeepGpuFrame),
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
pub(crate) enum DeepGpuFrame {
    Direct(wgpu::Texture),
    Morph {
        lower: wgpu::Texture,
        upper: wgpu::Texture,
        lower_transform: [f32; 4],
        upper_transform: [f32; 4],
        interpolation: f32,
    },
}

type FramePixels = (FrameImage, (u32, u32));

struct Keyframe {
    params: MandelbrotParams,
    pixels: Vec<u8>,
}

struct KeyframeCache {
    generation: u64,
    segment_index: u64,
    render_size: (u32, u32),
    pixel_style: PixelStyle,
    keyframes: Vec<Keyframe>,
    progresses: Vec<f64>,
    coverage_safe: bool,
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
struct DeepGpuKeyframe {
    params: MandelbrotParams,
    texture: wgpu::Texture,
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
struct DeepGpuKeyframeCache {
    generation: u64,
    segment_index: u64,
    render_size: (u32, u32),
    pixel_style: PixelStyle,
    keyframes: Vec<DeepGpuKeyframe>,
    progresses: Vec<f64>,
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
struct DeepGpuCacheRequest {
    generation: u64,
    width: u32,
    height: u32,
    resolution_scale: f64,
    pixel_style: PixelStyle,
    plan: KeyframePlan,
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
struct DeepGpuCacheResult {
    generation: u64,
    segment_index: u64,
    cache: std::result::Result<Option<DeepGpuKeyframeCache>, String>,
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
#[derive(Default)]
pub(crate) struct DeepGpuWorkCoordinator {
    state: Mutex<DeepGpuWorkState>,
    wake: Condvar,
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
#[derive(Default)]
struct DeepGpuWorkState {
    active: bool,
    waiting_render_frames: usize,
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
struct DeepGpuWorkGuard<'a>(&'a DeepGpuWorkCoordinator);

#[cfg(feature = "gpu-deep-zoom-prototype")]
impl Drop for DeepGpuWorkGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.0.state.lock() {
            state.active = false;
            self.0.wake.notify_all();
        }
    }
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
impl DeepGpuWorkCoordinator {
    pub(crate) fn with_render<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        self.with_priority(true, work)
    }

    pub(crate) fn with_cache<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        self.with_priority(false, work)
    }

    fn with_priority<T>(&self, render: bool, work: impl FnOnce() -> Result<T>) -> Result<T> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow!("deep GPU work coordinator lock poisoned"))?;
        if render {
            state.waiting_render_frames = state.waiting_render_frames.saturating_add(1);
            self.wake.notify_all();
            while state.active {
                state = self
                    .wake
                    .wait(state)
                    .map_err(|_| anyhow!("deep GPU work coordinator lock poisoned"))?;
            }
            state.waiting_render_frames -= 1;
        } else {
            while state.active || state.waiting_render_frames > 0 {
                state = self
                    .wake
                    .wait(state)
                    .map_err(|_| anyhow!("deep GPU work coordinator lock poisoned"))?;
            }
        }
        state.active = true;
        drop(state);

        let guard = DeepGpuWorkGuard(self);
        let result = work();
        drop(guard);
        result
    }
}

pub(crate) fn spawn(
    surface_id: u64,
    results: Sender<RenderedFrame>,
) -> Result<Sender<RenderRequest>> {
    spawn_impl(
        surface_id,
        results,
        #[cfg(feature = "gpu-deep-zoom-prototype")]
        None,
        #[cfg(feature = "gpu-deep-zoom-prototype")]
        None,
    )
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
#[derive(Clone)]
pub(crate) struct DeepWorkerDevice {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
    pub work_coordinator: Arc<DeepGpuWorkCoordinator>,
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
fn spawn_deep_gpu_cache_worker(
    device: DeepWorkerDevice,
    options: crate::gpu_perturbation::GpuPerturbationOptions,
    work_coordinator: Arc<DeepGpuWorkCoordinator>,
) -> Result<(Sender<DeepGpuCacheRequest>, Receiver<DeepGpuCacheResult>)> {
    let (requests, receiver) = mpsc::channel::<DeepGpuCacheRequest>();
    let (results, result_receiver) = mpsc::channel::<DeepGpuCacheResult>();
    std::thread::Builder::new()
        .name("mandelbrot-deep-keyframes".into())
        .spawn(move || {
            let renderer = crate::gpu_perturbation::GpuPerturbationRenderer::from_device(
                device.device,
                device.queue,
                device.adapter_info,
                options,
            );
            while let Ok(request) = receiver.recv() {
                let cache = renderer
                    .as_ref()
                    .map_err(|error| format!("{error:#}"))
                    .and_then(|renderer| {
                        build_deep_gpu_keyframe_cache(&request, renderer, &work_coordinator)
                            .map_err(|error| format!("{error:#}"))
                    });
                if results
                    .send(DeepGpuCacheResult {
                        generation: request.generation,
                        segment_index: request.plan.segment_index,
                        cache,
                    })
                    .is_err()
                {
                    break;
                }
            }
        })
        .context("starting deep GPU keyframe cache worker")?;
    Ok((requests, result_receiver))
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
pub(crate) fn spawn_deep_zoom(
    surface_id: u64,
    results: Sender<RenderedFrame>,
    options: crate::gpu_perturbation::GpuPerturbationOptions,
) -> Result<Sender<RenderRequest>> {
    spawn_impl(surface_id, results, Some(options), None)
}

/// Deep worker that renders on the presentation device and returns internally
/// scaled textures or texture pairs for GPU upscaling and direct presentation.
#[cfg(feature = "gpu-deep-zoom-prototype")]
pub(crate) fn spawn_deep_zoom_on_device(
    surface_id: u64,
    results: Sender<RenderedFrame>,
    options: crate::gpu_perturbation::GpuPerturbationOptions,
    device: DeepWorkerDevice,
) -> Result<Sender<RenderRequest>> {
    spawn_impl(surface_id, results, Some(options), Some(device))
}

fn spawn_impl(
    surface_id: u64,
    results: Sender<RenderedFrame>,
    #[cfg(feature = "gpu-deep-zoom-prototype")] deep_zoom: Option<
        crate::gpu_perturbation::GpuPerturbationOptions,
    >,
    #[cfg(feature = "gpu-deep-zoom-prototype")] deep_device: Option<DeepWorkerDevice>,
) -> Result<Sender<RenderRequest>> {
    #[cfg(feature = "gpu-deep-zoom-prototype")]
    let deep_raw = deep_device.is_some();
    #[cfg(feature = "gpu-deep-zoom-prototype")]
    let deep_gpu_work_coordinator = deep_device
        .as_ref()
        .map(|device| Arc::clone(&device.work_coordinator));
    #[cfg(feature = "gpu-deep-zoom-prototype")]
    let deep_gpu_cache_worker = if deep_raw {
        match (deep_device.as_ref(), deep_zoom) {
            (Some(device), Some(options)) => {
                match spawn_deep_gpu_cache_worker(
                    device.clone(),
                    options,
                    Arc::clone(
                        deep_gpu_work_coordinator
                            .as_ref()
                            .expect("deep GPU work coordinator exists"),
                    ),
                ) {
                    Ok(worker) => Some(worker),
                    Err(error) => {
                        eprintln!(
                            "mandelbrot-screensaver: asynchronous deep keyframe preparation unavailable; using direct rendering: {error:#}"
                        );
                        None
                    }
                }
            }
            _ => None,
        }
    } else {
        None
    };
    let (requests, receiver) = mpsc::channel::<RenderRequest>();
    std::thread::Builder::new()
        .name(format!("mandelbrot-output-{surface_id}"))
        .spawn(move || {
            let mut cached_map: Option<EscapeMap> = None;
            let mut keyframe_cache: Option<KeyframeCache> = None;
            #[cfg(feature = "gpu-deep-zoom-prototype")]
            let mut deep_gpu_keyframe_cache: Option<DeepGpuKeyframeCache> = None;
            #[cfg(feature = "gpu-deep-zoom-prototype")]
            let mut deep_gpu_cache_pending: Option<(u64, u64)> = None;
            #[cfg(feature = "gpu-deep-zoom-prototype")]
            let mut deep_gpu_cache_failed_for: Option<(u64, u64)> = None;
            let mut keyframe_fallback_logged_for: Option<u64> = None;
            #[cfg(feature = "gpu-deep-zoom-prototype")]
            let mut deep_renderer: Option<
                crate::gpu_perturbation::GpuPerturbationRenderer,
            > = None;
            while let Ok(request) = receiver.recv() {
                #[cfg(feature = "gpu-deep-zoom-prototype")]
                if deep_raw && let Some((_, cache_results)) = &deep_gpu_cache_worker {
                    while let Ok(result) = cache_results.try_recv() {
                        if deep_gpu_cache_pending == Some((result.generation, result.segment_index))
                        {
                            deep_gpu_cache_pending = None;
                        }
                        let active_segment = request
                            .keyframe_morph
                            .as_ref()
                            .map(|plan| (request.generation, plan.segment_index));
                        if active_segment != Some((result.generation, result.segment_index)) {
                            continue;
                        }
                        match result.cache {
                            Ok(Some(cache)) => {
                                deep_gpu_keyframe_cache = Some(cache);
                                deep_gpu_cache_failed_for = None;
                            }
                            Ok(None) => {
                                deep_gpu_keyframe_cache = None;
                                deep_gpu_cache_failed_for = active_segment;
                            }
                            Err(error) => {
                                eprintln!(
                                    "mandelbrot-screensaver: deep GPU keyframe preparation failed for segment {}; using direct rendering: {error}",
                                    result.segment_index
                                );
                                deep_gpu_keyframe_cache = None;
                                deep_gpu_cache_failed_for = active_segment;
                            }
                        }
                    }
                }
                #[cfg(feature = "gpu-deep-zoom-prototype")]
                if deep_renderer.is_none()
                    && let Some(options) = deep_zoom
                {
                    let created = match deep_device.as_ref() {
                        Some(device) => {
                            crate::gpu_perturbation::GpuPerturbationRenderer::from_device(
                                device.device.clone(),
                                device.queue.clone(),
                                device.adapter_info.clone(),
                                options,
                            )
                        }
                        None => {
                            crate::gpu_perturbation::GpuPerturbationRenderer::new(options)
                        }
                    };
                    match created {
                        Ok(renderer) => deep_renderer = Some(renderer),
                        Err(error) => {
                            let _ = results.send(RenderedFrame {
                                surface_id: request.surface_id,
                                generation: request.generation,
                                width: request.width,
                                height: request.height,
                                keyframes_ready: 0,
                                keyframe_fallback: false,
                                pixels: Err(format!("{error:#}")),
                            });
                            break;
                        }
                    }
                }
                let keyframe_active = request.keyframe_morph.is_some();
                let keyframe_result = request.keyframe_morph.as_ref().map(|plan| {
                    #[cfg(feature = "gpu-deep-zoom-prototype")]
                    if deep_zoom.is_some() && deep_raw {
                        let key = (request.generation, plan.segment_index);
                        let cache_matches = deep_gpu_keyframe_cache
                            .as_ref()
                            .and_then(|cache| deep_gpu_cache_matches(cache, &request, plan).ok())
                            .unwrap_or(false);
                        if cache_matches {
                            render_deep_gpu_keyframe_morph_from_cache(
                                &request,
                                plan,
                                deep_gpu_keyframe_cache
                                    .as_ref()
                                    .expect("deep GPU cache was checked"),
                            )
                        } else {
                            deep_gpu_keyframe_cache = None;
                            if deep_gpu_cache_pending != Some(key)
                                && deep_gpu_cache_failed_for != Some(key)
                            {
                                let cache_request = DeepGpuCacheRequest {
                                    generation: request.generation,
                                    width: request.width,
                                    height: request.height,
                                    resolution_scale: request.resolution_scale,
                                    pixel_style: request.pixel_style,
                                    plan: plan.clone(),
                                };
                                if deep_gpu_cache_worker
                                    .as_ref()
                                    .is_some_and(|(sender, _)| sender.send(cache_request).is_ok())
                                {
                                    deep_gpu_cache_pending = Some(key);
                                } else {
                                    deep_gpu_cache_failed_for = Some(key);
                                }
                            }
                            Ok(None)
                        }
                    } else if deep_zoom.is_some() {
                        finish_keyframe_morph(
                            &request,
                            render_deep_keyframe_morph(
                                &request,
                                plan,
                                deep_renderer
                                    .as_ref()
                                    .expect("deep zoom renderer was created"),
                                &mut keyframe_cache,
                            ),
                        )
                    } else {
                        finish_keyframe_morph(
                            &request,
                            render_keyframe_morph(&request, plan, &mut keyframe_cache),
                        )
                    }
                    #[cfg(not(feature = "gpu-deep-zoom-prototype"))]
                    {
                        finish_keyframe_morph(
                            &request,
                            render_keyframe_morph(&request, plan, &mut keyframe_cache),
                        )
                    }
                });
                let (result, keyframe_fallback) = match keyframe_result {
                    Some(Ok(Some(frame))) => (Ok(frame), false),
                    Some(Ok(None)) => {
                        let segment = request
                            .keyframe_morph
                            .as_ref()
                            .map(|plan| plan.segment_index);
                        if keyframe_fallback_logged_for != segment {
                            eprintln!(
                                "mandelbrot-screensaver: output {surface_id} is rendering a segment {segment:?} frame directly because its cache or coverage guard is unavailable"
                            );
                            keyframe_fallback_logged_for = segment;
                        }
                        (
                            direct_render(
                                &request,
                                &mut cached_map,
                                #[cfg(feature = "gpu-deep-zoom-prototype")]
                                deep_zoom,
                                #[cfg(feature = "gpu-deep-zoom-prototype")]
                                &mut deep_renderer,
                                #[cfg(feature = "gpu-deep-zoom-prototype")]
                                deep_raw,
                                #[cfg(feature = "gpu-deep-zoom-prototype")]
                                deep_gpu_work_coordinator.as_deref(),
                            ),
                            true,
                        )
                    }
                    Some(Err(error)) => (Err(error), false),
                    None => (
                        direct_render(
                            &request,
                            &mut cached_map,
                            #[cfg(feature = "gpu-deep-zoom-prototype")]
                            deep_zoom,
                            #[cfg(feature = "gpu-deep-zoom-prototype")]
                            &mut deep_renderer,
                            #[cfg(feature = "gpu-deep-zoom-prototype")]
                            deep_raw,
                            #[cfg(feature = "gpu-deep-zoom-prototype")]
                            deep_gpu_work_coordinator.as_deref(),
                        ),
                        false,
                    ),
                };
                let keyframes_ready = if keyframe_active && !keyframe_fallback {
                    #[cfg(feature = "gpu-deep-zoom-prototype")]
                    if deep_raw {
                        deep_gpu_keyframe_cache.as_ref().map_or(0, |cache| cache.keyframes.len())
                    } else {
                        keyframe_cache.as_ref().map_or(0, |cache| cache.keyframes.len())
                    }
                    #[cfg(not(feature = "gpu-deep-zoom-prototype"))]
                    keyframe_cache
                        .as_ref()
                        .map_or(0, |keyframes| keyframes.keyframes.len())
                } else {
                    0
                };
                let (pixels, (frame_width, frame_height)) = match result {
                    Ok((pixels, size)) => (Ok(pixels), size),
                    Err(error) => (
                        Err(format!("{error:#}")),
                        (request.width, request.height),
                    ),
                };
                if results
                    .send(RenderedFrame {
                        surface_id: request.surface_id,
                        generation: request.generation,
                        width: frame_width,
                        height: frame_height,
                        keyframes_ready,
                        keyframe_fallback,
                        pixels,
                    })
                    .is_err()
                {
                    break;
                }
            }
        })
        .context("starting Mandelbrot render worker")?;
    Ok(requests)
}

#[allow(clippy::needless_borrow)]
fn direct_render(
    request: &RenderRequest,
    cached_map: &mut Option<EscapeMap>,
    #[cfg(feature = "gpu-deep-zoom-prototype")] deep_zoom: Option<
        crate::gpu_perturbation::GpuPerturbationOptions,
    >,
    #[cfg(feature = "gpu-deep-zoom-prototype")] deep_renderer: &mut Option<
        crate::gpu_perturbation::GpuPerturbationRenderer,
    >,
    #[cfg(feature = "gpu-deep-zoom-prototype")] deep_raw: bool,
    #[cfg(feature = "gpu-deep-zoom-prototype")] work_coordinator: Option<&DeepGpuWorkCoordinator>,
) -> Result<FramePixels> {
    #[cfg(feature = "gpu-deep-zoom-prototype")]
    {
        if deep_zoom.is_some() {
            let renderer = deep_renderer
                .as_ref()
                .expect("deep zoom renderer was initialized before rendering");
            if deep_raw {
                let size =
                    scaled_dimensions(request.width, request.height, request.resolution_scale)?;
                let texture = if let Some(coordinator) = work_coordinator {
                    renderer.generate_texture_for_render(
                        size.0,
                        size.1,
                        request.params,
                        coordinator,
                    )?
                } else {
                    renderer.generate_texture(size.0, size.1, request.params)?
                };
                return Ok((FrameImage::Gpu(DeepGpuFrame::Direct(texture)), size));
            }
            return render_deep_zoom(request, renderer)
                .map(|pixels| (FrameImage::Cpu(pixels), (request.width, request.height)));
        }
    }
    render(request, cached_map)
        .map(|pixels| (FrameImage::Cpu(pixels), (request.width, request.height)))
}

fn finish_keyframe_morph(
    request: &RenderRequest,
    result: Result<Option<Vec<u8>>>,
) -> Result<Option<FramePixels>> {
    result.map(|pixels| {
        pixels.map(|pixels| (FrameImage::Cpu(pixels), (request.width, request.height)))
    })
}

fn render(request: &RenderRequest, cached_map: &mut Option<EscapeMap>) -> Result<Vec<u8>> {
    let (rendered_pixels, render_width, render_height) =
        render_raw(request, request.params, cached_map)?;
    finish_render(
        request,
        rendered_pixels,
        render_width,
        render_height,
        upscale_bgra_for_cpu,
    )
}

fn render_raw(
    request: &RenderRequest,
    params: MandelbrotParams,
    cached_map: &mut Option<EscapeMap>,
) -> Result<(Vec<u8>, u32, u32)> {
    let render_size = scaled_dimensions(request.width, request.height, request.resolution_scale)?;
    render_raw_at_size(request, params, render_size, cached_map)
}

fn render_raw_at_size(
    request: &RenderRequest,
    params: MandelbrotParams,
    render_size: (u32, u32),
    cached_map: &mut Option<EscapeMap>,
) -> Result<(Vec<u8>, u32, u32)> {
    let (render_width, render_height) = render_size;
    let render_byte_count = usize::try_from(render_width)
        .ok()
        .and_then(|width| {
            usize::try_from(render_height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .and_then(|count| count.checked_mul(4))
        .ok_or_else(|| anyhow!("image dimensions are too large"))?;
    let mut rendered_pixels = vec![0; render_byte_count];
    let adaptive_aa = (render_width, render_height) != (request.width, request.height)
        && request.pixel_style.size == 1;

    if request.cache_escape_map {
        if cached_map
            .as_ref()
            .is_none_or(|map| !map.matches(render_width, render_height, params, adaptive_aa))
        {
            *cached_map = Some(EscapeMap::generate_with_adaptive_aa(
                render_width,
                render_height,
                params,
                adaptive_aa,
            )?);
        }
        cached_map
            .as_ref()
            .expect("escape map was created")
            .colorize(
                &mut rendered_pixels,
                params.color_scheme,
                params.palette_phase,
            )?;
    } else {
        *cached_map = None;
        generate_mandelbrot_image_adaptive(
            &mut rendered_pixels,
            render_width,
            render_height,
            params,
            adaptive_aa,
        )?;
    }
    Ok((rendered_pixels, render_width, render_height))
}

fn render_keyframe_morph(
    request: &RenderRequest,
    plan: &KeyframePlan,
    cache: &mut Option<KeyframeCache>,
) -> Result<Option<Vec<u8>>> {
    let render_size = keyframe_render_size(
        (request.width, request.height),
        request.resolution_scale,
        request.pixel_style,
    )?;
    let cache_matches = cache.as_ref().is_some_and(|keyframes| {
        keyframes.generation == request.generation
            && keyframes.segment_index == plan.segment_index
            && keyframes.render_size == render_size
            && keyframes.pixel_style == request.pixel_style
    });
    if !cache_matches {
        // Release a stale cache before building its replacement so the per-output
        // limit also bounds memory during resize/reconfiguration.
        *cache = None;
        let aspect = f64::from(render_size.1) / f64::from(render_size.0);
        let coverage_safe = plan.uses_coverage_safe_keyframes();
        let (frame_bytes, progresses, views) = if coverage_safe {
            let Some((frame_bytes, max_count)) = keyframe_cache_capacity(render_size, usize::MAX)?
            else {
                return Ok(None);
            };
            let Some((progresses, views)) = plan.coverage_safe_views(aspect, max_count)? else {
                return Ok(None);
            };
            (frame_bytes, progresses, views)
        } else {
            let Some((frame_bytes, keyframe_count)) =
                keyframe_cache_capacity(render_size, plan.requested_count())?
            else {
                return Ok(None);
            };
            let Some(views) = plan.covered_views(keyframe_count, aspect)? else {
                return Ok(None);
            };
            (
                frame_bytes,
                uniform_keyframe_progresses(keyframe_count),
                views,
            )
        };
        let keyframe_count = views.len();
        let started = std::time::Instant::now();
        let mut keyframes = Vec::with_capacity(keyframe_count);
        let mut cached_map = None;
        for params in views {
            let (pixels, _, _) = render_raw_at_size(request, params, render_size, &mut cached_map)?;
            keyframes.push(Keyframe { params, pixels });
        }
        if std::env::var_os("SSAVER_BENCHMARK").is_some() {
            eprintln!(
                "mandelbrot-screensaver: keyframe cache prepared segment={} frames={} size={}x{} bytes={} elapsed_ms={:.1}",
                plan.segment_index,
                keyframe_count,
                render_size.0,
                render_size.1,
                frame_bytes * keyframe_count,
                started.elapsed().as_secs_f64() * 1000.0,
            );
        }
        *cache = Some(KeyframeCache {
            generation: request.generation,
            segment_index: plan.segment_index,
            render_size,
            pixel_style: request.pixel_style,
            keyframes,
            progresses,
            coverage_safe,
        });
    }
    let Some(raw) = morph_cached_keyframes(
        cache.as_ref().expect("keyframe cache was populated"),
        request.params,
        plan.progress,
    ) else {
        return Ok(None);
    };
    finish_render(
        request,
        raw,
        render_size.0,
        render_size.1,
        upscale_bgra_for_cpu,
    )
    .map(Some)
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
fn deep_keyframe_views(
    plan: &KeyframePlan,
    render_size: (u32, u32),
    aspect: f64,
) -> Result<Option<KeyframeCachePlan>> {
    let Some((frame_bytes, max_count)) = keyframe_cache_capacity(render_size, usize::MAX)? else {
        return Ok(None);
    };
    Ok(plan
        .coverage_safe_views(aspect, max_count)?
        .map(|(progresses, views)| KeyframeCachePlan {
            frame_bytes,
            progresses,
            views,
        }))
}

/// A deep view's offset and scale in keyframe UV space. Compute the center
/// difference before converting to f32, so sub-ULP centers remain distinct.
#[cfg(feature = "gpu-deep-zoom-prototype")]
fn deep_keyframe_transform(
    current: MandelbrotParams,
    keyframe: MandelbrotParams,
    aspect: f64,
) -> [f32; 4] {
    gpu_keyframe_transform(current, keyframe, aspect)
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
fn build_deep_gpu_keyframe_cache(
    request: &DeepGpuCacheRequest,
    renderer: &crate::gpu_perturbation::GpuPerturbationRenderer,
    work_coordinator: &DeepGpuWorkCoordinator,
) -> Result<Option<DeepGpuKeyframeCache>> {
    let plan = &request.plan;
    let render_size = keyframe_render_size(
        (request.width, request.height),
        request.resolution_scale,
        request.pixel_style,
    )?;
    let aspect = f64::from(render_size.1) / f64::from(render_size.0);
    let Some(cache_plan) = deep_keyframe_views(plan, render_size, aspect)? else {
        return Ok(None);
    };
    let frame_bytes = cache_plan.frame_bytes;
    let progresses = cache_plan.progresses;
    let views = cache_plan.views;
    let keyframe_count = views.len();
    let started = std::time::Instant::now();
    let mut keyframes = Vec::with_capacity(keyframe_count);
    for params in views {
        let texture = renderer.generate_texture_for_cache(
            render_size.0,
            render_size.1,
            params,
            work_coordinator,
        )?;
        keyframes.push(DeepGpuKeyframe { params, texture });
    }
    if std::env::var_os("SSAVER_BENCHMARK").is_some() {
        eprintln!(
            "mandelbrot-screensaver: deep GPU texture keyframe cache prepared segment={} frames={} size={}x{} bytes={} elapsed_ms={:.1}",
            plan.segment_index,
            keyframe_count,
            render_size.0,
            render_size.1,
            frame_bytes * keyframe_count,
            started.elapsed().as_secs_f64() * 1000.0,
        );
    }
    Ok(Some(DeepGpuKeyframeCache {
        generation: request.generation,
        segment_index: plan.segment_index,
        render_size,
        pixel_style: request.pixel_style,
        keyframes,
        progresses,
    }))
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
fn deep_gpu_cache_matches(
    cache: &DeepGpuKeyframeCache,
    request: &RenderRequest,
    plan: &KeyframePlan,
) -> Result<bool> {
    let render_size = keyframe_render_size(
        (request.width, request.height),
        request.resolution_scale,
        request.pixel_style,
    )?;
    Ok(cache.generation == request.generation
        && cache.segment_index == plan.segment_index
        && cache.render_size == render_size
        && cache.pixel_style == request.pixel_style)
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
fn render_deep_gpu_keyframe_morph_from_cache(
    request: &RenderRequest,
    plan: &KeyframePlan,
    cache: &DeepGpuKeyframeCache,
) -> Result<Option<FramePixels>> {
    let render_size = cache.render_size;
    let aspect = f64::from(render_size.1) / f64::from(render_size.0);
    let Some(pair) = keyframe_pair_at_progress(plan.progress, &cache.progresses) else {
        return Ok(None);
    };
    let lower = &cache.keyframes[pair.lower];
    let upper = &cache.keyframes[pair.upper];
    let lower_transform = deep_keyframe_transform(request.params, lower.params, aspect);
    let upper_transform = deep_keyframe_transform(request.params, upper.params, aspect);
    if !pair_contains_full_frame(lower.params, upper.params, request.params, aspect)
        || !(gpu_transform_contains_full_frame(lower_transform)
            || gpu_transform_contains_full_frame(upper_transform))
    {
        return Ok(None);
    }
    Ok(Some((
        FrameImage::Gpu(DeepGpuFrame::Morph {
            lower: lower.texture.clone(),
            upper: upper.texture.clone(),
            lower_transform,
            upper_transform,
            interpolation: pair.interpolation,
        }),
        render_size,
    )))
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
#[cfg(test)]
fn render_deep_gpu_keyframe_morph(
    request: &RenderRequest,
    plan: &KeyframePlan,
    renderer: &crate::gpu_perturbation::GpuPerturbationRenderer,
    cache: &mut Option<DeepGpuKeyframeCache>,
) -> Result<Option<FramePixels>> {
    if !cache
        .as_ref()
        .is_some_and(|cache| deep_gpu_cache_matches(cache, request, plan).unwrap_or(false))
    {
        let work_coordinator = DeepGpuWorkCoordinator::default();
        let cache_request = DeepGpuCacheRequest {
            generation: request.generation,
            width: request.width,
            height: request.height,
            resolution_scale: request.resolution_scale,
            pixel_style: request.pixel_style,
            plan: plan.clone(),
        };
        *cache = build_deep_gpu_keyframe_cache(&cache_request, renderer, &work_coordinator)?;
    }
    let Some(cache) = cache.as_ref() else {
        return Ok(None);
    };
    render_deep_gpu_keyframe_morph_from_cache(request, plan, cache)
}

/// Render deep keyframes through the perturbation renderer so high/low centers
/// survive, then reproject the host pixels exactly like the shallow CPU path.
#[cfg(feature = "gpu-deep-zoom-prototype")]
fn render_deep_keyframe_morph(
    request: &RenderRequest,
    plan: &KeyframePlan,
    renderer: &crate::gpu_perturbation::GpuPerturbationRenderer,
    cache: &mut Option<KeyframeCache>,
) -> Result<Option<Vec<u8>>> {
    let render_size = keyframe_render_size(
        (request.width, request.height),
        request.resolution_scale,
        request.pixel_style,
    )?;
    let cache_matches = cache.as_ref().is_some_and(|keyframes| {
        keyframes.generation == request.generation
            && keyframes.segment_index == plan.segment_index
            && keyframes.render_size == render_size
            && keyframes.pixel_style == request.pixel_style
    });
    if !cache_matches {
        *cache = None;
        let aspect = f64::from(render_size.1) / f64::from(render_size.0);
        let Some(cache_plan) = deep_keyframe_views(plan, render_size, aspect)? else {
            return Ok(None);
        };
        let frame_bytes = cache_plan.frame_bytes;
        let progresses = cache_plan.progresses;
        let views = cache_plan.views;
        let keyframe_count = views.len();
        let started = std::time::Instant::now();
        let mut keyframes = Vec::with_capacity(keyframe_count);
        for params in views {
            let (pixels, _) = renderer.generate_image(render_size.0, render_size.1, params)?;
            keyframes.push(Keyframe { params, pixels });
        }
        if std::env::var_os("SSAVER_BENCHMARK").is_some() {
            eprintln!(
                "mandelbrot-screensaver: deep keyframe cache prepared segment={} frames={} size={}x{} bytes={} elapsed_ms={:.1}",
                plan.segment_index,
                keyframe_count,
                render_size.0,
                render_size.1,
                frame_bytes * keyframe_count,
                started.elapsed().as_secs_f64() * 1000.0,
            );
        }
        *cache = Some(KeyframeCache {
            generation: request.generation,
            segment_index: plan.segment_index,
            render_size,
            pixel_style: request.pixel_style,
            keyframes,
            progresses,
            coverage_safe: true,
        });
    }
    let Some(raw) = morph_cached_keyframes(
        cache.as_ref().expect("keyframe cache was populated"),
        request.params,
        plan.progress,
    ) else {
        return Ok(None);
    };
    finish_render(
        request,
        raw,
        render_size.0,
        render_size.1,
        upscale_bgra_bilinear_parallel,
    )
    .map(Some)
}

fn morph_cached_keyframes(
    cache: &KeyframeCache,
    params: MandelbrotParams,
    progress: f64,
) -> Option<Vec<u8>> {
    let workers = cpu_render_workers(
        cache.keyframes.first()?.pixels.len() / 4,
        cache.render_size.1,
    );
    morph_cached_keyframes_with_workers(cache, params, progress, workers)
}

fn morph_cached_keyframes_with_workers(
    cache: &KeyframeCache,
    params: MandelbrotParams,
    progress: f64,
    workers: usize,
) -> Option<Vec<u8>> {
    let pair = keyframe_pair_at_progress(progress, &cache.progresses)?;
    let (width, height) = cache.render_size;
    let aspect = f64::from(height) / f64::from(width);
    let lower = &cache.keyframes[pair.lower];
    let upper = &cache.keyframes[pair.upper];
    if cache.coverage_safe {
        if !pair_contains_full_frame(lower.params, upper.params, params, aspect) {
            return None;
        }
    } else if !pair_covers(lower.params, upper.params, params, aspect) {
        return None;
    }
    let interpolation = f64::from(pair.interpolation);
    let mut output = vec![0; lower.pixels.len()];
    let workers = workers.max(1).min(height as usize);
    let rows_per_worker = (height as usize).div_ceil(workers);
    let bytes_per_row = width as usize * 4;
    let render_rows = |rows: &mut [u8], first_y: usize| {
        for (local_y, row) in rows.chunks_exact_mut(bytes_per_row).enumerate() {
            let y = (first_y + local_y) as u32;
            let v = (f64::from(y) + 0.5) / f64::from(height);
            for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let u = (x as f64 + 0.5) / f64::from(width);
                let lower_sample = sample_keyframe(lower, params, u, v, aspect, width, height);
                let upper_sample = sample_keyframe(upper, params, u, v, aspect, width, height);
                let color = match (lower_sample, upper_sample) {
                    (Some(lower_color), Some(upper_color)) => {
                        let (u_upper, v_upper) = keyframe_uv(upper, params, u, v, aspect);
                        let edge_distance = u_upper
                            .min(v_upper)
                            .min(1.0 - u_upper)
                            .min(1.0 - v_upper)
                            .max(0.0);
                        let edge_fade = (edge_distance / 0.008).clamp(0.0, 1.0);
                        blend_colors(lower_color, upper_color, interpolation * edge_fade)
                    }
                    (Some(color), None) | (None, Some(color)) => color,
                    (None, None) => [0, 0, 0, 255],
                };
                pixel.copy_from_slice(&color);
            }
        }
    };
    if workers == 1 {
        render_rows(&mut output, 0);
    } else {
        std::thread::scope(|scope| {
            for (block, rows) in output
                .chunks_mut(rows_per_worker * bytes_per_row)
                .enumerate()
            {
                let render_rows = &render_rows;
                scope.spawn(move || render_rows(rows, block * rows_per_worker));
            }
        });
    }
    Some(output)
}

fn sample_keyframe(
    keyframe: &Keyframe,
    current: MandelbrotParams,
    u: f64,
    v: f64,
    aspect: f64,
    width: u32,
    height: u32,
) -> Option<[u8; 4]> {
    let (keyframe_u, keyframe_v) = keyframe_uv(keyframe, current, u, v, aspect);
    sample_bilinear(&keyframe.pixels, width, height, keyframe_u, keyframe_v)
}

fn keyframe_uv(
    keyframe: &Keyframe,
    current: MandelbrotParams,
    u: f64,
    v: f64,
    aspect: f64,
) -> (f64, f64) {
    let (offset_real, offset_imaginary) = relative_center(current, keyframe.params);
    let real = offset_real + (u - 0.5) * current.view_width;
    let imaginary = offset_imaginary + (0.5 - v) * current.view_width * aspect;
    (
        0.5 + real / keyframe.params.view_width,
        0.5 - imaginary / (keyframe.params.view_width * aspect),
    )
}

fn sample_bilinear(pixels: &[u8], width: u32, height: u32, u: f64, v: f64) -> Option<[u8; 4]> {
    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
        return None;
    }
    let width = width.max(1);
    let height = height.max(1);
    let x = (u * f64::from(width) - 0.5).clamp(0.0, f64::from(width - 1));
    let y = (v * f64::from(height) - 0.5).clamp(0.0, f64::from(height - 1));
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = x - f64::from(x0);
    let fy = y - f64::from(y0);
    let offsets = [
        ((y0 * width + x0) * 4) as usize,
        ((y0 * width + x1) * 4) as usize,
        ((y1 * width + x0) * 4) as usize,
        ((y1 * width + x1) * 4) as usize,
    ];
    let mut color = [0; 4];
    for (channel, out) in color.iter_mut().enumerate() {
        let top = f64::from(pixels[offsets[0] + channel]) * (1.0 - fx)
            + f64::from(pixels[offsets[1] + channel]) * fx;
        let bottom = f64::from(pixels[offsets[2] + channel]) * (1.0 - fx)
            + f64::from(pixels[offsets[3] + channel]) * fx;
        *out = (top * (1.0 - fy) + bottom * fy).round() as u8;
    }
    Some(color)
}

fn blend_colors(lower: [u8; 4], upper: [u8; 4], amount: f64) -> [u8; 4] {
    let mut result = [255; 4];
    for channel in 0..3 {
        result[channel] = (f64::from(lower[channel]) * (1.0 - amount)
            + f64::from(upper[channel]) * amount)
            .round() as u8;
    }
    result
}

fn upscale_bgra_for_cpu(
    source: &[u8],
    source_width: u32,
    source_height: u32,
    destination: &mut [u8],
    destination_width: u32,
    destination_height: u32,
) -> Result<()> {
    let pixels = (destination_width as usize).saturating_mul(destination_height as usize);
    let upscale = if cpu_render_workers(pixels, destination_height) > 1 {
        upscale_bgra_bilinear_parallel
    } else {
        upscale_bgra_bilinear
    };
    upscale(
        source,
        source_width,
        source_height,
        destination,
        destination_width,
        destination_height,
    )
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
fn render_deep_zoom(
    request: &RenderRequest,
    renderer: &crate::gpu_perturbation::GpuPerturbationRenderer,
) -> Result<Vec<u8>> {
    let started = std::time::Instant::now();
    let (render_width, render_height) =
        scaled_dimensions(request.width, request.height, request.resolution_scale)?;
    let (pixels, stats) = renderer.generate_image(render_width, render_height, request.params)?;
    let postprocess_started = std::time::Instant::now();
    let pixels = finish_render(
        request,
        pixels,
        render_width,
        render_height,
        upscale_bgra_bilinear_parallel,
    )?;
    let postprocess = postprocess_started.elapsed();
    if std::env::var_os("SSAVER_BENCHMARK").is_some() {
        eprintln!(
            "mandelbrot-screensaver: GPU deep-zoom frame {}x{} tiles={} setup_ms={:.1} reference_ms={:.1} reference_cached={} offsets_ms={:.1} elapsed_ms={:.1} postprocess_ms={:.1} total_ms={:.1} bla={} pilot_skipped={}/{} skipped={:?} cpu_repairs={}",
            render_width,
            render_height,
            stats.gpu_dispatches,
            stats.setup.as_secs_f64() * 1000.0,
            stats.reference_setup.as_secs_f64() * 1000.0,
            stats.reference_cache_hit,
            stats.offsets_setup.as_secs_f64() * 1000.0,
            stats.elapsed.as_secs_f64() * 1000.0,
            postprocess.as_secs_f64() * 1000.0,
            started.elapsed().as_secs_f64() * 1000.0,
            stats.bla_enabled,
            stats.bla_pilot_skipped,
            stats.bla_pilot_advanced,
            stats
                .diagnostics_collected
                .then_some(stats.skipped_iterations),
            stats.delta_range_rebases + stats.precision_rebases + stats.reference_limit_repairs,
        );
    }
    Ok(pixels)
}

/// Render one GPU deep-zoom frame, including the requested scaling and effects.
#[cfg(feature = "gpu-deep-zoom-prototype")]
pub fn render_deep_zoom_image(
    width: u32,
    height: u32,
    params: MandelbrotParams,
    effects: crate::mandelbrot::RenderOptions,
    options: crate::gpu_perturbation::GpuPerturbationOptions,
) -> Result<Vec<u8>> {
    scaled_dimensions(width, height, effects.resolution_scale)?;
    crate::mandelbrot::validate_pixel_style(effects.pixel_style)?;
    if let Some(settings) = effects.film_grain {
        settings.validate()?;
    }
    if let Some(settings) = effects.crt {
        settings.validate()?;
    }
    crate::mandelbrot::image_geometry(width, height, params)?;
    let renderer = crate::gpu_perturbation::GpuPerturbationRenderer::new(options)?;
    let request = RenderRequest {
        surface_id: 0,
        generation: 0,
        width,
        height,
        resolution_scale: effects.resolution_scale,
        fxaa: effects.fxaa,
        pixel_style: effects.pixel_style,
        film_grain: effects.film_grain,
        crt: effects.crt,
        screen_distortion: effects.screen_distortion,
        distortion_time: 0.0,
        params,
        keyframe_morph: None,
        cache_escape_map: false,
    };
    render_deep_zoom(&request, &renderer)
}

fn finish_render(
    request: &RenderRequest,
    rendered_pixels: Vec<u8>,
    render_width: u32,
    render_height: u32,
    upscale: Upscale,
) -> Result<Vec<u8>> {
    let mut pixels = if request.pixel_style.size > 1 {
        let output_byte_count = usize::try_from(request.width)
            .ok()
            .and_then(|width| {
                usize::try_from(request.height)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .and_then(|count| count.checked_mul(4))
            .ok_or_else(|| anyhow!("output dimensions are too large"))?;
        let mut pixels = vec![0; output_byte_count];
        apply_pixelation_bgra(
            &rendered_pixels,
            (render_width, render_height),
            &mut pixels,
            (request.width, request.height),
            request.pixel_style,
        )?;
        pixels
    } else if (render_width, render_height) == (request.width, request.height) {
        rendered_pixels
    } else {
        let output_byte_count = usize::try_from(request.width)
            .ok()
            .and_then(|width| {
                usize::try_from(request.height)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .and_then(|count| count.checked_mul(4))
            .ok_or_else(|| anyhow!("output dimensions are too large"))?;
        let mut pixels = vec![0; output_byte_count];
        upscale(
            &rendered_pixels,
            render_width,
            render_height,
            &mut pixels,
            request.width,
            request.height,
        )?;
        pixels
    };
    if let Some(settings) = request.screen_distortion {
        apply_screen_distortion_bgra(
            &mut pixels,
            request.width,
            request.height,
            settings,
            request.distortion_time,
        )?;
    }
    if request.fxaa {
        apply_fxaa_bgra(&mut pixels, request.width, request.height)?;
    }
    if let Some(settings) = request.crt {
        apply_crt_bgra(&mut pixels, request.width, request.height, settings)?;
    }
    if let Some(settings) = request.film_grain {
        apply_film_grain_bgra(&mut pixels, request.width, request.height, settings)?;
    }
    Ok(pixels)
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "gpu-deep-zoom-prototype")]
    use std::{sync::Arc, thread};
    use std::{sync::mpsc, time::Duration};

    #[cfg(feature = "gpu-deep-zoom-prototype")]
    use super::DeepGpuWorkCoordinator;
    use super::{KeyframeCache, RenderRequest, finish_render, render, render_keyframe_morph};
    use crate::animation::AnimationConfig;
    use crate::keyframe::{KEYFRAME_PLAN_COUNT, KeyframePlan, keyframe_pair_at};
    use crate::mandelbrot::{
        ColorScheme, CrtSettings, EscapeMap, MandelbrotParams, PixelStyle,
        ScreenDistortionSettings, generate_mandelbrot_image,
    };
    use crate::traversal::{WaypointCandidate, WaypointSample, WaypointSegment};

    #[cfg(feature = "gpu-deep-zoom-prototype")]
    #[test]
    fn waiting_direct_frames_take_priority_over_deep_cache_work() {
        let coordinator = Arc::new(DeepGpuWorkCoordinator::default());
        let (cache_started, cache_started_rx) = mpsc::channel();
        let (release_cache, release_cache_rx) = mpsc::channel();
        let order = Arc::new(std::sync::Mutex::new(Vec::new()));

        let cache_coordinator = Arc::clone(&coordinator);
        let cache_order = Arc::clone(&order);
        let cache_thread = thread::spawn(move || {
            cache_coordinator
                .with_cache(|| {
                    cache_started.send(()).unwrap();
                    release_cache_rx.recv().unwrap();
                    cache_order.lock().unwrap().push("cache-first");
                    Ok(())
                })
                .unwrap();
            cache_coordinator
                .with_cache(|| {
                    cache_order.lock().unwrap().push("cache-next");
                    Ok(())
                })
                .unwrap();
        });
        cache_started_rx.recv().unwrap();

        let render_coordinator = Arc::clone(&coordinator);
        let render_order = Arc::clone(&order);
        let render_thread = thread::spawn(move || {
            render_coordinator
                .with_render(|| {
                    render_order.lock().unwrap().push("render");
                    Ok(())
                })
                .unwrap();
        });
        let mut state = coordinator.state.lock().unwrap();
        while state.waiting_render_frames == 0 {
            state = coordinator.wake.wait(state).unwrap();
        }
        drop(state);
        release_cache.send(()).unwrap();

        cache_thread.join().unwrap();
        render_thread.join().unwrap();
        assert_eq!(
            *order.lock().unwrap(),
            ["cache-first", "render", "cache-next"]
        );
    }

    #[test]
    #[ignore = "manual CPU keyframe reprojection benchmark"]
    fn cpu_keyframe_reprojection_benchmark() {
        use std::{hint::black_box, time::Instant};

        let (width, height) = (1280, 720);
        let params = MandelbrotParams::default();
        let mut pixels = vec![0; width as usize * height as usize * 4];
        generate_mandelbrot_image(&mut pixels, width, height, params).unwrap();
        let cache = KeyframeCache {
            generation: 1,
            segment_index: 0,
            render_size: (width, height),
            pixel_style: PixelStyle::default(),
            keyframes: vec![
                super::Keyframe {
                    params,
                    pixels: pixels.clone(),
                },
                super::Keyframe { params, pixels },
            ],
            progresses: vec![0.0, 1.0],
            coverage_safe: false,
        };
        let expected = super::morph_cached_keyframes_with_workers(&cache, params, 0.5, 1).unwrap();
        for workers in [1, 8] {
            let mut times = Vec::new();
            for _ in 0..7 {
                let start = Instant::now();
                let output = super::morph_cached_keyframes_with_workers(
                    black_box(&cache),
                    black_box(params),
                    0.5,
                    workers,
                )
                .unwrap();
                times.push(start.elapsed().as_secs_f64() * 1000.0);
                assert_eq!(output, expected);
                black_box(output);
            }
            times.sort_by(f64::total_cmp);
            println!(
                "cpu-morph-bench size={width}x{height} workers={workers} frames={} min_ms={:.3} median_ms={:.3} max_ms={:.3} exact=true",
                times.len(),
                times[0],
                times[times.len() / 2],
                times[times.len() - 1]
            );
        }
    }

    #[test]
    fn parallel_keyframe_reprojection_matches_serial() {
        let params = MandelbrotParams::default();
        for (width, height) in [(1, 1), (5, 3), (64, 48), (301, 251)] {
            let frame_len = width as usize * height as usize * 4;
            let lower = (0..frame_len)
                .map(|i| (i.wrapping_mul(17) % 256) as u8)
                .collect();
            let upper = (0..frame_len)
                .map(|i| (i.wrapping_mul(31) % 256) as u8)
                .collect();
            let cache = KeyframeCache {
                generation: 1,
                segment_index: 0,
                render_size: (width, height),
                pixel_style: PixelStyle::default(),
                keyframes: vec![
                    super::Keyframe {
                        params: MandelbrotParams {
                            view_width: params.view_width * 1.08,
                            center_real: params.center_real - 0.02,
                            ..params
                        },
                        pixels: lower,
                    },
                    super::Keyframe {
                        params: MandelbrotParams {
                            view_width: params.view_width * 1.08,
                            center_real: params.center_real + 0.02,
                            ..params
                        },
                        pixels: upper,
                    },
                ],
                progresses: vec![0.0, 1.0],
                coverage_safe: false,
            };
            for progress in [0.0, 0.25, 0.5, 0.75, 1.0] {
                let serial =
                    super::morph_cached_keyframes_with_workers(&cache, params, progress, 1);
                let parallel =
                    super::morph_cached_keyframes_with_workers(&cache, params, progress, 8);
                assert!(serial.is_some(), "size={width}x{height}");
                assert_eq!(
                    parallel, serial,
                    "size={width}x{height} progress={progress}"
                );
            }
        }
    }

    #[cfg(feature = "gpu-deep-zoom-prototype")]
    #[test]
    fn deep_gpu_reprojection_preserves_sub_ulp_center_offsets() {
        let keyframe = super::Keyframe {
            params: MandelbrotParams {
                center_real: -0.75,
                center_imaginary: 0.125,
                center_real_low: -1.0e-18,
                center_imaginary_low: 2.0e-18,
                view_width: 1.0e-16,
                ..MandelbrotParams::default()
            },
            pixels: vec![],
        };
        let current = MandelbrotParams {
            center_real_low: 1.0e-18,
            center_imaginary_low: -1.0e-18,
            view_width: 0.8e-16,
            ..keyframe.params
        };
        let aspect = 9.0 / 16.0;
        let transform = super::deep_keyframe_transform(current, keyframe.params, aspect);
        assert_ne!(transform[0], 0.0);
        assert_ne!(transform[1], 0.0);
        for (u, v) in [(0.0, 0.0), (0.25, 0.8), (0.5, 0.5), (1.0, 1.0)] {
            let expected = super::keyframe_uv(&keyframe, current, u, v, aspect);
            let actual_u = 0.5 + transform[0] + (u as f32 - 0.5) * transform[2];
            let actual_v = 0.5 + transform[1] + (v as f32 - 0.5) * transform[2];
            assert!((f64::from(actual_u) - expected.0).abs() < 1.0e-6);
            assert!((f64::from(actual_v) - expected.1).abs() < 1.0e-6);
        }
    }

    #[cfg(feature = "gpu-deep-zoom-prototype")]
    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn deep_gpu_keyframes_reuse_invalidate_and_fall_back() {
        use super::{DeepGpuFrame, FrameImage, render_deep_gpu_keyframe_morph};
        let renderer = crate::gpu_perturbation::GpuPerturbationRenderer::new(
            crate::gpu_perturbation::GpuPerturbationOptions {
                high_performance: true,
                compact_output: true,
                ..Default::default()
            },
        )
        .unwrap();
        let plan = plan_for(&test_segment(-0.5, 0.2), 3, 0.0);
        // Production live views carry no keyframe margin while cached keyframes
        // do (wayland.rs samples to_params_for_mode directly). Requesting the
        // margin-ed view verbatim would make the request identical to keyframe
        // 0, yielding an exact identity transform that the f32 containment
        // guard rejects by design; strip the margin to mirror a live frame.
        let mut params = plan.views(KEYFRAME_PLAN_COUNT).unwrap()[0];
        params.view_width /= 1.0 + crate::keyframe::KEYFRAME_VIEW_MARGIN;
        let mut request = morph_request(32, 24, PixelStyle::default(), params, plan);
        let mut cache = None;
        let frame = render_deep_gpu_keyframe_morph(
            &request,
            request.keyframe_morph.as_ref().unwrap(),
            &renderer,
            &mut cache,
        )
        .unwrap()
        .expect("a small covered segment should fit");
        assert!(matches!(
            frame.0,
            FrameImage::Gpu(DeepGpuFrame::Morph { .. })
        ));
        assert_eq!(frame.1, (32, 24));
        let cached_texture = cache.as_ref().unwrap().keyframes[0].texture.clone();
        render_deep_gpu_keyframe_morph(
            &request,
            request.keyframe_morph.as_ref().unwrap(),
            &renderer,
            &mut cache,
        )
        .unwrap()
        .unwrap();
        assert_eq!(cached_texture, cache.as_ref().unwrap().keyframes[0].texture);
        request.generation += 1;
        render_deep_gpu_keyframe_morph(
            &request,
            request.keyframe_morph.as_ref().unwrap(),
            &renderer,
            &mut cache,
        )
        .unwrap()
        .unwrap();
        assert_eq!(cache.as_ref().unwrap().generation, request.generation);
        assert_ne!(cached_texture, cache.as_ref().unwrap().keyframes[0].texture);
        request.params.center_real = 50.0;
        assert!(
            render_deep_gpu_keyframe_morph(
                &request,
                request.keyframe_morph.as_ref().unwrap(),
                &renderer,
                &mut cache,
            )
            .unwrap()
            .is_none()
        );
        request.width = 20_000;
        request.height = 20_000;
        request.generation += 1;
        assert!(
            render_deep_gpu_keyframe_morph(
                &request,
                request.keyframe_morph.as_ref().unwrap(),
                &renderer,
                &mut cache,
            )
            .unwrap()
            .is_none()
        );
        assert!(cache.is_none());
    }

    #[test]
    fn cpu_upscaler_preserves_pixels_and_extra_buffer_bytes() {
        for (sw, sh, dw, dh) in [(3, 5, 23, 17), (159, 97, 301, 251)] {
            let source: Vec<u8> = (0..sw * sh * 4).map(|i| (i * 13 % 256) as u8).collect();
            let size = (dw * dh * 4) as usize;
            let mut expected = vec![0xA5; size + 13];
            let mut actual = expected.clone();
            crate::mandelbrot::upscale_bgra_bilinear(&source, sw, sh, &mut expected, dw, dh)
                .unwrap();
            super::upscale_bgra_for_cpu(&source, sw, sh, &mut actual, dw, dh).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(&actual[size..], &[0xA5; 13]);
        }
    }

    #[test]
    fn crt_is_applied_by_the_deep_zoom_postprocess_path() {
        let request = RenderRequest {
            surface_id: 1,
            generation: 1,
            width: 8,
            height: 8,
            resolution_scale: 1.0,
            fxaa: false,
            pixel_style: PixelStyle::default(),
            film_grain: None,
            crt: Some(CrtSettings {
                scanlines: 0.5,
                vignette: 0.0,
            }),
            screen_distortion: None,
            distortion_time: 0.0,
            params: MandelbrotParams::default(),
            keyframe_morph: None,
            cache_escape_map: false,
        };
        let source = [200, 200, 200, 255].repeat(8 * 8);
        let pixels = finish_render(
            &request,
            source,
            8,
            8,
            crate::mandelbrot::upscale_bgra_bilinear,
        )
        .unwrap();

        assert_eq!(&pixels[0..4], &[200, 200, 200, 255]);
        assert_eq!(&pixels[8 * 4..8 * 4 + 4], &[100, 100, 100, 255]);
    }

    #[test]
    fn screen_distortion_is_applied_by_the_deep_zoom_postprocess_path() {
        let request = RenderRequest {
            surface_id: 1,
            generation: 1,
            width: 64,
            height: 48,
            resolution_scale: 1.0,
            fxaa: false,
            pixel_style: PixelStyle::default(),
            film_grain: None,
            crt: None,
            screen_distortion: Some(ScreenDistortionSettings {
                strength: 0.8,
                random_seed: 42,
            }),
            distortion_time: 1.25,
            params: MandelbrotParams::default(),
            keyframe_morph: None,
            cache_escape_map: false,
        };
        let source = (0..48)
            .flat_map(|y| {
                (0..64).flat_map(move |x| {
                    [
                        (x * 7 + y * 3) as u8,
                        (x * 2 + y * 11) as u8,
                        (x * 13 + y * 5) as u8,
                        255,
                    ]
                })
            })
            .collect::<Vec<_>>();
        let pixels = finish_render(
            &request,
            source.clone(),
            64,
            48,
            crate::mandelbrot::upscale_bgra_bilinear,
        )
        .unwrap();
        assert_ne!(pixels, source);
        assert!(
            pixels
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel[3] == 255)
        );
    }

    #[test]
    fn cached_escape_map_recolors_without_changing_geometry() {
        let params = MandelbrotParams::default();
        let mut map = Some(EscapeMap::generate(64, 48, params).unwrap());
        let request = RenderRequest {
            surface_id: 1,
            generation: 1,
            width: 64,
            height: 48,
            resolution_scale: 1.0,
            fxaa: false,
            pixel_style: PixelStyle::default(),
            film_grain: None,
            crt: None,
            screen_distortion: None,
            distortion_time: 0.0,
            params: MandelbrotParams {
                color_scheme: ColorScheme::Fire,
                palette_phase: 0.2,
                ..params
            },
            keyframe_morph: None,
            cache_escape_map: true,
        };
        let cached = render(&request, &mut map).unwrap();
        let animated_params = request.params;
        let still = render(&RenderRequest { params, ..request }, &mut map).unwrap();
        let mut direct = vec![0; cached.len()];
        generate_mandelbrot_image(&mut direct, 64, 48, animated_params).unwrap();
        assert_eq!(cached, direct);
        assert_ne!(cached, still);
    }

    #[test]
    fn cached_adaptive_samples_recolor_like_direct_rendering() {
        let params = MandelbrotParams {
            color_scheme: ColorScheme::Fire,
            ..MandelbrotParams::default()
        };
        let request = RenderRequest {
            surface_id: 1,
            generation: 1,
            width: 64,
            height: 48,
            resolution_scale: 0.5,
            fxaa: false,
            pixel_style: PixelStyle::default(),
            film_grain: None,
            crt: None,
            screen_distortion: None,
            distortion_time: 0.0,
            params,
            keyframe_morph: None,
            cache_escape_map: true,
        };
        let mut cached_map = None;
        let first = render(&request, &mut cached_map).unwrap();

        let animated_params = RenderRequest {
            params: MandelbrotParams {
                palette_phase: 0.2,
                ..params
            },
            ..request
        };
        let cached = render(&animated_params, &mut cached_map).unwrap();
        let mut direct_map = None;
        let direct = render(
            &RenderRequest {
                cache_escape_map: false,
                ..animated_params
            },
            &mut direct_map,
        )
        .unwrap();

        assert_ne!(first, cached);
        assert_eq!(cached, direct);
    }

    #[test]
    fn fxaa_is_applied_to_the_presented_cpu_frame_when_enabled() {
        let request = RenderRequest {
            surface_id: 1,
            generation: 1,
            width: 64,
            height: 48,
            resolution_scale: 0.5,
            fxaa: false,
            pixel_style: PixelStyle::default(),
            film_grain: None,
            crt: None,
            screen_distortion: None,
            distortion_time: 0.0,
            params: MandelbrotParams::default(),
            keyframe_morph: None,
            cache_escape_map: true,
        };
        let mut cached_map = None;
        let plain = render(&request, &mut cached_map).unwrap();
        let filtered = render(
            &RenderRequest {
                fxaa: true,
                ..request
            },
            &mut cached_map,
        )
        .unwrap();
        assert_ne!(plain, filtered);
    }

    #[test]
    fn pixelated_frames_recolor_from_cached_escape_map_without_adaptive_aa() {
        let request = RenderRequest {
            surface_id: 1,
            generation: 1,
            width: 64,
            height: 48,
            resolution_scale: 0.5,
            fxaa: false,
            pixel_style: PixelStyle {
                size: 4,
                rounded: false,
            },
            film_grain: None,
            crt: None,
            screen_distortion: None,
            distortion_time: 0.0,
            params: MandelbrotParams::default(),
            keyframe_morph: None,
            cache_escape_map: true,
        };
        let mut cached_map = None;
        let pixels = render(&request, &mut cached_map).unwrap();
        assert!(
            cached_map
                .as_ref()
                .unwrap()
                .matches(32, 24, request.params, false)
        );
        let palette_pixels = render(
            &RenderRequest {
                params: MandelbrotParams {
                    palette_phase: 0.3,
                    ..request.params
                },
                ..request
            },
            &mut cached_map,
        )
        .unwrap();
        assert_ne!(pixels, palette_pixels);
    }

    #[test]
    fn background_worker_returns_a_rendered_frame() {
        let (results_tx, results_rx) = mpsc::channel();
        let requests = super::spawn(7, results_tx).unwrap();
        requests
            .send(RenderRequest {
                surface_id: 7,
                generation: 3,
                width: 32,
                height: 24,
                resolution_scale: 0.5,
                fxaa: false,
                pixel_style: PixelStyle::default(),
                film_grain: None,
                crt: None,
                screen_distortion: None,
                distortion_time: 0.0,
                params: MandelbrotParams::default(),
                keyframe_morph: None,
                cache_escape_map: true,
            })
            .unwrap();
        let rendered = results_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(rendered.surface_id, 7);
        assert_eq!(rendered.generation, 3);
        assert_eq!((rendered.width, rendered.height), (32, 24));
        assert!(!rendered.keyframe_fallback);
        let pixels = match rendered.pixels.unwrap() {
            super::FrameImage::Cpu(pixels) => pixels,
            #[cfg(feature = "gpu-deep-zoom-prototype")]
            super::FrameImage::Gpu(_) => panic!("CPU worker returned a GPU texture"),
        };
        assert_eq!(pixels.len(), 32 * 24 * 4);
    }

    fn test_segment(start_real: f64, target_real: f64) -> WaypointSegment {
        WaypointSegment::new(
            WaypointCandidate {
                center_real: start_real,
                depth: 1.0,
                ..WaypointCandidate::default()
            },
            WaypointCandidate {
                center_real: target_real,
                center_imaginary: 0.1,
                depth: 4.0,
                ..WaypointCandidate::default()
            },
        )
        .unwrap()
    }

    fn plan_for(segment: &WaypointSegment, segment_index: u64, progress: f64) -> KeyframePlan {
        let sample = WaypointSample {
            waypoint: segment.sample(progress).unwrap(),
            segment_index,
            segment_progress: progress,
            segment_duration: Duration::from_secs(10),
            segment: segment.clone(),
        };
        KeyframePlan::from_waypoint_sample(
            &sample,
            MandelbrotParams::default(),
            AnimationConfig {
                zoom_speed: 1.0,
                ..AnimationConfig::default()
            },
            Duration::ZERO,
            KEYFRAME_PLAN_COUNT,
        )
        .unwrap()
    }

    fn morph_request(
        width: u32,
        height: u32,
        pixel_style: PixelStyle,
        params: MandelbrotParams,
        plan: KeyframePlan,
    ) -> RenderRequest {
        RenderRequest {
            surface_id: 1,
            generation: 1,
            width,
            height,
            resolution_scale: 1.0,
            fxaa: false,
            pixel_style,
            film_grain: None,
            crt: None,
            screen_distortion: None,
            distortion_time: 0.0,
            params,
            keyframe_morph: Some(plan),
            cache_escape_map: false,
        }
    }

    #[test]
    fn keyframe_morph_reports_when_a_cache_cannot_fit() {
        let segment = test_segment(-0.5, 0.2);
        let plan = plan_for(&segment, 0, 0.0);
        let request = morph_request(
            20_000,
            20_000,
            PixelStyle::default(),
            MandelbrotParams::default(),
            plan,
        );
        let mut cache = None;

        assert!(
            render_keyframe_morph(
                &request,
                request.keyframe_morph.as_ref().unwrap(),
                &mut cache
            )
            .unwrap()
            .is_none()
        );
        assert!(cache.is_none());
    }

    #[test]
    fn organic_shallow_route_builds_a_coverage_safe_cpu_cache() {
        use crate::animation::AnimationMode;
        use crate::traversal::organic::OrganicRoute;

        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let mut route = OrganicRoute::new(42, AnimationMode::Shallow, start, 0.75).unwrap();
        let sample = route.sample_context(Duration::from_secs(1)).unwrap();
        let animation = AnimationConfig {
            zoom_speed: 1.0,
            ..AnimationConfig::default()
        };
        let params = sample
            .waypoint
            .to_params_for_mode(MandelbrotParams::default(), 0.0, AnimationMode::Shallow)
            .unwrap();
        let plan = KeyframePlan::from_waypoint_sample(
            &sample,
            MandelbrotParams::default(),
            animation,
            Duration::ZERO,
            5,
        )
        .unwrap();
        let request = morph_request(32, 24, PixelStyle::default(), params, plan);
        let mut cache = None;
        let frame = render_keyframe_morph(
            &request,
            request.keyframe_morph.as_ref().unwrap(),
            &mut cache,
        )
        .unwrap()
        .expect("organic cache covers this frame");
        let cache = cache.unwrap();
        assert!(cache.coverage_safe);
        assert!(cache.keyframes.len() >= 5);
        assert_eq!(frame.len(), 32 * 24 * 4);
    }

    #[test]
    fn keyframe_morph_matches_pre_rendered_frames_at_keyframe_progress() {
        let segment = test_segment(-0.5, 0.2);
        let mut cache: Option<KeyframeCache> = None;

        for (index, progress) in [0.0, 0.5, 1.0].into_iter().enumerate() {
            let plan = plan_for(&segment, 0, progress);
            let views = plan.views(KEYFRAME_PLAN_COUNT).unwrap();
            let keyframe_index = (index * (KEYFRAME_PLAN_COUNT - 1)) / 2;
            let request = morph_request(32, 24, PixelStyle::default(), views[keyframe_index], plan);
            let image = render_keyframe_morph(
                &request,
                request.keyframe_morph.as_ref().unwrap(),
                &mut cache,
            )
            .unwrap()
            .expect("cache should fit on a small output");
            assert_eq!(
                image,
                cache.as_ref().unwrap().keyframes[keyframe_index].pixels
            );
        }

        let plan = plan_for(&segment, 0, 0.375);
        let pair = keyframe_pair_at(0.375, KEYFRAME_PLAN_COUNT).unwrap();
        assert_eq!((pair.lower, pair.upper), (3, 4));
        let views = plan.views(KEYFRAME_PLAN_COUNT).unwrap();
        let request = morph_request(32, 24, PixelStyle::default(), views[3], plan);
        let image = render_keyframe_morph(
            &request,
            request.keyframe_morph.as_ref().unwrap(),
            &mut cache,
        )
        .unwrap()
        .expect("intermediate progress should morph the same cache");
        assert_eq!(image.len(), 32 * 24 * 4);
        assert!(image.iter().any(|channel| *channel != 0));
    }

    #[test]
    fn keyframe_morph_rebuilds_for_a_new_segment() {
        let first = plan_for(&test_segment(-0.5, 0.2), 3, 0.0);
        let request = morph_request(
            32,
            24,
            PixelStyle::default(),
            MandelbrotParams::default(),
            first,
        );
        let mut cache: Option<KeyframeCache> = None;
        render_keyframe_morph(
            &request,
            request.keyframe_morph.as_ref().unwrap(),
            &mut cache,
        )
        .unwrap()
        .expect("first segment should fit");
        assert_eq!(cache.as_ref().unwrap().segment_index, 3);
        let first_pixels = cache.as_ref().unwrap().keyframes[0].pixels.clone();

        let second = plan_for(&test_segment(0.1, 0.4), 4, 0.0);
        let second_start = second.views(KEYFRAME_PLAN_COUNT).unwrap()[0];
        let request = morph_request(32, 24, PixelStyle::default(), second_start, second);
        render_keyframe_morph(
            &request,
            request.keyframe_morph.as_ref().unwrap(),
            &mut cache,
        )
        .unwrap()
        .expect("second segment should fit");
        assert_eq!(cache.as_ref().unwrap().segment_index, 4);
        assert_ne!(cache.as_ref().unwrap().keyframes[0].pixels, first_pixels);
    }

    #[test]
    fn keyframe_morph_falls_back_when_no_pair_view_covers_the_frame() {
        let plan = plan_for(&test_segment(-0.5, 0.2), 0, 0.0);
        let request = morph_request(
            32,
            24,
            PixelStyle::default(),
            MandelbrotParams {
                center_real: 50.0,
                ..MandelbrotParams::default()
            },
            plan,
        );
        let mut cache = None;
        assert!(
            render_keyframe_morph(
                &request,
                request.keyframe_morph.as_ref().unwrap(),
                &mut cache
            )
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn retro_keyframe_morph_renders_one_source_sample_per_block() {
        let plan = plan_for(&test_segment(-0.5, 0.2), 0, 0.0);
        let request = morph_request(
            96,
            72,
            PixelStyle {
                size: 12,
                rounded: false,
            },
            MandelbrotParams::default(),
            plan,
        );
        let mut cache: Option<KeyframeCache> = None;
        let image = render_keyframe_morph(
            &request,
            request.keyframe_morph.as_ref().unwrap(),
            &mut cache,
        )
        .unwrap()
        .expect("cache should fit on a small output");

        assert_eq!(image.len(), 96 * 72 * 4);
        assert_eq!(cache.as_ref().unwrap().render_size, (8, 6));
    }
    #[cfg(feature = "gpu-deep-zoom-prototype")]
    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn deep_zoom_worker_returns_scaled_gpu_frame_for_wayland_presentation() {
        let (results_tx, results_rx) = mpsc::channel();
        let requests = super::spawn_deep_zoom(
            7,
            results_tx,
            crate::gpu_perturbation::GpuPerturbationOptions {
                high_performance: true,
                profile: false,
                enable_bla: true,
                auto_bla: false,
                compact_output: true,
                scaled_f32: false,
            },
        )
        .unwrap();
        requests
            .send(RenderRequest {
                surface_id: 7,
                generation: 3,
                width: 64,
                height: 48,
                resolution_scale: 0.5,
                fxaa: false,
                pixel_style: PixelStyle::default(),
                film_grain: None,
                crt: None,
                screen_distortion: None,
                distortion_time: 0.0,
                params: MandelbrotParams {
                    center_real: 0.0,
                    center_imaginary: 1.0,
                    view_width: 3.5 / 1.0e12,
                    max_iterations: 1404,
                    ..MandelbrotParams::default()
                },
                keyframe_morph: None,
                cache_escape_map: false,
            })
            .unwrap();
        let rendered = results_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!((rendered.surface_id, rendered.generation), (7, 3));
        let super::FrameImage::Cpu(pixels) = rendered.pixels.unwrap() else {
            panic!("shared-memory worker returned a GPU texture");
        };
        assert_eq!(pixels.len(), 64 * 48 * 4);
        assert!(
            pixels
                .as_chunks::<4>()
                .0
                .iter()
                .any(|pixel| pixel[..3] != [0, 0, 0])
        );
    }

    #[cfg(feature = "gpu-deep-zoom-prototype")]
    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn deep_zoom_public_image_preserves_raw_gpu_output() {
        let params = MandelbrotParams {
            center_real: 0.0,
            center_imaginary: 1.0,
            view_width: 3.5 / 1.0e16,
            max_iterations: 1829,
            ..Default::default()
        };
        let options = crate::gpu_perturbation::GpuPerturbationOptions {
            high_performance: true,
            auto_bla: true,
            compact_output: true,
            ..Default::default()
        };
        let (raw, _) =
            crate::gpu_perturbation::generate_image_with_options(64, 36, params, options).unwrap();
        let image = super::render_deep_zoom_image(
            64,
            36,
            params,
            crate::mandelbrot::RenderOptions::default(),
            options,
        )
        .unwrap();
        assert_eq!(image, raw);
    }

    #[cfg(feature = "gpu-deep-zoom-prototype")]
    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn deep_zoom_crt_postprocess_matches_gpu_phosphor_palettes() {
        let gpu_options = crate::gpu_perturbation::GpuPerturbationOptions {
            high_performance: true,
            auto_bla: true,
            compact_output: true,
            ..Default::default()
        };
        let settings = CrtSettings {
            scanlines: 0.35,
            vignette: 0.2,
        };
        for color_scheme in [ColorScheme::Amber, ColorScheme::Green] {
            let params = MandelbrotParams {
                center_real: 0.0,
                center_imaginary: 1.0,
                view_width: 3.5 / 1.0e16,
                max_iterations: 1829,
                color_scheme,
                ..Default::default()
            };
            let (raw, _) =
                crate::gpu_perturbation::generate_image_with_options(64, 36, params, gpu_options)
                    .unwrap();
            let mut expected = raw.clone();
            crate::mandelbrot::apply_crt_bgra(&mut expected, 64, 36, settings).unwrap();

            let image = super::render_deep_zoom_image(
                64,
                36,
                params,
                crate::mandelbrot::RenderOptions {
                    crt: Some(settings),
                    ..Default::default()
                },
                gpu_options,
            )
            .unwrap();
            assert_eq!(image, expected);
            assert!(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .any(|pixel| match color_scheme {
                        ColorScheme::Amber => pixel[2] > pixel[1] && pixel[1] > pixel[0],
                        ColorScheme::Green => pixel[1] > pixel[0] && pixel[0] > pixel[2],
                        _ => false,
                    })
            );
        }
    }

    #[cfg(feature = "gpu-deep-zoom-prototype")]
    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn deep_zoom_screen_distortion_postprocess_matches_gpu_source() {
        let gpu_options = crate::gpu_perturbation::GpuPerturbationOptions {
            high_performance: true,
            auto_bla: true,
            compact_output: true,
            ..Default::default()
        };
        let settings = ScreenDistortionSettings {
            strength: 0.8,
            random_seed: 42,
        };
        let params = MandelbrotParams {
            center_real: 0.0,
            center_imaginary: 1.0,
            view_width: 3.5 / 1.0e16,
            max_iterations: 1829,
            ..Default::default()
        };
        let renderer = crate::gpu_perturbation::GpuPerturbationRenderer::new(gpu_options).unwrap();
        let (raw, _) = renderer.generate_image(64, 36, params).unwrap();
        let mut expected = raw.clone();
        crate::mandelbrot::apply_screen_distortion_bgra(&mut expected, 64, 36, settings, 1.1)
            .unwrap();
        let request = RenderRequest {
            surface_id: 1,
            generation: 1,
            width: 64,
            height: 36,
            resolution_scale: 1.0,
            fxaa: false,
            pixel_style: PixelStyle::default(),
            film_grain: None,
            crt: None,
            screen_distortion: Some(settings),
            distortion_time: 1.1,
            params,
            keyframe_morph: None,
            cache_escape_map: false,
        };

        let image = super::render_deep_zoom(&request, &renderer).unwrap();

        assert_eq!(image, expected);
        assert_ne!(image, raw);
    }

    #[cfg(feature = "gpu-deep-zoom-prototype")]
    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn profile_user_deep_zoom_stages() {
        let request = RenderRequest {
            surface_id: 1,
            generation: 1,
            width: 2560,
            height: 1440,
            resolution_scale: 0.25 + 0.75 * 39.0 / 99.0,
            fxaa: false,
            pixel_style: PixelStyle::default(),
            film_grain: None,
            crt: None,
            screen_distortion: None,
            distortion_time: 0.0,
            params: MandelbrotParams {
                center_real: -0.743643887037151,
                center_imaginary: 0.13182590420533,
                view_width: 3.5 / 1.0e8,
                max_iterations: 978,
                ..MandelbrotParams::default()
            },
            keyframe_morph: None,
            cache_escape_map: false,
        };
        let options = crate::gpu_perturbation::GpuPerturbationOptions {
            high_performance: true,
            auto_bla: true,
            compact_output: true,
            ..Default::default()
        };
        let renderer = crate::gpu_perturbation::GpuPerturbationRenderer::new(options).unwrap();
        for _ in 0..3 {
            let image = super::render_deep_zoom(&request, &renderer).unwrap();
            assert_eq!(image.len(), 2560 * 1440 * 4);
        }
    }
}
