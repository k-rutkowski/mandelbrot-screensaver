use std::{
    num::NonZeroU32,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender, TryRecvError},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use signal_hook::{
    consts::{SIGHUP, SIGINT, SIGQUIT, SIGTERM},
    flag,
};
use smithay_client_toolkit::{
    compositor::{CompositorHandler, CompositorState, FrameCallbackData, Region},
    delegate_registry,
    output::{OutputHandler, OutputState},
    reexports::{calloop::EventLoop, calloop_wayland_source::WaylandSource},
    registry::{ProvidesRegistryState, RegistryState},
    registry_handlers,
    seat::{
        Capability, SeatHandler, SeatState,
        keyboard::{KeyEvent, KeyboardHandler, Keysym, Modifiers, RawModifiers},
        pointer::{AxisScroll, PointerEvent, PointerEventKind, PointerHandler},
    },
    shell::{
        WaylandSurface,
        wlr_layer::{
            Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface,
            LayerSurfaceConfigure,
        },
    },
    shm::{
        Shm, ShmHandler,
        slot::{Buffer, SlotPool},
    },
};
use wayland_client::{
    Connection, QueueHandle,
    globals::registry_queue_init,
    protocol::{wl_keyboard, wl_output, wl_pointer, wl_seat, wl_shm, wl_surface},
};

use crate::{
    animation::AnimationConfig,
    fps_overlay::{FpsCounter, draw_fps_overlay},
    gpu_renderer::{GpuContext, GpuFrameRequest, GpuHostFrameTiming, GpuKeyframeMorph, GpuOutput},
    keyframe::{KEYFRAME_PLAN_COUNT, KeyframePlan},
    mandelbrot::{
        MandelbrotParams, RenderOptions, ScreenDistortionSettings, scaled_dimensions,
        validate_pixel_style,
    },
    options::{RendererMode, TestScreenSelection},
    render_worker::{self, RenderRequest, RenderedFrame},
    traversal::{WaypointCandidate, organic::OrganicRoute},
};

const NAMESPACE: &str = "org.mandelbrot.screensaver";
const SIGNAL_POLL_INTERVAL: Duration = Duration::from_millis(8);
const GPU_HOST_PROFILE_SAMPLE_LIMIT: usize = 512;

#[derive(Clone, Copy)]
enum KeyboardTransition {
    FocusLeft,
    KeyPressed(Keysym),
}

impl KeyboardTransition {
    const fn dismisses(self, test_mode: bool) -> bool {
        match self {
            Self::FocusLeft => false,
            Self::KeyPressed(keysym) => !test_mode || is_test_exit_key(keysym),
        }
    }
}

const fn is_test_exit_key(keysym: Keysym) -> bool {
    matches!(keysym, Keysym::q | Keysym::Q | Keysym::Escape)
}

const fn pointer_activity_dismisses(test_mode: bool) -> bool {
    !test_mode
}

#[derive(Default)]
struct GpuHostProfile {
    previous_callback_at: Option<Instant>,
    pending_callback_at: Option<Instant>,
    pending_deadline_wait_ms: Option<f64>,
    callback_interval_ms: Vec<f64>,
    callback_to_render_ms: Vec<f64>,
    fps_deadline_wait_ms: Vec<f64>,
    surface_acquire_ms: Vec<f64>,
    encoder_ms: Vec<f64>,
    queue_submit_ms: Vec<f64>,
    queue_present_ms: Vec<f64>,
    frame_host_ms: Vec<f64>,
}

impl GpuHostProfile {
    fn record_frame_callback(&mut self, at: Instant) {
        if let Some(previous) = self.previous_callback_at {
            Self::push_sample(
                &mut self.callback_interval_ms,
                at.saturating_duration_since(previous).as_secs_f64() * 1000.0,
            );
        }
        self.previous_callback_at = Some(at);
        self.pending_callback_at = Some(at);
        self.pending_deadline_wait_ms = None;
    }

    fn record_deadline_wait(&mut self, deadline: Instant) {
        if self.pending_deadline_wait_ms.is_none()
            && let Some(callback_at) = self.pending_callback_at
        {
            let wait = deadline.saturating_duration_since(callback_at);
            if !wait.is_zero() {
                self.pending_deadline_wait_ms = Some(wait.as_secs_f64() * 1000.0);
            }
        }
    }

    fn take_callback_to_render_ms(&mut self, render_started_at: Instant) -> Option<f64> {
        let callback_at = self.pending_callback_at.take()?;
        if let Some(deadline_wait) = self.pending_deadline_wait_ms.take() {
            Self::push_sample(&mut self.fps_deadline_wait_ms, deadline_wait);
        }
        Some(
            render_started_at
                .saturating_duration_since(callback_at)
                .as_secs_f64()
                * 1000.0,
        )
    }

    fn record_gpu_timing(
        &mut self,
        timing: GpuHostFrameTiming,
        callback_to_render_ms: Option<f64>,
    ) {
        if let Some(sample) = callback_to_render_ms {
            Self::push_sample(&mut self.callback_to_render_ms, sample);
        }
        Self::push_sample(&mut self.surface_acquire_ms, timing.surface_acquire_ms);
        Self::push_sample(&mut self.encoder_ms, timing.encoder_ms);
        Self::push_sample(&mut self.queue_submit_ms, timing.queue_submit_ms);
        Self::push_sample(&mut self.queue_present_ms, timing.queue_present_ms);
        Self::push_sample(&mut self.frame_host_ms, timing.frame_host_ms);
    }

    fn push_sample(samples: &mut Vec<f64>, value: f64) {
        if samples.len() < GPU_HOST_PROFILE_SAMPLE_LIMIT {
            samples.push(value);
        }
    }

    fn print(&self, output_id: u64, size: (u32, u32)) {
        eprintln!(
            "screensaver-gpu-host-profile output={output_id} size={}x{} callback_interval_ms={} fps_deadline_wait_ms={} callback_to_render_ms={} surface_acquire_ms={} encoder_ms={} queue_submit_ms={} queue_present_ms={} frame_host_ms={}",
            size.0,
            size.1,
            host_sample_summary(&self.callback_interval_ms),
            host_sample_summary(&self.fps_deadline_wait_ms),
            host_sample_summary(&self.callback_to_render_ms),
            host_sample_summary(&self.surface_acquire_ms),
            host_sample_summary(&self.encoder_ms),
            host_sample_summary(&self.queue_submit_ms),
            host_sample_summary(&self.queue_present_ms),
            host_sample_summary(&self.frame_host_ms),
        );
    }
}

fn dispatch_timeout_for_deadline(now: Instant, deadline: Option<Instant>) -> Duration {
    deadline
        .map(|deadline| {
            deadline
                .saturating_duration_since(now)
                .min(SIGNAL_POLL_INTERVAL)
        })
        .unwrap_or(SIGNAL_POLL_INTERVAL)
}

fn host_sample_summary(samples: &[f64]) -> String {
    if samples.is_empty() {
        return "n=0".to_owned();
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    let median = if sorted.len().is_multiple_of(2) {
        (sorted[middle - 1] + sorted[middle]) * 0.5
    } else {
        sorted[middle]
    };
    let p90_index = (sorted.len() * 9).div_ceil(10).saturating_sub(1);
    let p90 = sorted[p90_index];
    format!("n={} p50={median:.3} p90={p90:.3}", samples.len())
}

fn output_matches_profile_filter(output_name: Option<&str>, filter: Option<&str>) -> bool {
    filter.is_none_or(|filter| output_name == Some(filter))
}

fn output_matches_test_screen(
    selection: Option<TestScreenSelection>,
    screen_number: usize,
) -> bool {
    match selection {
        None | Some(TestScreenSelection::All) => true,
        Some(TestScreenSelection::Number(number)) => number.get() == screen_number,
    }
}

fn is_selected_test_screen(selection: Option<TestScreenSelection>, screen_number: usize) -> bool {
    matches!(selection, Some(TestScreenSelection::Number(number)) if number.get() == screen_number)
}

struct OutputNumberMap<T> {
    assignments: Vec<(T, usize)>,
    next_number: usize,
}

impl<T> Default for OutputNumberMap<T> {
    fn default() -> Self {
        Self {
            assignments: Vec::new(),
            next_number: 1,
        }
    }
}

impl<T: Eq> OutputNumberMap<T> {
    fn assign(&mut self, output: T) -> (usize, bool) {
        if let Some((_, number)) = self
            .assignments
            .iter()
            .find(|(assigned_output, _)| assigned_output == &output)
        {
            return (*number, false);
        }

        let number = self.next_number;
        self.next_number = self
            .next_number
            .checked_add(1)
            .expect("connected output numbering exhausted usize");
        self.assignments.push((output, number));
        (number, true)
    }

    fn remove(&mut self, output: &T) -> Option<usize> {
        let index = self
            .assignments
            .iter()
            .position(|(assigned_output, _)| assigned_output == output)?;
        Some(self.assignments.remove(index).1)
    }

    fn contains_number(&self, number: usize) -> bool {
        self.assignments
            .iter()
            .any(|(_, assigned_number)| *assigned_number == number)
    }

    fn numbers(&self) -> impl Iterator<Item = usize> + '_ {
        self.assignments.iter().map(|(_, number)| *number)
    }
}

struct OutputSurface {
    id: u64,
    screen_number: usize,
    // Drop GPU resources before the underlying SCTK layer surface.
    gpu: Option<GpuOutput>,
    output: wl_output::WlOutput,
    layer: LayerSurface,
    width: i32,
    height: i32,
    scale: i32,
    configured: bool,
    dirty: bool,
    frame_ready: bool,
    render_in_flight: bool,
    deep_direct: bool,
    deep_frame_size: Option<(u32, u32)>,
    pending_worker_frame: Option<RenderedFrame>,
    gpu_first_frame_logged: bool,
    presented_frames: u64,
    first_presented_at: Option<Instant>,
    last_presented_at: Option<Instant>,
    fps_counter: Option<FpsCounter>,
    generation: u64,
    next_frame_at: Instant,
    keyframes_ready: usize,
    keyframe_fallback: bool,
    gpu_host_profile: Option<GpuHostProfile>,
    render_requests: Option<Sender<RenderRequest>>,
    buffer: Option<Buffer>,
    opaque_region: Option<(i32, i32)>,
}

impl OutputSurface {
    fn matches(&self, surface: &wl_surface::WlSurface) -> bool {
        self.layer.wl_surface() == surface
    }

    fn record_presented_frame(&mut self, at: Instant) {
        self.presented_frames += 1;
        self.first_presented_at.get_or_insert(at);
        self.last_presented_at = Some(at);
        if let Some(counter) = &mut self.fps_counter {
            counter.record_frame(at);
        }
    }
}

struct App {
    registry_state: RegistryState,
    seat_state: SeatState,
    output_state: OutputState,
    compositor: CompositorState,
    layer_shell: LayerShell,
    shm: Shm,
    pool: SlotPool,
    surfaces: Vec<OutputSurface>,
    // Surfaces are dropped before the context/instance they were created from.
    gpu_context: Option<GpuContext>,
    gpu_unavailable: bool,
    renderer_mode: RendererMode,
    show_fps: bool,
    test_mode: bool,
    test_screen: Option<TestScreenSelection>,
    output_numbers: OutputNumberMap<wl_output::WlOutput>,
    #[cfg(feature = "gpu-deep-zoom-prototype")]
    deep_gpu: Option<crate::gpu_perturbation::GpuPerturbationOptions>,
    #[cfg(feature = "gpu-deep-zoom-prototype")]
    deep_gpu_work_coordinator: Arc<render_worker::DeepGpuWorkCoordinator>,
    render_results_tx: Sender<RenderedFrame>,
    render_results_rx: Receiver<RenderedFrame>,
    next_surface_id: u64,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    pointer: Option<wl_pointer::WlPointer>,
    last_pointer: Option<(f64, f64)>,
    mandelbrot: MandelbrotParams,
    animation: AnimationConfig,
    render_options: RenderOptions,
    zoom_elapsed: Duration,
    palette_elapsed: Duration,
    distortion_elapsed: f64,
    waypoint_route: Option<OrganicRoute>,
    waypoint_seed: Option<u64>,
    animation_clock_updated_at: Instant,
    terminated: Arc<AtomicBool>,
    exit: bool,
    failure: Option<anyhow::Error>,
}

struct RunConfig {
    renderer_mode: RendererMode,
    render_options: RenderOptions,
    show_fps: bool,
    test_mode: bool,
    test_screen: Option<TestScreenSelection>,
    traversal_seed: Option<u64>,
    #[cfg(feature = "gpu-deep-zoom-prototype")]
    deep_gpu: Option<crate::gpu_perturbation::GpuPerturbationOptions>,
}

#[derive(Clone, Copy)]
pub struct RunOptions {
    pub renderer_mode: RendererMode,
    pub render_options: RenderOptions,
    pub show_fps: bool,
    pub test_mode: bool,
    pub test_screen: Option<TestScreenSelection>,
    pub traversal_seed: Option<u64>,
}

/// Installed before the cursor is hidden, so a signal at any point still runs the cursor guard.
pub fn termination_flag() -> Result<Arc<AtomicBool>> {
    let terminated = Arc::new(AtomicBool::new(false));
    for signal in [SIGINT, SIGTERM, SIGHUP, SIGQUIT] {
        flag::register(signal, Arc::clone(&terminated)).context("installing signal handler")?;
    }
    Ok(terminated)
}

pub fn run(
    terminated: Arc<AtomicBool>,
    mandelbrot: MandelbrotParams,
    animation: AnimationConfig,
    options: RunOptions,
) -> Result<()> {
    run_impl(
        terminated,
        mandelbrot,
        animation,
        RunConfig {
            renderer_mode: options.renderer_mode,
            render_options: options.render_options,
            show_fps: options.show_fps,
            test_mode: options.test_mode,
            test_screen: options.test_screen,
            traversal_seed: options.traversal_seed,
            #[cfg(feature = "gpu-deep-zoom-prototype")]
            deep_gpu: None,
        },
    )
}

/// Opt-in offscreen GPU deep renderer, presented through Wayland SHM.
#[cfg(feature = "gpu-deep-zoom-prototype")]
pub fn run_deep_zoom(
    terminated: Arc<AtomicBool>,
    mandelbrot: MandelbrotParams,
    animation: AnimationConfig,
    options: RunOptions,
    deep_gpu: crate::gpu_perturbation::GpuPerturbationOptions,
) -> Result<()> {
    run_impl(
        terminated,
        mandelbrot,
        animation,
        RunConfig {
            renderer_mode: options.renderer_mode,
            render_options: options.render_options,
            show_fps: options.show_fps,
            test_mode: options.test_mode,
            test_screen: options.test_screen,
            traversal_seed: options.traversal_seed,
            deep_gpu: Some(deep_gpu),
        },
    )
}

fn run_impl(
    terminated: Arc<AtomicBool>,
    mandelbrot: MandelbrotParams,
    animation: AnimationConfig,
    config: RunConfig,
) -> Result<()> {
    let RunConfig {
        renderer_mode,
        render_options,
        show_fps,
        test_mode,
        test_screen,
        traversal_seed,
        #[cfg(feature = "gpu-deep-zoom-prototype")]
        deep_gpu,
    } = config;
    animation.validate().context("invalid animation settings")?;
    let waypoint_seed = if animation.effective_zoom_speed() > 0.0 {
        Some(traversal_seed.ok_or_else(|| {
            anyhow!("an effective seed is required for animated waypoint traversal")
        })?)
    } else {
        None
    };
    scaled_dimensions(1, 1, render_options.resolution_scale).context("invalid resolution scale")?;
    validate_pixel_style(render_options.pixel_style).context("invalid pixel style")?;
    if let Some(settings) = render_options.film_grain {
        settings.validate().context("invalid film grain settings")?;
    }
    if let Some(settings) = render_options.crt {
        settings.validate().context("invalid CRT settings")?;
    }
    let connection = Connection::connect_to_env().context("connecting to Wayland")?;
    let (globals, mut event_queue) =
        registry_queue_init(&connection).context("reading Wayland globals")?;
    let qh = event_queue.handle();
    let mut event_loop: EventLoop<App> = EventLoop::try_new().context("creating event loop")?;

    let compositor = CompositorState::bind(&globals, &qh).context("wl_compositor unavailable")?;
    let layer_shell = LayerShell::bind(&globals, &qh).context("wlr-layer-shell unavailable")?;
    let shm = Shm::bind(&globals, &qh).context("wl_shm unavailable")?;
    let pool = SlotPool::new(4, &shm).context("creating shared-memory pool")?;
    let (render_results_tx, render_results_rx) = mpsc::channel();
    #[cfg(feature = "gpu-deep-zoom-prototype")]
    let deep_gpu_work_coordinator = Arc::new(render_worker::DeepGpuWorkCoordinator::default());
    let mut app = App {
        registry_state: RegistryState::new(&globals),
        seat_state: SeatState::new(&globals, &qh),
        output_state: OutputState::new(&globals, &qh),
        compositor,
        layer_shell,
        shm,
        pool,
        surfaces: Vec::new(),
        gpu_context: None,
        gpu_unavailable: false,
        renderer_mode,
        show_fps,
        test_mode,
        test_screen,
        output_numbers: OutputNumberMap::default(),
        #[cfg(feature = "gpu-deep-zoom-prototype")]
        deep_gpu,
        #[cfg(feature = "gpu-deep-zoom-prototype")]
        deep_gpu_work_coordinator,
        render_results_tx,
        render_results_rx,
        next_surface_id: 1,
        keyboard: None,
        pointer: None,
        last_pointer: None,
        mandelbrot,
        animation,
        render_options,
        zoom_elapsed: Duration::ZERO,
        palette_elapsed: Duration::ZERO,
        distortion_elapsed: 0.0,
        waypoint_route: None,
        waypoint_seed,
        animation_clock_updated_at: Instant::now(),
        terminated,
        exit: false,
        failure: None,
    };

    event_queue
        .roundtrip(&mut app)
        .context("discovering Wayland outputs")?;
    app.validate_test_screen()?;
    WaylandSource::new(connection, event_queue)
        .insert(event_loop.handle())
        .map_err(|error| anyhow!("registering Wayland event source: {error:?}"))?;

    while !app.exit {
        let dispatch_timeout = app.dispatch_timeout(Instant::now());
        event_loop
            .dispatch(dispatch_timeout, &mut app)
            .context("dispatching Wayland events")?;
        app.tick(&qh);
        if let Some(error) = app.failure.take() {
            app.print_benchmark_stats();
            return Err(error);
        }
    }
    app.print_benchmark_stats();
    Ok(())
}

impl App {
    fn validate_test_screen(&self) -> Result<()> {
        let Some(TestScreenSelection::Number(number)) = self.test_screen else {
            return Ok(());
        };
        let number = number.get();
        if self.output_numbers.contains_number(number)
            && self
                .surfaces
                .iter()
                .any(|surface| surface.screen_number == number)
        {
            return Ok(());
        }

        let active = self
            .output_numbers
            .numbers()
            .map(|number| number.to_string())
            .collect::<Vec<_>>();
        let active = if active.is_empty() {
            "none".to_owned()
        } else {
            active.join(", ")
        };
        bail!("--test-screen {number} is unavailable; active screen numbers: {active}");
    }

    fn dispatch_timeout(&self, now: Instant) -> Duration {
        let animated = self.animation.effective_zoom_speed() > 0.0
            || self.animation.effective_palette_speed() > 0.0
            || screen_distortion_is_animated(self.render_options.screen_distortion);
        self.surfaces
            .iter()
            .filter(|surface| {
                surface.configured
                    && surface.frame_ready
                    && !surface.render_in_flight
                    && (surface.dirty || animated)
            })
            .map(|surface| surface.next_frame_at)
            .min()
            .map_or(SIGNAL_POLL_INTERVAL, |deadline| {
                dispatch_timeout_for_deadline(now, Some(deadline))
            })
    }

    fn add_output(&mut self, output: wl_output::WlOutput, qh: &QueueHandle<Self>) {
        if self.surfaces.iter().any(|surface| surface.output == output) {
            return;
        }
        let (screen_number, is_new_screen) = self.output_numbers.assign(output.clone());
        let output_name = self.output_state.info(&output).and_then(|info| info.name);
        if self.test_screen.is_some() && is_new_screen {
            let default = if screen_number == 1 { " (default)" } else { "" };
            eprintln!(
                "mandelbrot-screensaver: test screen {screen_number}{default} output={}",
                output_name.as_deref().unwrap_or("<unnamed>")
            );
        }
        if !output_matches_test_screen(self.test_screen, screen_number) {
            return;
        }

        let host_profile_filter = if std::env::var_os("SSAVER_GPU_HOST_PROFILE").is_some() {
            std::env::var_os("SSAVER_GPU_HOST_PROFILE_OUTPUT")
                .map(|value| value.to_string_lossy().into_owned())
        } else {
            None
        };
        if !output_matches_profile_filter(output_name.as_deref(), host_profile_filter.as_deref()) {
            eprintln!(
                "mandelbrot-screensaver: GPU host profile skipping output={} filter={}",
                output_name.as_deref().unwrap_or("<unknown>"),
                host_profile_filter.as_deref().unwrap_or_default(),
            );
            return;
        }
        if let Some(filter) = &host_profile_filter {
            eprintln!("mandelbrot-screensaver: GPU host profile selected output={filter}");
        }
        let id = self.next_surface_id;
        self.next_surface_id = self.next_surface_id.wrapping_add(1);
        let wl_surface = self.compositor.create_surface(qh);
        let layer = self.layer_shell.create_layer_surface(
            qh,
            wl_surface,
            Layer::Overlay,
            Some(NAMESPACE),
            Some(&output),
        );
        layer.set_anchor(Anchor::TOP | Anchor::BOTTOM | Anchor::LEFT | Anchor::RIGHT);
        layer.set_size(0, 0);
        layer.set_exclusive_zone(-1);
        layer.set_keyboard_interactivity(KeyboardInteractivity::Exclusive);
        layer.commit();
        self.surfaces.push(OutputSurface {
            id,
            screen_number,
            gpu: None,
            output,
            layer,
            width: 1,
            height: 1,
            scale: 1,
            configured: false,
            dirty: true,
            frame_ready: true,
            render_in_flight: false,
            deep_direct: false,
            deep_frame_size: None,
            pending_worker_frame: None,
            gpu_first_frame_logged: false,
            presented_frames: 0,
            first_presented_at: None,
            last_presented_at: None,
            fps_counter: self.show_fps.then(FpsCounter::default),
            generation: 0,
            next_frame_at: Instant::now(),
            keyframes_ready: 0,
            keyframe_fallback: false,
            gpu_host_profile: std::env::var_os("SSAVER_GPU_HOST_PROFILE")
                .is_some()
                .then(GpuHostProfile::default),
            render_requests: None,
            buffer: None,
            opaque_region: None,
        });
    }

    fn ensure_output_renderer(&mut self, connection: &Connection, id: u64) {
        let Some(output) = self.surfaces.iter().find(|output| output.id == id) else {
            return;
        };
        if output.gpu.is_some() || output.render_requests.is_some() {
            return;
        }

        #[cfg(feature = "gpu-deep-zoom-prototype")]
        if self.deep_gpu.is_some() {
            self.start_deep_renderer(connection, id);
            return;
        }

        if self.renderer_mode == RendererMode::Cpu || self.gpu_unavailable {
            self.start_cpu_renderer(id);
            return;
        }

        let wl_surface = output.layer.wl_surface().clone();
        let dimensions = physical_dimensions(output.width, output.height, output.scale);
        let gpu_result = dimensions.and_then(|(width, height)| {
            if let Some(context) = self.gpu_context.as_ref() {
                context
                    .create_output(connection, &wl_surface, width, height, self.render_options)
                    .map(|output| (None, output))
            } else {
                GpuContext::new(connection, &wl_surface, width, height, self.render_options)
                    .map(|(context, output)| (Some(context), output))
            }
        });

        match gpu_result {
            Ok((context, gpu)) => {
                if let Some(context) = context {
                    self.gpu_context = Some(context);
                }
                if let Some(output) = self.surfaces.iter_mut().find(|output| output.id == id) {
                    output.gpu = Some(gpu);
                }
            }
            Err(error) if self.renderer_mode == RendererMode::Gpu => {
                self.failure = Some(error.context("initializing requested GPU renderer"));
                self.exit = true;
            }
            Err(error) => {
                if self.gpu_context.is_none() {
                    self.gpu_unavailable = true;
                }
                eprintln!(
                    "mandelbrot-screensaver: GPU unavailable for output {id}; falling back to CPU: {error:#}"
                );
                self.start_cpu_renderer(id);
            }
        }
    }

    /// Start deep rendering on the presenting device. Frames arrive as raw,
    /// internally scaled pixels and are upscaled and post-processed by the GPU
    /// blit path. Falls back to the offscreen worker plus shared memory when
    /// presenting fails — for the f64 path when no presenting adapter supports
    /// `SHADER_F64`, and for any other deep-presentation failure. The
    /// scaled-f32 prototype relaxes the `SHADER_F64` requirement, so
    /// non-f64-capable presenting adapters can take the deep path behind the
    /// `--renderer=deep-gpu-fast` mode.
    #[cfg(feature = "gpu-deep-zoom-prototype")]
    fn start_deep_renderer(&mut self, connection: &Connection, id: u64) {
        if self.renderer_mode == RendererMode::Cpu {
            self.start_cpu_renderer(id);
            return;
        }
        let Some(output) = self.surfaces.iter().find(|output| output.id == id) else {
            return;
        };
        let options = self
            .deep_gpu
            .expect("deep renderer was requested only with deep options");
        let wl_surface = output.layer.wl_surface().clone();
        let dimensions = physical_dimensions(output.width, output.height, output.scale);
        let gpu_result = dimensions.and_then(|(width, height)| {
            if let Some(context) = self.gpu_context.as_ref() {
                context
                    .create_output(connection, &wl_surface, width, height, self.render_options)
                    .map(|output| (None, output))
            } else {
                GpuContext::new_deep(
                    connection,
                    &wl_surface,
                    width,
                    height,
                    self.render_options,
                    options.scaled_f32,
                )
                .map(|(context, output)| (Some(context), output))
            }
        });
        let (context, gpu) = match gpu_result {
            Ok(result) => result,
            Err(error) => {
                eprintln!(
                    "mandelbrot-screensaver: deep GPU presentation unavailable for output {id}; falling back to shared memory: {error:#}"
                );
                self.start_cpu_renderer(id);
                return;
            }
        };
        if let Some(context) = context {
            self.gpu_context = Some(context);
        }
        let Some(context) = self.gpu_context.as_ref() else {
            self.failure = Some(anyhow!(
                "deep GPU presentation initialized without a GPU context"
            ));
            self.exit = true;
            return;
        };
        let device = render_worker::DeepWorkerDevice {
            device: context.device().clone(),
            queue: context.queue().clone(),
            adapter_info: context.adapter_info(),
            work_coordinator: Arc::clone(&self.deep_gpu_work_coordinator),
        };
        match render_worker::spawn_deep_zoom_on_device(
            id,
            self.render_results_tx.clone(),
            options,
            device,
        ) {
            Ok(requests) => {
                eprintln!(
                    "mandelbrot-screensaver: deep traversal presents directly through the GPU surface"
                );
                if let Some(output) = self.surfaces.iter_mut().find(|output| output.id == id) {
                    output.gpu = Some(gpu);
                    output.deep_direct = true;
                    output.render_requests = Some(requests);
                }
            }
            Err(error) => {
                eprintln!(
                    "mandelbrot-screensaver: deep GPU worker unavailable for output {id}; falling back to shared memory: {error:#}"
                );
                self.start_cpu_renderer(id);
            }
        }
    }

    fn start_cpu_renderer(&mut self, id: u64) {
        #[cfg(feature = "gpu-deep-zoom-prototype")]
        let worker = match self.deep_gpu {
            Some(options) => {
                render_worker::spawn_deep_zoom(id, self.render_results_tx.clone(), options)
            }
            None => render_worker::spawn(id, self.render_results_tx.clone()),
        };
        #[cfg(not(feature = "gpu-deep-zoom-prototype"))]
        let worker = render_worker::spawn(id, self.render_results_tx.clone());
        let requests = match worker {
            Ok(requests) => requests,
            Err(error) => {
                self.failure = Some(error.context("starting render worker"));
                self.exit = true;
                return;
            }
        };
        if let Some(output) = self.surfaces.iter_mut().find(|output| output.id == id) {
            output.render_requests = Some(requests);
        }
    }

    fn print_benchmark_stats(&self) {
        let print_benchmark = std::env::var_os("SSAVER_BENCHMARK").is_some();
        let print_gpu_host_profile = std::env::var_os("SSAVER_GPU_HOST_PROFILE").is_some();
        if !print_benchmark && !print_gpu_host_profile {
            return;
        }
        for surface in &self.surfaces {
            let elapsed = surface
                .first_presented_at
                .zip(surface.last_presented_at)
                .map_or(Duration::ZERO, |(first, last)| {
                    last.saturating_duration_since(first)
                });
            let fps = if surface.presented_frames > 1 && elapsed > Duration::ZERO {
                (surface.presented_frames - 1) as f64 / elapsed.as_secs_f64()
            } else {
                0.0
            };
            let size = physical_dimensions(surface.width, surface.height, surface.scale)
                .map(|(width, height)| format!("{width}x{height}"))
                .unwrap_or_else(|_| "unknown".to_owned());
            let render_size = if let Some((width, height)) = surface.deep_frame_size {
                format!("{width}x{height}")
            } else if let Some(gpu) = &surface.gpu {
                let (width, height) = gpu.render_size();
                format!("{width}x{height}")
            } else {
                physical_dimensions(surface.width, surface.height, surface.scale)
                    .and_then(|(width, height)| {
                        scaled_dimensions(width, height, self.render_options.resolution_scale)
                    })
                    .map(|(width, height)| format!("{width}x{height}"))
                    .unwrap_or_else(|_| "unknown".to_owned())
            };
            let renderer_name = if surface.deep_direct {
                "gpu-deep"
            } else if surface.gpu.is_some() {
                "gpu"
            } else {
                #[cfg(feature = "gpu-deep-zoom-prototype")]
                if self.deep_gpu.is_some() {
                    "gpu-deep-shm"
                } else {
                    "cpu"
                }
                #[cfg(not(feature = "gpu-deep-zoom-prototype"))]
                {
                    "cpu"
                }
            };
            if print_benchmark {
                eprintln!(
                    "screensaver-benchmark renderer={} output={} size={} render_size={} scale={} pixel_size={} rounded_pixels={} frames={} elapsed_ms={:.1} fps={fps:.2}",
                    renderer_name,
                    surface.id,
                    size,
                    render_size,
                    self.render_options.resolution_scale,
                    self.render_options.pixel_style.size,
                    self.render_options.pixel_style.rounded,
                    surface.presented_frames,
                    elapsed.as_secs_f64() * 1000.0,
                );
            }
            if print_gpu_host_profile
                && surface.gpu.is_some()
                && let Some(profile) = &surface.gpu_host_profile
            {
                let profile_size =
                    physical_dimensions(surface.width, surface.height, surface.scale)
                        .unwrap_or((0, 0));
                profile.print(surface.id, profile_size);
            }
        }
    }

    fn keyboard_transition(&mut self, transition: KeyboardTransition) {
        if transition.dismisses(self.test_mode) {
            self.request_dismiss();
        }
    }

    fn request_dismiss(&mut self) {
        self.exit = true;
    }

    fn tick(&mut self, qh: &QueueHandle<Self>) {
        if self.exit || self.terminated.load(Ordering::Relaxed) {
            self.request_dismiss();
            return;
        }
        self.collect_rendered_frames();
        self.present_due_worker_frames(qh);
        if self.exit {
            return;
        }
        self.advance_animation_clock(Instant::now());
        self.schedule_render_requests(qh);
    }

    fn advance_animation_clock(&mut self, now: Instant) {
        let elapsed = now.saturating_duration_since(self.animation_clock_updated_at);
        self.animation_clock_updated_at = now;
        self.distortion_elapsed += elapsed.as_secs_f64();
        let zoom_speed = self.animation.effective_zoom_speed();
        if zoom_speed > 0.0 {
            self.zoom_elapsed += Duration::from_secs_f64(elapsed.as_secs_f64() * zoom_speed);
        }
        let palette_speed = self.animation.effective_palette_speed();
        if palette_speed > 0.0 {
            self.palette_elapsed += Duration::from_secs_f64(elapsed.as_secs_f64() * palette_speed);
        }
    }

    fn collect_rendered_frames(&mut self) {
        loop {
            let rendered = match self.render_results_rx.try_recv() {
                Ok(rendered) => rendered,
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => return,
            };
            let Some(surface_index) = self
                .surfaces
                .iter()
                .position(|surface| surface.id == rendered.surface_id)
            else {
                continue;
            };
            let surface = &mut self.surfaces[surface_index];
            if !finish_worker_render(
                &mut surface.render_in_flight,
                surface.generation,
                rendered.generation,
            ) {
                continue;
            }
            surface.keyframes_ready = rendered.keyframes_ready;
            surface.keyframe_fallback = rendered.keyframe_fallback;
            if let Err(error) = &rendered.pixels {
                self.failure = Some(anyhow!("rendering Mandelbrot frame: {error}"));
                self.exit = true;
                return;
            }
            debug_assert!(surface.pending_worker_frame.is_none());
            surface.pending_worker_frame = Some(rendered);
        }
    }

    // CPU and deep render workers prepare frames ahead, but presentation remains
    // bounded by both the compositor callback and the FPS deadline.
    fn present_due_worker_frames(&mut self, qh: &QueueHandle<Self>) {
        let frame_interval = self.animation.frame_interval();
        #[cfg(feature = "gpu-deep-zoom-prototype")]
        let render_options = self.render_options;
        for surface in &mut self.surfaces {
            if surface
                .pending_worker_frame
                .as_ref()
                .is_some_and(|frame| frame.generation != surface.generation)
            {
                surface.pending_worker_frame = None;
            }
            if !shm_present_due(surface.frame_ready, Instant::now(), surface.next_frame_at) {
                continue;
            }
            let Some(frame) = surface.pending_worker_frame.take() else {
                continue;
            };
            let image = match frame.pixels {
                Ok(image) => image,
                Err(error) => {
                    self.failure = Some(anyhow!("rendering Mandelbrot frame: {error}"));
                    self.exit = true;
                    return;
                }
            };
            #[cfg(feature = "gpu-deep-zoom-prototype")]
            if surface.deep_direct {
                let Some(context) = self.gpu_context.as_ref() else {
                    self.failure = Some(anyhow!("deep GPU output exists without a GPU context"));
                    self.exit = true;
                    return;
                };
                let (width, height) =
                    match physical_dimensions(surface.width, surface.height, surface.scale) {
                        Ok(dimensions) => dimensions,
                        Err(error) => {
                            self.failure = Some(error);
                            self.exit = true;
                            return;
                        }
                    };
                let fps_tenths = surface.fps_counter.as_ref().map(FpsCounter::fps_tenths);
                if let Err(error) = update_opaque_region(&self.compositor, surface) {
                    self.failure = Some(error);
                    self.exit = true;
                    return;
                }
                let callback_surface = surface.layer.wl_surface().clone();
                let gpu = surface.gpu.as_mut().expect("deep GPU output was checked");
                let (texture, morph) = match &image {
                    render_worker::FrameImage::Cpu(_) => {
                        self.failure = Some(anyhow!("deep GPU presenter received CPU pixels"));
                        self.exit = true;
                        return;
                    }
                    render_worker::FrameImage::Gpu(render_worker::DeepGpuFrame::Direct(
                        texture,
                    )) => (texture, None),
                    render_worker::FrameImage::Gpu(render_worker::DeepGpuFrame::Morph {
                        lower,
                        upper,
                        lower_transform,
                        upper_transform,
                        interpolation,
                    }) => (
                        lower,
                        Some(crate::gpu_renderer::DeepMorph {
                            upper_texture: upper,
                            lower_transform: *lower_transform,
                            upper_transform: *upper_transform,
                            interpolation: *interpolation,
                        }),
                    ),
                };
                let presented = gpu.present_texture(
                    context,
                    render_options,
                    crate::gpu_renderer::DeepPresentFrame {
                        output_size: (width, height),
                        source_size: (frame.width, frame.height),
                        texture,
                        morph,
                        fps_tenths,
                        distortion_time: self.distortion_elapsed,
                    },
                    move || {
                        callback_surface.frame(qh, FrameCallbackData(callback_surface.clone()));
                    },
                );
                match presented {
                    Ok(true) => {
                        let presented_at = Instant::now();
                        surface.record_presented_frame(presented_at);
                        if !surface.gpu_first_frame_logged {
                            eprintln!(
                                "mandelbrot-screensaver: deep GPU frame presented on output {} at {}x{} (rendered at {}x{})",
                                surface.id, width, height, frame.width, frame.height
                            );
                            surface.gpu_first_frame_logged = true;
                        }
                        surface.dirty = false;
                        surface.frame_ready = false;
                        surface.deep_frame_size = Some((frame.width, frame.height));
                        surface.next_frame_at = presented_at + frame_interval;
                    }
                    Ok(false) => {
                        surface.next_frame_at = Instant::now() + frame_interval;
                    }
                    Err(error) => {
                        self.failure = Some(error.context("presenting deep GPU frame"));
                        self.exit = true;
                        return;
                    }
                }
                continue;
            }
            let mut pixels = match image {
                render_worker::FrameImage::Cpu(pixels) => pixels,
                #[cfg(feature = "gpu-deep-zoom-prototype")]
                render_worker::FrameImage::Gpu(_) => {
                    self.failure = Some(anyhow!(
                        "GPU texture cannot be presented through shared memory"
                    ));
                    self.exit = true;
                    return;
                }
            };
            if let Some(counter) = &surface.fps_counter {
                draw_fps_overlay(&mut pixels, frame.width, frame.height, counter.fps_tenths());
            }
            if let Err(error) = present_surface(
                &self.compositor,
                &mut self.pool,
                surface,
                qh,
                frame.width,
                frame.height,
                pixels,
            ) {
                self.failure = Some(error);
                self.exit = true;
                return;
            }
            let presented_at = Instant::now();
            surface.record_presented_frame(presented_at);
            surface.next_frame_at = presented_at + frame_interval;
        }
    }

    fn schedule_render_requests(&mut self, qh: &QueueHandle<Self>) {
        if self.waypoint_route.is_none()
            && let Some(seed) = self.waypoint_seed
        {
            // Use the lowest selected output number as the stable reference
            // for the shared route clock. Wait for its actual configured size.
            let Some(reference) = self
                .surfaces
                .iter()
                .min_by_key(|surface| surface.screen_number)
            else {
                return;
            };
            if !reference.configured || reference.width <= 0 || reference.height <= 0 {
                return;
            }
            let aspect = f64::from(reference.height) / f64::from(reference.width);
            let start = WaypointCandidate {
                center_real: self.animation.start_real,
                center_real_low: 0.0,
                center_imaginary: self.animation.start_imaginary,
                center_imaginary_low: 0.0,
                depth: self.animation.start_depth,
            };
            let route = OrganicRoute::new(seed, self.animation.mode, start, aspect);
            match route {
                Ok(route) => {
                    self.waypoint_route = Some(route);
                    self.advance_animation_clock(Instant::now());
                    self.zoom_elapsed = Duration::ZERO;
                }
                Err(error) => {
                    self.failure = Some(error.context("constructing organic waypoint route"));
                    self.exit = true;
                    return;
                }
            }
        }
        let now = Instant::now();
        let zoom_elapsed = self.zoom_elapsed;
        let zoom_speed = self.animation.effective_zoom_speed();
        let palette_phase = self
            .animation
            .palette_phase_at_elapsed(self.palette_elapsed);
        let sampled = match self.waypoint_route.as_mut() {
            Some(route) => route.sample_context(zoom_elapsed).and_then(|sample| {
                let params = sample.waypoint.to_params_for_mode(
                    self.mandelbrot,
                    palette_phase,
                    self.animation.mode,
                )?;
                let requested_count = if self.animation.mode.is_deep() {
                    crate::keyframe::DEEP_KEYFRAME_PLAN_COUNT
                } else {
                    KEYFRAME_PLAN_COUNT
                };
                let plan = KeyframePlan::from_waypoint_sample(
                    &sample,
                    self.mandelbrot,
                    self.animation,
                    self.palette_elapsed,
                    requested_count,
                )?;
                Ok((params, Some(plan)))
            }),
            None => Ok((
                self.animation.sample_at_elapsed(
                    self.mandelbrot,
                    zoom_elapsed,
                    self.palette_elapsed,
                ),
                None,
            )),
        };
        let (params, keyframe_plan) = match sampled {
            Ok(sampled) => sampled,
            Err(error) => {
                self.failure = Some(error.context("sampling randomized waypoint route"));
                self.exit = true;
                return;
            }
        };
        let distortion_animated =
            screen_distortion_is_animated(self.render_options.screen_distortion);
        let animated = zoom_speed > 0.0
            || self.animation.effective_palette_speed() > 0.0
            || distortion_animated;
        let cache_escape_map = self.animation.effective_zoom_speed() == 0.0
            && self.animation.effective_palette_speed() > 0.0;
        let frame_interval = self.animation.frame_interval();
        let gpu_context = self.gpu_context.as_ref();
        let mut failure = None;

        for surface in &mut self.surfaces {
            let due = if surface.gpu.is_none() || surface.deep_direct {
                shm_render_due(
                    surface.dirty,
                    animated,
                    surface.pending_worker_frame.is_some(),
                )
            } else {
                (surface.dirty || animated) && now >= surface.next_frame_at
            };
            #[cfg(feature = "gpu-deep-zoom-prototype")]
            let profile_normal_gpu = self.deep_gpu.is_none();
            #[cfg(not(feature = "gpu-deep-zoom-prototype"))]
            let profile_normal_gpu = true;
            if profile_normal_gpu
                && surface.gpu.is_some()
                && surface.configured
                && surface.frame_ready
                && !surface.render_in_flight
                && (surface.dirty || animated)
                && now < surface.next_frame_at
                && let Some(profile) = surface.gpu_host_profile.as_mut()
            {
                profile.record_deadline_wait(surface.next_frame_at);
            }
            if !surface.configured || !surface.frame_ready || surface.render_in_flight || !due {
                continue;
            }
            let (width, height) =
                match physical_dimensions(surface.width, surface.height, surface.scale) {
                    Ok(dimensions) => dimensions,
                    Err(error) => {
                        failure = Some(error);
                        break;
                    }
                };

            if surface.gpu.is_some() && !surface.deep_direct {
                let Some(context) = gpu_context else {
                    failure = Some(anyhow!("GPU output exists without a GPU context"));
                    break;
                };
                if let Err(error) = update_opaque_region(&self.compositor, surface) {
                    failure = Some(error);
                    break;
                }
                let callback_surface = surface.layer.wl_surface().clone();
                let fps_tenths = surface.fps_counter.as_ref().map(FpsCounter::fps_tenths);
                let keyframe_morph = keyframe_plan.clone().map(|plan| GpuKeyframeMorph { plan });
                let callback_to_render_ms = surface
                    .gpu_host_profile
                    .as_mut()
                    .and_then(|profile| profile.take_callback_to_render_ms(Instant::now()));
                let rendered = {
                    let gpu = surface.gpu.as_mut().expect("GPU output was checked");
                    gpu.render(
                        context,
                        GpuFrameRequest {
                            generation: surface.generation,
                            size: (width, height),
                            resolution_scale: self.render_options.resolution_scale,
                            params,
                            fps_tenths,
                            keyframe_morph,
                            distortion_time: self.distortion_elapsed,
                        },
                        || {
                            callback_surface.frame(qh, FrameCallbackData(callback_surface.clone()));
                        },
                    )
                };
                match rendered {
                    Ok(result) => {
                        if let (Some(profile), Some(timing)) =
                            (surface.gpu_host_profile.as_mut(), result.host_timing)
                        {
                            profile.record_gpu_timing(timing, callback_to_render_ms);
                        }
                        surface.keyframes_ready = result.keyframes_ready;
                        surface.keyframe_fallback = result.keyframe_fallback;
                        if result.presented {
                            let presented_at = Instant::now();
                            surface.record_presented_frame(presented_at);
                            if !surface.gpu_first_frame_logged {
                                let (render_width, render_height) = result.render_size;
                                eprintln!(
                                    "mandelbrot-screensaver: GPU frame presented on output {} at {}x{} (rendered at {}x{})",
                                    surface.id, width, height, render_width, render_height
                                );
                                surface.gpu_first_frame_logged = true;
                            }
                            surface.dirty = false;
                            surface.frame_ready = false;
                            surface.next_frame_at = presented_at + frame_interval;
                        } else {
                            surface.next_frame_at = now + frame_interval;
                        }
                    }
                    Err(error) => {
                        failure = Some(error.context("rendering GPU Mandelbrot frame"));
                        break;
                    }
                }
            } else {
                let Some(render_requests) = surface.render_requests.as_ref() else {
                    failure = Some(anyhow!("output has neither GPU nor CPU renderer"));
                    break;
                };
                let request = RenderRequest {
                    surface_id: surface.id,
                    generation: surface.generation,
                    width,
                    height,
                    params,
                    keyframe_morph: keyframe_plan.clone(),
                    cache_escape_map,
                    resolution_scale: self.render_options.resolution_scale,
                    fxaa: self.render_options.fxaa,
                    pixel_style: self.render_options.pixel_style,
                    film_grain: self.render_options.film_grain,
                    crt: self.render_options.crt,
                    screen_distortion: self.render_options.screen_distortion,
                    distortion_time: self.distortion_elapsed,
                };
                if render_requests.send(request).is_err() {
                    failure = Some(anyhow!("Mandelbrot render worker stopped"));
                    break;
                }
                surface.render_in_flight = true;
            }
        }
        if let Some(error) = failure {
            self.failure = Some(error);
            self.exit = true;
        }
    }
}

fn shm_present_due(frame_ready: bool, now: Instant, deadline: Instant) -> bool {
    frame_ready && now >= deadline
}

fn shm_render_due(dirty: bool, animated: bool, pending: bool) -> bool {
    (dirty || animated) && !pending
}

fn finish_worker_render(in_flight: &mut bool, generation: u64, rendered_generation: u64) -> bool {
    *in_flight = false;
    generation == rendered_generation
}

fn screen_distortion_is_animated(settings: Option<ScreenDistortionSettings>) -> bool {
    settings.is_some_and(|settings| settings.strength > 0.0)
}

fn physical_dimensions(width: i32, height: i32, scale: i32) -> Result<(u32, u32)> {
    let width = width
        .checked_mul(scale)
        .context("output buffer width overflow")?;
    let height = height
        .checked_mul(scale)
        .context("output buffer height overflow")?;
    Ok((
        u32::try_from(width).context("output width is negative")?,
        u32::try_from(height).context("output height is negative")?,
    ))
}

fn present_surface(
    compositor: &CompositorState,
    pool: &mut SlotPool,
    surface: &mut OutputSurface,
    qh: &QueueHandle<App>,
    width: u32,
    height: u32,
    pixels: Vec<u8>,
) -> Result<()> {
    let width = i32::try_from(width).context("output width exceeds Wayland limits")?;
    let height = i32::try_from(height).context("output height exceeds Wayland limits")?;
    let stride = width.checked_mul(4).context("output stride overflow")?;
    let expected_len = usize::try_from(width)
        .ok()
        .and_then(|width| {
            usize::try_from(height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .and_then(|pixels| pixels.checked_mul(4))
        .context("output image size overflow")?;
    if pixels.len() != expected_len {
        bail!("render worker returned a buffer with the wrong size");
    }

    let buffer = {
        let (buffer, canvas) = pool
            .create_buffer(width, height, stride, wl_shm::Format::Argb8888)
            .context("creating layer buffer")?;
        canvas[..expected_len].copy_from_slice(&pixels);
        buffer
    };
    buffer
        .attach_to(surface.layer.wl_surface())
        .context("attaching layer buffer")?;
    surface.buffer = Some(buffer);
    update_opaque_region(compositor, surface)?;
    surface
        .layer
        .wl_surface()
        .damage_buffer(0, 0, width, height);
    surface
        .layer
        .wl_surface()
        .frame(qh, FrameCallbackData(surface.layer.wl_surface().clone()));
    surface.layer.commit();
    surface.dirty = false;
    surface.frame_ready = false;
    Ok(())
}

fn update_opaque_region(compositor: &CompositorState, surface: &mut OutputSurface) -> Result<()> {
    let target = Some((surface.width, surface.height));
    if surface.opaque_region == target {
        return Ok(());
    }
    if let Some((width, height)) = target {
        let region = Region::new(compositor).context("creating opaque region")?;
        region.add(0, 0, width, height);
        surface
            .layer
            .wl_surface()
            .set_opaque_region(Some(region.wl_region()));
    } else {
        surface.layer.wl_surface().set_opaque_region(None);
    }
    surface.opaque_region = target;
    Ok(())
}

impl CompositorHandler for App {
    fn scale_factor_changed(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        surface: &wl_surface::WlSurface,
        factor: i32,
    ) {
        if let Some(output) = self
            .surfaces
            .iter_mut()
            .find(|candidate| candidate.matches(surface))
        {
            output.scale = factor.max(1);
            output.keyframes_ready = 0;
            output.keyframe_fallback = false;
            output.layer.wl_surface().set_buffer_scale(output.scale);
            output.generation = output.generation.wrapping_add(1);
            output.dirty = true;
            output.next_frame_at = Instant::now();
        }
    }

    fn transform_changed(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: wl_output::Transform,
    ) {
    }

    fn frame(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        surface: &wl_surface::WlSurface,
        _: u32,
    ) {
        if let Some(output) = self
            .surfaces
            .iter_mut()
            .find(|candidate| candidate.matches(surface))
        {
            if let Some(profile) = output.gpu_host_profile.as_mut() {
                profile.record_frame_callback(Instant::now());
            }
            output.frame_ready = true;
        }
    }

    fn surface_enter(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: &wl_output::WlOutput,
    ) {
    }
    fn surface_leave(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: &wl_output::WlOutput,
    ) {
    }
}

impl OutputHandler for App {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.output_state
    }
    fn new_output(&mut self, _: &Connection, qh: &QueueHandle<Self>, output: wl_output::WlOutput) {
        self.add_output(output, qh);
    }
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn output_destroyed(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        output: wl_output::WlOutput,
    ) {
        let screen_number = self.output_numbers.remove(&output);
        self.surfaces.retain(|surface| surface.output != output);
        if screen_number.is_some_and(|removed| is_selected_test_screen(self.test_screen, removed)) {
            let removed = screen_number.expect("selected screen number was checked");
            self.failure = Some(anyhow!("selected test screen {removed} disconnected"));
            self.exit = true;
            return;
        }
        if self.surfaces.is_empty() {
            self.exit = true;
        }
    }
}

impl LayerShellHandler for App {
    fn closed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &LayerSurface) {
        self.exit = true;
    }

    fn configure(
        &mut self,
        connection: &Connection,
        _: &QueueHandle<Self>,
        layer: &LayerSurface,
        configure: LayerSurfaceConfigure,
        _: u32,
    ) {
        let id = {
            let Some(surface) = self
                .surfaces
                .iter_mut()
                .find(|surface| surface.layer.wl_surface() == layer.wl_surface())
            else {
                return;
            };
            let initially_configured = !surface.configured;
            surface.width = NonZeroU32::new(configure.new_size.0)
                .map_or(surface.width.max(1), |value| value.get() as i32);
            surface.height = NonZeroU32::new(configure.new_size.1)
                .map_or(surface.height.max(1), |value| value.get() as i32);
            surface.configured = true;
            surface.keyframes_ready = 0;
            surface.keyframe_fallback = false;
            surface.dirty = true;
            surface.next_frame_at = Instant::now();
            if initially_configured {
                surface.frame_ready = true;
            }
            surface.generation = surface.generation.wrapping_add(1);
            surface.id
        };
        self.ensure_output_renderer(connection, id);
    }
}

impl SeatHandler for App {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seat_state
    }
    fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}

    fn new_capability(
        &mut self,
        _: &Connection,
        qh: &QueueHandle<Self>,
        seat: wl_seat::WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Keyboard && self.keyboard.is_none() {
            match self.seat_state.get_keyboard(qh, &seat, None) {
                Ok(keyboard) => self.keyboard = Some(keyboard),
                Err(error) => self.failure = Some(anyhow!("creating keyboard: {error}")),
            }
        }
        if capability == Capability::Pointer && self.pointer.is_none() {
            match self.seat_state.get_pointer(qh, &seat) {
                Ok(pointer) => self.pointer = Some(pointer),
                Err(error) => self.failure = Some(anyhow!("creating pointer: {error}")),
            }
        }
    }

    fn remove_capability(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: wl_seat::WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Keyboard {
            self.keyboard.take();
        }
        if capability == Capability::Pointer {
            self.pointer.take();
        }
    }
    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}
}

impl KeyboardHandler for App {
    fn enter(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: &wl_surface::WlSurface,
        _: u32,
        _: &[u32],
        _: &[Keysym],
    ) {
    }
    fn leave(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: &wl_surface::WlSurface,
        _: u32,
    ) {
        // Hyprland transfers focus between per-output layer surfaces during startup.
        self.keyboard_transition(KeyboardTransition::FocusLeft);
    }
    fn press_key(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: u32,
        event: KeyEvent,
    ) {
        self.keyboard_transition(KeyboardTransition::KeyPressed(event.keysym));
    }
    fn repeat_key(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: u32,
        _: KeyEvent,
    ) {
    }
    fn release_key(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: u32,
        _: KeyEvent,
    ) {
    }
    fn update_modifiers(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: u32,
        _: Modifiers,
        _: RawModifiers,
        _: u32,
    ) {
    }
}

impl PointerHandler for App {
    fn pointer_frame(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_pointer::WlPointer,
        events: &[PointerEvent],
    ) {
        if !pointer_activity_dismisses(self.test_mode) {
            return;
        }
        for event in events {
            if !self
                .surfaces
                .iter()
                .any(|surface| surface.matches(&event.surface))
            {
                continue;
            }
            match event.kind {
                PointerEventKind::Enter { .. } => self.last_pointer = Some(event.position),
                PointerEventKind::Motion { .. } => {
                    if self
                        .last_pointer
                        .is_some_and(|previous| previous != event.position)
                    {
                        self.request_dismiss();
                    }
                    self.last_pointer = Some(event.position);
                }
                PointerEventKind::Press { .. } => self.request_dismiss(),
                PointerEventKind::Axis {
                    horizontal,
                    vertical,
                    ..
                } if scrolled(&horizontal) || scrolled(&vertical) => self.request_dismiss(),
                PointerEventKind::Leave { .. } => self.last_pointer = None,
                PointerEventKind::Release { .. } | PointerEventKind::Axis { .. } => {}
            }
        }
    }
}

// A scroll's closing stop event carries no distance, so only a real scroll counts as input.
fn scrolled(axis: &AxisScroll) -> bool {
    axis.absolute != 0.0 || axis.discrete != 0 || axis.value120 != 0
}

impl ShmHandler for App {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.shm
    }
}

delegate_registry!(App);
impl ProvidesRegistryState for App {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry_state
    }
    registry_handlers![OutputState, SeatState];
}
smithay_client_toolkit::delegate_dispatch2!(App);

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{
        AxisScroll, GpuHostFrameTiming, GpuHostProfile, KeyboardTransition, Keysym,
        OutputNumberMap, ScreenDistortionSettings, dispatch_timeout_for_deadline,
        host_sample_summary, is_selected_test_screen, output_matches_profile_filter,
        output_matches_test_screen, pointer_activity_dismisses, screen_distortion_is_animated,
        scrolled,
    };
    use crate::options::TestScreenSelection;

    #[test]
    fn gpu_host_profile_tracks_callback_and_render_timings() {
        let start = Instant::now();
        let mut profile = GpuHostProfile::default();
        profile.record_frame_callback(start);
        profile.record_deadline_wait(start + Duration::from_millis(8));
        let callback_to_render =
            profile.take_callback_to_render_ms(start + Duration::from_millis(10));
        profile.record_gpu_timing(
            GpuHostFrameTiming {
                surface_acquire_ms: 0.5,
                encoder_ms: 0.7,
                queue_submit_ms: 0.2,
                queue_present_ms: 0.1,
                frame_host_ms: 1.6,
            },
            callback_to_render,
        );
        profile.record_frame_callback(start + Duration::from_millis(20));

        assert_eq!(profile.callback_to_render_ms, [10.0]);
        assert_eq!(profile.fps_deadline_wait_ms, [8.0]);
        assert_eq!(profile.callback_interval_ms, [20.0]);
        assert_eq!(profile.surface_acquire_ms, [0.5]);
        assert_eq!(profile.encoder_ms, [0.7]);
        assert_eq!(profile.queue_submit_ms, [0.2]);
        assert_eq!(profile.queue_present_ms, [0.1]);
        assert_eq!(profile.frame_host_ms, [1.6]);
    }

    #[test]
    fn host_profile_output_filter_is_opt_in_and_matches_names_exactly() {
        assert!(output_matches_profile_filter(Some("DP-1"), None));
        assert!(output_matches_profile_filter(Some("DP-1"), Some("DP-1")));
        assert!(!output_matches_profile_filter(Some("DP-2"), Some("DP-1")));
        assert!(!output_matches_profile_filter(None, Some("DP-1")));
    }

    #[test]
    fn test_screen_numbering_is_stable_while_outputs_remain_connected() {
        let mut numbers = OutputNumberMap::default();
        assert_eq!(numbers.assign("default"), (1, true));
        assert_eq!(numbers.assign("second"), (2, true));
        assert_eq!(numbers.assign("default"), (1, false));

        assert_eq!(numbers.remove(&"second"), Some(2));
        assert_eq!(numbers.assign("hotplugged"), (3, true));
        assert!(numbers.contains_number(1));
        assert!(numbers.contains_number(3));
        assert!(!numbers.contains_number(2));
    }

    #[test]
    fn test_screen_selection_matches_number_or_all() {
        assert!(output_matches_test_screen(None, 1));
        assert!(output_matches_test_screen(
            Some(TestScreenSelection::All),
            2
        ));
        assert!(output_matches_test_screen(
            Some(TestScreenSelection::Number(
                std::num::NonZeroUsize::new(2).unwrap()
            )),
            2
        ));
        assert!(!output_matches_test_screen(
            Some(TestScreenSelection::Number(
                std::num::NonZeroUsize::new(2).unwrap()
            )),
            1
        ));
    }

    #[test]
    fn disconnecting_only_fails_when_the_selected_number_is_removed() {
        let selected = Some(TestScreenSelection::Number(
            std::num::NonZeroUsize::new(2).unwrap(),
        ));
        assert!(is_selected_test_screen(selected, 2));
        assert!(!is_selected_test_screen(selected, 1));
        assert!(!is_selected_test_screen(Some(TestScreenSelection::All), 2));
        assert!(!is_selected_test_screen(None, 2));
    }

    #[test]
    fn host_profile_p90_uses_nearest_rank_for_small_samples() {
        assert_eq!(host_sample_summary(&[0.1, 0.2]), "n=2 p50=0.150 p90=0.200");
    }

    #[test]
    fn dispatch_timeout_wakes_at_deadline_but_keeps_signal_poll_cap() {
        let now = Instant::now();
        assert_eq!(
            dispatch_timeout_for_deadline(now, None),
            Duration::from_millis(8)
        );
        assert_eq!(
            dispatch_timeout_for_deadline(now, Some(now + Duration::from_millis(3))),
            Duration::from_millis(3)
        );
        assert_eq!(
            dispatch_timeout_for_deadline(now, Some(now + Duration::from_millis(20))),
            Duration::from_millis(8)
        );
        assert_eq!(
            dispatch_timeout_for_deadline(now, Some(now - Duration::from_millis(1))),
            Duration::ZERO
        );
    }

    #[test]
    fn enabled_screen_distortion_keeps_static_scene_rendering() {
        assert!(screen_distortion_is_animated(Some(
            ScreenDistortionSettings {
                strength: 0.35,
                random_seed: 42,
            }
        )));
        assert!(!screen_distortion_is_animated(Some(
            ScreenDistortionSettings {
                strength: 0.0,
                random_seed: 42,
            }
        )));
        assert!(!screen_distortion_is_animated(None));
    }

    #[test]
    fn shm_frame_is_rendered_ahead_but_never_presented_before_fps_deadline() {
        use super::{shm_present_due, shm_render_due};
        let now = std::time::Instant::now();
        let deadline = now + std::time::Duration::from_millis(83);
        assert!(shm_render_due(false, true, false));
        assert!(!shm_render_due(false, true, true));
        assert!(!shm_render_due(false, false, false));
        assert!(shm_render_due(true, false, false));
        assert!(!shm_present_due(true, now, deadline));
        assert!(!shm_present_due(false, deadline, deadline));
        assert!(shm_present_due(true, deadline, deadline));
    }

    #[test]
    fn stale_worker_result_releases_in_flight_state_after_resize() {
        let mut in_flight = true;
        assert!(!super::finish_worker_render(&mut in_flight, 7, 6));
        assert!(!in_flight);
        in_flight = true;
        assert!(super::finish_worker_render(&mut in_flight, 7, 7));
        assert!(!in_flight);
    }

    #[test]
    fn only_a_scroll_with_distance_is_user_activity() {
        let stop = AxisScroll {
            stop: true,
            ..AxisScroll::default()
        };
        assert!(!scrolled(&stop));
        assert!(scrolled(&AxisScroll {
            value120: 120,
            ..AxisScroll::default()
        }));
        assert!(scrolled(&AxisScroll {
            absolute: 4.5,
            ..AxisScroll::default()
        }));
    }

    #[test]
    fn output_focus_transfer_is_not_user_activity() {
        assert!(!KeyboardTransition::FocusLeft.dismisses(false));
        assert!(!KeyboardTransition::FocusLeft.dismisses(true));
    }

    #[test]
    fn test_mode_exits_only_for_q_or_escape() {
        let other_key = KeyboardTransition::KeyPressed(Keysym::a);
        assert!(other_key.dismisses(false));
        assert!(!other_key.dismisses(true));

        for key in [Keysym::q, Keysym::Q, Keysym::Escape] {
            let transition = KeyboardTransition::KeyPressed(key);
            assert!(transition.dismisses(false));
            assert!(transition.dismisses(true));
        }
    }

    #[test]
    fn pointer_activity_is_ignored_only_in_test_mode() {
        assert!(pointer_activity_dismisses(false));
        assert!(!pointer_activity_dismisses(true));
    }
}
