use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

use mandelbrot_screensaver::mandelbrot::{
    CrtSettings, EscapeMap, MandelbrotParams, RenderOptions, generate_mandelbrot_image,
    generate_mandelbrot_image_scaled_with_effects,
    generate_mandelbrot_image_scaled_with_effects_at_time,
};
use mandelbrot_screensaver::options::Options;

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const RENDERS: usize = 5;
const PALETTE_FRAMES: usize = 30;
const CRT_RENDER_PAIRS: usize = 20;
const DISTORTION_RENDER_PAIRS: usize = 20;

struct CountingAllocator;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static DEALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            ALLOCATED_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        DEALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.dealloc(pointer, layout) };
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let replacement = unsafe { System.realloc(pointer, layout, new_size) };
        if !replacement.is_null() {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            ALLOCATED_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        }
        replacement
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn main() {
    let params = MandelbrotParams::default();
    let mut pixels = vec![0u8; WIDTH as usize * HEIGHT as usize * 4];
    generate_mandelbrot_image(&mut pixels, WIDTH, HEIGHT, params).expect("warm up renderer");

    let allocations_before = ALLOCATIONS.load(Ordering::Relaxed);
    let deallocations_before = DEALLOCATIONS.load(Ordering::Relaxed);
    let bytes_before = ALLOCATED_BYTES.load(Ordering::Relaxed);
    let started = Instant::now();
    for _ in 0..RENDERS {
        generate_mandelbrot_image(&mut pixels, WIDTH, HEIGHT, black_box(params))
            .expect("render Mandelbrot image");
    }
    let elapsed = started.elapsed();
    let allocations = ALLOCATIONS.load(Ordering::Relaxed) - allocations_before;
    let deallocations = DEALLOCATIONS.load(Ordering::Relaxed) - deallocations_before;
    let allocated_bytes = ALLOCATED_BYTES.load(Ordering::Relaxed) - bytes_before;

    let mut oracle = vec![0u8; pixels.len()];
    generate_mandelbrot_image(&mut oracle, WIDTH, HEIGHT, params).expect("render oracle");
    assert_eq!(pixels, oracle, "Mandelbrot rendering is not deterministic");
    black_box(&pixels);
    let checksum = fnv1a(&pixels);
    println!(
        "mandelbrot-render-bench renders={RENDERS} size={WIDTH}x{HEIGHT} max_iterations={} elapsed_ms={:.3} ms_per_render={:.3} renders_per_second={:.1} allocations={allocations} deallocations={deallocations} allocated_bytes={allocated_bytes} checksum={checksum:016x}",
        params.max_iterations,
        elapsed.as_secs_f64() * 1000.0,
        elapsed.as_secs_f64() * 1000.0 / RENDERS as f64,
        RENDERS as f64 / elapsed.as_secs_f64(),
    );

    let escape_map = EscapeMap::generate(WIDTH, HEIGHT, params).expect("cache escape values");
    let mut palette_pixels = vec![0u8; pixels.len()];
    let palette_phase =
        |frame: usize| 0.35 * (std::f64::consts::TAU * frame as f64 / PALETTE_FRAMES as f64).sin();
    escape_map
        .colorize(&mut palette_pixels, params.color_scheme, palette_phase(0))
        .expect("warm up palette renderer");
    let allocations_before = ALLOCATIONS.load(Ordering::Relaxed);
    let deallocations_before = DEALLOCATIONS.load(Ordering::Relaxed);
    let bytes_before = ALLOCATED_BYTES.load(Ordering::Relaxed);
    let started = Instant::now();
    for frame in 0..PALETTE_FRAMES {
        escape_map
            .colorize(
                &mut palette_pixels,
                params.color_scheme,
                black_box(palette_phase(frame)),
            )
            .expect("recolor cached escape values");
    }
    let palette_elapsed = started.elapsed();
    let allocations = ALLOCATIONS.load(Ordering::Relaxed) - allocations_before;
    let deallocations = DEALLOCATIONS.load(Ordering::Relaxed) - deallocations_before;
    let allocated_bytes = ALLOCATED_BYTES.load(Ordering::Relaxed) - bytes_before;
    let mut palette_oracle = vec![0u8; pixels.len()];
    generate_mandelbrot_image(
        &mut palette_oracle,
        WIDTH,
        HEIGHT,
        MandelbrotParams {
            palette_phase: palette_phase(PALETTE_FRAMES - 1),
            ..params
        },
    )
    .expect("render palette oracle");
    assert_eq!(
        palette_pixels, palette_oracle,
        "cached palette render differs from a full render"
    );
    let palette_checksum = fnv1a(&palette_pixels);
    println!(
        "mandelbrot-palette-bench frames={PALETTE_FRAMES} size={WIDTH}x{HEIGHT} elapsed_ms={:.3} ms_per_frame={:.3} frames_per_second={:.1} allocations={allocations} deallocations={deallocations} allocated_bytes={allocated_bytes} checksum={palette_checksum:016x}",
        palette_elapsed.as_secs_f64() * 1000.0,
        palette_elapsed.as_secs_f64() * 1000.0 / PALETTE_FRAMES as f64,
        PALETTE_FRAMES as f64 / palette_elapsed.as_secs_f64(),
    );

    let crt_settings = CrtSettings {
        scanlines: 0.35,
        vignette: 0.20,
    };
    let baseline_options = RenderOptions::default();
    let crt_options = RenderOptions {
        crt: Some(crt_settings),
        ..baseline_options
    };
    let mut baseline_frame = vec![0u8; pixels.len()];
    let mut crt_frame = vec![0u8; pixels.len()];
    for _ in 0..2 {
        generate_mandelbrot_image_scaled_with_effects(
            &mut baseline_frame,
            WIDTH,
            HEIGHT,
            params,
            baseline_options,
        )
        .expect("warm up baseline CRT benchmark");
        generate_mandelbrot_image_scaled_with_effects(
            &mut crt_frame,
            WIDTH,
            HEIGHT,
            params,
            crt_options,
        )
        .expect("warm up CRT benchmark");
    }
    assert_ne!(
        baseline_frame, crt_frame,
        "CRT effect did not change the frame"
    );

    let mut baseline_elapsed = std::time::Duration::ZERO;
    let mut crt_elapsed = std::time::Duration::ZERO;
    for _ in 0..CRT_RENDER_PAIRS {
        let started = Instant::now();
        generate_mandelbrot_image_scaled_with_effects(
            &mut baseline_frame,
            WIDTH,
            HEIGHT,
            black_box(params),
            baseline_options,
        )
        .expect("render baseline CRT benchmark frame");
        baseline_elapsed += started.elapsed();
        black_box(&baseline_frame);

        let started = Instant::now();
        generate_mandelbrot_image_scaled_with_effects(
            &mut crt_frame,
            WIDTH,
            HEIGHT,
            black_box(params),
            crt_options,
        )
        .expect("render CRT benchmark frame");
        crt_elapsed += started.elapsed();
        black_box(&crt_frame);
    }
    let baseline_ms = baseline_elapsed.as_secs_f64() * 1000.0 / CRT_RENDER_PAIRS as f64;
    let crt_ms = crt_elapsed.as_secs_f64() * 1000.0 / CRT_RENDER_PAIRS as f64;
    println!(
        "mandelbrot-crt-bench pairs={CRT_RENDER_PAIRS} size={WIDTH}x{HEIGHT} scanlines=35% vignette=20% baseline_ms_per_frame={baseline_ms:.3} crt_ms_per_frame={crt_ms:.3} overhead_percent={:.1}",
        (crt_ms / baseline_ms - 1.0) * 100.0,
    );

    let mut distortion_run = Options::default();
    distortion_run.screen_distortion.enabled = true;
    distortion_run.screen_distortion.strength = 35;
    distortion_run
        .initialize_random_seeds()
        .expect("initialize distortion benchmark seed");
    let distortion_options = distortion_run.render_options();
    let distortion_time = 1.1;
    let mut distortion_baseline = vec![0u8; pixels.len()];
    let mut distorted_frame = vec![0u8; pixels.len()];
    for _ in 0..2 {
        generate_mandelbrot_image_scaled_with_effects_at_time(
            &mut distortion_baseline,
            WIDTH,
            HEIGHT,
            params,
            baseline_options,
            distortion_time,
        )
        .expect("warm up baseline distortion benchmark");
        generate_mandelbrot_image_scaled_with_effects_at_time(
            &mut distorted_frame,
            WIDTH,
            HEIGHT,
            params,
            distortion_options,
            distortion_time,
        )
        .expect("warm up screen distortion benchmark");
    }
    assert_ne!(
        distortion_baseline, distorted_frame,
        "screen distortion did not change the frame"
    );

    let allocations_before = ALLOCATIONS.load(Ordering::Relaxed);
    let deallocations_before = DEALLOCATIONS.load(Ordering::Relaxed);
    let bytes_before = ALLOCATED_BYTES.load(Ordering::Relaxed);
    let mut baseline_elapsed = std::time::Duration::ZERO;
    let mut distortion_elapsed = std::time::Duration::ZERO;
    for _ in 0..DISTORTION_RENDER_PAIRS {
        let started = Instant::now();
        generate_mandelbrot_image_scaled_with_effects_at_time(
            &mut distortion_baseline,
            WIDTH,
            HEIGHT,
            black_box(params),
            baseline_options,
            distortion_time,
        )
        .expect("render baseline distortion benchmark frame");
        baseline_elapsed += started.elapsed();
        black_box(&distortion_baseline);

        let started = Instant::now();
        generate_mandelbrot_image_scaled_with_effects_at_time(
            &mut distorted_frame,
            WIDTH,
            HEIGHT,
            black_box(params),
            distortion_options,
            distortion_time,
        )
        .expect("render screen distortion benchmark frame");
        distortion_elapsed += started.elapsed();
        black_box(&distorted_frame);
    }
    let allocations = ALLOCATIONS.load(Ordering::Relaxed) - allocations_before;
    let deallocations = DEALLOCATIONS.load(Ordering::Relaxed) - deallocations_before;
    let allocated_bytes = ALLOCATED_BYTES.load(Ordering::Relaxed) - bytes_before;
    let baseline_ms = baseline_elapsed.as_secs_f64() * 1000.0 / DISTORTION_RENDER_PAIRS as f64;
    let distortion_ms = distortion_elapsed.as_secs_f64() * 1000.0 / DISTORTION_RENDER_PAIRS as f64;
    println!(
        "mandelbrot-distortion-bench pairs={DISTORTION_RENDER_PAIRS} size={WIDTH}x{HEIGHT} strength=35% effect_time={distortion_time:.2}s baseline_ms_per_frame={baseline_ms:.3} distortion_ms_per_frame={distortion_ms:.3} overhead_percent={:.1} allocations={allocations} deallocations={deallocations} allocated_bytes={allocated_bytes}",
        (distortion_ms / baseline_ms - 1.0) * 100.0,
    );
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    })
}
