use std::{env, process::ExitCode, time::Duration};

use anyhow::{Context, Result};
use mandelbrot_screensaver::{
    launch,
    mandelbrot::{MandelbrotParams, generate_mandelbrot_image_scaled_with_effects},
    options,
    options::{Options, RendererMode},
    wayland,
};

const HEADLESS_WIDTH: u32 = 160;
const HEADLESS_HEIGHT: u32 = 90;

fn main() -> ExitCode {
    let parsed = match options::parse() {
        Ok(parsed) => parsed,
        Err(error) => {
            eprintln!("mandelbrot-screensaver: {error:#}");
            return ExitCode::from(2);
        }
    };
    let Some(mut options) = parsed else {
        options::print_help();
        return ExitCode::SUCCESS;
    };
    if let Err(error) = options.initialize_random_seeds() {
        eprintln!("mandelbrot-screensaver: {error:#}");
        return ExitCode::FAILURE;
    }
    if let Some(seed) = options.seed {
        eprintln!("mandelbrot-screensaver: traversal seed={seed}");
    }
    if options.headless {
        return report(run_headless(options));
    }
    report(run_overlay(options))
}

fn report(result: Result<i32>) -> ExitCode {
    match result {
        Ok(code) => ExitCode::from(code.clamp(0, 255) as u8),
        Err(error) => {
            eprintln!("mandelbrot-screensaver: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run_overlay(options: Options) -> Result<i32> {
    let Some(_instance_lock) = launch::acquire_lock() else {
        return Ok(0);
    };
    if env::var_os("WAYLAND_DISPLAY").is_none() && env::var_os("WAYLAND_SOCKET").is_none() {
        anyhow::bail!("no WAYLAND_DISPLAY (use --headless on this box)");
    }
    launch::quiet_walker();
    let terminated = wayland::termination_flag()?;
    let _cursor = launch::CursorGuard::hide();
    let params = base_params(&options);
    let render_options = options.render_options();
    let run_options = wayland::RunOptions {
        renderer_mode: options.renderer,
        render_options,
        show_fps: options.show_fps,
        test_mode: options.test_mode,
        test_screen: options.test_screen,
        traversal_seed: options.seed,
    };
    if options.animation.mode.is_deep() {
        #[cfg(feature = "gpu-deep-zoom-prototype")]
        {
            wayland::run_deep_zoom(
                terminated,
                params,
                options.animation,
                run_options,
                deep_gpu_options(options.renderer == RendererMode::DeepGpuFast),
            )
            .context("deep traversal screensaver failed")?;
            return Ok(0);
        }
        #[cfg(not(feature = "gpu-deep-zoom-prototype"))]
        anyhow::bail!("--renderer=deep-gpu requires a build with the gpu-deep-zoom Cargo feature");
    }
    wayland::run(terminated, params, options.animation, run_options)
        .context("screensaver failed")?;
    Ok(0)
}

fn run_headless(options: Options) -> Result<i32> {
    if options.animation.mode.is_deep() {
        #[cfg(feature = "gpu-deep-zoom-prototype")]
        {
            return run_deep_headless(&options);
        }
        #[cfg(not(feature = "gpu-deep-zoom-prototype"))]
        anyhow::bail!("--renderer=deep-gpu requires a build with the gpu-deep-zoom Cargo feature");
    }
    if options.renderer == RendererMode::Gpu {
        anyhow::bail!("--renderer gpu requires a Wayland display; omit --headless");
    }
    let mut pixels = vec![0; HEADLESS_WIDTH as usize * HEADLESS_HEIGHT as usize * 4];
    let base_params = base_params(&options);
    let params = options.animation.sample(base_params, Duration::ZERO);
    let render_options = options.render_options();
    generate_mandelbrot_image_scaled_with_effects(
        &mut pixels,
        HEADLESS_WIDTH,
        HEADLESS_HEIGHT,
        params,
        render_options,
    )?;
    let colored_pixels = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| pixel[0] != 0 || pixel[1] != 0 || pixel[2] != 0)
        .count();
    println!(
        "effect=mandelbrot color_scheme={} animation={} route_speed={} palette_speed={} start_depth={} fps={} renderer=cpu preset={} detail_level={} resolution_scale={} fxaa={} pixel_size={} rounded_pixels={} size={}x{} colored_pixels={colored_pixels} backend=rust",
        params.color_scheme.name(),
        options.animation.mode.name(),
        options.animation.zoom_speed,
        options.animation.palette_speed,
        options.animation.start_depth,
        options.animation.fps,
        options.preset.name(),
        options.detail_level,
        render_options.resolution_scale,
        options.fxaa,
        render_options.pixel_style.size,
        render_options.pixel_style.rounded,
        HEADLESS_WIDTH,
        HEADLESS_HEIGHT,
    );
    Ok(0)
}

fn base_params(options: &Options) -> MandelbrotParams {
    MandelbrotParams {
        color_scheme: options.color_scheme,
        ..MandelbrotParams::default()
    }
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
fn deep_gpu_options(
    scaled_f32: bool,
) -> mandelbrot_screensaver::gpu_perturbation::GpuPerturbationOptions {
    mandelbrot_screensaver::gpu_perturbation::GpuPerturbationOptions {
        high_performance: true,
        enable_bla: false,
        auto_bla: true,
        compact_output: true,
        profile: false,
        scaled_f32,
    }
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
fn run_deep_headless(options: &Options) -> Result<i32> {
    let params = options
        .animation
        .sample(base_params(options), Duration::ZERO);
    let effects = options.render_options();
    let image = mandelbrot_screensaver::render_deep_zoom_image(
        HEADLESS_WIDTH,
        HEADLESS_HEIGHT,
        params,
        effects,
        deep_gpu_options(options.renderer == RendererMode::DeepGpuFast),
    )?;
    let colored = image
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| pixel[..3] != [0, 0, 0])
        .count();
    println!(
        "effect=mandelbrot color_scheme={} animation={} route_speed={} palette_speed={} fps={} renderer={} preset={} detail_level={} resolution_scale={} fxaa={} pixel_size={} rounded_pixels={} size={HEADLESS_WIDTH}x{HEADLESS_HEIGHT} start_depth={} colored_pixels={colored} backend=vulkan-offscreen",
        params.color_scheme.name(),
        options.animation.mode.name(),
        options.animation.zoom_speed,
        options.animation.palette_speed,
        options.animation.fps,
        options.renderer.name(),
        options.preset.name(),
        options.detail_level,
        effects.resolution_scale,
        effects.fxaa,
        effects.pixel_style.size,
        effects.pixel_style.rounded,
        options.animation.start_depth,
    );
    Ok(0)
}
