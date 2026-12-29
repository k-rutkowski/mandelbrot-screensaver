//! Offscreen-only performance probe; use `--help` for arguments and scope.

use std::{env, fs, time::Instant};

use anyhow::{Context, Result, bail};
use mandelbrot_screensaver::{
    gpu_perturbation::{GpuPerturbationOptions, generate_image_with_options},
    mandelbrot::{ColorScheme, MandelbrotParams},
};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--help") {
        println!(
            "Usage: gpu_deep_zoom_probe WIDTH HEIGHT ZOOM CENTER_REAL CENTER_IMAG [--profile] [--high-performance] [--bla | --auto-bla] [--compact] [--f32] [--output FILE]\n\
            Offscreen Vulkan SHADER_F64 experiment; not the app renderer. Dispatches are tiled and waited individually. --profile uses timestamps if supported. --bla forces heuristic skipping; --auto-bla pilots whether it may help. --compact disables per-pixel iteration diagnostics. --f32 runs the experimental scaled-f32 inner loop (no SHADER_F64 requirement). --output writes a PPM image."
        );
        return Ok(());
    }
    if args.len() < 5 {
        bail!("expected five positional arguments; use --help for usage");
    }
    let width: u32 = args[0].parse().context("invalid width")?;
    let height: u32 = args[1].parse().context("invalid height")?;
    let zoom: f64 = args[2].parse().context("invalid zoom")?;
    if !zoom.is_finite() || zoom < 1.0 {
        bail!("zoom must be finite and at least 1");
    }
    let mut options = GpuPerturbationOptions::default();
    let mut output = None;
    let mut index = 5;
    while index < args.len() {
        match args[index].as_str() {
            "--profile" => options.profile = true,
            "--high-performance" => options.high_performance = true,
            "--bla" => options.enable_bla = true,
            "--auto-bla" => options.auto_bla = true,
            "--compact" => options.compact_output = true,
            "--f32" => options.scaled_f32 = true,
            "--output" => {
                index += 1;
                output = Some(args.get(index).context("--output requires a path")?);
            }
            option => bail!("unknown option: {option}"),
        }
        index += 1;
    }
    let params = MandelbrotParams {
        center_real: args[3].parse().context("invalid real center")?,
        center_real_low: 0.0,
        center_imaginary: args[4].parse().context("invalid imaginary center")?,
        center_imaginary_low: 0.0,
        view_width: 3.5 / zoom,
        max_iterations: 128 + (32.0 * zoom.log2()).round() as u32,
        color_scheme: ColorScheme::DeepBlue,
        palette_phase: 0.0,
    };
    let started = Instant::now();
    let (image, stats) = generate_image_with_options(width, height, params, options)?;
    println!(
        "pixels={} iterations={} setup_ms={:.3} dispatch_readback_repair_ms={:.3} total_ms={:.3}",
        stats.pixels,
        params.max_iterations,
        stats.setup.as_secs_f64() * 1000.0,
        stats.elapsed.as_secs_f64() * 1000.0,
        started.elapsed().as_secs_f64() * 1000.0
    );
    println!(
        "gpu_ms={:?} max_tile_gpu_ms={:?} tiles={} readback_ms={:?} cpu_processing_ms={:.3}",
        stats.gpu_compute.map(|t| t.as_secs_f64() * 1000.0),
        stats.max_gpu_dispatch.map(|t| t.as_secs_f64() * 1000.0),
        stats.gpu_dispatches,
        stats.readback.map(|t| t.as_secs_f64() * 1000.0),
        stats.cpu_processing.as_secs_f64() * 1000.0
    );
    println!(
        "diagnostics_collected={} loop_visits={} rebase_events={} skipped_iterations={} gpu_glitch_pixels={} gpu_reference_limit_pixels={} cpu_repairs={}",
        stats.diagnostics_collected,
        stats.loop_visits,
        stats.rebase_events,
        stats.skipped_iterations,
        stats.glitch_rebases,
        stats.reference_limit_rebases,
        stats.delta_range_rebases + stats.precision_rebases + stats.reference_limit_repairs
    );
    println!(
        "bla_enabled={} selection_ms={:.3} pilot_advanced={} pilot_skipped={} pilot_truncated={}",
        stats.bla_enabled,
        stats.bla_selection_time.as_secs_f64() * 1000.0,
        stats.bla_pilot_advanced,
        stats.bla_pilot_skipped,
        stats.bla_pilot_truncated
    );
    if let Some(path) = output {
        let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
        for pixel in image.as_chunks::<4>().0 {
            ppm.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
        }
        fs::write(path, ppm).context("writing PPM")?;
    }
    Ok(())
}
