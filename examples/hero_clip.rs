//! Throwaway helper: render one frame through the app's own CPU pipeline with
//! the real effect stack (retro-rounded pixelation, screen distortion at a
//! given strength and effect time). Not part of the normal application.
use anyhow::{Context, Result, bail};
use mandelbrot_screensaver::mandelbrot::{
    ColorScheme, MandelbrotParams, PixelStyle, RenderOptions, ScreenDistortionSettings,
    generate_mandelbrot_image_scaled_with_effects_at_time,
};
use std::fs;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 7 {
        bail!(
            "Usage: hero_clip WIDTH HEIGHT ZOOM CENTER_REAL CENTER_IMAG PALETTE OUTPUT \
             [--pixel-size N --rounded | --distortion F --effect-time T]"
        );
    }
    let width: u32 = args[0].parse().context("invalid width")?;
    let height: u32 = args[1].parse().context("invalid height")?;
    let zoom: f64 = args[2].parse().context("invalid zoom")?;
    if !zoom.is_finite() || zoom < 1.0 {
        bail!("zoom must be finite and at least 1");
    }
    let mut options = RenderOptions::default();
    let mut effect_time = 0.0;
    let mut index = 7;
    while index < args.len() {
        match args[index].as_str() {
            "--pixel-size" => {
                index += 1;
                let size: u32 = args
                    .get(index)
                    .context("--pixel-size requires a value")?
                    .parse()
                    .context("invalid pixel size")?;
                options.pixel_style = PixelStyle {
                    size,
                    rounded: false,
                };
            }
            "--rounded" => options.pixel_style.rounded = true,
            "--distortion" => {
                index += 1;
                let strength: f32 = args
                    .get(index)
                    .context("--distortion requires a value")?
                    .parse()
                    .context("invalid distortion strength")?;
                let mut settings = ScreenDistortionSettings::default();
                settings.strength = strength;
                options.screen_distortion = Some(settings);
            }
            "--effect-time" => {
                index += 1;
                effect_time = args
                    .get(index)
                    .context("--effect-time requires a value")?
                    .parse()
                    .context("invalid effect time")?;
            }
            option => bail!("unknown option: {option}"),
        }
        index += 1;
    }
    let color_scheme = ColorScheme::parse(&args[5])
        .with_context(|| format!("unknown palette '{}'", args[5]))?;
    let params = MandelbrotParams {
        center_real: args[3].parse().context("invalid real center")?,
        center_real_low: 0.0,
        center_imaginary: args[4].parse().context("invalid imaginary center")?,
        center_imaginary_low: 0.0,
        view_width: 3.5 / zoom,
        max_iterations: 128 + (32.0 * zoom.log2()).round() as u32,
        color_scheme,
        palette_phase: 0.0,
    };
    let mut image = vec![0; width as usize * height as usize * 4];
    generate_mandelbrot_image_scaled_with_effects_at_time(
        &mut image,
        width,
        height,
        params,
        options,
        effect_time,
    )?;
    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    for pixel in image.as_chunks::<4>().0 {
        ppm.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
    }
    fs::write(&args[6], ppm).context("writing PPM")?;
    Ok(())
}