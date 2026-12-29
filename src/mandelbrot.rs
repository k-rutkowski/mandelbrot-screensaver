use anyhow::{Result, anyhow, bail};

pub const MIN_RESOLUTION_SCALE: f64 = 0.25;
pub const MAX_RESOLUTION_SCALE: f64 = 1.0;
pub const MIN_PIXEL_SIZE: u32 = 1;
pub const MAX_PIXEL_SIZE: u32 = 64;
pub const MAX_FILM_GRAIN_STRENGTH: u32 = 32;
pub const MAX_FILM_GRAIN_SIZE: u32 = 16;
pub const MAX_FILM_GRAIN_COLOR: f32 = 1.0;
const CPU_RENDER_PARALLEL_THRESHOLD_PIXELS: usize = 64 * 1024;
const MAX_CPU_RENDER_WORKERS: usize = 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PixelStyle {
    pub size: u32,
    pub rounded: bool,
}

impl Default for PixelStyle {
    fn default() -> Self {
        Self {
            size: MIN_PIXEL_SIZE,
            rounded: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FilmGrainSettings {
    /// Noise amplitude in 8-bit channel values.
    pub strength: f32,
    /// Added to the one-pixel base cell size; zero gives one-pixel grain cells.
    pub size: u32,
    /// Color variation from 0 (monochrome) to 1 (full color).
    pub color: f32,
    /// Randomly assigned once per run and never user-configurable.
    pub(crate) random_seed: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CrtSettings {
    /// Darkening applied to output-row scanline bands, in the range 0..1.
    pub scanlines: f32,
    /// Edge darkening applied toward the screen corners, in the range 0..1.
    pub vignette: f32,
}

impl CrtSettings {
    pub fn validate(self) -> Result<()> {
        if !self.scanlines.is_finite() || !(0.0..=1.0).contains(&self.scanlines) {
            bail!("CRT scanline strength must be between 0 and 1");
        }
        if !self.vignette.is_finite() || !(0.0..=1.0).contains(&self.vignette) {
            bail!("CRT vignette strength must be between 0 and 1");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScreenDistortionSettings {
    /// Maximum glitch strength, normalized to 0..1.
    pub strength: f32,
    /// Selected once per launch; stable across frames in the run.
    pub(crate) random_seed: u32,
}

impl ScreenDistortionSettings {
    pub fn validate(self) -> Result<()> {
        if !self.strength.is_finite() || !(0.0..=1.0).contains(&self.strength) {
            bail!("screen distortion strength must be between 0 and 1");
        }
        Ok(())
    }
}

impl FilmGrainSettings {
    pub fn validate(self) -> Result<()> {
        if !self.strength.is_finite()
            || !(0.0..=MAX_FILM_GRAIN_STRENGTH as f32).contains(&self.strength)
        {
            bail!("film grain strength must be between 0 and {MAX_FILM_GRAIN_STRENGTH}");
        }
        if self.size > MAX_FILM_GRAIN_SIZE {
            bail!("film grain size must be between 0 and {MAX_FILM_GRAIN_SIZE}");
        }
        if !self.color.is_finite() || !(0.0..=MAX_FILM_GRAIN_COLOR).contains(&self.color) {
            bail!("film grain color must be between 0 and 1");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderOptions {
    pub resolution_scale: f64,
    pub fxaa: bool,
    pub pixel_style: PixelStyle,
    pub film_grain: Option<FilmGrainSettings>,
    pub crt: Option<CrtSettings>,
    pub screen_distortion: Option<ScreenDistortionSettings>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            resolution_scale: MAX_RESOLUTION_SCALE,
            fxaa: false,
            pixel_style: PixelStyle::default(),
            film_grain: None,
            crt: None,
            screen_distortion: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ColorScheme {
    #[default]
    DeepBlue,
    Fire,
    Ice,
    Forest,
    Sunset,
    Purple,
    Grayscale,
    Neon,
    Amber,
    Green,
}

impl ColorScheme {
    pub const ALL: [Self; 10] = [
        Self::DeepBlue,
        Self::Fire,
        Self::Ice,
        Self::Forest,
        Self::Sunset,
        Self::Purple,
        Self::Grayscale,
        Self::Neon,
        Self::Amber,
        Self::Green,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::DeepBlue => "deep-blue",
            Self::Fire => "fire",
            Self::Ice => "ice",
            Self::Forest => "forest",
            Self::Sunset => "sunset",
            Self::Purple => "purple",
            Self::Grayscale => "grayscale",
            Self::Neon => "neon",
            Self::Amber => "amber",
            Self::Green => "green",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "deep-blue" => Some(Self::DeepBlue),
            "fire" => Some(Self::Fire),
            "ice" => Some(Self::Ice),
            "forest" => Some(Self::Forest),
            "sunset" => Some(Self::Sunset),
            "purple" => Some(Self::Purple),
            "grayscale" => Some(Self::Grayscale),
            "neon" => Some(Self::Neon),
            "amber" => Some(Self::Amber),
            "green" => Some(Self::Green),
            _ => None,
        }
    }

    pub const fn names() -> &'static str {
        "deep-blue, fire, ice, forest, sunset, purple, grayscale, neon, amber, green"
    }

    pub(crate) const fn gpu_palette(self) -> (f32, f32, u32) {
        match self {
            Self::DeepBlue => (std::f32::consts::TAU / 3.0, 0.48, 0),
            Self::Fire => (0.0, 0.64, 0),
            Self::Ice => (std::f32::consts::PI, 0.60, 0),
            Self::Forest => (4.0 * std::f32::consts::PI / 3.0, 0.58, 0),
            Self::Sunset => (5.0 * std::f32::consts::PI / 3.0, 0.64, 0),
            Self::Purple => (std::f32::consts::PI / 3.0, 0.64, 0),
            Self::Grayscale => (0.0, 1.0, 1),
            Self::Neon => (std::f32::consts::PI / 6.0, 0.80, 0),
            Self::Amber => (0.0, 1.0, 2),
            Self::Green => (0.0, 1.0, 3),
        }
    }

    pub(crate) fn color(self, smooth_iteration: f64, palette_phase: f64) -> [u8; 4] {
        if matches!(self, Self::Grayscale | Self::Amber | Self::Green) {
            let pulse = 1.0 + 0.2 * palette_phase.sin();
            let value = pulse * 255.0 * (1.0 - (-smooth_iteration / 24.0).exp());
            let (blue, green, red) = match self {
                Self::Grayscale => (value, value, value),
                Self::Amber => (value * 0.10, value * 0.62, value),
                Self::Green => (value * 0.20, value, value * 0.12),
                _ => unreachable!(),
            };
            return [
                blue.round() as u8,
                green.round() as u8,
                red.round() as u8,
                255,
            ];
        }

        let (hue_offset, brightness) = match self {
            Self::DeepBlue => (std::f64::consts::TAU / 3.0, 0.48),
            Self::Fire => (0.0, 0.64),
            Self::Ice => (std::f64::consts::PI, 0.60),
            Self::Forest => (4.0 * std::f64::consts::PI / 3.0, 0.58),
            Self::Sunset => (5.0 * std::f64::consts::PI / 3.0, 0.64),
            Self::Purple => (std::f64::consts::PI / 3.0, 0.64),
            Self::Neon => (std::f64::consts::PI / 6.0, 0.80),
            Self::Grayscale | Self::Amber | Self::Green => unreachable!(),
        };
        let phase = smooth_iteration * 0.055 + hue_offset + palette_phase;
        let channel =
            |offset: f64| (brightness * 127.5 * (1.0 + (phase + offset).cos())).round() as u8;
        [channel(4.18879), channel(2.094395), channel(0.0), 255]
    }
}

/// View and detail controls for generating a static Mandelbrot image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MandelbrotParams {
    /// Center of the view on the real axis.
    pub center_real: f64,
    /// Low-order residual for a deep center not representable in `center_real` alone.
    pub center_real_low: f64,
    /// Center of the view on the imaginary axis.
    pub center_imaginary: f64,
    /// Low-order residual for a deep center not representable in `center_imaginary` alone.
    pub center_imaginary_low: f64,
    /// Width of the view in the complex plane. Height follows the image aspect ratio.
    pub view_width: f64,
    /// Maximum orbit iterations before a point is considered part of the set.
    pub max_iterations: u32,
    pub color_scheme: ColorScheme,
    /// Small palette offset in radians, used for palette animation.
    pub palette_phase: f64,
}

impl Default for MandelbrotParams {
    fn default() -> Self {
        Self {
            center_real: -0.5,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            view_width: 3.5,
            max_iterations: 128,
            color_scheme: ColorScheme::default(),
            palette_phase: 0.0,
        }
    }
}

/// Generate a Mandelbrot image into a Wayland-compatible `ARGB8888` buffer.
///
/// Pixels are written as native little-endian BGRA bytes with opaque alpha.
/// The caller controls the view and iteration detail through `params`.
pub fn generate_mandelbrot_image(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    params: MandelbrotParams,
) -> Result<()> {
    generate_mandelbrot_image_inner(pixels, width, height, params, false)
}

pub(crate) fn generate_mandelbrot_image_adaptive(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    params: MandelbrotParams,
    adaptive_aa: bool,
) -> Result<()> {
    generate_mandelbrot_image_inner(pixels, width, height, params, adaptive_aa)
}

fn generate_mandelbrot_image_inner(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    params: MandelbrotParams,
    adaptive_aa: bool,
) -> Result<()> {
    if adaptive_aa {
        return EscapeMap::generate_with_adaptive_aa(width, height, params, true)?.colorize(
            pixels,
            params.color_scheme,
            params.palette_phase,
        );
    }

    let (pixel_count, left, top, step_real, step_imaginary) =
        image_geometry(width, height, params)?;
    let byte_count = pixel_count
        .checked_mul(4)
        .ok_or_else(|| anyhow!("image buffer is too large"))?;
    if pixels.len() < byte_count {
        bail!("pixel buffer is smaller than the image dimensions");
    }

    let workers = cpu_render_workers(pixel_count, height);
    render_mandelbrot_rows_parallel(
        &mut pixels[..byte_count],
        width,
        height,
        params,
        (left, top, step_real, step_imaginary),
        workers,
    );
    Ok(())
}

pub(crate) fn cpu_render_workers(pixel_count: usize, height: u32) -> usize {
    if pixel_count < CPU_RENDER_PARALLEL_THRESHOLD_PIXELS {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_CPU_RENDER_WORKERS)
            .min(height.max(1) as usize)
    }
}

fn render_mandelbrot_rows_parallel(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    params: MandelbrotParams,
    geometry: (f64, f64, f64, f64),
    workers: usize,
) {
    #[cfg(target_arch = "x86_64")]
    let render_rows: CpuRowRenderer = if std::is_x86_feature_detected!("avx2") {
        render_mandelbrot_rows_avx2
    } else {
        render_mandelbrot_rows
    };
    #[cfg(not(target_arch = "x86_64"))]
    let render_rows: CpuRowRenderer = render_mandelbrot_rows;
    render_mandelbrot_rows_parallel_with(
        pixels,
        width,
        height,
        params,
        geometry,
        workers,
        render_rows,
    );
}

type CpuRowRenderer = fn(&mut [u8], usize, usize, MandelbrotParams, (f64, f64, f64, f64));

fn render_mandelbrot_rows_parallel_with(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    params: MandelbrotParams,
    geometry: (f64, f64, f64, f64),
    workers: usize,
    render_rows: CpuRowRenderer,
) {
    let width = width as usize;
    let height = height as usize;
    let row_bytes = width * 4;
    let workers = workers.max(1).min(height);
    let rows_per_worker = height.div_ceil(workers);
    let (left, top, step_real, step_imaginary) = geometry;

    if workers == 1 {
        render_rows(pixels, width, 0, params, geometry);
        return;
    }

    std::thread::scope(|scope| {
        for (block, rows) in pixels.chunks_mut(rows_per_worker * row_bytes).enumerate() {
            let first_y = block * rows_per_worker;
            scope.spawn(move || {
                render_rows(
                    rows,
                    width,
                    first_y,
                    params,
                    (left, top, step_real, step_imaginary),
                );
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
fn render_mandelbrot_rows_avx2(
    pixels: &mut [u8],
    width: usize,
    first_y: usize,
    params: MandelbrotParams,
    geometry: (f64, f64, f64, f64),
) {
    if !std::is_x86_feature_detected!("avx2") {
        return render_mandelbrot_rows(pixels, width, first_y, params, geometry);
    }
    // The feature check above guarantees that the CPU can execute AVX2.
    unsafe { render_mandelbrot_rows_avx2_inner(pixels, width, first_y, params, geometry) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn render_mandelbrot_rows_avx2_inner(
    pixels: &mut [u8],
    width: usize,
    first_y: usize,
    params: MandelbrotParams,
    (left, top, step_real, step_imaginary): (f64, f64, f64, f64),
) {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_pd();
    let two = _mm256_set1_pd(2.0);
    let four = _mm256_set1_pd(4.0);
    for (local_y, row) in pixels.chunks_exact_mut(width * 4).enumerate() {
        let y = first_y + local_y;
        let imaginary = top - (f64::from(y as u32) + 0.5) * step_imaginary;
        let imaginary_vector = _mm256_set1_pd(imaginary);
        let (blocks, remainder) = row.as_chunks_mut::<16>();
        for (block, bytes) in blocks.iter_mut().enumerate() {
            let first_x = block * 4;
            let real = std::array::from_fn::<_, 4, _>(|lane| {
                left + (f64::from((first_x + lane) as u32) + 0.5) * step_real
            });
            let cr = _mm256_set_pd(real[3], real[2], real[1], real[0]);
            let lane = |index: usize| {
                if belongs_to_main_cardioid_or_bulb(real[index], imaginary) {
                    0_i64
                } else {
                    -1_i64
                }
            };
            let mut active =
                _mm256_castsi256_pd(_mm256_set_epi64x(lane(3), lane(2), lane(1), lane(0)));
            let mut zr = zero;
            let mut zi = zero;
            let mut escaped_magnitude = zero;
            let mut iterations = _mm256_setzero_si256();
            // Lanes stop counting independently at exactly the scalar escape step.
            for _ in 0..params.max_iterations {
                if _mm256_movemask_pd(active) == 0 {
                    break;
                }
                let next_real = _mm256_add_pd(
                    _mm256_sub_pd(_mm256_mul_pd(zr, zr), _mm256_mul_pd(zi, zi)),
                    cr,
                );
                let next_imaginary =
                    _mm256_add_pd(_mm256_mul_pd(_mm256_mul_pd(two, zr), zi), imaginary_vector);
                zr = next_real;
                zi = next_imaginary;
                let magnitude = _mm256_add_pd(_mm256_mul_pd(zr, zr), _mm256_mul_pd(zi, zi));
                iterations = _mm256_sub_epi64(iterations, _mm256_castpd_si256(active));
                let still_active =
                    _mm256_and_pd(active, _mm256_cmp_pd::<_CMP_LE_OQ>(magnitude, four));
                let escaped = _mm256_andnot_pd(still_active, active);
                escaped_magnitude = _mm256_blendv_pd(escaped_magnitude, magnitude, escaped);
                active = still_active;
            }
            let mut magnitudes = [0.0; 4];
            let mut counts = [0_u64; 4];
            unsafe {
                _mm256_storeu_pd(magnitudes.as_mut_ptr(), escaped_magnitude);
                _mm256_storeu_si256(counts.as_mut_ptr().cast(), iterations);
            }
            for (index, pixel) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let magnitude_squared = magnitudes[index];
                let color = if magnitude_squared > 4.0 || !magnitude_squared.is_finite() {
                    let iteration = counts[index] as f64;
                    let smooth_iteration = if magnitude_squared.is_finite() {
                        iteration + 1.0 - (magnitude_squared.sqrt().ln().ln() / 2.0_f64.ln())
                    } else {
                        iteration
                    };
                    params
                        .color_scheme
                        .color(smooth_iteration, params.palette_phase)
                } else {
                    [0, 0, 0, 255]
                };
                pixel.copy_from_slice(&color);
            }
        }
        let first_x = width - width % 4;
        for (lane, pixel) in remainder.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let real = left + (f64::from((first_x + lane) as u32) + 0.5) * step_real;
            pixel.copy_from_slice(&pixel_color(
                real,
                imaginary,
                params.max_iterations,
                params.color_scheme,
                params.palette_phase,
            ));
        }
    }
}

fn render_mandelbrot_rows(
    pixels: &mut [u8],
    width: usize,
    first_y: usize,
    params: MandelbrotParams,
    (left, top, step_real, step_imaginary): (f64, f64, f64, f64),
) {
    let row_bytes = width * 4;
    for (local_y, row) in pixels.chunks_exact_mut(row_bytes).enumerate() {
        let y = first_y + local_y;
        let imaginary = top - (f64::from(y as u32) + 0.5) * step_imaginary;
        for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let real = left + (f64::from(x as u32) + 0.5) * step_real;
            let color = pixel_color(
                real,
                imaginary,
                params.max_iterations,
                params.color_scheme,
                params.palette_phase,
            );
            pixel.copy_from_slice(&color);
        }
    }
}

/// Render at a scaled internal resolution and bilinearly upscale into the output buffer.
pub fn generate_mandelbrot_image_scaled(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    params: MandelbrotParams,
    resolution_scale: f64,
) -> Result<()> {
    generate_mandelbrot_image_scaled_with_fxaa(
        pixels,
        width,
        height,
        params,
        resolution_scale,
        false,
    )
}

pub fn generate_mandelbrot_image_scaled_with_fxaa(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    params: MandelbrotParams,
    resolution_scale: f64,
    fxaa: bool,
) -> Result<()> {
    generate_mandelbrot_image_scaled_with_effects(
        pixels,
        width,
        height,
        params,
        RenderOptions {
            resolution_scale,
            fxaa,
            ..RenderOptions::default()
        },
    )
}

pub fn generate_mandelbrot_image_scaled_with_effects(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    params: MandelbrotParams,
    options: RenderOptions,
) -> Result<()> {
    generate_mandelbrot_image_scaled_with_effects_at_time(
        pixels, width, height, params, options, 0.0,
    )
}

/// Render a frame with time-based effects sampled at `effect_time` seconds.
/// This makes an animated effect frame independently reproducible.
pub fn generate_mandelbrot_image_scaled_with_effects_at_time(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    params: MandelbrotParams,
    options: RenderOptions,
    effect_time: f64,
) -> Result<()> {
    let RenderOptions {
        resolution_scale,
        fxaa,
        pixel_style,
        film_grain,
        crt,
        screen_distortion,
    } = options;
    validate_pixel_style(pixel_style)?;
    if let Some(settings) = film_grain {
        settings.validate()?;
    }
    if let Some(settings) = crt {
        settings.validate()?;
    }
    let (render_width, render_height) = scaled_dimensions(width, height, resolution_scale)?;
    if pixel_style.size > MIN_PIXEL_SIZE {
        let render_len = pixel_buffer_len(render_width, render_height)?;
        let mut rendered = vec![0; render_len];
        generate_mandelbrot_image_inner(&mut rendered, render_width, render_height, params, false)?;
        apply_pixelation_bgra(
            &rendered,
            (render_width, render_height),
            pixels,
            (width, height),
            pixel_style,
        )?;
    } else if (render_width, render_height) == (width, height) {
        generate_mandelbrot_image(pixels, width, height, params)?;
    } else {
        let render_len = pixel_buffer_len(render_width, render_height)?;
        let mut rendered = vec![0; render_len];
        generate_mandelbrot_image_inner(&mut rendered, render_width, render_height, params, true)?;
        upscale_bgra_bilinear(
            &rendered,
            render_width,
            render_height,
            pixels,
            width,
            height,
        )?;
    }

    if let Some(settings) = screen_distortion {
        apply_screen_distortion_bgra(pixels, width, height, settings, effect_time)?;
    }
    if fxaa {
        apply_fxaa_bgra(pixels, width, height)?;
    }
    if let Some(settings) = crt {
        apply_crt_bgra(pixels, width, height, settings)?;
    }
    if let Some(settings) = film_grain {
        apply_film_grain_bgra(pixels, width, height, settings)?;
    }
    Ok(())
}

pub(crate) fn validate_pixel_style(pixel_style: PixelStyle) -> Result<()> {
    if !(MIN_PIXEL_SIZE..=MAX_PIXEL_SIZE).contains(&pixel_style.size) {
        bail!("pixel size must be between {MIN_PIXEL_SIZE} and {MAX_PIXEL_SIZE}");
    }
    if pixel_style.rounded && pixel_style.size == MIN_PIXEL_SIZE {
        bail!("rounded pixel style requires block size greater than 1");
    }
    Ok(())
}

pub(crate) fn scaled_dimensions(
    width: u32,
    height: u32,
    resolution_scale: f64,
) -> Result<(u32, u32)> {
    if width == 0 || height == 0 {
        bail!("image dimensions must be positive");
    }
    if !resolution_scale.is_finite()
        || !(MIN_RESOLUTION_SCALE..=MAX_RESOLUTION_SCALE).contains(&resolution_scale)
    {
        bail!("resolution scale must be between 0.25 and 1.0");
    }
    let scaled = |dimension: u32| {
        ((f64::from(dimension) * resolution_scale).round() as u32).clamp(1, dimension)
    };
    Ok((scaled(width), scaled(height)))
}

pub(crate) fn upscale_bgra_bilinear(
    source: &[u8],
    source_width: u32,
    source_height: u32,
    destination: &mut [u8],
    destination_width: u32,
    destination_height: u32,
) -> Result<()> {
    let source_len = pixel_buffer_len(source_width, source_height)?;
    let destination_len = pixel_buffer_len(destination_width, destination_height)?;
    if source.len() < source_len || destination.len() < destination_len {
        bail!("pixel buffer is smaller than the image dimensions");
    }
    if (source_width, source_height) == (destination_width, destination_height) {
        destination[..destination_len].copy_from_slice(&source[..source_len]);
        return Ok(());
    }

    let src_w = source_width as usize;
    let src_h = source_height as usize;
    let dst_w = destination_width as usize;
    let dst_h = destination_height as usize;
    for y in 0..dst_h {
        let source_y =
            ((y as f64 + 0.5) * src_h as f64 / dst_h as f64 - 0.5).clamp(0.0, (src_h - 1) as f64);
        let y0 = source_y.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = (source_y - y0 as f64) as f32;
        for x in 0..dst_w {
            let source_x = ((x as f64 + 0.5) * src_w as f64 / dst_w as f64 - 0.5)
                .clamp(0.0, (src_w - 1) as f64);
            let x0 = source_x.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = (source_x - x0 as f64) as f32;
            let p00 = (y0 * src_w + x0) * 4;
            let p10 = (y0 * src_w + x1) * 4;
            let p01 = (y1 * src_w + x0) * 4;
            let p11 = (y1 * src_w + x1) * 4;
            let out = (y * dst_w + x) * 4;
            for channel in 0..4 {
                let top = f32::from(source[p00 + channel]) * (1.0 - fx)
                    + f32::from(source[p10 + channel]) * fx;
                let bottom = f32::from(source[p01 + channel]) * (1.0 - fx)
                    + f32::from(source[p11 + channel]) * fx;
                destination[out + channel] = (top * (1.0 - fy) + bottom * fy).round() as u8;
            }
        }
    }
    Ok(())
}

/// Equivalent bilinear scaling with a precomputed horizontal mapping and
/// distributed output rows, without changing rounding.
pub(crate) fn upscale_bgra_bilinear_parallel(
    source: &[u8],
    source_width: u32,
    source_height: u32,
    destination: &mut [u8],
    destination_width: u32,
    destination_height: u32,
) -> Result<()> {
    let source_len = pixel_buffer_len(source_width, source_height)?;
    let destination_len = pixel_buffer_len(destination_width, destination_height)?;
    if source.len() < source_len || destination.len() < destination_len {
        bail!("pixel buffer is smaller than the image dimensions");
    }
    if (source_width, source_height) == (destination_width, destination_height) {
        destination[..destination_len].copy_from_slice(&source[..source_len]);
        return Ok(());
    }
    let src_w = source_width as usize;
    let src_h = source_height as usize;
    let dst_w = destination_width as usize;
    let dst_h = destination_height as usize;
    let columns: Vec<_> = (0..dst_w)
        .map(|x| {
            let source_x = ((x as f64 + 0.5) * src_w as f64 / dst_w as f64 - 0.5)
                .clamp(0.0, (src_w - 1) as f64);
            let x0 = source_x.floor() as usize;
            (
                x0 * 4,
                (x0 + 1).min(src_w - 1) * 4,
                (source_x - x0 as f64) as f32,
            )
        })
        .collect();
    let workers = if dst_h < 128 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8)
    };
    let rows_per_worker = dst_h.div_ceil(workers);
    let row_bytes = dst_w * 4;
    std::thread::scope(|scope| {
        for (block, destination_rows) in destination[..destination_len]
            .chunks_mut(rows_per_worker * row_bytes)
            .enumerate()
        {
            let columns = &columns;
            scope.spawn(move || {
                for (local_y, row) in destination_rows.chunks_mut(row_bytes).enumerate() {
                    let y = block * rows_per_worker + local_y;
                    let source_y = ((y as f64 + 0.5) * src_h as f64 / dst_h as f64 - 0.5)
                        .clamp(0.0, (src_h - 1) as f64);
                    let y0 = source_y.floor() as usize;
                    let y1 = (y0 + 1).min(src_h - 1);
                    let fy = (source_y - y0 as f64) as f32;
                    let row0 = &source[y0 * src_w * 4..(y0 + 1) * src_w * 4];
                    let row1 = &source[y1 * src_w * 4..(y1 + 1) * src_w * 4];
                    for (pixel, &(x0, x1, fx)) in row.as_chunks_mut::<4>().0.iter_mut().zip(columns)
                    {
                        for channel in 0..4 {
                            let top = f32::from(row0[x0 + channel]) * (1.0 - fx)
                                + f32::from(row0[x1 + channel]) * fx;
                            let bottom = f32::from(row1[x0 + channel]) * (1.0 - fx)
                                + f32::from(row1[x1 + channel]) * fx;
                            pixel[channel] = (top * (1.0 - fy) + bottom * fy).round() as u8;
                        }
                    }
                }
            });
        }
    });
    Ok(())
}

pub(crate) fn apply_pixelation_bgra(
    source: &[u8],
    source_size: (u32, u32),
    destination: &mut [u8],
    destination_size: (u32, u32),
    pixel_style: PixelStyle,
) -> Result<()> {
    validate_pixel_style(pixel_style)?;
    let (source_width, source_height) = source_size;
    let (destination_width, destination_height) = destination_size;
    let source_len = pixel_buffer_len(source_width, source_height)?;
    let destination_len = pixel_buffer_len(destination_width, destination_height)?;
    if source.len() < source_len || destination.len() < destination_len {
        bail!("pixel buffer is smaller than the image dimensions");
    }

    let block_size = pixel_style.size as usize;
    let source_width = source_width as usize;
    let source_height = source_height as usize;
    let destination_width = destination_width as usize;
    let destination_height = destination_height as usize;
    for cell_y in (0..destination_height).step_by(block_size) {
        let cell_height = block_size.min(destination_height - cell_y);
        let center_y = cell_y as f64 + cell_height as f64 * 0.5;
        let source_y = ((center_y * source_height as f64 / destination_height as f64).floor()
            as usize)
            .min(source_height - 1);
        for cell_x in (0..destination_width).step_by(block_size) {
            let cell_width = block_size.min(destination_width - cell_x);
            let center_x = cell_x as f64 + cell_width as f64 * 0.5;
            let source_x = ((center_x * source_width as f64 / destination_width as f64).floor()
                as usize)
                .min(source_width - 1);
            let source_offset = (source_y * source_width + source_x) * 4;
            for y in cell_y..cell_y + cell_height {
                for x in cell_x..cell_x + cell_width {
                    let coverage = if pixel_style.rounded {
                        rounded_pixel_coverage(x, y, cell_x, cell_y, cell_width, cell_height)
                    } else {
                        1.0
                    };
                    let destination_offset = (y * destination_width + x) * 4;
                    for channel in 0..3 {
                        destination[destination_offset + channel] =
                            (f64::from(source[source_offset + channel]) * coverage).round() as u8;
                    }
                    destination[destination_offset + 3] = 255;
                }
            }
        }
    }
    Ok(())
}

fn rounded_pixel_coverage(
    x: usize,
    y: usize,
    cell_x: usize,
    cell_y: usize,
    cell_width: usize,
    cell_height: usize,
) -> f64 {
    let width = cell_width as f64;
    let height = cell_height as f64;
    let radius = width.min(height) * 0.22;
    let qx = ((x as f64 + 0.5) - (cell_x as f64 + width * 0.5)).abs() - (width * 0.5 - radius);
    let qy = ((y as f64 + 0.5) - (cell_y as f64 + height * 0.5)).abs() - (height * 0.5 - radius);
    let outside = qx.max(0.0).hypot(qy.max(0.0));
    let distance = outside + qx.max(qy).min(0.0) - radius;
    1.0 - smoothstep(-0.5, 0.5, distance)
}

fn smoothstep(edge0: f64, edge1: f64, value: f64) -> f64 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(crate) fn apply_fxaa_bgra(pixels: &mut [u8], width: u32, height: u32) -> Result<()> {
    let byte_count = pixel_buffer_len(width, height)?;
    if pixels.len() < byte_count {
        bail!("pixel buffer is smaller than the image dimensions");
    }
    if width < 3 || height < 3 {
        return Ok(());
    }

    let source = pixels[..byte_count].to_vec();
    let width_usize = width as usize;
    let height_usize = height as usize;
    for y in 1..height_usize - 1 {
        for x in 1..width_usize - 1 {
            let center = sample_bgra_rgb(&source, width_usize, x, y);
            let luma_center = fxaa_luma(center);
            let luma_nw = fxaa_luma(sample_bgra_rgb(&source, width_usize, x - 1, y - 1));
            let luma_ne = fxaa_luma(sample_bgra_rgb(&source, width_usize, x + 1, y - 1));
            let luma_sw = fxaa_luma(sample_bgra_rgb(&source, width_usize, x - 1, y + 1));
            let luma_se = fxaa_luma(sample_bgra_rgb(&source, width_usize, x + 1, y + 1));
            let luma_min = luma_center
                .min(luma_nw)
                .min(luma_ne)
                .min(luma_sw)
                .min(luma_se);
            let luma_max = luma_center
                .max(luma_nw)
                .max(luma_ne)
                .max(luma_sw)
                .max(luma_se);
            let threshold = (luma_max * 0.125).max(0.0625);
            if luma_max - luma_min < threshold {
                continue;
            }

            let mut direction_x = -((luma_nw + luma_ne) - (luma_sw + luma_se));
            let mut direction_y = (luma_nw + luma_sw) - (luma_ne + luma_se);
            let direction_reduce =
                (((luma_nw + luma_ne + luma_sw + luma_se) * 0.25) * 0.125).max(1.0 / 128.0);
            let reciprocal = 1.0 / (direction_x.abs().min(direction_y.abs()) + direction_reduce);
            direction_x = (direction_x * reciprocal).clamp(-8.0, 8.0);
            direction_y = (direction_y * reciprocal).clamp(-8.0, 8.0);

            let rgb_a = average_rgb(
                sample_bgra_rgb_bilinear(
                    &source,
                    width_usize,
                    height_usize,
                    x as f32 + direction_x * (1.0 / 3.0 - 0.5),
                    y as f32 + direction_y * (1.0 / 3.0 - 0.5),
                ),
                sample_bgra_rgb_bilinear(
                    &source,
                    width_usize,
                    height_usize,
                    x as f32 + direction_x * (2.0 / 3.0 - 0.5),
                    y as f32 + direction_y * (2.0 / 3.0 - 0.5),
                ),
            );
            let rgb_b = average_rgb(
                rgb_a,
                average_rgb(
                    sample_bgra_rgb_bilinear(
                        &source,
                        width_usize,
                        height_usize,
                        x as f32 - direction_x * 0.5,
                        y as f32 - direction_y * 0.5,
                    ),
                    sample_bgra_rgb_bilinear(
                        &source,
                        width_usize,
                        height_usize,
                        x as f32 + direction_x * 0.5,
                        y as f32 + direction_y * 0.5,
                    ),
                ),
            );
            let luma_b = fxaa_luma(rgb_b);
            let color = if luma_b < luma_min || luma_b > luma_max {
                rgb_a
            } else {
                rgb_b
            };
            let offset = (y * width_usize + x) * 4;
            pixels[offset] = color[2].round().clamp(0.0, 255.0) as u8;
            pixels[offset + 1] = color[1].round().clamp(0.0, 255.0) as u8;
            pixels[offset + 2] = color[0].round().clamp(0.0, 255.0) as u8;
        }
    }
    Ok(())
}

const DISTORTION_EVENT_PERIOD: f32 = 5.0;
const DISTORTION_EVENT_DURATION: f32 = 0.55;

pub(crate) fn apply_screen_distortion_bgra(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    settings: ScreenDistortionSettings,
    time: f64,
) -> Result<()> {
    settings.validate()?;
    if !time.is_finite() || time < 0.0 {
        bail!("screen distortion time must be finite and nonnegative");
    }
    let byte_count = pixel_buffer_len(width, height)?;
    if pixels.len() < byte_count {
        bail!("pixel buffer is smaller than the image dimensions");
    }
    if settings.strength == 0.0 {
        return Ok(());
    }

    let source = pixels[..byte_count].to_vec();
    let width_usize = width as usize;
    let height_usize = height as usize;
    let width_f32 = width as f32;
    let height_f32 = height as f32;
    let time = time as f32;
    let (burst, event_seed) = screen_distortion_burst(time, settings.random_seed);
    let time_step = (time * 12.0).floor() as u32;
    let strength = settings.strength;
    let rgb_split = 0.004 * strength * burst;
    let rgb_split_pixels = (rgb_split * width_f32).round() as usize;
    let screen_x: Vec<_> = (0..width_usize)
        .map(|x| (x as f32 + 0.5) / width_f32)
        .collect();
    let workers = if height_usize < 64 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(4)
    };
    let rows_per_worker = height_usize.div_ceil(workers);
    let row_bytes = width_usize * 4;
    std::thread::scope(|scope| {
        for (block, destination_rows) in pixels[..byte_count]
            .chunks_mut(rows_per_worker * row_bytes)
            .enumerate()
        {
            let source = &source;
            let screen_x = &screen_x;
            scope.spawn(move || {
                for (local_y, row) in destination_rows.chunks_mut(row_bytes).enumerate() {
                    let y = block * rows_per_worker + local_y;
                    let screen_y = (y as f32 + 0.5) / height_f32;
                    let band = (screen_y * 24.0).floor() as u32;
                    let hit = distortion_random(event_seed, band ^ time_step.wrapping_mul(7))
                        > 1.0 - 0.3 * burst;
                    let tear = if hit {
                        let noise = distortion_random(
                            event_seed,
                            band.wrapping_mul(3).wrapping_add(time_step),
                        );
                        (noise - 0.5) * 0.06 * strength * burst
                    } else {
                        0.0
                    };
                    let wave = (screen_y * 40.0 + time * 18.0).sin()
                        * (0.0015 * strength + 0.0105 * strength * burst);
                    let roll = 0.08 * strength * burst
                        + (screen_y * 300.0 + time * 40.0).sin() * 0.002 * strength * burst;
                    let source_y = (screen_y + roll).clamp(0.0, 1.0);

                    for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        let source_u = (screen_x[x] + wave + tear).clamp(0.0, 1.0);
                        let center = sample_screen_distortion_bgra(
                            source, width, height, source_u, source_y,
                        );
                        if rgb_split_pixels > 0 {
                            let source_pixel_x = ((source_u * width_f32 - 0.5)
                                .round()
                                .clamp(0.0, width_f32 - 1.0))
                                as usize;
                            let source_pixel_y = ((source_y * height_f32 - 0.5)
                                .round()
                                .clamp(0.0, height_f32 - 1.0))
                                as usize;
                            let red_x = (source_pixel_x + rgb_split_pixels).min(width_usize - 1);
                            let blue_x = source_pixel_x.saturating_sub(rgb_split_pixels);
                            pixel[0] = source[(source_pixel_y * width_usize + blue_x) * 4];
                            pixel[1] = center[1];
                            pixel[2] = source[(source_pixel_y * width_usize + red_x) * 4 + 2];
                        } else {
                            pixel[..3].copy_from_slice(&center[..3]);
                        }
                    }
                }
            });
        }
    });
    Ok(())
}

fn screen_distortion_burst(time: f32, seed: u32) -> (f32, u32) {
    let event_index = (time / DISTORTION_EVENT_PERIOD).floor() as u32;
    let event_seed = distortion_hash(seed, event_index ^ 0xA511_E9B3);
    let phase = time.rem_euclid(DISTORTION_EVENT_PERIOD);
    let event_start = 0.75 + distortion_random(event_seed, 0x68BC_21EB) * 0.25;
    let age = phase - event_start;
    let burst = if (0.0..DISTORTION_EVENT_DURATION).contains(&age) {
        (std::f32::consts::PI * age / DISTORTION_EVENT_DURATION)
            .sin()
            .powi(2)
    } else {
        0.0
    };
    (burst, event_seed)
}

fn distortion_random(seed: u32, key: u32) -> f32 {
    (distortion_hash(seed, key) >> 8) as f32 / 16_777_215.0
}

fn distortion_hash(seed: u32, key: u32) -> u32 {
    let mut hash = seed ^ key.wrapping_mul(0x9E37_79B9);
    hash ^= hash >> 16;
    hash = hash.wrapping_mul(0x7FEB_352D);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x846C_A68B);
    hash ^ (hash >> 16)
}

fn sample_screen_distortion_bgra(
    pixels: &[u8],
    width: u32,
    height: u32,
    u: f32,
    v: f32,
) -> [u8; 3] {
    let x = (u * width as f32 - 0.5).clamp(0.0, (width - 1) as f32);
    let y = (v * height as f32 - 0.5).clamp(0.0, (height - 1) as f32);
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fraction_x = x - x0 as f32;
    let fraction_y = y - y0 as f32;
    let offsets = [
        ((y0 * width + x0) * 4) as usize,
        ((y0 * width + x1) * 4) as usize,
        ((y1 * width + x0) * 4) as usize,
        ((y1 * width + x1) * 4) as usize,
    ];
    let mut color = [0; 3];
    for (channel, output) in color.iter_mut().enumerate() {
        let top = f32::from(pixels[offsets[0] + channel]) * (1.0 - fraction_x)
            + f32::from(pixels[offsets[1] + channel]) * fraction_x;
        let bottom = f32::from(pixels[offsets[2] + channel]) * (1.0 - fraction_x)
            + f32::from(pixels[offsets[3] + channel]) * fraction_x;
        *output = (top * (1.0 - fraction_y) + bottom * fraction_y).round() as u8;
    }
    color
}

pub(crate) fn apply_crt_bgra(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    settings: CrtSettings,
) -> Result<()> {
    settings.validate()?;
    let byte_count = pixel_buffer_len(width, height)?;
    if pixels.len() < byte_count {
        bail!("pixel buffer is smaller than the image dimensions");
    }
    if settings.scanlines == 0.0 && settings.vignette == 0.0 {
        return Ok(());
    }

    let width_usize = width as usize;
    let height_usize = height as usize;
    let x_scale = 2.0 / width as f32;
    let y_scale = 2.0 / height as f32;
    for y in 0..height_usize {
        let normalized_y = (y as f32 + 0.5) * y_scale - 1.0;
        let normalized_y_squared = normalized_y * normalized_y;
        let scanline_darkening = match y % 4 {
            1 | 3 => settings.scanlines,
            2 => settings.scanlines * settings.scanlines,
            _ => 0.0,
        };
        let scanline = 1.0 - scanline_darkening;
        for x in 0..width_usize {
            let normalized_x = (x as f32 + 0.5) * x_scale - 1.0;
            let radius_squared = normalized_x * normalized_x + normalized_y_squared;
            let vignette = 1.0 - settings.vignette * radius_squared.clamp(0.0, 1.0);
            let factor = scanline * vignette;
            let offset = (y * width_usize + x) * 4;
            for channel in 0..3 {
                pixels[offset + channel] =
                    (f32::from(pixels[offset + channel]) * factor).round() as u8;
            }
        }
    }
    Ok(())
}

pub(crate) fn apply_film_grain_bgra(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    settings: FilmGrainSettings,
) -> Result<()> {
    settings.validate()?;
    let byte_count = pixel_buffer_len(width, height)?;
    if pixels.len() < byte_count {
        bail!("pixel buffer is smaller than the image dimensions");
    }
    if settings.strength == 0.0 {
        return Ok(());
    }

    let width = width as usize;
    let height = height as usize;
    let cell_size = settings.size as usize + 1;
    let strength = f64::from(settings.strength);
    let color = f64::from(settings.color);
    for y in 0..height {
        for x in 0..width {
            let grain_x = (x / cell_size) as u32;
            let grain_y = (y / cell_size) as u32;
            let random_bits = film_grain_hash(grain_x, grain_y, settings.random_seed);
            let monochrome = film_grain_channel_noise(random_bits, 3);
            let offset = (y * width + x) * 4;
            for channel in 0..3 {
                let rgb_channel = (2 - channel) as u32;
                let colored = film_grain_channel_noise(random_bits, rgb_channel);
                let noise = monochrome * (1.0 - color) + colored * color;
                let value = f64::from(pixels[offset + channel]) + noise * strength;
                pixels[offset + channel] = value.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(())
}

fn film_grain_hash(x: u32, y: u32, seed: u32) -> u32 {
    let mut hash = seed ^ x.wrapping_mul(0x9E37_79B9) ^ y.wrapping_mul(0x85EB_CA6B);
    hash ^= hash >> 16;
    hash = hash.wrapping_mul(0x7FEB_352D);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x846C_A68B);
    hash ^= hash >> 16;
    hash
}

fn film_grain_channel_noise(random_bits: u32, channel: u32) -> f64 {
    let value = (random_bits >> (channel * 8)) & 0xff;
    (f64::from(value) / 255.0) * 2.0 - 1.0
}

fn sample_bgra_rgb(pixels: &[u8], width: usize, x: usize, y: usize) -> [f32; 3] {
    let offset = (y * width + x) * 4;
    [
        f32::from(pixels[offset + 2]),
        f32::from(pixels[offset + 1]),
        f32::from(pixels[offset]),
    ]
}

fn sample_bgra_rgb_bilinear(
    pixels: &[u8],
    width: usize,
    height: usize,
    x: f32,
    y: f32,
) -> [f32; 3] {
    let x = x.clamp(0.0, (width - 1) as f32);
    let y = y.clamp(0.0, (height - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let top = average_rgb_weighted(
        sample_bgra_rgb(pixels, width, x0, y0),
        sample_bgra_rgb(pixels, width, x1, y0),
        fx,
    );
    let bottom = average_rgb_weighted(
        sample_bgra_rgb(pixels, width, x0, y1),
        sample_bgra_rgb(pixels, width, x1, y1),
        fx,
    );
    average_rgb_weighted(top, bottom, fy)
}

fn average_rgb(first: [f32; 3], second: [f32; 3]) -> [f32; 3] {
    average_rgb_weighted(first, second, 0.5)
}

fn average_rgb_weighted(first: [f32; 3], second: [f32; 3], weight: f32) -> [f32; 3] {
    std::array::from_fn(|channel| first[channel] * (1.0 - weight) + second[channel] * weight)
}

fn fxaa_luma(rgb: [f32; 3]) -> f32 {
    rgb[0] * 0.299 + rgb[1] * 0.587 + rgb[2] * 0.114
}

fn pixel_buffer_len(width: u32, height: u32) -> Result<usize> {
    if width == 0 || height == 0 {
        bail!("image dimensions must be positive");
    }
    usize::try_from(width)
        .ok()
        .and_then(|width| {
            usize::try_from(height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| anyhow!("image buffer is too large"))
}

pub(crate) fn image_geometry(
    width: u32,
    height: u32,
    params: MandelbrotParams,
) -> Result<(usize, f64, f64, f64, f64)> {
    if width == 0 || height == 0 {
        bail!("image dimensions must be positive");
    }
    if !params.center_real.is_finite()
        || !params.center_real_low.is_finite()
        || !params.center_imaginary.is_finite()
        || !params.center_imaginary_low.is_finite()
        || !params.view_width.is_finite()
        || params.view_width <= 0.0
        || params.max_iterations == 0
        || !params.palette_phase.is_finite()
    {
        bail!("invalid Mandelbrot parameters");
    }

    let pixel_count = usize::try_from(width)
        .ok()
        .and_then(|width| {
            usize::try_from(height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .ok_or_else(|| anyhow!("image dimensions are too large"))?;
    let aspect = f64::from(height) / f64::from(width);
    let view_height = params.view_width * aspect;
    let center_real = params.center_real + params.center_real_low;
    let center_imaginary = params.center_imaginary + params.center_imaginary_low;
    let left = center_real - params.view_width / 2.0;
    let right = center_real + params.view_width / 2.0;
    let top = center_imaginary + view_height / 2.0;
    let bottom = center_imaginary - view_height / 2.0;
    if !view_height.is_finite()
        || view_height <= 0.0
        || !left.is_finite()
        || !right.is_finite()
        || !top.is_finite()
        || !bottom.is_finite()
    {
        bail!("Mandelbrot view bounds are too large");
    }
    Ok((
        pixel_count,
        left,
        top,
        params.view_width / f64::from(width),
        view_height / f64::from(height),
    ))
}

/// Cached escape-time data for recoloring a fixed view without recomputing orbits.
pub struct EscapeMap {
    width: u32,
    height: u32,
    center_real: f64,
    center_real_low: f64,
    center_imaginary: f64,
    center_imaginary_low: f64,
    view_width: f64,
    #[cfg(feature = "cpu-deep-zoom-prototype")]
    left: f64,
    #[cfg(feature = "cpu-deep-zoom-prototype")]
    top: f64,
    #[cfg(feature = "cpu-deep-zoom-prototype")]
    step_real: f64,
    #[cfg(feature = "cpu-deep-zoom-prototype")]
    step_imaginary: f64,
    max_iterations: u32,
    smooth_iterations: Vec<f32>,
    adaptive_aa: bool,
    edge_samples: Vec<EdgeSamples>,
}

struct EdgeSamples {
    pixel_index: usize,
    smooth_iterations: [f32; 4],
}

impl EscapeMap {
    pub fn generate(width: u32, height: u32, params: MandelbrotParams) -> Result<Self> {
        Self::generate_with_adaptive_aa(width, height, params, false)
    }

    pub(crate) fn generate_with_adaptive_aa(
        width: u32,
        height: u32,
        params: MandelbrotParams,
        adaptive_aa: bool,
    ) -> Result<Self> {
        let pixel_count = (width as usize).saturating_mul(height as usize);
        let workers = cpu_render_workers(pixel_count, height);
        Self::generate_with_adaptive_aa_workers(width, height, params, adaptive_aa, workers)
    }

    fn generate_with_adaptive_aa_workers(
        width: u32,
        height: u32,
        params: MandelbrotParams,
        adaptive_aa: bool,
        workers: usize,
    ) -> Result<Self> {
        let (pixel_count, left, top, step_real, step_imaginary) =
            image_geometry(width, height, params)?;
        let mut smooth_iterations = vec![-1.0; pixel_count];
        let mut near_boundary = vec![false; if adaptive_aa { pixel_count } else { 0 }];
        let geometry = (left, top, step_real, step_imaginary);
        fill_escape_map_rows_parallel(
            &mut smooth_iterations,
            &mut near_boundary,
            width,
            height,
            params.max_iterations,
            geometry,
            adaptive_aa,
            workers,
        );
        let edge_samples = if adaptive_aa {
            generate_edge_samples(
                width,
                height,
                geometry,
                params.max_iterations,
                &smooth_iterations,
                &near_boundary,
                workers,
            )
        } else {
            Vec::new()
        };
        Ok(Self {
            width,
            height,
            center_real: params.center_real,
            center_real_low: params.center_real_low,
            center_imaginary: params.center_imaginary,
            center_imaginary_low: params.center_imaginary_low,
            view_width: params.view_width,
            #[cfg(feature = "cpu-deep-zoom-prototype")]
            left,
            #[cfg(feature = "cpu-deep-zoom-prototype")]
            top,
            #[cfg(feature = "cpu-deep-zoom-prototype")]
            step_real,
            #[cfg(feature = "cpu-deep-zoom-prototype")]
            step_imaginary,
            max_iterations: params.max_iterations,
            smooth_iterations,
            adaptive_aa,
            edge_samples,
        })
    }

    /// Deterministic low-resolution interest estimate from boundary density and
    /// neighboring escape-time variation. The score is in 0..=1.
    pub(crate) fn interest_score(&self) -> f64 {
        let width = self.width as usize;
        let height = self.height as usize;
        self.interest_score_in_region(0, 0, width, height)
    }

    /// Distance from the view center to the nearest sampled inside/outside
    /// transition, measured in horizontal view widths. No transition means
    /// that this scout cannot establish where the boundary lies.
    pub(crate) fn nearest_boundary_distance(&self) -> Option<f64> {
        let width = self.width as usize;
        let height = self.height as usize;
        if width < 2 || height < 2 {
            return None;
        }
        let mut nearest = f64::INFINITY;
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                let escaped = self.smooth_iterations[index] >= 0.0;
                for (nx, ny) in [
                    (x + 1 < width).then_some((x + 1, y)),
                    (y + 1 < height).then_some((x, y + 1)),
                ]
                .into_iter()
                .flatten()
                {
                    if escaped == (self.smooth_iterations[ny * width + nx] >= 0.0) {
                        continue;
                    }
                    let center_x = (x as f64 + nx as f64 + 1.0) * 0.5;
                    let center_y = (y as f64 + ny as f64 + 1.0) * 0.5;
                    let dx = (center_x - width as f64 * 0.5) / width as f64;
                    let dy = (center_y - height as f64 * 0.5) / width as f64;
                    nearest = nearest.min(dx.hypot(dy));
                }
            }
        }
        nearest.is_finite().then_some(nearest)
    }

    #[cfg(test)]
    pub(crate) fn escaped_fraction(&self) -> f64 {
        self.smooth_iterations
            .iter()
            .filter(|value| **value >= 0.0)
            .count() as f64
            / self.smooth_iterations.len() as f64
    }

    fn interest_score_in_region(
        &self,
        x_start: usize,
        y_start: usize,
        x_end: usize,
        y_end: usize,
    ) -> f64 {
        if x_end.saturating_sub(x_start) < 2 || y_end.saturating_sub(y_start) < 2 {
            return 0.0;
        }

        let width = self.width as usize;
        let mut neighbor_pairs = 0usize;
        let mut boundary_pairs = 0usize;
        let mut escaped_pairs = 0usize;
        let mut escape_variation = 0.0;
        for y in y_start..y_end {
            for x in x_start..x_end {
                let index = y * width + x;
                let value = self.smooth_iterations[index];
                for neighbor in [
                    (x + 1 < x_end).then_some(index + 1),
                    (y + 1 < y_end).then_some(index + width),
                ]
                .into_iter()
                .flatten()
                {
                    neighbor_pairs += 1;
                    let neighbor_value = self.smooth_iterations[neighbor];
                    let escaped = value >= 0.0;
                    let neighbor_escaped = neighbor_value >= 0.0;
                    if escaped != neighbor_escaped {
                        boundary_pairs += 1;
                    } else if escaped {
                        escaped_pairs += 1;
                        escape_variation +=
                            (f64::from((value - neighbor_value).abs()) / 8.0).min(1.0);
                    }
                }
            }
        }

        if neighbor_pairs == 0 {
            return 0.0;
        }
        let boundary_density = boundary_pairs as f64 / neighbor_pairs as f64;
        let mean_escape_variation = if escaped_pairs == 0 {
            0.0
        } else {
            escape_variation / escaped_pairs as f64
        };
        (0.75 * boundary_density + 0.25 * mean_escape_variation).clamp(0.0, 1.0)
    }

    /// Return adjacent coarse-scout samples whose escape classifications differ.
    /// Deep waypoint refinement bisects these deterministic boundary brackets.
    #[cfg(feature = "cpu-deep-zoom-prototype")]
    pub(crate) fn boundary_pairs(&self) -> Vec<[[f64; 2]; 2]> {
        let width = self.width as usize;
        let height = self.height as usize;
        let mut pairs = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                let escaped = self.smooth_iterations[index] >= 0.0;
                for neighbor in [
                    (x + 1 < width).then_some((x + 1, y)),
                    (y + 1 < height).then_some((x, y + 1)),
                ]
                .into_iter()
                .flatten()
                {
                    let neighbor_index = neighbor.1 * width + neighbor.0;
                    if escaped == (self.smooth_iterations[neighbor_index] >= 0.0) {
                        continue;
                    }
                    let center = |px: usize, py: usize| {
                        [
                            self.left + (px as f64 + 0.5) * self.step_real,
                            self.top - (py as f64 + 0.5) * self.step_imaginary,
                        ]
                    };
                    pairs.push([center(x, y), center(neighbor.0, neighbor.1)]);
                }
            }
        }
        pairs
    }

    /// Score each coarse boundary bracket by nearby boundary density and
    /// escape-time variation, preserving [`Self::boundary_pairs`] ordering.
    #[cfg(feature = "cpu-deep-zoom-prototype")]
    pub(crate) fn boundary_pair_interest_scores(&self) -> Vec<f64> {
        let width = self.width as usize;
        let height = self.height as usize;
        let mut scores = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                let escaped = self.smooth_iterations[index] >= 0.0;
                for neighbor in [
                    (x + 1 < width).then_some((x + 1, y)),
                    (y + 1 < height).then_some((x, y + 1)),
                ]
                .into_iter()
                .flatten()
                {
                    let neighbor_index = neighbor.1 * width + neighbor.0;
                    if escaped == (self.smooth_iterations[neighbor_index] >= 0.0) {
                        continue;
                    }
                    let x_start = x.min(neighbor.0).saturating_sub(2);
                    let y_start = y.min(neighbor.1).saturating_sub(2);
                    let x_end = x.max(neighbor.0).saturating_add(3).min(width);
                    let y_end = y.max(neighbor.1).saturating_add(3).min(height);
                    scores.push(self.interest_score_in_region(x_start, y_start, x_end, y_end));
                }
            }
        }
        scores
    }

    pub(crate) fn matches(
        &self,
        width: u32,
        height: u32,
        params: MandelbrotParams,
        adaptive_aa: bool,
    ) -> bool {
        self.width == width
            && self.height == height
            && self.center_real == params.center_real
            && self.center_real_low == params.center_real_low
            && self.center_imaginary == params.center_imaginary
            && self.center_imaginary_low == params.center_imaginary_low
            && self.view_width == params.view_width
            && self.max_iterations == params.max_iterations
            && self.adaptive_aa == adaptive_aa
    }

    pub fn colorize(
        &self,
        pixels: &mut [u8],
        color_scheme: ColorScheme,
        palette_phase: f64,
    ) -> Result<()> {
        let workers = cpu_render_workers(self.smooth_iterations.len(), self.height);
        self.colorize_with_workers(pixels, color_scheme, palette_phase, workers)
    }

    fn colorize_with_workers(
        &self,
        pixels: &mut [u8],
        color_scheme: ColorScheme,
        palette_phase: f64,
        workers: usize,
    ) -> Result<()> {
        let byte_count = self
            .smooth_iterations
            .len()
            .checked_mul(4)
            .ok_or_else(|| anyhow!("image buffer is too large"))?;
        if pixels.len() < byte_count {
            bail!("pixel buffer is smaller than the image dimensions");
        }
        if !palette_phase.is_finite() {
            bail!("palette phase must be finite");
        }
        let workers = workers.max(1).min(self.height as usize);
        if workers == 1 {
            colorize_escape_rows(
                &mut pixels[..byte_count],
                &self.smooth_iterations,
                &self.edge_samples,
                0,
                color_scheme,
                palette_phase,
            );
            return Ok(());
        }
        let rows_per_worker = (self.height as usize).div_ceil(workers);
        let samples_per_worker = rows_per_worker * self.width as usize;
        std::thread::scope(|scope| {
            for (block, (output, smooth)) in pixels[..byte_count]
                .chunks_mut(samples_per_worker * 4)
                .zip(self.smooth_iterations.chunks(samples_per_worker))
                .enumerate()
            {
                let first = block * samples_per_worker;
                let end = first + smooth.len();
                let edge_start = self
                    .edge_samples
                    .partition_point(|edge| edge.pixel_index < first);
                let edge_end = self
                    .edge_samples
                    .partition_point(|edge| edge.pixel_index < end);
                let edges = &self.edge_samples[edge_start..edge_end];
                scope.spawn(move || {
                    colorize_escape_rows(output, smooth, edges, first, color_scheme, palette_phase);
                });
            }
        });
        Ok(())
    }
}

fn colorize_escape_rows(
    pixels: &mut [u8],
    smooth_iterations: &[f32],
    edge_samples: &[EdgeSamples],
    first_index: usize,
    color_scheme: ColorScheme,
    palette_phase: f64,
) {
    for (index, smooth_iteration) in smooth_iterations.iter().enumerate() {
        let color = if *smooth_iteration < 0.0 {
            [0, 0, 0, 255]
        } else {
            color_scheme.color(f64::from(*smooth_iteration), palette_phase)
        };
        pixels[index * 4..index * 4 + 4].copy_from_slice(&color);
    }
    for samples in edge_samples {
        let color = average_sample_colors(samples.smooth_iterations, color_scheme, palette_phase);
        let offset = (samples.pixel_index - first_index) * 4;
        pixels[offset..offset + 4].copy_from_slice(&color);
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_escape_map_rows_parallel(
    smooth_iterations: &mut [f32],
    near_boundary: &mut [bool],
    width: u32,
    height: u32,
    max_iterations: u32,
    geometry: (f64, f64, f64, f64),
    adaptive_aa: bool,
    workers: usize,
) {
    let workers = workers.max(1).min(height as usize);
    if workers == 1 {
        return fill_escape_map_rows(
            smooth_iterations,
            near_boundary,
            width,
            0,
            max_iterations,
            geometry,
            adaptive_aa,
        );
    }
    let rows_per_worker = (height as usize).div_ceil(workers);
    let chunk_len = rows_per_worker * width as usize;
    std::thread::scope(|scope| {
        if adaptive_aa {
            for (block, (smooth, boundary)) in smooth_iterations
                .chunks_mut(chunk_len)
                .zip(near_boundary.chunks_mut(chunk_len))
                .enumerate()
            {
                scope.spawn(move || {
                    fill_escape_map_rows(
                        smooth,
                        boundary,
                        width,
                        block * rows_per_worker,
                        max_iterations,
                        geometry,
                        true,
                    );
                });
            }
        } else {
            for (block, smooth) in smooth_iterations.chunks_mut(chunk_len).enumerate() {
                scope.spawn(move || {
                    fill_escape_map_rows(
                        smooth,
                        &mut [],
                        width,
                        block * rows_per_worker,
                        max_iterations,
                        geometry,
                        false,
                    );
                });
            }
        }
    });
}

fn fill_escape_map_rows(
    smooth_iterations: &mut [f32],
    near_boundary: &mut [bool],
    width: u32,
    first_y: usize,
    max_iterations: u32,
    (left, top, step_real, step_imaginary): (f64, f64, f64, f64),
    adaptive_aa: bool,
) {
    let pixel_radius = 0.5 * step_real.hypot(step_imaginary);
    let width = width as usize;
    for (local_y, row) in smooth_iterations.chunks_exact_mut(width).enumerate() {
        let y = first_y + local_y;
        let imaginary = top - (y as f64 + 0.5) * step_imaginary;
        for (x, result) in row.iter_mut().enumerate() {
            let real = left + (x as f64 + 0.5) * step_real;
            if let Some(smooth_iteration) = escape_iteration(real, imaginary, max_iterations) {
                *result = smooth_iteration as f32;
                if adaptive_aa
                    && let Some(sample) =
                        escape_iteration_with_distance(real, imaginary, max_iterations)
                {
                    near_boundary[local_y * width + x] = sample.distance <= pixel_radius;
                }
            }
        }
    }
}

fn generate_edge_samples(
    width: u32,
    height: u32,
    geometry: (f64, f64, f64, f64),
    max_iterations: u32,
    smooth_iterations: &[f32],
    near_boundary: &[bool],
    workers: usize,
) -> Vec<EdgeSamples> {
    let workers = workers.max(1).min(height as usize);
    if workers == 1 {
        return generate_edge_samples_for_rows(
            width,
            height,
            geometry,
            max_iterations,
            smooth_iterations,
            near_boundary,
            0,
            height as usize,
        );
    }
    let rows_per_worker = (height as usize).div_ceil(workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for first_y in (0..height as usize).step_by(rows_per_worker) {
            let end_y = (first_y + rows_per_worker).min(height as usize);
            handles.push(scope.spawn(move || {
                generate_edge_samples_for_rows(
                    width,
                    height,
                    geometry,
                    max_iterations,
                    smooth_iterations,
                    near_boundary,
                    first_y,
                    end_y,
                )
            }));
        }
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("adaptive AA worker panicked"))
            .collect()
    })
}

#[allow(clippy::too_many_arguments)]
fn generate_edge_samples_for_rows(
    width: u32,
    height: u32,
    geometry: (f64, f64, f64, f64),
    max_iterations: u32,
    smooth_iterations: &[f32],
    near_boundary: &[bool],
    first_y: usize,
    end_y: usize,
) -> Vec<EdgeSamples> {
    let (left, top, step_real, step_imaginary) = geometry;
    let width_usize = width as usize;
    let mut edges = Vec::new();
    for y in first_y..end_y {
        for x in 0..width_usize {
            let index = y * width_usize + x;
            if !near_boundary[index]
                && !has_neighbor_variation(x, y, width_usize, height as usize, smooth_iterations)
            {
                continue;
            }
            let mut samples = [-1.0; 4];
            for (sample_index, (offset_x, offset_y)) in
                [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
                    .into_iter()
                    .enumerate()
            {
                let real = left + (x as f64 + offset_x) * step_real;
                let imaginary = top - (y as f64 + offset_y) * step_imaginary;
                if let Some(smooth_iteration) = escape_iteration(real, imaginary, max_iterations) {
                    samples[sample_index] = smooth_iteration as f32;
                }
            }
            edges.push(EdgeSamples {
                pixel_index: index,
                smooth_iterations: samples,
            });
        }
    }
    edges
}

fn has_neighbor_variation(
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    smooth_iterations: &[f32],
) -> bool {
    let index = y * width + x;
    let center = smooth_iterations[index];
    let center_is_inside = center < 0.0;
    for neighbor_y in y.saturating_sub(1)..=(y + 1).min(height - 1) {
        for neighbor_x in x.saturating_sub(1)..=(x + 1).min(width - 1) {
            if neighbor_x == x && neighbor_y == y {
                continue;
            }
            let neighbor = smooth_iterations[neighbor_y * width + neighbor_x];
            if (neighbor < 0.0) != center_is_inside {
                return true;
            }
        }
    }
    false
}

fn average_sample_colors(
    smooth_iterations: [f32; 4],
    color_scheme: ColorScheme,
    palette_phase: f64,
) -> [u8; 4] {
    let mut totals = [0_u32; 3];
    for smooth_iteration in smooth_iterations {
        let color = if smooth_iteration < 0.0 {
            [0, 0, 0, 255]
        } else {
            color_scheme.color(f64::from(smooth_iteration), palette_phase)
        };
        for (total, channel) in totals.iter_mut().zip(color) {
            *total += u32::from(channel);
        }
    }
    [
        ((totals[0] + 2) / 4) as u8,
        ((totals[1] + 2) / 4) as u8,
        ((totals[2] + 2) / 4) as u8,
        255,
    ]
}

struct EscapeDistanceSample {
    distance: f64,
}

fn escape_iteration_with_distance(
    real: f64,
    imaginary: f64,
    max_iterations: u32,
) -> Option<EscapeDistanceSample> {
    if belongs_to_main_cardioid_or_bulb(real, imaginary) {
        return None;
    }

    let (mut z_real, mut z_imaginary) = (0.0, 0.0);
    let (mut derivative_real, mut derivative_imaginary) = (0.0, 0.0);
    let mut iteration = 0;
    let mut magnitude_squared = 0.0;
    while magnitude_squared <= 4.0 && iteration < max_iterations {
        let next_derivative_real =
            2.0 * (z_real * derivative_real - z_imaginary * derivative_imaginary) + 1.0;
        let next_derivative_imaginary =
            2.0 * (z_real * derivative_imaginary + z_imaginary * derivative_real);
        let next_real = z_real * z_real - z_imaginary * z_imaginary + real;
        z_imaginary = 2.0 * z_real * z_imaginary + imaginary;
        z_real = next_real;
        derivative_real = next_derivative_real;
        derivative_imaginary = next_derivative_imaginary;
        magnitude_squared = z_real * z_real + z_imaginary * z_imaginary;
        iteration += 1;
    }
    if magnitude_squared <= 4.0 {
        return None;
    }

    let magnitude = magnitude_squared.sqrt();
    let derivative_magnitude = derivative_real.hypot(derivative_imaginary);
    let distance = if derivative_magnitude > 0.0 && magnitude.is_finite() {
        magnitude * magnitude.ln() / derivative_magnitude
    } else {
        f64::INFINITY
    };
    Some(EscapeDistanceSample { distance })
}

fn pixel_color(
    real: f64,
    imaginary: f64,
    max_iterations: u32,
    color_scheme: ColorScheme,
    palette_phase: f64,
) -> [u8; 4] {
    escape_iteration(real, imaginary, max_iterations).map_or([0, 0, 0, 255], |smooth_iteration| {
        color_scheme.color(smooth_iteration, palette_phase)
    })
}

fn escape_iteration(real: f64, imaginary: f64, max_iterations: u32) -> Option<f64> {
    if belongs_to_main_cardioid_or_bulb(real, imaginary) {
        return None;
    }

    let (mut z_real, mut z_imaginary) = (0.0, 0.0);
    let mut iteration = 0;
    let mut magnitude_squared = 0.0;
    while magnitude_squared <= 4.0 && iteration < max_iterations {
        let next_real = z_real * z_real - z_imaginary * z_imaginary + real;
        z_imaginary = 2.0 * z_real * z_imaginary + imaginary;
        z_real = next_real;
        magnitude_squared = z_real * z_real + z_imaginary * z_imaginary;
        iteration += 1;
    }
    if magnitude_squared <= 4.0 {
        return None;
    }

    Some(if magnitude_squared.is_finite() {
        let magnitude = magnitude_squared.sqrt();
        f64::from(iteration) + 1.0 - (magnitude.ln().ln() / 2.0_f64.ln())
    } else {
        f64::from(iteration)
    })
}

fn belongs_to_main_cardioid_or_bulb(real: f64, imaginary: f64) -> bool {
    let x = real - 0.25;
    let q = x * x + imaginary * imaginary;
    q * (q + x) <= 0.25 * imaginary * imaginary
        || (real + 1.0) * (real + 1.0) + imaginary * imaginary <= 0.0625
}

#[cfg(test)]
mod tests {
    use super::{
        ColorScheme, CrtSettings, FilmGrainSettings, MandelbrotParams, RenderOptions,
        ScreenDistortionSettings, generate_mandelbrot_image, generate_mandelbrot_image_scaled,
        generate_mandelbrot_image_scaled_with_effects,
    };

    #[test]
    #[ignore = "manual CPU worker-scaling benchmark"]
    fn cpu_worker_scaling_benchmark() {
        use std::{hint::black_box, time::Instant};

        let width = 1280;
        let height = 720;
        let cases = [
            ("overview", MandelbrotParams::default()),
            (
                "boundary",
                MandelbrotParams {
                    center_real: -0.7436438870371587,
                    center_imaginary: 0.13182590420533,
                    view_width: 3.5 / 16.0,
                    max_iterations: 256,
                    ..MandelbrotParams::default()
                },
            ),
            (
                "exterior",
                MandelbrotParams {
                    center_real: 1.0,
                    center_imaginary: 1.0,
                    view_width: 0.2,
                    ..MandelbrotParams::default()
                },
            ),
        ];
        for (name, params) in cases {
            let (count, left, top, sx, sy) = super::image_geometry(width, height, params).unwrap();
            let geometry = (left, top, sx, sy);
            let mut output = vec![0u8; count * 4];
            let mut oracle = output.clone();
            super::render_mandelbrot_rows_parallel_with(
                &mut oracle,
                width,
                height,
                params,
                geometry,
                1,
                super::render_mandelbrot_rows,
            );
            for workers in [1, 2, 4, 8, 16] {
                super::render_mandelbrot_rows_parallel_with(
                    &mut output,
                    width,
                    height,
                    params,
                    geometry,
                    workers,
                    super::render_mandelbrot_rows,
                );
                assert_eq!(output, oracle, "case={name} workers={workers}");
                let mut times = Vec::new();
                for _ in 0..7 {
                    let start = Instant::now();
                    super::render_mandelbrot_rows_parallel_with(
                        black_box(&mut output),
                        width,
                        height,
                        black_box(params),
                        geometry,
                        workers,
                        super::render_mandelbrot_rows,
                    );
                    times.push(start.elapsed().as_secs_f64() * 1000.0);
                }
                times.sort_by(f64::total_cmp);
                println!(
                    "cpu-worker-bench case={name} size={width}x{height} kernel=scalar workers={workers} samples={} min_ms={:.3} median_ms={:.3} max_ms={:.3} exact=true",
                    times.len(),
                    times[0],
                    times[times.len() / 2],
                    times[times.len() - 1]
                );
                black_box(&output);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_f64_matches_scalar_render_exactly() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let cases = [
            MandelbrotParams::default(),
            MandelbrotParams {
                center_real: -0.7436438870371587,
                center_imaginary: 0.13182590420533,
                view_width: 3.5 / 32.0,
                max_iterations: 288,
                color_scheme: ColorScheme::Fire,
                palette_phase: 0.2,
                ..MandelbrotParams::default()
            },
            MandelbrotParams {
                center_real: 1.0,
                center_imaginary: 1.0,
                view_width: 0.2,
                max_iterations: 1,
                ..MandelbrotParams::default()
            },
        ];
        for (width, height) in [(1, 1), (3, 5), (4, 7), (5, 3), (64, 48), (257, 151)] {
            for params in cases {
                let (count, left, top, sx, sy) =
                    super::image_geometry(width, height, params).unwrap();
                let geometry = (left, top, sx, sy);
                let mut expected = vec![0xA5; count * 4 + 13];
                let mut actual = expected.clone();
                super::render_mandelbrot_rows(
                    &mut expected[..count * 4],
                    width as usize,
                    0,
                    params,
                    geometry,
                );
                super::render_mandelbrot_rows_avx2(
                    &mut actual[..count * 4],
                    width as usize,
                    0,
                    params,
                    geometry,
                );
                assert_eq!(actual, expected, "size={width}x{height} params={params:?}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "manual CPU SIMD benchmark"]
    fn cpu_simd_benchmark() {
        use std::{hint::black_box, time::Instant};

        if !std::is_x86_feature_detected!("avx2") {
            println!("cpu-simd-bench skipped: AVX2 unavailable");
            return;
        }
        let (width, height) = (1280, 720);
        let cases = [
            ("overview", MandelbrotParams::default()),
            (
                "boundary",
                MandelbrotParams {
                    center_real: -0.7436438870371587,
                    center_imaginary: 0.13182590420533,
                    view_width: 3.5 / 16.0,
                    max_iterations: 256,
                    ..MandelbrotParams::default()
                },
            ),
            (
                "exterior",
                MandelbrotParams {
                    center_real: 1.0,
                    center_imaginary: 1.0,
                    view_width: 0.2,
                    ..MandelbrotParams::default()
                },
            ),
        ];
        for (name, params) in cases {
            let (count, left, top, sx, sy) = super::image_geometry(width, height, params).unwrap();
            let geometry = (left, top, sx, sy);
            let mut output = vec![0; count * 4];
            let mut oracle = output.clone();
            super::render_mandelbrot_rows_parallel_with(
                &mut oracle,
                width,
                height,
                params,
                geometry,
                1,
                super::render_mandelbrot_rows,
            );
            for workers in [1, 8] {
                for (kernel_name, kernel) in [
                    (
                        "scalar",
                        super::render_mandelbrot_rows as super::CpuRowRenderer,
                    ),
                    (
                        "avx2-f64",
                        super::render_mandelbrot_rows_avx2 as super::CpuRowRenderer,
                    ),
                ] {
                    super::render_mandelbrot_rows_parallel_with(
                        &mut output,
                        width,
                        height,
                        params,
                        geometry,
                        workers,
                        kernel,
                    );
                    assert_eq!(output, oracle, "case={name} kernel={kernel_name}");
                    let mut times = Vec::new();
                    for _ in 0..7 {
                        let start = Instant::now();
                        super::render_mandelbrot_rows_parallel_with(
                            black_box(&mut output),
                            width,
                            height,
                            black_box(params),
                            geometry,
                            workers,
                            kernel,
                        );
                        times.push(start.elapsed().as_secs_f64() * 1000.0);
                    }
                    times.sort_by(f64::total_cmp);
                    println!(
                        "cpu-simd-bench case={name} size={width}x{height} kernel={kernel_name} workers={workers} samples={} min_ms={:.3} median_ms={:.3} max_ms={:.3} exact=true",
                        times.len(),
                        times[0],
                        times[times.len() / 2],
                        times[times.len() - 1]
                    );
                    black_box(&output);
                }
            }
        }
    }

    #[test]
    #[ignore = "manual CPU adaptive-AA benchmark"]
    fn cpu_adaptive_aa_benchmark() {
        use std::{hint::black_box, time::Instant};

        let (width, height) = (795, 447);
        let params = MandelbrotParams {
            center_real: -0.7436438870371587,
            center_imaginary: 0.13182590420533,
            view_width: 3.5 / 16.0,
            max_iterations: 256,
            ..MandelbrotParams::default()
        };
        for adaptive in [false, true] {
            let mut output = vec![0; width as usize * height as usize * 4];
            super::generate_mandelbrot_image_inner(&mut output, width, height, params, adaptive)
                .unwrap();
            let mut times = Vec::new();
            for _ in 0..7 {
                let start = Instant::now();
                super::generate_mandelbrot_image_inner(
                    black_box(&mut output),
                    width,
                    height,
                    black_box(params),
                    adaptive,
                )
                .unwrap();
                times.push(start.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(f64::total_cmp);
            println!(
                "cpu-aa-bench case=boundary size={width}x{height} adaptive={adaptive} samples={} min_ms={:.3} median_ms={:.3} max_ms={:.3}",
                times.len(),
                times[0],
                times[times.len() / 2],
                times[times.len() - 1]
            );
            black_box(&output);
        }
    }

    #[test]
    #[ignore = "manual adaptive-AA stage benchmark"]
    fn cpu_adaptive_aa_stages_benchmark() {
        use std::{hint::black_box, time::Instant};

        let (width, height) = (795, 447);
        let params = MandelbrotParams {
            center_real: -0.7436438870371587,
            center_imaginary: 0.13182590420533,
            view_width: 3.5 / 16.0,
            max_iterations: 256,
            ..MandelbrotParams::default()
        };
        let reference =
            super::EscapeMap::generate_with_adaptive_aa_workers(width, height, params, true, 1)
                .unwrap();
        let mut output = vec![0; width as usize * height as usize * 4];
        let mut oracle = output.clone();
        reference
            .colorize(&mut oracle, params.color_scheme, params.palette_phase)
            .unwrap();
        for workers in [1, 8] {
            let mut generation = Vec::new();
            let mut colorize = Vec::new();
            for _ in 0..7 {
                let start = Instant::now();
                let map = super::EscapeMap::generate_with_adaptive_aa_workers(
                    width,
                    height,
                    black_box(params),
                    true,
                    workers,
                )
                .unwrap();
                generation.push(start.elapsed().as_secs_f64() * 1000.0);
                let start = Instant::now();
                map.colorize_with_workers(
                    black_box(&mut output),
                    params.color_scheme,
                    params.palette_phase,
                    workers,
                )
                .unwrap();
                colorize.push(start.elapsed().as_secs_f64() * 1000.0);
                assert_eq!(output, oracle);
            }
            generation.sort_by(f64::total_cmp);
            colorize.sort_by(f64::total_cmp);
            println!(
                "cpu-aa-stage-bench size={width}x{height} workers={workers} samples=7 generation_median_ms={:.3} colorize_median_ms={:.3} exact=true",
                generation[3], colorize[3]
            );
        }
    }

    #[test]
    fn parallel_escape_maps_match_serial_including_adaptive_samples() {
        let cases = [
            MandelbrotParams::default(),
            MandelbrotParams {
                center_real: -0.7436438870371587,
                center_imaginary: 0.13182590420533,
                view_width: 3.5 / 16.0,
                max_iterations: 256,
                ..MandelbrotParams::default()
            },
        ];
        for (width, height) in [(1, 1), (17, 11), (301, 251)] {
            for params in cases {
                for adaptive in [false, true] {
                    let serial = super::EscapeMap::generate_with_adaptive_aa_workers(
                        width, height, params, adaptive, 1,
                    )
                    .unwrap();
                    let parallel = super::EscapeMap::generate_with_adaptive_aa_workers(
                        width, height, params, adaptive, 8,
                    )
                    .unwrap();
                    assert_eq!(serial.smooth_iterations, parallel.smooth_iterations);
                    let edges = |map: &super::EscapeMap| {
                        map.edge_samples
                            .iter()
                            .map(|edge| {
                                (edge.pixel_index, edge.smooth_iterations.map(f32::to_bits))
                            })
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(edges(&serial), edges(&parallel));
                    let size = width as usize * height as usize * 4;
                    let mut expected = vec![0xA5; size + 13];
                    let mut actual = expected.clone();
                    serial
                        .colorize_with_workers(&mut expected, ColorScheme::Fire, 0.2, 1)
                        .unwrap();
                    parallel
                        .colorize_with_workers(&mut actual, ColorScheme::Fire, 0.2, 8)
                        .unwrap();
                    assert_eq!(
                        actual, expected,
                        "size={width}x{height} adaptive={adaptive}"
                    );
                    assert_eq!(&actual[size..], &[0xA5; 13]);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn render_rows_avx2_f32_experiment(
        pixels: &mut [u8],
        width: usize,
        first_y: usize,
        params: MandelbrotParams,
        geometry: (f64, f64, f64, f64),
    ) {
        assert!(std::is_x86_feature_detected!("avx2"));
        // This experiment is called only after AVX2 runtime detection.
        unsafe { render_rows_avx2_f32_experiment_inner(pixels, width, first_y, params, geometry) }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn render_rows_avx2_f32_experiment_inner(
        pixels: &mut [u8],
        width: usize,
        first_y: usize,
        params: MandelbrotParams,
        (left, top, sx, sy): (f64, f64, f64, f64),
    ) {
        use std::arch::x86_64::*;

        let zero = _mm256_setzero_ps();
        let two = _mm256_set1_ps(2.0);
        let four = _mm256_set1_ps(4.0);
        for (local_y, row) in pixels.chunks_exact_mut(width * 4).enumerate() {
            let imaginary = top - ((first_y + local_y) as f64 + 0.5) * sy;
            let ci = _mm256_set1_ps(imaginary as f32);
            let (chunks, remainder) = row.as_chunks_mut::<32>();
            for (block, bytes) in chunks.iter_mut().enumerate() {
                let real = std::array::from_fn::<_, 8, _>(|lane| {
                    left + ((block * 8 + lane) as f64 + 0.5) * sx
                });
                let cr = _mm256_set_ps(
                    real[7] as f32,
                    real[6] as f32,
                    real[5] as f32,
                    real[4] as f32,
                    real[3] as f32,
                    real[2] as f32,
                    real[1] as f32,
                    real[0] as f32,
                );
                let lane = |i: usize| {
                    if super::belongs_to_main_cardioid_or_bulb(real[i], imaginary) {
                        0
                    } else {
                        -1
                    }
                };
                let mut active = _mm256_castsi256_ps(_mm256_set_epi32(
                    lane(7),
                    lane(6),
                    lane(5),
                    lane(4),
                    lane(3),
                    lane(2),
                    lane(1),
                    lane(0),
                ));
                let mut zr = zero;
                let mut zi = zero;
                let mut escaped_magnitude = zero;
                let mut iterations = _mm256_setzero_si256();
                for _ in 0..params.max_iterations {
                    if _mm256_movemask_ps(active) == 0 {
                        break;
                    }
                    let next_real = _mm256_add_ps(
                        _mm256_sub_ps(_mm256_mul_ps(zr, zr), _mm256_mul_ps(zi, zi)),
                        cr,
                    );
                    let next_imaginary =
                        _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(two, zr), zi), ci);
                    zr = next_real;
                    zi = next_imaginary;
                    let magnitude = _mm256_add_ps(_mm256_mul_ps(zr, zr), _mm256_mul_ps(zi, zi));
                    iterations = _mm256_sub_epi32(iterations, _mm256_castps_si256(active));
                    let still_active =
                        _mm256_and_ps(active, _mm256_cmp_ps::<_CMP_LE_OQ>(magnitude, four));
                    let escaped = _mm256_andnot_ps(still_active, active);
                    escaped_magnitude = _mm256_blendv_ps(escaped_magnitude, magnitude, escaped);
                    active = still_active;
                }
                let mut magnitudes = [0.0_f32; 8];
                let mut counts = [0_u32; 8];
                unsafe {
                    _mm256_storeu_ps(magnitudes.as_mut_ptr(), escaped_magnitude);
                    _mm256_storeu_si256(counts.as_mut_ptr().cast(), iterations);
                }
                for (i, pixel) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let magnitude_squared = f64::from(magnitudes[i]);
                    let color = if magnitude_squared > 4.0 || !magnitude_squared.is_finite() {
                        let iteration = f64::from(counts[i]);
                        let smooth = if magnitude_squared.is_finite() {
                            iteration + 1.0 - magnitude_squared.sqrt().ln().ln() / 2.0_f64.ln()
                        } else {
                            iteration
                        };
                        params.color_scheme.color(smooth, params.palette_phase)
                    } else {
                        [0, 0, 0, 255]
                    };
                    pixel.copy_from_slice(&color);
                }
            }
            let first_x = width - width % 8;
            for (index, pixel) in remainder.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let real = left + ((first_x + index) as f64 + 0.5) * sx;
                pixel.copy_from_slice(&super::pixel_color(
                    real,
                    imaginary,
                    params.max_iterations,
                    params.color_scheme,
                    params.palette_phase,
                ));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "manual approximate f32 SIMD comparison"]
    fn cpu_simd_f32_accuracy_benchmark() {
        use std::{hint::black_box, time::Instant};

        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let (width, height) = (1280, 720);
        let cases = [
            ("overview", MandelbrotParams::default()),
            (
                "boundary16",
                MandelbrotParams {
                    center_real: -0.7436438870371587,
                    center_imaginary: 0.13182590420533,
                    view_width: 3.5 / 16.0,
                    max_iterations: 256,
                    ..MandelbrotParams::default()
                },
            ),
            (
                "boundary32",
                MandelbrotParams {
                    center_real: -0.7436438870371587,
                    center_imaginary: 0.13182590420533,
                    view_width: 3.5 / 32.0,
                    max_iterations: 288,
                    ..MandelbrotParams::default()
                },
            ),
        ];
        for (name, params) in cases {
            let (count, left, top, sx, sy) = super::image_geometry(width, height, params).unwrap();
            let geometry = (left, top, sx, sy);
            let mut reference = vec![0; count * 4];
            super::render_mandelbrot_rows_parallel_with(
                &mut reference,
                width,
                height,
                params,
                geometry,
                8,
                super::render_mandelbrot_rows_avx2,
            );
            for (kernel_name, kernel) in [
                (
                    "avx2-f64",
                    super::render_mandelbrot_rows_avx2 as super::CpuRowRenderer,
                ),
                (
                    "avx2-f32",
                    render_rows_avx2_f32_experiment as super::CpuRowRenderer,
                ),
            ] {
                let mut output = vec![0; count * 4];
                super::render_mandelbrot_rows_parallel_with(
                    &mut output,
                    width,
                    height,
                    params,
                    geometry,
                    8,
                    kernel,
                );
                let mut times = Vec::new();
                for _ in 0..7 {
                    let started = Instant::now();
                    super::render_mandelbrot_rows_parallel_with(
                        black_box(&mut output),
                        width,
                        height,
                        black_box(params),
                        geometry,
                        8,
                        kernel,
                    );
                    times.push(started.elapsed().as_secs_f64() * 1000.0);
                }
                times.sort_by(f64::total_cmp);
                let mut changed = 0_usize;
                let mut over_10 = 0_usize;
                let mut classification = 0_usize;
                for (a, b) in reference
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(output.as_chunks::<4>().0.iter())
                {
                    let max = (0..3).map(|i| a[i].abs_diff(b[i])).max().unwrap();
                    changed += usize::from(max > 0);
                    over_10 += usize::from(max > 10);
                    classification += usize::from((a[..3] == [0, 0, 0]) != (b[..3] == [0, 0, 0]));
                }
                println!(
                    "cpu-f32-bench case={name} size={width}x{height} kernel={kernel_name} workers=8 samples={} min_ms={:.3} median_ms={:.3} max_ms={:.3} changed_pixels={changed} rgb_error_gt10={over_10} classification_diff={classification} total_pixels={count}",
                    times.len(),
                    times[0],
                    times[times.len() / 2],
                    times[times.len() - 1]
                );
            }
        }
    }

    #[test]
    fn parallel_deep_upscale_matches_existing_bilinear_exactly() {
        for (sw, sh, dw, dh) in [
            (1, 1, 1, 1),
            (1, 7, 9, 3),
            (3, 5, 23, 17),
            (7, 9, 11, 129),
            (17, 13, 257, 259),
            (23, 17, 3, 5),
            (1396, 785, 2560, 1440),
        ] {
            let mut state = 0x9e37_79b9_u32;
            let source: Vec<u8> = (0..sw * sh * 4)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 24) as u8
                })
                .collect();
            let mut expected = vec![0; (dw * dh * 4) as usize];
            let mut actual = expected.clone();
            super::upscale_bgra_bilinear(&source, sw, sh, &mut expected, dw, dh).unwrap();
            super::upscale_bgra_bilinear_parallel(&source, sw, sh, &mut actual, dw, dh).unwrap();
            assert_eq!(actual, expected, "{sw}x{sh} -> {dw}x{dh}");
        }
        assert!(super::upscale_bgra_bilinear_parallel(&[], 2, 2, &mut [0; 16], 2, 2).is_err());
        assert!(super::upscale_bgra_bilinear_parallel(&[0; 16], 2, 2, &mut [], 2, 2).is_err());
    }

    #[test]
    #[ignore = "manual CPU upscale benchmark"]
    fn cpu_upscale_benchmark() {
        use std::{hint::black_box, time::Instant};

        let (sw, sh, dw, dh) = (1590, 895, 2560, 1440);
        let source: Vec<u8> = (0..sw * sh * 4).map(|i| (i * 17 % 256) as u8).collect();
        let mut oracle = vec![0; (dw * dh * 4) as usize];
        super::upscale_bgra_bilinear(&source, sw, sh, &mut oracle, dw, dh).unwrap();
        for (name, scale) in [
            (
                "serial",
                super::upscale_bgra_bilinear
                    as fn(&[u8], u32, u32, &mut [u8], u32, u32) -> anyhow::Result<()>,
            ),
            (
                "parallel",
                super::upscale_bgra_bilinear_parallel
                    as fn(&[u8], u32, u32, &mut [u8], u32, u32) -> anyhow::Result<()>,
            ),
        ] {
            let mut output = vec![0; oracle.len()];
            let mut times = Vec::new();
            for _ in 0..7 {
                let start = Instant::now();
                scale(black_box(&source), sw, sh, black_box(&mut output), dw, dh).unwrap();
                times.push(start.elapsed().as_secs_f64() * 1000.0);
                assert_eq!(output, oracle);
            }
            times.sort_by(f64::total_cmp);
            println!(
                "cpu-upscale-bench source={sw}x{sh} output={dw}x{dh} mode={name} samples=7 min_ms={:.3} median_ms={:.3} max_ms={:.3} exact=true",
                times[0], times[3], times[6]
            );
        }
    }

    fn render(params: MandelbrotParams) -> Vec<u8> {
        let (width, height) = (64, 48);
        let mut pixels = vec![0; width * height * 4];
        generate_mandelbrot_image(&mut pixels, width as u32, height as u32, params).unwrap();
        pixels
    }

    #[test]
    fn parallel_cpu_rows_match_serial_render_bit_for_bit() {
        let (width, height) = (301, 251);
        let params = MandelbrotParams {
            color_scheme: ColorScheme::Neon,
            palette_phase: 0.31,
            ..MandelbrotParams::default()
        };
        let (pixel_count, left, top, step_real, step_imaginary) =
            super::image_geometry(width, height, params).unwrap();
        let byte_count = pixel_count * 4;
        let geometry = (left, top, step_real, step_imaginary);
        let mut serial = vec![0; byte_count];
        super::render_mandelbrot_rows(&mut serial, width as usize, 0, params, geometry);

        let mut explicitly_parallel = vec![0; byte_count];
        super::render_mandelbrot_rows_parallel(
            &mut explicitly_parallel,
            width,
            height,
            params,
            geometry,
            4,
        );
        assert_eq!(explicitly_parallel, serial);

        let mut dispatched = vec![0xa5; byte_count + 12];
        generate_mandelbrot_image(&mut dispatched, width, height, params).unwrap();
        assert_eq!(&dispatched[..byte_count], serial);
        assert_eq!(&dispatched[byte_count..], &[0xa5; 12]);
    }

    fn pixel(pixels: &[u8], x: usize, y: usize, width: usize) -> [u8; 4] {
        let offset = (y * width + x) * 4;
        pixels[offset..offset + 4].try_into().unwrap()
    }

    #[test]
    fn image_has_an_interior_and_colored_exterior() {
        let pixels = render(MandelbrotParams::default());
        assert_eq!(pixel(&pixels, 32, 24, 64), [0, 0, 0, 255]);
        let exterior = pixel(&pixels, 0, 0, 64);
        assert_eq!(exterior[3], 255);
        assert_ne!(exterior, [0, 0, 0, 255]);
    }

    #[test]
    fn palette_phase_changes_the_exterior_colors() {
        let still = render(MandelbrotParams::default());
        let animated = render(MandelbrotParams {
            palette_phase: 0.35,
            ..MandelbrotParams::default()
        });
        assert_ne!(still, animated);
    }

    #[test]
    fn resolution_scaling_renders_low_then_upscales_to_native_dimensions() {
        let mut native = vec![0; 64 * 48 * 4];
        let mut scaled = vec![0; 64 * 48 * 4];
        generate_mandelbrot_image(&mut native, 64, 48, MandelbrotParams::default()).unwrap();
        generate_mandelbrot_image_scaled(&mut scaled, 64, 48, MandelbrotParams::default(), 0.5)
            .unwrap();
        assert_eq!(native.len(), scaled.len());
        assert_ne!(native, scaled);
        assert_eq!(scaled[3], 255);
        assert_eq!(scaled[(47 * 64 + 63) * 4 + 3], 255);
    }

    #[test]
    fn adaptive_aa_supersamples_edge_pixels_and_recolors_them() {
        let params = MandelbrotParams::default();
        let map = super::EscapeMap::generate_with_adaptive_aa(32, 24, params, true).unwrap();
        assert!(!map.edge_samples.is_empty());

        let mut adaptive = vec![0; 32 * 24 * 4];
        map.colorize(&mut adaptive, ColorScheme::Fire, 0.2).unwrap();
        let mut reference = vec![0; adaptive.len()];
        super::EscapeMap::generate(32, 24, params)
            .unwrap()
            .colorize(&mut reference, ColorScheme::Fire, 0.2)
            .unwrap();
        assert_ne!(adaptive, reference);
        assert!(
            adaptive
                .iter()
                .skip(3)
                .step_by(4)
                .all(|alpha| *alpha == 255)
        );
    }

    #[test]
    fn fxaa_leaves_flat_images_unchanged() {
        let mut pixels = [48, 96, 144, 255].repeat(8 * 8);
        let original = pixels.clone();
        super::apply_fxaa_bgra(&mut pixels, 8, 8).unwrap();
        assert_eq!(pixels, original);
    }

    #[test]
    fn film_grain_is_deterministic_seeded_and_preserves_alpha() {
        let original = [128, 128, 128, 77].repeat(16 * 16);
        let settings = FilmGrainSettings {
            strength: 8.0,
            size: 0,
            color: 0.0,
            random_seed: 5,
        };
        let mut first = original.clone();
        let mut repeated = original.clone();
        super::apply_film_grain_bgra(&mut first, 16, 16, settings).unwrap();
        super::apply_film_grain_bgra(&mut repeated, 16, 16, settings).unwrap();
        assert_eq!(first, repeated);
        assert_ne!(first, original);
        assert!(first.iter().skip(3).step_by(4).all(|alpha| *alpha == 77));

        let mut different_seed = original.clone();
        super::apply_film_grain_bgra(
            &mut different_seed,
            16,
            16,
            FilmGrainSettings {
                random_seed: 6,
                ..settings
            },
        )
        .unwrap();
        assert_ne!(first, different_seed);
    }

    #[test]
    fn film_grain_is_applied_to_the_final_scaled_image() {
        let (width, height) = (64, 48);
        let mut plain = vec![0; width * height * 4];
        let mut grained = plain.clone();
        let params = MandelbrotParams::default();
        generate_mandelbrot_image_scaled_with_effects(
            &mut plain,
            width as u32,
            height as u32,
            params,
            RenderOptions::default(),
        )
        .unwrap();
        generate_mandelbrot_image_scaled_with_effects(
            &mut grained,
            width as u32,
            height as u32,
            params,
            RenderOptions {
                film_grain: Some(FilmGrainSettings {
                    strength: 8.0,
                    size: 0,
                    color: 0.2,
                    random_seed: 5,
                }),
                ..RenderOptions::default()
            },
        )
        .unwrap();
        assert_ne!(plain, grained);
        assert!(
            grained
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel[3] == 255)
        );
    }

    #[test]
    fn crt_effect_adds_static_scanlines_and_vignette() {
        let original = [200, 200, 200, 255].repeat(8 * 8);
        let settings = CrtSettings {
            scanlines: 0.5,
            vignette: 0.5,
        };
        let mut first = original.clone();
        let mut repeated = original.clone();
        super::apply_crt_bgra(&mut first, 8, 8, settings).unwrap();
        super::apply_crt_bgra(&mut repeated, 8, 8, settings).unwrap();
        assert_eq!(first, repeated);

        let pixel = |pixels: &[u8], x: usize, y: usize| pixels[(y * 8 + x) * 4];
        assert!(pixel(&first, 4, 4) > pixel(&first, 4, 5));
        assert!(pixel(&first, 4, 4) > pixel(&first, 0, 0));
        assert!(first.as_chunks::<4>().0.iter().all(|pixel| pixel[3] == 255));
    }

    #[test]
    fn maximum_crt_strength_uses_broader_bands_and_vignette() {
        let original = [200, 200, 200, 255].repeat(8 * 8);
        let pixel = |pixels: &[u8], x: usize, y: usize| pixels[(y * 8 + x) * 4];

        let mut scanlines = original.clone();
        super::apply_crt_bgra(
            &mut scanlines,
            8,
            8,
            CrtSettings {
                scanlines: 1.0,
                vignette: 0.0,
            },
        )
        .unwrap();
        assert_eq!(pixel(&scanlines, 4, 0), 200);
        assert_eq!(pixel(&scanlines, 4, 1), 0);
        assert_eq!(pixel(&scanlines, 4, 2), 0);
        assert_eq!(pixel(&scanlines, 4, 3), 0);
        assert_eq!(pixel(&scanlines, 4, 4), 200);

        let mut vignette = original;
        super::apply_crt_bgra(
            &mut vignette,
            8,
            8,
            CrtSettings {
                scanlines: 0.0,
                vignette: 1.0,
            },
        )
        .unwrap();
        assert!(pixel(&vignette, 4, 4) > pixel(&vignette, 0, 4) * 3);
    }

    #[test]
    fn screen_distortion_is_identity_at_zero_strength() {
        let mut pixels = [48, 96, 144, 255].repeat(8 * 8);
        let original = pixels.clone();
        super::apply_screen_distortion_bgra(
            &mut pixels,
            8,
            8,
            ScreenDistortionSettings {
                strength: 0.0,
                random_seed: 42,
            },
            2.0,
        )
        .unwrap();
        assert_eq!(pixels, original);
    }

    #[test]
    fn screen_distortion_is_stable_for_a_fixed_run_time_and_seed() {
        let mut original = Vec::with_capacity(32 * 24 * 4);
        for y in 0..24 {
            for x in 0..32 {
                original.extend_from_slice(&[
                    ((x * 7 + y * 3) % 256) as u8,
                    ((x * 2 + y * 11) % 256) as u8,
                    ((x * 13 + y * 5) % 256) as u8,
                    255,
                ]);
            }
        }
        let settings = ScreenDistortionSettings {
            strength: 0.8,
            random_seed: 42,
        };
        let mut first = original.clone();
        let mut repeated = original;
        super::apply_screen_distortion_bgra(&mut first, 32, 24, settings, 1.25).unwrap();
        super::apply_screen_distortion_bgra(&mut repeated, 32, 24, settings, 1.25).unwrap();

        assert_eq!(first, repeated);
        assert!(first.as_chunks::<4>().0.iter().all(|pixel| pixel[3] == 255));
    }

    #[test]
    fn screen_distortion_changes_with_effect_time() {
        let (width, height) = (128, 96);
        let mut at_start = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let value = (x * 8 + y * 3) as u8;
                at_start.extend_from_slice(&[value, value, value, 255]);
            }
        }
        let mut later = at_start.clone();
        let settings = ScreenDistortionSettings {
            strength: 0.6,
            random_seed: 7,
        };
        super::apply_screen_distortion_bgra(
            &mut at_start,
            width as u32,
            height as u32,
            settings,
            1.25,
        )
        .unwrap();
        super::apply_screen_distortion_bgra(&mut later, width as u32, height as u32, settings, 1.8)
            .unwrap();

        assert_ne!(at_start, later);
    }

    #[test]
    fn crt_effect_is_applied_to_the_final_scaled_image() {
        let (width, height) = (64, 48);
        let mut plain = vec![0; width * height * 4];
        let mut crt = plain.clone();
        let params = MandelbrotParams::default();
        generate_mandelbrot_image_scaled_with_effects(
            &mut plain,
            width as u32,
            height as u32,
            params,
            RenderOptions::default(),
        )
        .unwrap();
        generate_mandelbrot_image_scaled_with_effects(
            &mut crt,
            width as u32,
            height as u32,
            params,
            RenderOptions {
                crt: Some(CrtSettings {
                    scanlines: 0.5,
                    vignette: 0.5,
                }),
                ..RenderOptions::default()
            },
        )
        .unwrap();
        assert_ne!(plain, crt);
        assert!(crt.as_chunks::<4>().0.iter().all(|pixel| pixel[3] == 255));
    }

    #[test]
    fn zero_strength_leaves_pixels_unchanged() {
        let mut pixels = [48, 96, 144, 255].repeat(8 * 8);
        let original = pixels.clone();
        super::apply_film_grain_bgra(
            &mut pixels,
            8,
            8,
            FilmGrainSettings {
                strength: 0.0,
                size: 0,
                color: 0.0,
                random_seed: 5,
            },
        )
        .unwrap();
        assert_eq!(pixels, original);
    }

    #[test]
    fn fxaa_softens_a_high_contrast_edge_and_preserves_alpha() {
        let (width, height) = (8, 8);
        let mut pixels = vec![0; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let offset = (y * width + x) * 4;
                pixels[offset..offset + 4].copy_from_slice(if x >= y {
                    &[255, 255, 255, 255]
                } else {
                    &[0, 0, 0, 255]
                });
            }
        }
        super::apply_fxaa_bgra(&mut pixels, width as u32, height as u32).unwrap();
        assert!(
            pixels
                .as_chunks::<4>()
                .0
                .iter()
                .any(|pixel| { pixel[0] > 0 && pixel[0] < 255 && pixel[1] > 0 && pixel[1] < 255 })
        );
        assert!(pixels.iter().skip(3).step_by(4).all(|alpha| *alpha == 255));
    }

    #[test]
    fn pixelation_samples_one_color_per_output_block() {
        let mut source = [0; 4 * 4 * 4];
        for y in 0..4 {
            for x in 0..4 {
                let offset = (y * 4 + x) * 4;
                source[offset..offset + 4].copy_from_slice(&[
                    (x * 20) as u8,
                    (y * 30) as u8,
                    50,
                    255,
                ]);
            }
        }
        let mut destination = [0; 4 * 4 * 4];
        super::apply_pixelation_bgra(
            &source,
            (4, 4),
            &mut destination,
            (4, 4),
            super::PixelStyle {
                size: 2,
                rounded: false,
            },
        )
        .unwrap();
        for y in 0..4 {
            for x in 0..4 {
                let sample_x = if x < 2 { 1 } else { 3 };
                let sample_y = if y < 2 { 1 } else { 3 };
                let offset = (y * 4 + x) * 4;
                let sample_offset = (sample_y * 4 + sample_x) * 4;
                assert_eq!(
                    &destination[offset..offset + 4],
                    &source[sample_offset..sample_offset + 4]
                );
            }
        }
    }

    #[test]
    fn rounded_pixelation_softens_only_the_block_corners() {
        let source = [200, 150, 100, 255].repeat(8 * 8);
        let mut destination = [0; 8 * 8 * 4];
        super::apply_pixelation_bgra(
            &source,
            (8, 8),
            &mut destination,
            (8, 8),
            super::PixelStyle {
                size: 8,
                rounded: true,
            },
        )
        .unwrap();
        let corner = 0;
        let center = (3 * 8 + 3) * 4;
        assert!(destination[corner] > 0 && destination[corner] < source[0]);
        assert_eq!(&destination[center..center + 4], &[200, 150, 100, 255]);
        assert!(
            destination
                .iter()
                .skip(3)
                .step_by(4)
                .all(|alpha| *alpha == 255)
        );
    }

    #[test]
    fn low_iteration_exterior_is_deep_blue() {
        let params = MandelbrotParams {
            center_real: 3.0,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            view_width: 0.1,
            max_iterations: 1,
            color_scheme: ColorScheme::default(),
            palette_phase: 0.0,
        };
        let mut pixels = [0; 4];
        generate_mandelbrot_image(&mut pixels, 1, 1, params).unwrap();

        assert!(u16::from(pixels[0]) > u16::from(pixels[1]) * 2);
        assert!(u16::from(pixels[0]) > u16::from(pixels[2]) * 2);
        assert!(pixels[0] < 128);
    }

    #[test]
    fn all_named_palettes_render_distinct_images() {
        let mut images = Vec::new();
        for scheme in ColorScheme::ALL {
            assert_eq!(ColorScheme::parse(scheme.name()), Some(scheme));
            let image = render(MandelbrotParams {
                color_scheme: scheme,
                ..MandelbrotParams::default()
            });
            assert!(
                !images.contains(&image),
                "{} duplicates a palette",
                scheme.name()
            );
            images.push(image);
        }
        assert_eq!(images.len(), 10);
        assert_eq!(ColorScheme::parse("unknown"), None);
    }

    #[test]
    fn view_parameters_change_the_generated_image() {
        let default = render(MandelbrotParams::default());
        let zoomed = render(MandelbrotParams {
            view_width: 1.25,
            ..MandelbrotParams::default()
        });
        assert_ne!(default, zoomed);
    }

    #[test]
    fn escape_on_the_last_iteration_is_still_colored() {
        let params = MandelbrotParams {
            center_real: 3.0,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            view_width: 0.1,
            max_iterations: 1,
            color_scheme: ColorScheme::default(),
            palette_phase: 0.0,
        };
        let mut pixels = [0; 4];
        generate_mandelbrot_image(&mut pixels, 1, 1, params).unwrap();
        assert_ne!(pixels, [0, 0, 0, 255]);
    }

    #[test]
    fn rejects_invalid_parameters_and_short_buffers() {
        let params = MandelbrotParams {
            view_width: 0.0,
            ..MandelbrotParams::default()
        };
        let mut pixels = vec![0; 4];
        assert!(generate_mandelbrot_image(&mut pixels, 1, 1, params).is_err());
        assert!(generate_mandelbrot_image(&mut pixels, 2, 1, MandelbrotParams::default()).is_err());
    }
}
