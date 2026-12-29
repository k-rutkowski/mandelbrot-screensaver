//! Experimental CPU deep-zoom renderer using a shared arbitrary-precision orbit.
//!
//! This path is behind the `cpu-deep-zoom-prototype` Cargo feature and is not
//! used by the normal CPU, GPU, headless, or Wayland rendering paths. Its
//! 256-bit arithmetic is provided by the MIT-licensed `astro-float-num` crate.

use anyhow::{Context, Result, anyhow, bail};
use astro_float::{BigFloat, RoundingMode};

use crate::mandelbrot::{MandelbrotParams, image_geometry};

const PRECISION_BITS: usize = 256;
const GLITCH_RELATIVE_MAGNITUDE_SQUARED: f64 = 1.0 / 16.0;
const MIN_REFERENCE_MAGNITUDE_SQUARED: f64 = 1.0e-300;
const MAX_REFERENCE_MAGNITUDE_SQUARED: f64 = 1.0e300;
const ROUNDING: RoundingMode = RoundingMode::ToEven;

/// Basic counters for one experimental perturbation render.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PerturbationStats {
    pub pixels: usize,
    pub perturbed_pixels: usize,
    pub glitch_rebases: usize,
    pub reference_limit_rebases: usize,
    pub delta_range_rebases: usize,
    pub reference_orbit_iterations: usize,
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
pub(crate) struct GpuPerturbationInputF64 {
    /// The current view center. When the reference orbit is reused from a nearby
    /// cached center, the offsets below are shifted so pixel `dc` is relative to
    /// the CACHED center while this field remains the view center.
    pub center: [f64; 2],
    pub reference: Vec<[f64; 4]>,
    pub horizontal_offsets: Vec<f64>,
    pub vertical_offsets: Vec<f64>,
    pub reference_time: std::time::Duration,
    pub offsets_time: std::time::Duration,
}

/// Generate an image with the CPU perturbation prototype and return its counters.
///
/// The pixel buffer uses the same opaque BGRA byte order as
/// [`crate::mandelbrot::generate_mandelbrot_image`]. Enable Cargo feature
/// `cpu-deep-zoom-prototype` to compile this module.
pub fn generate_image(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    params: MandelbrotParams,
) -> Result<PerturbationStats> {
    let (pixel_count, _, _, _, _) = image_geometry(width, height, params)?;
    let byte_count = pixel_count
        .checked_mul(4)
        .ok_or_else(|| anyhow!("image buffer is too large"))?;
    if pixels.len() < byte_count {
        bail!("pixel buffer is smaller than the image dimensions");
    }

    let width_float = float(f64::from(width));
    let height_float = float(f64::from(height));
    let view_width = float(params.view_width);
    let view_height = divide(&multiply(&view_width, &height_float)?, &width_float)?;
    let step_real = divide(&view_width, &width_float)?;
    let step_imaginary = divide(&view_height, &height_float)?;
    if step_real.is_zero() || step_imaginary.is_zero() {
        bail!("view is too small to represent distinct pixel coordinates");
    }

    let max_orbit_len = usize::try_from(params.max_iterations)
        .ok()
        .and_then(|iterations| iterations.checked_add(1))
        .ok_or_else(|| anyhow!("iteration limit is too large"))?;
    let mut reference = Vec::new();
    reference
        .try_reserve(max_orbit_len)
        .context("allocating the perturbation reference orbit")?;
    let center = complex_center(params)?;
    let constants = OrbitConstants::new();
    build_reference_orbit(&mut reference, &center, params.max_iterations, &constants)?;

    let mut stats = PerturbationStats {
        pixels: pixel_count,
        reference_orbit_iterations: reference.len().saturating_sub(1),
        ..PerturbationStats::default()
    };
    let denominator_x = float(2.0 * f64::from(width));
    let denominator_y = float(2.0 * f64::from(height));

    for y in 0..height {
        let numerator_y = i64::from(height) - (2 * i64::from(y) + 1);
        let offset_imaginary = multiply(
            &divide(&integer(numerator_y), &denominator_y)?,
            &view_height,
        )?;
        for x in 0..width {
            let numerator_x = 2 * i64::from(x) + 1 - i64::from(width);
            let offset_real =
                multiply(&divide(&integer(numerator_x), &denominator_x)?, &view_width)?;
            let offset = ComplexBigFloat::new(offset_real, offset_imaginary.clone());
            let pixel_coordinate = center.add(&offset)?;
            let (smooth_iteration, rebase_reason) = perturb_pixel(
                &reference,
                &offset,
                &pixel_coordinate,
                params.max_iterations,
                &constants,
            )?;
            match rebase_reason {
                None => stats.perturbed_pixels += 1,
                Some(RebaseReason::Glitch) => stats.glitch_rebases += 1,
                Some(RebaseReason::ReferenceLimit) => stats.reference_limit_rebases += 1,
                Some(RebaseReason::DeltaRange) => stats.delta_range_rebases += 1,
            }
            let color = smooth_iteration.map_or([0, 0, 0, 255], |iteration| {
                params.color_scheme.color(iteration, params.palette_phase)
            });
            let index = (y as usize * width as usize + x as usize) * 4;
            pixels[index..index + 4].copy_from_slice(&color);
        }
    }
    Ok(stats)
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
pub(crate) fn gpu_reference_f64(
    params: MandelbrotParams,
    max_iterations: u32,
) -> Result<Vec<[f64; 4]>> {
    let center = complex_center(params)?;
    let constants = OrbitConstants::new();
    let max_orbit_len = usize::try_from(max_iterations)
        .ok()
        .and_then(|iterations| iterations.checked_add(1))
        .ok_or_else(|| anyhow!("iteration limit is too large"))?;
    let mut reference = Vec::new();
    reference
        .try_reserve(max_orbit_len)
        .context("allocating the GPU perturbation reference orbit")?;
    build_reference_orbit(&mut reference, &center, max_iterations, &constants)?;
    let mut gpu_reference = Vec::with_capacity(reference.len());
    for point in &reference {
        let real = to_f64(&point.z.real);
        let imaginary = to_f64(&point.z.imaginary);
        if !real.is_finite() || !imaginary.is_finite() {
            break;
        }
        if (real == 0.0 && !point.z.real.is_zero())
            || (imaginary == 0.0 && !point.z.imaginary.is_zero())
        {
            bail!("GPU f64 reference orbit underflowed");
        }
        let real_residual = subtract(&point.z.real, &float(real))?;
        let imaginary_residual = subtract(&point.z.imaginary, &float(imaginary))?;
        let real_low = to_f64(&real_residual);
        let imaginary_low = to_f64(&imaginary_residual);
        if !real_low.is_finite() || !imaginary_low.is_finite() {
            bail!("GPU reference residual is outside the f64 range");
        }
        if (real_low == 0.0 && !real_residual.is_zero())
            || (imaginary_low == 0.0 && !imaginary_residual.is_zero())
        {
            bail!("GPU reference residual underflowed f64");
        }
        gpu_reference.push([real, imaginary, real_low, imaginary_low]);
    }

    Ok(gpu_reference)
}

/// Bisect a coarse inside/outside bracket with deterministic 256-bit CPU
/// classifications and return a high/low f64 center representation.
pub(crate) fn refine_boundary_pair(
    first: [f64; 2],
    second: [f64; 2],
    max_iterations: u32,
    steps: u32,
) -> Result<Option<[f64; 4]>> {
    refine_boundary_pair_high_low(
        [first[0], 0.0, first[1], 0.0],
        [second[0], 0.0, second[1], 0.0],
        max_iterations,
        steps,
    )
}

/// Refine a boundary bracket whose endpoints retain sub-ULP coordinate offsets.
pub(crate) fn refine_boundary_pair_high_low(
    first: [f64; 4],
    second: [f64; 4],
    max_iterations: u32,
    steps: u32,
) -> Result<Option<[f64; 4]>> {
    refine_boundary_pair_high_low_impl(first, second, max_iterations, steps, false)
}

/// Keep the inside endpoint of the refined bracket for the next local search.
pub(crate) fn refine_boundary_pair_high_low_inside(
    first: [f64; 4],
    second: [f64; 4],
    max_iterations: u32,
    steps: u32,
) -> Result<Option<[f64; 4]>> {
    refine_boundary_pair_high_low_impl(first, second, max_iterations, steps, true)
}

fn refine_boundary_pair_high_low_impl(
    first: [f64; 4],
    second: [f64; 4],
    max_iterations: u32,
    steps: u32,
    keep_inside: bool,
) -> Result<Option<[f64; 4]>> {
    if steps == 0 || steps > 128 {
        bail!("boundary refinement steps must be between 1 and 128");
    }
    let mut left = complex_high_low(first)?;
    let mut right = complex_high_low(second)?;
    let constants = OrbitConstants::new();
    let left_inside = center_is_inside(&left, max_iterations, &constants)?;
    if left_inside == center_is_inside(&right, max_iterations, &constants)? {
        return Ok(None);
    }

    for _ in 0..steps {
        let midpoint = midpoint(&left, &right)?;
        if center_is_inside(&midpoint, max_iterations, &constants)? == left_inside {
            left = midpoint;
        } else {
            right = midpoint;
        }
    }

    let center = if keep_inside {
        if left_inside { left } else { right }
    } else {
        midpoint(&left, &right)?
    };
    let (real_high, real_low) = split_high_low(&center.real)?;
    let (imaginary_high, imaginary_low) = split_high_low(&center.imaginary)?;
    let result = [real_high, real_low, imaginary_high, imaginary_low];
    // Splitting the arbitrary-precision point into two f64s can move it across
    // a very narrow boundary. Never label that rounded point inside without
    // checking the exact high/low coordinates that the renderer will use.
    if keep_inside && !center_is_inside(&complex_high_low(result)?, max_iterations, &constants)? {
        return Ok(None);
    }
    Ok(Some(result))
}

/// Return the largest iteration budget at which this pair still straddles the
/// set boundary, bounded by `max_iterations`.
pub(crate) fn deepest_boundary_iterations(
    pair: [[f64; 2]; 2],
    max_iterations: u32,
) -> Result<Option<u32>> {
    deepest_boundary_iterations_high_low(
        [pair[0][0], 0.0, pair[0][1], 0.0],
        [pair[1][0], 0.0, pair[1][1], 0.0],
        max_iterations,
    )
}

/// Determine whether a high/low bracket remains valid at the target budget.
pub(crate) fn deepest_boundary_iterations_high_low(
    first: [f64; 4],
    second: [f64; 4],
    max_iterations: u32,
) -> Result<Option<u32>> {
    let left = complex_high_low(first)?;
    let right = complex_high_low(second)?;
    let constants = OrbitConstants::new();
    let left_escape = center_escape_iteration(&left, max_iterations, &constants)?;
    let right_escape = center_escape_iteration(&right, max_iterations, &constants)?;

    Ok(match (left_escape, right_escape) {
        (Some(left), Some(right)) if left != right => Some(left.max(right) - 1),
        (Some(_), None) | (None, Some(_)) => Some(max_iterations),
        _ => None,
    })
}

#[cfg(all(test, feature = "gpu-deep-zoom-prototype"))]
pub(crate) fn gpu_input_f64(
    width: u32,
    height: u32,
    params: MandelbrotParams,
) -> Result<GpuPerturbationInputF64> {
    let reference_started = std::time::Instant::now();
    let reference = gpu_reference_f64(params, params.max_iterations)?;
    gpu_input_with_reference(
        width,
        height,
        params,
        reference,
        reference_started.elapsed(),
        [0.0; 2],
    )
}

/// Build the per-frame GPU input. `reference` may be a cached orbit built
/// around a different center than `params`; then `shift` is the displacement
/// from that cached center to the current center, and every pixel offset is
/// made relative to the cached center by adding it. The shader's recurrence
/// adds `dc` at every step, the glitch rebase squares the accumulated `z` and
/// adds `dc`, and the BLA approximation applies `B * dc`, so this one CPU-side
/// shift keeps all three consistent without a shader change.
#[cfg(feature = "gpu-deep-zoom-prototype")]
pub(crate) fn gpu_input_with_reference(
    width: u32,
    height: u32,
    params: MandelbrotParams,
    reference: Vec<[f64; 4]>,
    reference_time: std::time::Duration,
    shift: [f64; 2],
) -> Result<GpuPerturbationInputF64> {
    image_geometry(width, height, params)?;
    let width_float = float(f64::from(width));
    let height_float = float(f64::from(height));
    let view_width = float(params.view_width);
    let view_height = divide(&multiply(&view_width, &height_float)?, &width_float)?;
    let offsets_started = std::time::Instant::now();
    let denominator_x = float(2.0 * f64::from(width));
    let denominator_y = float(2.0 * f64::from(height));
    let mut horizontal_offsets = Vec::with_capacity(width as usize);
    for x in 0..width {
        let numerator = 2 * i64::from(x) + 1 - i64::from(width);
        let offset = multiply(&divide(&integer(numerator), &denominator_x)?, &view_width)?;
        let offset_f64 = to_f64(&offset);
        if !offset_f64.is_finite() {
            bail!("horizontal GPU pixel offset is outside the f64 range");
        }
        if offset_f64 == 0.0 && !offset.is_zero() {
            bail!("horizontal GPU pixel offset underflowed f64");
        }
        let dc = offset_f64 + shift[0];
        if !dc.is_finite() {
            bail!("shifted horizontal GPU pixel offset is outside the f64 range");
        }
        horizontal_offsets.push(dc);
    }
    let mut vertical_offsets = Vec::with_capacity(height as usize);
    for y in 0..height {
        let numerator = i64::from(height) - (2 * i64::from(y) + 1);
        let offset = multiply(&divide(&integer(numerator), &denominator_y)?, &view_height)?;
        let offset_f64 = to_f64(&offset);
        if !offset_f64.is_finite() {
            bail!("vertical GPU pixel offset is outside the f64 range");
        }
        if offset_f64 == 0.0 && !offset.is_zero() {
            bail!("vertical GPU pixel offset underflowed f64");
        }
        let dc = offset_f64 + shift[1];
        if !dc.is_finite() {
            bail!("shifted vertical GPU pixel offset is outside the f64 range");
        }
        vertical_offsets.push(dc);
    }

    Ok(GpuPerturbationInputF64 {
        center: [
            params.center_real + params.center_real_low,
            params.center_imaginary + params.center_imaginary_low,
        ],
        reference,
        horizontal_offsets,
        vertical_offsets,
        reference_time,
        offsets_time: offsets_started.elapsed(),
    })
}

/// Replace GPU pixels that require a higher-precision escape or rebase decision.
/// Reconstruct offsets from the original view, not the rounded GPU offsets.
#[cfg(feature = "gpu-deep-zoom-prototype")]
pub(crate) fn repair_gpu_pixels(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    params: MandelbrotParams,
    indices: &[usize],
) -> Result<()> {
    if indices.is_empty() {
        return Ok(());
    }
    let (pixel_count, _, _, _, _) = image_geometry(width, height, params)?;
    if pixels.len()
        < pixel_count
            .checked_mul(4)
            .ok_or_else(|| anyhow!("image buffer is too large"))?
        || indices.iter().any(|&index| index >= pixel_count)
    {
        bail!("invalid GPU repair buffer or pixel index");
    }
    let center = complex_center(params)?;
    let view_width = float(params.view_width);
    let view_height = divide(
        &multiply(&view_width, &float(f64::from(height)))?,
        &float(f64::from(width)),
    )?;
    let denominator_x = float(2.0 * f64::from(width));
    let denominator_y = float(2.0 * f64::from(height));
    let constants = OrbitConstants::new();
    for &index in indices {
        let x = (index % width as usize) as i64;
        let y = (index / width as usize) as i64;
        let offset = ComplexBigFloat::new(
            multiply(
                &divide(&integer(2 * x + 1 - i64::from(width)), &denominator_x)?,
                &view_width,
            )?,
            multiply(
                &divide(&integer(i64::from(height) - (2 * y + 1)), &denominator_y)?,
                &view_height,
            )?,
        );
        let coordinate = center.add(&offset)?;
        let smooth = direct_orbit(&coordinate, params.max_iterations, &constants)?;
        let color = smooth.map_or([0, 0, 0, 255], |iteration| {
            params.color_scheme.color(iteration, params.palette_phase)
        });
        pixels[index * 4..index * 4 + 4].copy_from_slice(&color);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum RebaseReason {
    Glitch,
    ReferenceLimit,
    DeltaRange,
}

struct OrbitConstants {
    two: BigFloat,
    four: BigFloat,
    glitch_ratio_squared: BigFloat,
    min_reference_magnitude_squared: BigFloat,
    max_reference_magnitude_squared: BigFloat,
}

impl OrbitConstants {
    fn new() -> Self {
        Self {
            two: float(2.0),
            four: float(4.0),
            glitch_ratio_squared: float(GLITCH_RELATIVE_MAGNITUDE_SQUARED),
            min_reference_magnitude_squared: float(MIN_REFERENCE_MAGNITUDE_SQUARED),
            max_reference_magnitude_squared: float(MAX_REFERENCE_MAGNITUDE_SQUARED),
        }
    }
}

struct ReferencePoint {
    z: ComplexBigFloat,
    magnitude_squared: BigFloat,
}

fn build_reference_orbit(
    reference: &mut Vec<ReferencePoint>,
    center: &ComplexBigFloat,
    max_iterations: u32,
    constants: &OrbitConstants,
) -> Result<()> {
    let mut z = ComplexBigFloat::zero();
    reference.push(ReferencePoint {
        magnitude_squared: z.magnitude_squared()?,
        z: z.clone(),
    });
    for _ in 0..max_iterations {
        z = z.square_plus(center, constants)?;
        if !z.is_finite() {
            break;
        }
        let magnitude_squared = z.magnitude_squared()?;
        reference.push(ReferencePoint {
            z: z.clone(),
            magnitude_squared: magnitude_squared.clone(),
        });
        if is_greater_or_equal(
            &magnitude_squared,
            &constants.max_reference_magnitude_squared,
        )? {
            break;
        }
    }
    Ok(())
}

fn perturb_pixel(
    reference: &[ReferencePoint],
    offset: &ComplexBigFloat,
    pixel_coordinate: &ComplexBigFloat,
    max_iterations: u32,
    constants: &OrbitConstants,
) -> Result<(Option<f64>, Option<RebaseReason>)> {
    let mut delta = ComplexBigFloat::zero();
    for iteration in 0..=max_iterations {
        let Some(reference_point) = reference.get(iteration as usize) else {
            return Ok((
                direct_orbit(pixel_coordinate, max_iterations, constants)?,
                Some(RebaseReason::ReferenceLimit),
            ));
        };
        let z = reference_point.z.add(&delta)?;
        if !z.is_finite() {
            return Ok((
                direct_orbit(pixel_coordinate, max_iterations, constants)?,
                Some(RebaseReason::DeltaRange),
            ));
        }
        let magnitude_squared = z.magnitude_squared()?;
        if is_greater(&magnitude_squared, &constants.four)? {
            return Ok((Some(smooth_iteration(iteration, magnitude_squared)?), None));
        }
        if iteration == max_iterations {
            return Ok((None, None));
        }

        if is_greater(
            &reference_point.magnitude_squared,
            &constants.min_reference_magnitude_squared,
        )? {
            let glitch_limit = multiply(
                &reference_point.magnitude_squared,
                &constants.glitch_ratio_squared,
            )?;
            if is_less(&magnitude_squared, &glitch_limit)? {
                return Ok((
                    direct_orbit(pixel_coordinate, max_iterations, constants)?,
                    Some(RebaseReason::Glitch),
                ));
            }
        }

        delta = perturbation_step(&reference_point.z, &delta, offset, constants)?;
        if !delta.is_finite() {
            return Ok((
                direct_orbit(pixel_coordinate, max_iterations, constants)?,
                Some(RebaseReason::DeltaRange),
            ));
        }
    }
    unreachable!("iteration range includes its maximum endpoint")
}

fn perturbation_step(
    reference: &ComplexBigFloat,
    delta: &ComplexBigFloat,
    offset: &ComplexBigFloat,
    constants: &OrbitConstants,
) -> Result<ComplexBigFloat> {
    let linear = reference.multiply(delta)?;
    let linear = linear.scale(&constants.two)?;
    let quadratic = delta.square()?;
    linear.add(&quadratic)?.add(offset)
}

fn direct_orbit(
    coordinate: &ComplexBigFloat,
    max_iterations: u32,
    constants: &OrbitConstants,
) -> Result<Option<f64>> {
    let mut z = ComplexBigFloat::zero();
    for iteration in 0..=max_iterations {
        let magnitude_squared = z.magnitude_squared()?;
        if is_greater(&magnitude_squared, &constants.four)? {
            return Ok(Some(smooth_iteration(iteration, magnitude_squared)?));
        }
        if iteration == max_iterations {
            return Ok(None);
        }
        z = z.square_plus(coordinate, constants)?;
    }
    unreachable!("iteration range includes its maximum endpoint")
}

fn smooth_iteration(iteration: u32, magnitude_squared: BigFloat) -> Result<f64> {
    let magnitude = magnitude_squared.sqrt(PRECISION_BITS, ROUNDING);
    if magnitude.is_nan() {
        bail!("256-bit square root failed: {:?}", magnitude.err());
    }
    let magnitude = to_f64(&magnitude);
    if magnitude.is_finite() {
        Ok(f64::from(iteration) + 1.0 - (magnitude.ln().ln() / std::f64::consts::LN_2))
    } else {
        Ok(f64::from(iteration))
    }
}

#[derive(Clone)]
struct ComplexBigFloat {
    real: BigFloat,
    imaginary: BigFloat,
}

impl ComplexBigFloat {
    fn new(real: BigFloat, imaginary: BigFloat) -> Self {
        Self { real, imaginary }
    }

    fn zero() -> Self {
        Self::new(float(0.0), float(0.0))
    }

    fn add(&self, other: &Self) -> Result<Self> {
        Ok(Self::new(
            add(&self.real, &other.real)?,
            add(&self.imaginary, &other.imaginary)?,
        ))
    }

    fn multiply(&self, other: &Self) -> Result<Self> {
        let real = subtract(
            &multiply(&self.real, &other.real)?,
            &multiply(&self.imaginary, &other.imaginary)?,
        )?;
        let imaginary = add(
            &multiply(&self.real, &other.imaginary)?,
            &multiply(&self.imaginary, &other.real)?,
        )?;
        Ok(Self::new(real, imaginary))
    }

    fn square(&self) -> Result<Self> {
        let real = subtract(
            &multiply(&self.real, &self.real)?,
            &multiply(&self.imaginary, &self.imaginary)?,
        )?;
        let imaginary = multiply(&multiply(&self.real, &self.imaginary)?, &float(2.0))?;
        Ok(Self::new(real, imaginary))
    }

    fn square_plus(&self, other: &Self, _constants: &OrbitConstants) -> Result<Self> {
        self.square()?.add(other)
    }

    fn scale(&self, value: &BigFloat) -> Result<Self> {
        Ok(Self::new(
            multiply(&self.real, value)?,
            multiply(&self.imaginary, value)?,
        ))
    }

    fn magnitude_squared(&self) -> Result<BigFloat> {
        add(
            &multiply(&self.real, &self.real)?,
            &multiply(&self.imaginary, &self.imaginary)?,
        )
    }

    fn is_finite(&self) -> bool {
        !self.real.is_nan()
            && !self.real.is_inf()
            && !self.imaginary.is_nan()
            && !self.imaginary.is_inf()
    }
}

fn complex_center(params: MandelbrotParams) -> Result<ComplexBigFloat> {
    complex_high_low([
        params.center_real,
        params.center_real_low,
        params.center_imaginary,
        params.center_imaginary_low,
    ])
}

fn complex_high_low(point: [f64; 4]) -> Result<ComplexBigFloat> {
    Ok(ComplexBigFloat::new(
        add(&float(point[0]), &float(point[1]))?,
        add(&float(point[2]), &float(point[3]))?,
    ))
}

fn center_is_inside(
    center: &ComplexBigFloat,
    max_iterations: u32,
    constants: &OrbitConstants,
) -> Result<bool> {
    Ok(center_escape_iteration(center, max_iterations, constants)?.is_none())
}

fn center_escape_iteration(
    center: &ComplexBigFloat,
    max_iterations: u32,
    constants: &OrbitConstants,
) -> Result<Option<u32>> {
    let mut z = ComplexBigFloat::zero();
    for iteration in 0..=max_iterations {
        if is_greater(&z.magnitude_squared()?, &constants.four)? {
            return Ok(Some(iteration));
        }
        if iteration == max_iterations {
            return Ok(None);
        }
        z = z.square_plus(center, constants)?;
        if !z.is_finite() {
            return Ok(Some(iteration + 1));
        }
    }
    unreachable!("iteration range includes its maximum endpoint")
}

fn midpoint(left: &ComplexBigFloat, right: &ComplexBigFloat) -> Result<ComplexBigFloat> {
    let half = float(0.5);
    Ok(ComplexBigFloat::new(
        multiply(&add(&left.real, &right.real)?, &half)?,
        multiply(&add(&left.imaginary, &right.imaginary)?, &half)?,
    ))
}

fn split_high_low(value: &BigFloat) -> Result<(f64, f64)> {
    let high = to_f64(value);
    if !high.is_finite() {
        bail!("refined boundary center is outside the f64 range");
    }
    let residual = subtract(value, &float(high))?;
    let low = to_f64(&residual);
    if !low.is_finite() || (low == 0.0 && !residual.is_zero()) {
        bail!("refined boundary residual is outside the f64 range");
    }
    Ok((high, low))
}

fn float(value: f64) -> BigFloat {
    BigFloat::from_f64(value, PRECISION_BITS)
}

fn integer(value: i64) -> BigFloat {
    BigFloat::from_i64(value, PRECISION_BITS)
}

fn add(left: &BigFloat, right: &BigFloat) -> Result<BigFloat> {
    checked(left.add(right, PRECISION_BITS, ROUNDING))
}

fn subtract(left: &BigFloat, right: &BigFloat) -> Result<BigFloat> {
    checked(left.sub(right, PRECISION_BITS, ROUNDING))
}

fn multiply(left: &BigFloat, right: &BigFloat) -> Result<BigFloat> {
    checked(left.mul(right, PRECISION_BITS, ROUNDING))
}

fn divide(left: &BigFloat, right: &BigFloat) -> Result<BigFloat> {
    checked(left.div(right, PRECISION_BITS, ROUNDING))
}

fn checked(value: BigFloat) -> Result<BigFloat> {
    if value.is_nan() {
        bail!("256-bit arithmetic failed: {:?}", value.err());
    }
    Ok(value)
}

fn is_greater(left: &BigFloat, right: &BigFloat) -> Result<bool> {
    left.cmp(right)
        .map(|ordering| ordering > 0)
        .ok_or_else(|| anyhow!("cannot compare a NaN perturbation value"))
}

fn is_greater_or_equal(left: &BigFloat, right: &BigFloat) -> Result<bool> {
    left.cmp(right)
        .map(|ordering| ordering >= 0)
        .ok_or_else(|| anyhow!("cannot compare a NaN perturbation value"))
}

fn is_less(left: &BigFloat, right: &BigFloat) -> Result<bool> {
    left.cmp(right)
        .map(|ordering| ordering < 0)
        .ok_or_else(|| anyhow!("cannot compare a NaN perturbation value"))
}

fn to_f64(value: &BigFloat) -> f64 {
    if value.is_nan() {
        f64::NAN
    } else if value.is_inf_pos() {
        f64::INFINITY
    } else if value.is_inf_neg() {
        f64::NEG_INFINITY
    } else {
        value.to_string().parse().unwrap_or(f64::NAN)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ComplexBigFloat, OrbitConstants, add, build_reference_orbit, direct_orbit, divide, float,
        generate_image, integer, multiply, subtract, to_f64,
    };
    use crate::mandelbrot::{MandelbrotParams, generate_mandelbrot_image};

    #[test]
    fn high_precision_addition_preserves_offsets_below_f64_ulp() {
        let center = float(-0.75);
        let offset = float(1.0e-40);
        let shifted = add(&center, &offset).unwrap();
        let recovered = subtract(&shifted, &center).unwrap();
        assert!((to_f64(&recovered) / 1.0e-40 - 1.0).abs() < 1.0e-15);
    }

    #[test]
    fn reference_orbit_starts_at_zero_and_uses_the_mandelbrot_recurrence() {
        let center = ComplexBigFloat::new(float(-0.75), float(0.125));
        let mut reference = Vec::new();
        let constants = OrbitConstants::new();
        build_reference_orbit(&mut reference, &center, 2, &constants).unwrap();
        assert_eq!(reference.len(), 3);
        assert!(reference[0].z.real.is_zero());
        assert!(reference[0].z.imaginary.is_zero());
        assert_eq!(to_f64(&reference[1].z.real), -0.75);
        assert_eq!(to_f64(&reference[1].z.imaginary), 0.125);
        assert_eq!(to_f64(&reference[2].z.real), -0.203125);
        assert_eq!(to_f64(&reference[2].z.imaginary), -0.0625);
    }

    #[test]
    fn perturbation_image_matches_direct_high_precision_on_a_small_zoomed_view() {
        let params = MandelbrotParams {
            center_real: -0.743643887037151,
            center_imaginary: 0.13182590420533,
            view_width: 3.5 / 1000.0,
            max_iterations: 256,
            ..MandelbrotParams::default()
        };
        let (width, height) = (32, 24);
        assert_direct_equivalence(params, width, height);
    }

    #[test]
    fn perturbation_rebases_match_direct_orbits_at_the_stress_landmark() {
        let view_width = 3.5 / 10_000.0;
        let view_height = view_width * 1440.0 / 2560.0;
        let params = MandelbrotParams {
            center_real: -0.743643887037151 + view_width / (2.0 * 2560.0),
            center_imaginary: 0.13182590420533 - view_height / (2.0 * 1440.0),
            view_width,
            max_iterations: 553,
            ..MandelbrotParams::default()
        };
        let stats = assert_direct_equivalence(params, 64, 36);
        assert!(stats.glitch_rebases > 0);
    }

    #[test]
    fn high_precision_perturbation_resolves_the_period_two_endpoint_at_deep_zoom() {
        let view_width = 3.5 / 1.0e16;
        let view_height = view_width * 1440.0 / 2560.0;
        let params = MandelbrotParams {
            center_real: -2.0 + view_width / (2.0 * 2560.0),
            center_imaginary: -view_height / (2.0 * 1440.0),
            view_width,
            max_iterations: 1829,
            ..MandelbrotParams::default()
        };
        let stats = assert_direct_equivalence(params, 20, 12);
        assert!(stats.glitch_rebases > 0);
    }

    #[test]
    fn precise_center_residual_changes_a_sub_ulp_deep_view() {
        let params = MandelbrotParams {
            center_real: -2.0,
            center_real_low: 1.0e-20,
            view_width: 3.5e-20,
            max_iterations: 2_300,
            ..MandelbrotParams::default()
        };
        let rounded_center = MandelbrotParams {
            center_real_low: 0.0,
            ..params
        };
        let (width, height) = (16, 9);
        let mut precise_pixels = vec![0; width * height * 4];
        let mut rounded_pixels = vec![0; width * height * 4];
        generate_image(&mut precise_pixels, width as u32, height as u32, params).unwrap();
        generate_image(
            &mut rounded_pixels,
            width as u32,
            height as u32,
            rounded_center,
        )
        .unwrap();

        assert_ne!(precise_pixels, rounded_pixels);
        assert_direct_equivalence(params, width, height);
    }

    #[test]
    fn boundary_refinement_finds_a_sub_ulp_edge_center() {
        let constants = OrbitConstants::new();
        let inside = ComplexBigFloat::new(float(0.1), float(0.1));
        let outside = ComplexBigFloat::new(float(0.5), float(0.1));
        assert!(super::center_is_inside(&inside, 1_000, &constants).unwrap());
        assert!(!super::center_is_inside(&outside, 1_000, &constants).unwrap());

        let refined = super::refine_boundary_pair([0.1, 0.1], [0.5, 0.1], 1_000, 72)
            .unwrap()
            .expect("the bracket has opposite escape classifications");
        assert!((0.1..0.5).contains(&refined[0]));
        assert!((refined[1].abs() > 0.0) || (refined[3].abs() > 0.0));
    }

    #[test]
    fn boundary_refinement_accepts_sub_ulp_bracket_endpoints() {
        // Both endpoints round to -2.0 in f64, but only the negative residual
        // escapes. Preserving the residual is essential to retain the bracket.
        let outside = [-2.0, -1.0e-20, 0.0, 0.0];
        let inside = [-2.0, 1.0e-20, 0.0, 0.0];
        assert_eq!(
            super::deepest_boundary_iterations_high_low(outside, inside, 128).unwrap(),
            Some(128)
        );
        let refined = super::refine_boundary_pair_high_low(outside, inside, 128, 40)
            .unwrap()
            .expect("the high/low endpoints straddle the boundary");
        assert_eq!(refined[0], -2.0);
        assert!(refined[1].abs() < 1.0e-30);
        assert_eq!(refined[2], 0.0);
        assert_eq!(refined[3], 0.0);
        let inside_refined = super::refine_boundary_pair_high_low_inside(outside, inside, 128, 40)
            .unwrap()
            .expect("the rounded inside endpoint remains validated");
        assert!(
            super::center_is_inside(
                &super::complex_high_low(inside_refined).unwrap(),
                128,
                &OrbitConstants::new(),
            )
            .unwrap()
        );
    }

    #[test]
    fn boundary_iteration_search_returns_the_deepest_validated_limit() {
        let pair = [[0.25001, 0.0], [0.25002, 0.0]];
        let requested_iterations = 2_300;
        let deepest = super::deepest_boundary_iterations(pair, requested_iterations)
            .unwrap()
            .expect("the escape times differ");
        let constants = OrbitConstants::new();
        let left = ComplexBigFloat::new(float(pair[0][0]), float(pair[0][1]));
        let right = ComplexBigFloat::new(float(pair[1][0]), float(pair[1][1]));

        assert!(deepest < requested_iterations);
        assert_ne!(
            super::center_is_inside(&left, deepest, &constants).unwrap(),
            super::center_is_inside(&right, deepest, &constants).unwrap()
        );
        assert_eq!(
            super::center_is_inside(&left, deepest + 1, &constants).unwrap(),
            super::center_is_inside(&right, deepest + 1, &constants).unwrap()
        );
        assert_eq!(
            super::deepest_boundary_iterations([[0.0, 0.0], [3.0, 0.0]], 128).unwrap(),
            Some(128)
        );
        assert_eq!(
            super::deepest_boundary_iterations([[3.0, 0.0], [4.0, 0.0]], 128).unwrap(),
            None
        );
    }

    #[cfg(feature = "gpu-deep-zoom-prototype")]
    #[test]
    fn gpu_reference_keeps_a_sub_ulp_center_residual() {
        let params = MandelbrotParams {
            center_real: -2.0,
            center_real_low: 1.0e-20,
            center_imaginary: 0.0,
            center_imaginary_low: -2.0e-20,
            ..MandelbrotParams::default()
        };
        let reference = super::gpu_reference_f64(params, 1).unwrap();
        assert_eq!(reference[1][0], -2.0);
        assert!((reference[1][2] - 1.0e-20).abs() < 1e-34);
        assert!((reference[1][1] + reference[1][3] + 2.0e-20).abs() < 1e-34);
    }

    #[test]
    fn high_precision_pixel_spacing_is_smaller_than_f64_ulp_without_collapsing() {
        let center = float(-2.0);
        let pixel_step = divide(&float(3.5 / 1.0e16), &float(2560.0)).unwrap();
        assert_eq!(-2.0 + to_f64(&pixel_step), -2.0);

        let first = add(&center, &pixel_step).unwrap();
        let second_step = multiply(&pixel_step, &integer(2)).unwrap();
        let second = add(&center, &second_step).unwrap();
        assert_eq!(
            to_f64(&subtract(&first, &center).unwrap()),
            to_f64(&pixel_step)
        );
        assert_eq!(
            to_f64(&subtract(&second, &first).unwrap()),
            to_f64(&pixel_step)
        );
    }

    #[test]
    fn perturbation_preserves_standard_rendering_at_shallow_depth() {
        let params = MandelbrotParams {
            view_width: 3.5 / 32.0,
            max_iterations: 160,
            ..MandelbrotParams::default()
        };
        let (width, height) = (64, 48);
        let mut perturbed = vec![0; width * height * 4];
        generate_image(&mut perturbed, width as u32, height as u32, params).unwrap();
        let mut direct = vec![0; perturbed.len()];
        generate_mandelbrot_image(&mut direct, width as u32, height as u32, params).unwrap();
        assert_eq!(perturbed, direct);
    }

    fn assert_direct_equivalence(
        params: MandelbrotParams,
        width: usize,
        height: usize,
    ) -> super::PerturbationStats {
        let mut perturbed = vec![0; width * height * 4];
        let stats = generate_image(&mut perturbed, width as u32, height as u32, params).unwrap();
        let mut direct = vec![0; perturbed.len()];
        let center = super::complex_center(params).unwrap();
        for y in 0..height {
            for x in 0..width {
                let coordinate = center
                    .add(&pixel_offset(
                        x as u32,
                        y as u32,
                        width as u32,
                        height as u32,
                        params,
                    ))
                    .unwrap();
                let smooth =
                    direct_orbit(&coordinate, params.max_iterations, &OrbitConstants::new())
                        .unwrap();
                let color = smooth.map_or([0, 0, 0, 255], |iteration| {
                    params.color_scheme.color(iteration, params.palette_phase)
                });
                let index = (y * width + x) * 4;
                direct[index..index + 4].copy_from_slice(&color);
            }
        }
        assert_eq!(perturbed, direct);
        assert_eq!(stats.pixels, width * height);
        assert_eq!(
            stats.pixels,
            stats.perturbed_pixels
                + stats.glitch_rebases
                + stats.reference_limit_rebases
                + stats.delta_range_rebases
        );
        stats
    }

    fn pixel_offset(
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        params: MandelbrotParams,
    ) -> ComplexBigFloat {
        let view_width = float(params.view_width);
        let view_height = multiply(
            &view_width,
            &divide(&float(f64::from(height)), &float(f64::from(width))).unwrap(),
        )
        .unwrap();
        let numerator_x = 2 * i64::from(x) + 1 - i64::from(width);
        let numerator_y = i64::from(height) - (2 * i64::from(y) + 1);
        ComplexBigFloat::new(
            multiply(
                &divide(&integer(numerator_x), &float(2.0 * f64::from(width))).unwrap(),
                &view_width,
            )
            .unwrap(),
            multiply(
                &divide(&integer(numerator_y), &float(2.0 * f64::from(height))).unwrap(),
                &view_height,
            )
            .unwrap(),
        )
    }
}
