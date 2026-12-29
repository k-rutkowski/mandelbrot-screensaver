//! Components for the organic route, exercised independently of rendering.

use std::time::Duration;

use super::{
    CURVE_RNG_SALT, DEEP_REFINEMENT_RNG_SALT, INTEREST_CANDIDATES_PER_WAYPOINT, MAX_F64_DEPTH,
    MAX_LATERAL_DEVIATION, MAX_RECENT_WAYPOINTS, ScoredWaypointCandidate, SplitMix64,
    WaypointCandidate, WaypointCandidateStream, WaypointSample, WaypointSegment,
    refine_deep_target,
};
use crate::animation::{AnimationMode, DEFAULT_LOOP_SECONDS};
use crate::mandelbrot::MandelbrotParams;

const MIN_DEPTH_STEP_OCTAVES: f64 = 0.25;
const MAX_DEPTH_STEP_OCTAVES: f64 = 1.0;
const EFFORT_SAMPLES: usize = 128;
const DEPTH_EPISODE_RNG_SALT: u64 = 0x8ebc_6af0_9c88_c6e3;
const MAX_REFINEMENT_CANDIDATES: usize = 8;
/// Preferred maximum turn between consecutive route chords, in radians (about
/// 120 degrees). Candidates exceeding it are skipped when other candidates in
/// the fixed budget satisfy the bound; when none do, score order still wins.
const MAX_KNOT_TURN_ANGLE: f64 = 2.0944;

/// A cubic Bézier scalar. Its curve lies inside its control-point hull.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cubic {
    controls: [f64; 4],
}

impl Cubic {
    fn from_hermite(start: f64, end: f64, start_tangent: f64, end_tangent: f64) -> Self {
        Self {
            controls: [
                start,
                start + start_tangent / 3.0,
                end - end_tangent / 3.0,
                end,
            ],
        }
    }

    fn sample(self, t: f64) -> f64 {
        let t = t.clamp(0.0, 1.0);
        let [a, b, c, d] = self.controls;
        let ab = lerp(a, b, t);
        let bc = lerp(b, c, t);
        let cd = lerp(c, d, t);
        lerp(lerp(ab, bc, t), lerp(bc, cd, t), t)
    }

    #[cfg(test)]
    fn split(self, t: f64) -> (Self, Self) {
        let t = t.clamp(0.0, 1.0);
        let [a, b, c, d] = self.controls;
        let ab = lerp(a, b, t);
        let bc = lerp(b, c, t);
        let cd = lerp(c, d, t);
        let abc = lerp(ab, bc, t);
        let bcd = lerp(bc, cd, t);
        let middle = lerp(abc, bcd, t);
        (
            Self {
                controls: [a, ab, abc, middle],
            },
            Self {
                controls: [middle, bcd, cd, d],
            },
        )
    }

    #[cfg(test)]
    fn hull(self) -> (f64, f64) {
        self.controls
            .into_iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), value| {
                (min.min(value), max.max(value))
            })
    }
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Closed interval with outward rounding for conservative geometry bounds.
#[derive(Clone, Copy, Debug)]
struct Bounds {
    lower: f64,
    upper: f64,
}

impl Bounds {
    fn point(value: f64) -> Self {
        Self {
            lower: value,
            upper: value,
        }
    }

    fn add(self, other: Self) -> Self {
        Self {
            lower: (self.lower + other.lower).next_down(),
            upper: (self.upper + other.upper).next_up(),
        }
    }

    fn subtract(self, other: Self) -> Self {
        Self {
            lower: (self.lower - other.upper).next_down(),
            upper: (self.upper - other.lower).next_up(),
        }
    }

    fn half(self) -> Self {
        Self {
            lower: (self.lower * 0.5).next_down(),
            upper: (self.upper * 0.5).next_up(),
        }
    }

    fn midpoint(self, other: Self) -> Self {
        self.half().add(other.half())
    }

    fn max_abs(self) -> f64 {
        self.lower.abs().max(self.upper.abs())
    }

    fn union(self, other: Self) -> Self {
        Self {
            lower: self.lower.min(other.lower),
            upper: self.upper.max(other.upper),
        }
    }

    fn expand(self, error: f64) -> Self {
        Self {
            lower: (self.lower - error).next_down(),
            upper: (self.upper + error).next_up(),
        }
    }

    /// Multiply nonnegative intervals with directed rounding.
    fn multiply_nonnegative(self, other: Self) -> Self {
        Self {
            lower: (self.lower * other.lower).next_down().max(0.0),
            upper: (self.upper * other.upper).next_up(),
        }
    }

    fn divide_positive(self, divisor: f64) -> Self {
        Self {
            lower: (self.lower / divisor).next_down().max(0.0),
            upper: (self.upper / divisor).next_up(),
        }
    }
}

/// Enclose exp(x) for a nonnegative log-depth interval without assuming any
/// error bound for the platform libm. After exact power-of-two range reduction,
/// positive Taylor terms give a lower bound; a geometric tail bounds the rest.
/// All arithmetic, including seven squarings, is outward-rounded. The maximum
/// argument covers the entire supported deep log-depth range with headroom.
fn exp_depth_bounds(log_depth: Bounds) -> Option<Bounds> {
    const MAX_LOG_DEPTH: f64 = 64.0;
    const SQUARINGS: usize = 7;
    const TAYLOR_TERMS: u32 = 20;

    if !log_depth.lower.is_finite()
        || !log_depth.upper.is_finite()
        || log_depth.lower < 0.0
        || log_depth.lower > log_depth.upper
        || log_depth.upper > MAX_LOG_DEPTH
    {
        return None;
    }

    let mut x = log_depth;
    for _ in 0..SQUARINGS {
        x = x.half();
        x.lower = x.lower.max(0.0);
    }
    let mut term = Bounds::point(1.0);
    let mut sum = Bounds::point(1.0);
    for n in 1..=TAYLOR_TERMS {
        term = term.multiply_nonnegative(x).divide_positive(f64::from(n));
        sum = sum.add(term);
    }
    // Every term after the first omitted one has ratio at most x/(N+2).
    let first_omitted = term
        .multiply_nonnegative(x)
        .divide_positive(f64::from(TAYLOR_TERMS + 1))
        .upper;
    let ratio = (x.upper / f64::from(TAYLOR_TERMS + 2)).next_up();
    let denominator = (1.0 - ratio).next_down();
    if denominator <= 0.0 {
        return None;
    }
    let tail = (first_omitted / denominator).next_up();
    sum.upper = (sum.upper + tail).next_up();
    for _ in 0..SQUARINGS {
        sum = sum.multiply_nonnegative(sum);
    }
    (sum.lower.is_finite() && sum.upper.is_finite()).then_some(sum)
}

/// Bézier control intervals enclose the exact subdivision despite f64 rounding.
#[derive(Clone, Copy, Debug)]
struct BoundedCubic {
    controls: [Bounds; 4],
}

impl BoundedCubic {
    fn new(curve: Cubic) -> Self {
        Self {
            controls: curve.controls.map(Bounds::point),
        }
    }

    fn split(self) -> (Self, Self) {
        let [a, b, c, d] = self.controls;
        let ab = a.midpoint(b);
        let bc = b.midpoint(c);
        let cd = c.midpoint(d);
        let abc = ab.midpoint(bc);
        let bcd = bc.midpoint(cd);
        let middle = abc.midpoint(bcd);
        (
            Self {
                controls: [a, ab, abc, middle],
            },
            Self {
                controls: [middle, bcd, cd, d],
            },
        )
    }

    fn hull(self) -> Bounds {
        self.controls.into_iter().fold(
            Bounds {
                lower: f64::INFINITY,
                upper: f64::NEG_INFINITY,
            },
            |hull, control| Bounds {
                lower: hull.lower.min(control.lower),
                upper: hull.upper.max(control.upper),
            },
        )
    }
}

/// A subdivided real-valued hull plus a global error bound for the actual
/// three-level f64 de Casteljau evaluation in `Cubic::sample`.
#[derive(Clone, Copy, Debug)]
struct EvaluatedCubicBounds {
    hull: BoundedCubic,
    evaluation_error: f64,
}

impl EvaluatedCubicBounds {
    fn new(curve: Cubic) -> Option<Self> {
        let magnitude = curve
            .controls
            .iter()
            .map(|value| value.abs())
            .fold(0.0, f64::max);
        // Each lerp uses one subtraction, multiplication and addition. A
        // 128-epsilon absolute allowance covers all three levels and normal
        // rounding propagation; the subnormal allowance covers underflow.
        // Reject extreme controls where intermediate differences may overflow.
        if curve.controls.iter().any(|value| !value.is_finite()) || magnitude > f64::MAX / 8.0 {
            return None;
        }
        let evaluation_error =
            ((magnitude * (128.0 * f64::EPSILON)).next_up() + f64::from_bits(256)).next_up();
        Some(Self {
            hull: BoundedCubic::new(curve),
            evaluation_error,
        })
    }

    fn split(self) -> (Self, Self) {
        let (left, right) = self.hull.split();
        (
            Self { hull: left, ..self },
            Self {
                hull: right,
                ..self
            },
        )
    }

    fn hull(self) -> Bounds {
        let hull = self.hull.hull();
        Bounds {
            lower: (hull.lower - self.evaluation_error).next_down(),
            upper: (hull.upper + self.evaluation_error).next_up(),
        }
    }
}

/// Prove one source contains the entire center hull and maximum view width.
/// The caller must enclose evaluation, coordinate-conversion, and depth-to-width
/// errors in the inputs; invalid or uncertain inputs fail closed. These bounds
/// alone are not yet a guarantee for the running renderer.
fn source_contains_hull(
    real: Bounds,
    imaginary: Bounds,
    source_real: Bounds,
    source_imaginary: Bounds,
    maximum_view_width: f64,
    minimum_source_width: f64,
    aspect: f64,
) -> bool {
    if [
        real.lower,
        real.upper,
        imaginary.lower,
        imaginary.upper,
        source_real.lower,
        source_real.upper,
        source_imaginary.lower,
        source_imaginary.upper,
        maximum_view_width,
        minimum_source_width,
        aspect,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || maximum_view_width <= 0.0
        || minimum_source_width <= 0.0
        || aspect <= 0.0
        || real.lower > real.upper
        || imaginary.lower > imaginary.upper
        || source_real.lower > source_real.upper
        || source_imaginary.lower > source_imaginary.upper
    {
        return false;
    }

    let horizontal = Bounds::point(real.subtract(source_real).max_abs())
        .add(Bounds::point(maximum_view_width).half())
        .upper;
    let vertical_half_view = ((aspect * maximum_view_width).next_up() * 0.5).next_up();
    let vertical = Bounds::point(imaginary.subtract(source_imaginary).max_abs())
        .add(Bounds::point(vertical_half_view))
        .upper;
    let source_half_width = Bounds::point(minimum_source_width).half().lower;
    let source_half_height = ((aspect * minimum_source_width).next_down() * 0.5).next_down();
    horizontal.is_finite()
        && vertical.is_finite()
        && source_half_width.is_finite()
        && source_half_height.is_finite()
        && horizontal <= source_half_width
        && vertical <= source_half_height
}

/// Shape-preserving tangent at a uniformly spaced log-depth knot.
fn monotone_tangent(previous: f64, current: f64, next: f64) -> f64 {
    let before = current - previous;
    let after = next - current;
    if before == 0.0 || after == 0.0 || before.is_sign_positive() != after.is_sign_positive() {
        0.0
    } else {
        // This form avoids the overflow possible in 2 * before * after.
        2.0 / (1.0 / before + 1.0 / after)
    }
}

/// A center curve expressed relative to its start, retaining sub-ULP offsets.
#[derive(Clone, Copy, Debug, PartialEq)]
struct CenterCurve {
    start: WaypointCandidate,
    target: WaypointCandidate,
    real: Cubic,
    imaginary: Cubic,
}

impl CenterCurve {
    fn new(
        start: WaypointCandidate,
        target: WaypointCandidate,
        start_tangent: [f64; 2],
        end_tangent: [f64; 2],
    ) -> Self {
        let delta = center_delta(start, target);
        Self {
            start,
            target,
            real: Cubic::from_hermite(0.0, delta[0], start_tangent[0], end_tangent[0]),
            imaginary: Cubic::from_hermite(0.0, delta[1], start_tangent[1], end_tangent[1]),
        }
    }

    fn sample(self, progress: f64) -> WaypointCandidate {
        if progress <= 0.0 {
            return self.start;
        }
        if progress >= 1.0 {
            return self.target;
        }
        let (center_real, center_real_low) = add_offset(
            self.start.center_real,
            self.start.center_real_low,
            self.real.sample(progress),
        );
        let (center_imaginary, center_imaginary_low) = add_offset(
            self.start.center_imaginary,
            self.start.center_imaginary_low,
            self.imaginary.sample(progress),
        );
        WaypointCandidate {
            center_real,
            center_real_low,
            center_imaginary,
            center_imaginary_low,
            ..self.start
        }
    }
}

fn center_delta(start: WaypointCandidate, target: WaypointCandidate) -> [f64; 2] {
    [
        (target.center_real - start.center_real) + (target.center_real_low - start.center_real_low),
        (target.center_imaginary - start.center_imaginary)
            + (target.center_imaginary_low - start.center_imaginary_low),
    ]
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let high = a + b;
    let b_virtual = high - a;
    let low = (a - (high - b_virtual)) + (b - b_virtual);
    (high, low)
}

fn add_offset(high: f64, low: f64, offset: f64) -> (f64, f64) {
    let (sum, residual) = two_sum(high, offset);
    two_sum(sum, low + residual)
}

/// Bound the reconstructed high/low center relative to the original anchor.
/// `two_sum` preserves each sum and its residual; the only non-exact addition
/// between the two transforms is `low + residual`, bounded here explicitly.
fn reconstruction_error(high: f64, low: f64, offset_magnitude: f64) -> Option<f64> {
    if !high.is_finite()
        || !low.is_finite()
        || !offset_magnitude.is_finite()
        || high.abs() > f64::MAX / 8.0
        || low.abs() > f64::MAX / 8.0
        || offset_magnitude > f64::MAX / 8.0
    {
        return None;
    }
    let first_magnitude = (high.abs() + offset_magnitude).next_up();
    let residual_magnitude =
        ((first_magnitude * f64::EPSILON).next_up() + f64::from_bits(16)).next_up();
    let low_sum_magnitude = (low.abs() + residual_magnitude).next_up();
    let error = ((low_sum_magnitude * f64::EPSILON).next_up() + f64::from_bits(16)).next_up();
    error.is_finite().then_some(error)
}

fn relative_coordinate(high: f64, low: f64, anchor_high: f64, anchor_low: f64) -> Bounds {
    Bounds::point(high)
        .subtract(Bounds::point(anchor_high))
        .add(Bounds::point(low).subtract(Bounds::point(anchor_low)))
}

#[derive(Clone, Copy, Debug)]
struct EvaluatedCenterBounds {
    real: EvaluatedCubicBounds,
    imaginary: EvaluatedCubicBounds,
    real_reconstruction_error: f64,
    imaginary_reconstruction_error: f64,
    target_real: Bounds,
    target_imaginary: Bounds,
    includes_target: bool,
}

impl EvaluatedCenterBounds {
    fn new(curve: CenterCurve) -> Option<Self> {
        let real = EvaluatedCubicBounds::new(curve.real)?;
        let imaginary = EvaluatedCubicBounds::new(curve.imaginary)?;
        let start = curve.start;
        let target = curve.target;
        Some(Self {
            real,
            imaginary,
            real_reconstruction_error: reconstruction_error(
                start.center_real,
                start.center_real_low,
                real.hull().max_abs(),
            )?,
            imaginary_reconstruction_error: reconstruction_error(
                start.center_imaginary,
                start.center_imaginary_low,
                imaginary.hull().max_abs(),
            )?,
            target_real: relative_coordinate(
                target.center_real,
                target.center_real_low,
                start.center_real,
                start.center_real_low,
            ),
            target_imaginary: relative_coordinate(
                target.center_imaginary,
                target.center_imaginary_low,
                start.center_imaginary,
                start.center_imaginary_low,
            ),
            includes_target: true,
        })
    }

    fn split(self) -> (Self, Self) {
        let (left_real, right_real) = self.real.split();
        let (left_imaginary, right_imaginary) = self.imaginary.split();
        (
            Self {
                real: left_real,
                imaginary: left_imaginary,
                includes_target: false,
                ..self
            },
            Self {
                real: right_real,
                imaginary: right_imaginary,
                ..self
            },
        )
    }

    fn hull(self) -> (Bounds, Bounds) {
        let mut real = self.real.hull().expand(self.real_reconstruction_error);
        let mut imaginary = self
            .imaginary
            .hull()
            .expand(self.imaginary_reconstruction_error);
        if self.includes_target {
            real = real.union(self.target_real);
            imaginary = imaginary.union(self.target_imaginary);
        }
        (real, imaginary)
    }
}

/// One shared tangent per knot, averaged over the two chords on either side
/// with heavier weight on the chords adjacent to the knot. Handles are bounded
/// to 22% of the shortest nonzero chord in the window, including the seeded
/// lateral deviation. Neighboring legs recompute the same window centered on
/// their shared knot, so tangents stay shared.
fn center_tangent(window: &[WaypointCandidate; 5], lateral_unit: f64) -> [f64; 2] {
    const WEIGHTS: [f64; 4] = [0.15, 0.35, 0.35, 0.15];
    let chords = [
        center_delta(window[0], window[1]),
        center_delta(window[1], window[2]),
        center_delta(window[2], window[3]),
        center_delta(window[3], window[4]),
    ];
    let mut tangent = [0.0; 2];
    for (chord, weight) in chords.iter().zip(WEIGHTS) {
        tangent[0] += chord[0] * weight;
        tangent[1] += chord[1] * weight;
    }
    let mut shortest = f64::INFINITY;
    for chord in &chords {
        let length = chord[0].hypot(chord[1]);
        if length > 0.0 {
            shortest = shortest.min(length);
        }
    }
    let max_tangent = if shortest.is_finite() {
        3.0 * MAX_LATERAL_DEVIATION * shortest
    } else {
        0.0
    };
    let length = tangent[0].hypot(tangent[1]);
    if length > 0.0 {
        let lateral = lateral_unit.clamp(-1.0, 1.0) * max_tangent;
        tangent = [
            tangent[0] - tangent[1] / length * lateral,
            tangent[1] + tangent[0] / length * lateral,
        ];
    }
    let length = tangent[0].hypot(tangent[1]);
    if length > max_tangent && length > 0.0 {
        tangent[0] *= max_tangent / length;
        tangent[1] *= max_tangent / length;
    }
    tangent
}

/// A single shared curve parameter drives both center and log-depth.
#[derive(Clone, Copy, Debug, PartialEq)]
struct FlightCurve {
    center: CenterCurve,
    log_depth: Cubic,
}

impl FlightCurve {
    fn new(center: CenterCurve, start_tangent: f64, end_tangent: f64) -> Self {
        Self {
            log_depth: Cubic::from_hermite(
                center.start.depth.ln(),
                center.target.depth.ln(),
                start_tangent,
                end_tangent,
            ),
            center,
        }
    }

    fn sample(self, progress: f64) -> WaypointCandidate {
        if progress <= 0.0 {
            return self.center.start;
        }
        if progress >= 1.0 {
            return self.center.target;
        }
        WaypointCandidate {
            depth: self.depth_at(progress),
            ..self.center.sample(progress)
        }
    }

    /// Use the certified lower exponential bound so coverage does not depend on
    /// an unspecified libm error. The endpoint clamp prevents numerical depth
    /// overshoot while preserving the original endpoint values.
    fn depth_at(self, progress: f64) -> f64 {
        if progress <= 0.0 {
            return self.center.start.depth;
        }
        if progress >= 1.0 {
            return self.center.target.depth;
        }
        let log_depth = self.log_depth.sample(progress).max(0.0);
        let lower = exp_depth_bounds(Bounds::point(log_depth))
            .expect("validated flight depth is within the exponential bound")
            .lower;
        lower.clamp(
            self.center.start.depth.min(self.center.target.depth),
            self.center.start.depth.max(self.center.target.depth),
        )
    }
}

/// Bounds over one geometric-parameter interval of a complete flight.
#[derive(Clone, Copy, Debug)]
struct FlightBounds {
    center: EvaluatedCenterBounds,
    log_depth: EvaluatedCubicBounds,
    includes_start: bool,
    includes_target: bool,
}

impl FlightBounds {
    fn new(curve: FlightCurve) -> Option<Self> {
        Some(Self {
            center: EvaluatedCenterBounds::new(curve.center)?,
            log_depth: EvaluatedCubicBounds::new(curve.log_depth)?,
            includes_start: true,
            includes_target: true,
        })
    }

    fn split(self) -> (Self, Self) {
        let (left_center, right_center) = self.center.split();
        let (left_depth, right_depth) = self.log_depth.split();
        (
            Self {
                center: left_center,
                log_depth: left_depth,
                includes_target: false,
                ..self
            },
            Self {
                center: right_center,
                log_depth: right_depth,
                includes_start: false,
                ..self
            },
        )
    }

    fn maximum_view_width(self, curve: FlightCurve, base_width: f64) -> Option<f64> {
        if !base_width.is_finite() || base_width <= 0.0 {
            return None;
        }
        let log_hull = self.log_depth.hull();
        let mut depth = exp_depth_bounds(Bounds {
            lower: log_hull.lower.max(0.0),
            upper: log_hull.upper.max(0.0),
        })?
        .lower;
        // `depth_at` clamps every interior sample to the endpoint depth range.
        depth = depth.max(curve.center.start.depth.min(curve.center.target.depth));
        if self.includes_start {
            depth = depth.min(curve.center.start.depth);
        }
        if self.includes_target {
            depth = depth.min(curve.center.target.depth);
        }
        let width = (base_width / depth).next_up();
        (width.is_finite() && width > 0.0).then_some(width)
    }
}

/// Geometry-only keyframe schedule. Source/target sampling uses geometric
/// progress; renderer timing and shader numerical bounds are separate concerns.
struct CoverageScheduler {
    curve: FlightCurve,
    base_width: f64,
    aspect: f64,
    margin: f64,
    maximum_count: usize,
    progresses: Vec<f64>,
}

impl CoverageScheduler {
    fn schedule(
        curve: FlightCurve,
        base_width: f64,
        aspect: f64,
        margin: f64,
        minimum_count: usize,
        maximum_count: usize,
    ) -> Option<Vec<f64>> {
        if !base_width.is_finite()
            || base_width <= 0.0
            || !aspect.is_finite()
            || aspect <= 0.0
            || !margin.is_finite()
            || margin <= 0.0
            || minimum_count < 2
            || minimum_count > maximum_count
        {
            return None;
        }
        let bounds = FlightBounds::new(curve)?;
        let mut scheduler = Self {
            curve,
            base_width,
            aspect,
            margin,
            maximum_count,
            progresses: vec![0.0],
        };
        scheduler.visit(bounds, 0.0, 1.0, 0, minimum_count - 1)?;
        Some(scheduler.progresses)
    }

    fn visit(
        &mut self,
        bounds: FlightBounds,
        start: f64,
        end: f64,
        depth: u32,
        required_intervals: usize,
    ) -> Option<()> {
        let maximum_width = bounds.maximum_view_width(self.curve, self.base_width)?;
        let (real, imaginary) = bounds.center.hull();
        let contains = |progress| {
            let source = self.curve.sample(progress);
            let anchor = self.curve.center.start;
            let source_real = relative_coordinate(
                source.center_real,
                source.center_real_low,
                anchor.center_real,
                anchor.center_real_low,
            );
            let source_imaginary = relative_coordinate(
                source.center_imaginary,
                source.center_imaginary_low,
                anchor.center_imaginary,
                anchor.center_imaginary_low,
            );
            let source_width = (self.base_width / source.depth) * (1.0 + self.margin);
            source_contains_hull(
                real,
                imaginary,
                source_real,
                source_imaginary,
                maximum_width,
                source_width,
                self.aspect,
            )
        };
        if required_intervals == 1 && (contains(start) || contains(end)) {
            if self.progresses.len() >= self.maximum_count {
                return None;
            }
            self.progresses.push(end);
            return Some(());
        }
        // Bound both work and floating-point subdivision. A failure falls back
        // to direct rendering; it never creates an unproven schedule.
        if depth >= 52 || self.progresses.len() >= self.maximum_count {
            return None;
        }
        let middle = (start + end) * 0.5;
        if middle <= start || middle >= end {
            return None;
        }
        let (left, right) = bounds.split();
        let left_required = (required_intervals / 2).max(1);
        let right_required = required_intervals.saturating_sub(left_required).max(1);
        self.visit(left, start, middle, depth + 1, left_required)?;
        self.visit(right, middle, end, depth + 1, right_required)
    }
}

/// Deterministic cumulative screen-pan plus normalized log-depth effort.
#[derive(Clone, Debug, PartialEq)]
struct EffortTable {
    cumulative: Vec<f64>,
}

impl EffortTable {
    fn new(
        curve: FlightCurve,
        aspect: f64,
        base_width: f64,
        max_log_depth: f64,
    ) -> anyhow::Result<Self> {
        if !aspect.is_finite()
            || aspect <= 0.0
            || !base_width.is_finite()
            || base_width <= 0.0
            || !max_log_depth.is_finite()
            || max_log_depth <= 0.0
        {
            anyhow::bail!("effort geometry must be finite and positive");
        }
        let mut cumulative = Vec::with_capacity(EFFORT_SAMPLES + 1);
        cumulative.push(0.0);
        let mut previous = [
            curve.center.real.sample(0.0),
            curve.center.imaginary.sample(0.0),
        ];
        let mut previous_depth = curve.log_depth.sample(0.0);
        for index in 1..=EFFORT_SAMPLES {
            let progress = index as f64 / EFFORT_SAMPLES as f64;
            let midpoint = (index as f64 - 0.5) / EFFORT_SAMPLES as f64;
            let center = [
                curve.center.real.sample(progress),
                curve.center.imaginary.sample(progress),
            ];
            let depth = curve.log_depth.sample(progress);
            let view_width = base_width / curve.depth_at(midpoint);
            let pan =
                (center[0] - previous[0]).hypot((center[1] - previous[1]) / aspect) / view_width;
            let zoom = (depth - previous_depth).abs() / max_log_depth;
            let next = cumulative[index - 1] + pan + zoom;
            if !next.is_finite() {
                anyhow::bail!("route effort must be finite");
            }
            cumulative.push(next);
            previous = center;
            previous_depth = depth;
        }
        Ok(Self { cumulative })
    }

    fn total(&self) -> f64 {
        self.cumulative[EFFORT_SAMPLES]
    }

    fn first_step(&self) -> f64 {
        self.cumulative[1] - self.cumulative[0]
    }

    fn last_step(&self) -> f64 {
        self.cumulative[EFFORT_SAMPLES] - self.cumulative[EFFORT_SAMPLES - 1]
    }

    fn effort_span(&self, lower: usize, previous_step: f64, next_step: f64) -> Cubic {
        let upper = lower + 1;
        let a = self.cumulative[lower];
        let b = self.cumulative[upper];
        let before = if lower == 0 {
            a - previous_step
        } else {
            self.cumulative[lower - 1]
        };
        let after = if upper == EFFORT_SAMPLES {
            b + next_step
        } else {
            self.cumulative[upper + 1]
        };
        Cubic::from_hermite(
            a,
            b,
            monotone_tangent(before, a, b),
            monotone_tangent(a, b, after),
        )
    }

    /// Map geometric progress to the corresponding virtual-time fraction.
    /// Keyframe palette phases need this inverse of the route clock mapping.
    fn time_fraction_at_progress(&self, progress: f64, previous_step: f64, next_step: f64) -> f64 {
        if progress <= 0.0 || self.total() <= 0.0 {
            return 0.0;
        }
        if progress >= 1.0 {
            return 1.0;
        }
        let position = progress * EFFORT_SAMPLES as f64;
        let lower = (position.floor() as usize).min(EFFORT_SAMPLES - 1);
        let effort = self
            .effort_span(lower, previous_step, next_step)
            .sample(position - lower as f64);
        (effort / self.total()).clamp(0.0, 1.0)
    }

    /// Invert a monotone cubic effort table. Neighboring segment steps give
    /// both sides of a knot the same tangent instead of a velocity discontinuity.
    fn progress_at_effort(&self, effort: f64, previous_step: f64, next_step: f64) -> f64 {
        if effort <= 0.0 || self.total() <= 0.0 {
            return 0.0;
        }
        if effort >= self.total() {
            return 1.0;
        }
        let upper = self.cumulative.partition_point(|value| *value < effort);
        let lower = upper - 1;
        let span = self.effort_span(lower, previous_step, next_step);
        let mut lo = 0.0;
        let mut hi = 1.0;
        for _ in 0..48 {
            let middle = (lo + hi) * 0.5;
            if span.sample(middle) < effort {
                lo = middle;
            } else {
                hi = middle;
            }
        }
        (lower as f64 + (lo + hi) * 0.5) / EFFORT_SAMPLES as f64
    }
}

/// Seeded episode lengths and depth steps; rendering never advances this RNG.
struct DepthEpisodes {
    rng: SplitMix64,
    minimum_legs: usize,
    maximum_legs: usize,
    remaining: usize,
    direction: f64,
}

impl DepthEpisodes {
    fn new(seed: u64, minimum_legs: usize, maximum_legs: usize) -> anyhow::Result<Self> {
        if minimum_legs == 0 || minimum_legs > maximum_legs {
            anyhow::bail!("depth episode lengths must be positive and ordered");
        }
        Ok(Self {
            rng: SplitMix64::new(seed),
            minimum_legs,
            maximum_legs,
            remaining: 0,
            direction: 1.0,
        })
    }

    /// Return the next natural-log depth. Reverse early when a full step would
    /// cross a bound, so every step retains the requested octave range.
    fn next(&mut self, current: f64, maximum: f64) -> anyhow::Result<f64> {
        if !current.is_finite()
            || !maximum.is_finite()
            || maximum < 2.0 * std::f64::consts::LN_2
            || !(0.0..=maximum).contains(&current)
        {
            anyhow::bail!("invalid log-depth or depth range");
        }
        if self.remaining == 0 {
            let span = self.maximum_legs - self.minimum_legs;
            let offset = ((u128::from(self.rng.next_u64()) * (span as u128 + 1)) >> 64) as usize;
            self.remaining = self.minimum_legs + offset;
            self.direction = if self.rng.next_unit_f64() < 0.5 {
                -1.0
            } else {
                1.0
            };
        }
        let octaves = MIN_DEPTH_STEP_OCTAVES
            + (MAX_DEPTH_STEP_OCTAVES - MIN_DEPTH_STEP_OCTAVES) * self.rng.next_unit_f64();
        let step = octaves * std::f64::consts::LN_2;
        let mut next = current + self.direction * step;
        if !(0.0..=maximum).contains(&next) {
            self.direction = -self.direction;
            next = current + self.direction * step;
        }
        self.remaining -= 1;
        Ok(next)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Knot {
    waypoint: WaypointCandidate,
    lateral_unit: f64,
    /// False for an explicit same-center retreat when no boundary is found.
    refined_or_shallow: bool,
}

/// Build one leg from six deterministic knots so both neighboring legs use
/// the same tangent at their shared knot. The leg spans `window[2]` to
/// `window[3]`; each endpoint tangent averages a five-knot window centered on
/// that knot, and the next leg's shifted window recomputes the same values.
fn flight_between(window: &[Knot; 6]) -> FlightCurve {
    let start_tangent = center_tangent(
        &[
            window[0].waypoint,
            window[1].waypoint,
            window[2].waypoint,
            window[3].waypoint,
            window[4].waypoint,
        ],
        window[2].lateral_unit,
    );
    let end_tangent = center_tangent(
        &[
            window[1].waypoint,
            window[2].waypoint,
            window[3].waypoint,
            window[4].waypoint,
            window[5].waypoint,
        ],
        window[3].lateral_unit,
    );
    let center = CenterCurve::new(
        window[2].waypoint,
        window[3].waypoint,
        start_tangent,
        end_tangent,
    );
    FlightCurve::new(
        center,
        monotone_tangent(
            window[1].waypoint.depth.ln(),
            window[2].waypoint.depth.ln(),
            window[3].waypoint.depth.ln(),
        ),
        monotone_tangent(
            window[2].waypoint.depth.ln(),
            window[3].waypoint.depth.ln(),
            window[4].waypoint.depth.ln(),
        ),
    )
}

/// Try candidates in deterministic score order, without accepting a refinement
/// that silently changes the episode's requested depth.
fn choose_refined_candidate(
    candidates: &[ScoredWaypointCandidate],
    depth: f64,
    mut refine: impl FnMut(WaypointCandidate) -> anyhow::Result<WaypointCandidate>,
) -> anyhow::Result<Option<WaypointCandidate>> {
    for candidate in candidates.iter().take(MAX_REFINEMENT_CANDIDATES) {
        let refined = refine(candidate.candidate)?;
        if refined.depth == depth {
            return Ok(Some(refined));
        }
    }
    Ok(None)
}

/// Score the existing fixed candidate budget within the current view, retaining
/// high/low offsets when the local displacement is smaller than one f64 ULP.
fn ranked_local_candidates(
    stream: &mut WaypointCandidateStream,
    recent: &[WaypointCandidate],
    current: WaypointCandidate,
    depth: f64,
) -> anyhow::Result<Vec<ScoredWaypointCandidate>> {
    if !depth.is_finite() || !(1.0..=stream.mode.max_depth()).contains(&depth) {
        anyhow::bail!("waypoint candidate depth exceeds the selected traversal range");
    }
    let radius = 0.5 * MandelbrotParams::default().view_width / current.depth;
    if !radius.is_finite() || radius <= 0.0 {
        anyhow::bail!("local candidate radius must be finite and positive");
    }
    let mut ranked = Vec::with_capacity(INTEREST_CANDIDATES_PER_WAYPOINT);
    for _ in 0..INTEREST_CANDIDATES_PER_WAYPOINT {
        let real_offset = (2.0 * stream.rng.next_unit_f64() - 1.0) * radius;
        let imaginary_offset = (2.0 * stream.rng.next_unit_f64() - 1.0) * radius;
        let (center_real, center_real_low) =
            add_offset(current.center_real, current.center_real_low, real_offset);
        let (center_imaginary, center_imaginary_low) = add_offset(
            current.center_imaginary,
            current.center_imaginary_low,
            imaginary_offset,
        );
        let candidate = WaypointCandidate {
            center_real,
            center_real_low,
            center_imaginary,
            center_imaginary_low,
            depth,
        };
        let scout = candidate.interest_map()?;
        let interest_score = scout.interest_score();
        let novelty_score = candidate.novelty_score(recent);
        // Prefer a boundary near the center, not merely somewhere at the edge
        // of a visually interesting preview. A missing transition scores zero.
        let proximity = scout
            .nearest_boundary_distance()
            .map_or(0.0, |distance| (1.0 - 2.0 * distance).max(0.0));
        let selection_score = proximity * (0.6 + 0.2 * interest_score + 0.2 * novelty_score);
        ranked.push(ScoredWaypointCandidate {
            candidate,
            interest_score,
            novelty_score,
            selection_score,
        });
    }
    ranked.sort_by(|left, right| right.selection_score.total_cmp(&left.selection_score));
    Ok(ranked)
}

/// Refine a boundary between nearby ranked candidates at the requested depth.
/// High/low endpoints prevent a jump to an unrelated coarse scout location.
#[cfg(feature = "cpu-deep-zoom-prototype")]
fn refine_local_deep_candidates(
    candidates: &[ScoredWaypointCandidate],
    current: WaypointCandidate,
    depth: f64,
) -> anyhow::Result<Option<WaypointCandidate>> {
    use super::{MAX_DEEP_BOUNDARY_REFINEMENT_STEPS, iteration_budget_for_depth};

    let first = current;
    let point = |candidate: WaypointCandidate| {
        [
            candidate.center_real,
            candidate.center_real_low,
            candidate.center_imaginary,
            candidate.center_imaginary_low,
        ]
    };
    let requested_iterations = iteration_budget_for_depth(
        MandelbrotParams::default().max_iterations,
        depth,
        AnimationMode::Deep,
    );
    for candidate in candidates.iter().take(MAX_REFINEMENT_CANDIDATES) {
        let second = candidate.candidate;
        if crate::perturbation::deepest_boundary_iterations_high_low(
            point(first),
            point(second),
            requested_iterations,
        )? != Some(requested_iterations)
        {
            continue;
        }
        let delta = center_delta(first, second);
        let distance = delta[0].hypot(delta[1]);
        let tolerance = MandelbrotParams::default().view_width / depth / 1024.0;
        let steps = if distance <= tolerance {
            1
        } else {
            (distance / tolerance)
                .log2()
                .ceil()
                .clamp(1.0, f64::from(MAX_DEEP_BOUNDARY_REFINEMENT_STEPS)) as u32
        };
        if let Some(
            [
                center_real,
                center_real_low,
                center_imaginary,
                center_imaginary_low,
            ],
        ) = crate::perturbation::refine_boundary_pair_high_low_inside(
            point(first),
            point(second),
            requested_iterations,
            steps,
        )? {
            return Ok(Some(WaypointCandidate {
                center_real,
                center_real_low,
                center_imaginary,
                center_imaginary_low,
                depth,
            }));
        }
    }
    Ok(None)
}

#[cfg(not(feature = "cpu-deep-zoom-prototype"))]
fn refine_local_deep_candidates(
    _candidates: &[ScoredWaypointCandidate],
    _current: WaypointCandidate,
    _depth: f64,
) -> anyhow::Result<Option<WaypointCandidate>> {
    Ok(None)
}

/// Deterministic knot generation is independent of sampling and rendering.
struct KnotGenerator {
    stream: WaypointCandidateStream,
    episodes: DepthEpisodes,
    refinement_rng: SplitMix64,
    lateral_rng: SplitMix64,
    recent: Vec<WaypointCandidate>,
    mode: AnimationMode,
    start: Knot,
}

impl KnotGenerator {
    #[cfg(test)]
    fn new(seed: u64, mode: AnimationMode, start: WaypointCandidate) -> anyhow::Result<Self> {
        Self::new_with_episode_range(seed, mode, start, 3, 6)
    }

    fn new_with_episode_range(
        seed: u64,
        mode: AnimationMode,
        start: WaypointCandidate,
        minimum_legs: usize,
        maximum_legs: usize,
    ) -> anyhow::Result<Self> {
        if !start.center_real.is_finite()
            || !start.center_real_low.is_finite()
            || !start.center_imaginary.is_finite()
            || !start.center_imaginary_low.is_finite()
            || !start.depth.is_finite()
            || !(1.0..=mode.max_depth()).contains(&start.depth)
        {
            anyhow::bail!("starting waypoint coordinates or depth are invalid");
        }
        let mut lateral_rng = SplitMix64::new(seed ^ CURVE_RNG_SALT);
        let start = Knot {
            waypoint: start,
            lateral_unit: 2.0 * lateral_rng.next_unit_f64() - 1.0,
            // An arbitrary deep --start is not automatically a validated target.
            refined_or_shallow: !mode.is_deep() || start.depth <= MAX_F64_DEPTH,
        };
        Ok(Self {
            stream: WaypointCandidateStream::new(seed, mode),
            episodes: DepthEpisodes::new(
                seed ^ DEPTH_EPISODE_RNG_SALT,
                minimum_legs,
                maximum_legs,
            )?,
            refinement_rng: SplitMix64::new(seed ^ DEEP_REFINEMENT_RNG_SALT),
            lateral_rng,
            recent: vec![start.waypoint],
            mode,
            start,
        })
    }

    fn next(&mut self) -> anyhow::Result<Knot> {
        let current = *self.recent.last().expect("generator always has a start");
        let log_depth = self
            .episodes
            .next(current.depth.ln(), self.mode.max_depth().ln())?;
        let depth = log_depth.exp().clamp(1.0, self.mode.max_depth());
        let mut candidates =
            ranked_local_candidates(&mut self.stream, &self.recent, current, depth)?;
        // Skip candidates that would turn sharply from the previous chord when
        // other candidates in the same budget keep the turn bounded, so flown
        // waypoints avoid near-reversals. Score order still decides among the
        // bounded candidates, and the filter consumes no random numbers.
        if self.recent.len() >= 2 {
            let previous = self.recent[self.recent.len() - 2];
            let incoming = [
                (current.center_real + current.center_real_low)
                    - (previous.center_real + previous.center_real_low),
                (current.center_imaginary + current.center_imaginary_low)
                    - (previous.center_imaginary + previous.center_imaginary_low),
            ];
            let incoming_length = incoming[0].hypot(incoming[1]);
            if incoming_length > 0.0 {
                let bounded = |candidate: &ScoredWaypointCandidate| {
                    let outgoing = [
                        (candidate.candidate.center_real + candidate.candidate.center_real_low)
                            - (current.center_real + current.center_real_low),
                        (candidate.candidate.center_imaginary
                            + candidate.candidate.center_imaginary_low)
                            - (current.center_imaginary + current.center_imaginary_low),
                    ];
                    let outgoing_length = outgoing[0].hypot(outgoing[1]);
                    if outgoing_length == 0.0 {
                        return true;
                    }
                    let dot = (incoming[0] * outgoing[0] + incoming[1] * outgoing[1])
                        / (incoming_length * outgoing_length);
                    dot.clamp(-1.0, 1.0).acos() <= MAX_KNOT_TURN_ANGLE
                };
                if candidates.iter().any(bounded) {
                    candidates.retain(bounded);
                }
            }
        }
        let step = (log_depth - current.depth.ln()).abs();
        let no_boundary = candidates
            .first()
            .is_none_or(|candidate| candidate.selection_score <= 0.0);
        // A depth-32 f64 scout cannot rule out a smaller deep boundary; let
        // high/low bracket refinement decide those candidates first.
        let needs_deep_refinement = self.mode.is_deep() && depth > MAX_F64_DEPTH;
        let can_retreat = no_boundary && !needs_deep_refinement && current.depth.ln() >= step;
        if no_boundary && !can_retreat && !needs_deep_refinement {
            // At the shallow limit there may be no boundary in the local view
            // (for example, an arbitrary distant --start). Head toward the set
            // using the existing candidate budget rather than zooming in place.
            let distance = |candidate: &ScoredWaypointCandidate| {
                (candidate.candidate.center_real + 0.5 + candidate.candidate.center_real_low).hypot(
                    candidate.candidate.center_imaginary + candidate.candidate.center_imaginary_low,
                )
            };
            candidates.sort_by(|left, right| distance(left).total_cmp(&distance(right)));
        }
        let refined = if can_retreat {
            None
        } else if needs_deep_refinement {
            refine_local_deep_candidates(&candidates, current, depth)?
        } else {
            choose_refined_candidate(&candidates, depth, |candidate| {
                refine_deep_target(candidate, self.mode, &mut self.refinement_rng)
            })?
        };
        let (waypoint, refined_or_shallow) = match refined {
            Some(waypoint) => (waypoint, true),
            None if can_retreat || needs_deep_refinement => {
                // A scout with no boundary, or an unvalidated deep bracket,
                // cannot justify zooming farther inward at the current center.
                // Reverse the same sampled step outward without claiming a
                // refined target.
                let retreat_depth = (current.depth.ln() - step).exp().max(1.0);
                if self.episodes.direction > 0.0 {
                    // This safety reversal begins a new three-leg outward
                    // episode; repeated failed brackets must not keep extending
                    // an existing episode beyond its selected length.
                    self.episodes.direction = -1.0;
                    self.episodes.remaining = 2;
                }
                (
                    WaypointCandidate {
                        depth: retreat_depth,
                        ..current
                    },
                    false,
                )
            }
            None => anyhow::bail!("waypoint candidate batch must not be empty"),
        };
        self.recent.push(waypoint);
        if self.recent.len() > MAX_RECENT_WAYPOINTS {
            self.recent.remove(0);
        }
        Ok(Knot {
            waypoint,
            lateral_unit: 2.0 * self.lateral_rng.next_unit_f64() - 1.0,
            refined_or_shallow,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
struct PreparedLeg {
    curve: FlightCurve,
    effort: EffortTable,
    duration: Duration,
}

impl PreparedLeg {
    fn new(curve: FlightCurve, mode: AnimationMode, aspect: f64) -> anyhow::Result<Self> {
        let effort = EffortTable::new(
            curve,
            aspect,
            MandelbrotParams::default().view_width,
            mode.max_depth().ln(),
        )?;
        let seconds = DEFAULT_LOOP_SECONDS * effort.total();
        if !seconds.is_finite() || seconds <= 0.0 || seconds >= u64::MAX as f64 {
            anyhow::bail!("organic waypoint leg needs a finite positive duration");
        }
        let duration = Duration::try_from_secs_f64(seconds)
            .map_err(|_| anyhow::anyhow!("organic waypoint leg duration is out of range"))?;
        if duration.is_zero() {
            anyhow::bail!("organic waypoint leg duration is below timer resolution");
        }
        Ok(Self {
            curve,
            effort,
            duration,
        })
    }
}

#[derive(Clone, Debug)]
struct OrganicSample {
    waypoint: WaypointCandidate,
    segment_index: u64,
    geometric_progress: f64,
}

/// Stateful virtual-time route with deterministic neighboring-knot lookahead.
/// Generation and timing are independent of frame cadence and cache readiness.
pub(crate) struct OrganicRoute {
    generator: KnotGenerator,
    // Two knots before the current leg's start, the current leg's start and
    // target, and two knots beyond them; the current leg spans indices 2–3 and
    // the prepared next leg spans indices 3–4, so every endpoint tangent window
    // stays shared between neighboring legs.
    knots: [Knot; 7],
    current: PreparedLeg,
    next: PreparedLeg,
    previous_last_step: f64,
    segment_index: u64,
    segment_started_at: Duration,
    last_elapsed: Duration,
    mode: AnimationMode,
    aspect: f64,
}

impl OrganicRoute {
    pub(crate) fn new(
        seed: u64,
        mode: AnimationMode,
        start: WaypointCandidate,
        aspect: f64,
    ) -> anyhow::Result<Self> {
        if !aspect.is_finite() || aspect <= 0.0 {
            anyhow::bail!("organic route aspect ratio must be finite and positive");
        }
        let mut generator = KnotGenerator::new_with_episode_range(seed, mode, start, 3, 6)?;
        let first = generator.start;
        let target = generator.next()?;
        let following = generator.next()?;
        let extra = generator.next()?;
        let beyond = generator.next()?;
        let knots = [first, first, first, target, following, extra, beyond];
        let current = PreparedLeg::new(
            flight_between(&[knots[0], knots[1], knots[2], knots[3], knots[4], knots[5]]),
            mode,
            aspect,
        )?;
        let next = PreparedLeg::new(
            flight_between(&[knots[1], knots[2], knots[3], knots[4], knots[5], knots[6]]),
            mode,
            aspect,
        )?;
        let previous_last_step = current.effort.first_step();
        Ok(Self {
            generator,
            knots,
            current,
            next,
            previous_last_step,
            segment_index: 0,
            segment_started_at: Duration::ZERO,
            last_elapsed: Duration::ZERO,
            mode,
            aspect,
        })
    }

    fn sample(&mut self, elapsed: Duration) -> anyhow::Result<OrganicSample> {
        if elapsed < self.last_elapsed {
            anyhow::bail!("organic route time must be monotonic");
        }
        self.last_elapsed = elapsed;
        loop {
            let boundary = self
                .segment_started_at
                .checked_add(self.current.duration)
                .ok_or_else(|| anyhow::anyhow!("organic route duration overflowed"))?;
            if elapsed < boundary {
                break;
            }
            self.advance(boundary)?;
        }
        let segment_elapsed = elapsed.saturating_sub(self.segment_started_at);
        // Use the rounded segment duration so the clock reaches exactly the
        // table endpoint at the same instant as the next segment begins.
        let fraction = segment_elapsed.as_secs_f64() / self.current.duration.as_secs_f64();
        let progress = self.current.effort.progress_at_effort(
            fraction * self.current.effort.total(),
            self.previous_last_step,
            self.next.effort.first_step(),
        );
        Ok(OrganicSample {
            waypoint: self.current.curve.sample(progress),
            segment_index: self.segment_index,
            geometric_progress: progress,
        })
    }

    pub(crate) fn sample_context(&mut self, elapsed: Duration) -> anyhow::Result<WaypointSample> {
        let sample = self.sample(elapsed)?;
        let segment = OrganicSegment {
            leg: self.current.clone(),
            previous_step: self.previous_last_step,
            next_step: self.next.effort.first_step(),
        };
        Ok(WaypointSample {
            waypoint: sample.waypoint,
            segment_index: sample.segment_index,
            segment_progress: sample.geometric_progress,
            segment_duration: self.current.duration,
            segment: WaypointSegment::from_organic(segment)?,
        })
    }

    fn advance(&mut self, boundary: Duration) -> anyhow::Result<()> {
        let future = self.generator.next()?;
        self.knots.rotate_left(1);
        self.knots[6] = future;
        self.previous_last_step = self.current.effort.last_step();
        self.current = self.next.clone();
        self.next = PreparedLeg::new(
            flight_between(&[
                self.knots[1],
                self.knots[2],
                self.knots[3],
                self.knots[4],
                self.knots[5],
                self.knots[6],
            ]),
            self.mode,
            self.aspect,
        )?;
        self.segment_index = self
            .segment_index
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("organic route segment index overflowed"))?;
        self.segment_started_at = boundary;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct OrganicSegment {
    leg: PreparedLeg,
    previous_step: f64,
    next_step: f64,
}

impl OrganicSegment {
    pub(super) fn start(&self) -> WaypointCandidate {
        self.leg.curve.center.start
    }

    pub(super) fn target(&self) -> WaypointCandidate {
        self.leg.curve.center.target
    }

    pub(super) fn duration(&self) -> Duration {
        self.leg.duration
    }

    pub(super) fn sample(&self, progress: f64) -> WaypointCandidate {
        self.leg.curve.sample(progress)
    }

    pub(super) fn time_fraction_at_progress(&self, progress: f64) -> f64 {
        self.leg
            .effort
            .time_fraction_at_progress(progress, self.previous_step, self.next_step)
    }

    pub(super) fn coverage_progresses(
        &self,
        aspect: f64,
        base_width: f64,
        margin: f64,
        minimum_count: usize,
        maximum_count: usize,
    ) -> Option<Vec<f64>> {
        CoverageScheduler::schedule(
            self.leg.curve,
            base_width,
            aspect,
            margin,
            minimum_count,
            maximum_count,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AnimationMode, BoundedCubic, Bounds, CenterCurve, CoverageScheduler, Cubic, DepthEpisodes,
        EffortTable, EvaluatedCenterBounds, EvaluatedCubicBounds, FlightCurve, KnotGenerator,
        OrganicRoute, ScoredWaypointCandidate, SplitMix64, WaypointCandidate, center_delta,
        center_tangent, choose_refined_candidate, exp_depth_bounds, flight_between,
        monotone_tangent, ranked_local_candidates, relative_coordinate, source_contains_hull,
    };
    use crate::{keyframe::pair_contains_full_frame, mandelbrot::MandelbrotParams};
    use std::time::Duration;

    #[test]
    fn depth_exponential_bounds_cover_range_and_reject_invalid_inputs() {
        for index in 0..=1024 {
            let x = 64.0 * f64::from(index) / 1024.0;
            let bounds = exp_depth_bounds(Bounds::point(x)).unwrap();
            assert!(bounds.lower <= x.exp() && bounds.upper >= x.exp());
            assert!(bounds.upper / bounds.lower < 1.0 + 1e-11);
        }
        let wide = exp_depth_bounds(Bounds {
            lower: 2.0,
            upper: 10.0,
        })
        .unwrap();
        assert!(wide.lower <= 2.0_f64.exp() && wide.upper >= 10.0_f64.exp());
        for invalid in [f64::NAN, f64::INFINITY, -1.0, 64.1] {
            assert!(exp_depth_bounds(Bounds::point(invalid)).is_none());
        }
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn depth_exponential_bounds_enclose_high_precision_reference() {
        use astro_float::{BigFloat, Consts, RoundingMode};

        let mut constants = Consts::new().unwrap();
        let mut rng = SplitMix64::new(0x5ca1_ab1e);
        for index in 0..256 {
            let x = if index == 0 {
                0.0
            } else if index == 1 {
                64.0
            } else {
                64.0 * rng.next_unit_f64()
            };
            let bounds = exp_depth_bounds(Bounds::point(x)).unwrap();
            let input = BigFloat::from_f64(x, 256);
            let lower = input.exp(256, RoundingMode::Down, &mut constants);
            let upper = input.exp(256, RoundingMode::Up, &mut constants);
            let lower_bound = BigFloat::from_f64(bounds.lower, 256);
            let upper_bound = BigFloat::from_f64(bounds.upper, 256);
            assert!(lower_bound.cmp(&lower).unwrap() <= 0, "x={x}");
            assert!(upper_bound.cmp(&upper).unwrap() >= 0, "x={x}");
        }
    }

    #[test]
    fn cubic_splits_preserve_curve_and_have_conservative_hulls() {
        let curve = Cubic::from_hermite(-2.0, 3.0, 9.0, -4.0);
        for split in [0.1, 0.37, 0.5, 0.9] {
            let (left, right) = curve.split(split);
            assert_eq!(left.controls[3], right.controls[0]);
            for index in 0..=100 {
                let t = f64::from(index) / 100.0;
                let left_value = left.sample(t);
                let right_value = right.sample(t);
                assert!((left_value - curve.sample(split * t)).abs() < 1e-12);
                assert!((right_value - curve.sample(split + (1.0 - split) * t)).abs() < 1e-12);
                let (left_min, left_max) = left.hull();
                let (right_min, right_max) = right.hull();
                assert!((left_min - 1e-12..=left_max + 1e-12).contains(&left_value));
                assert!((right_min - 1e-12..=right_max + 1e-12).contains(&right_value));
            }
        }
    }

    #[test]
    fn subdivided_hulls_enclose_actual_f64_curve_evaluation() {
        fn check(curve: Cubic, bounds: EvaluatedCubicBounds, start: f64, end: f64, depth: u8) {
            let hull = bounds.hull();
            for t in [start, (start + end) * 0.5, end] {
                let sampled = curve.sample(t);
                assert!(
                    (hull.lower..=hull.upper).contains(&sampled),
                    "sample={sampled:e}, bounds={hull:?}, t={t}"
                );
            }
            if depth > 0 {
                let middle = (start + end) * 0.5;
                let (left, right) = bounds.split();
                check(curve, left, start, middle, depth - 1);
                check(curve, right, middle, end, depth - 1);
            }
        }

        for scale in [1.0, 1e-20, 1e-300, 1e-310] {
            let curve = Cubic {
                controls: [-scale, 0.5 * scale, -0.75 * scale, scale],
            };
            check(
                curve,
                EvaluatedCubicBounds::new(curve).unwrap(),
                0.0,
                1.0,
                9,
            );
        }
        assert!(
            EvaluatedCubicBounds::new(Cubic {
                controls: [f64::MAX, 0.0, 0.0, 0.0]
            })
            .is_none()
        );
        assert!(
            EvaluatedCubicBounds::new(Cubic {
                controls: [f64::NAN, 0.0, 0.0, 0.0]
            })
            .is_none()
        );
    }

    #[test]
    fn coverage_bounds_are_aspect_aware_and_fail_closed() {
        let point = Bounds::point;
        assert!(source_contains_hull(
            Bounds {
                lower: -0.02,
                upper: 0.03,
            },
            Bounds {
                lower: -0.01,
                upper: 0.01,
            },
            point(0.0),
            point(0.0),
            1.0,
            1.08,
            0.5625,
        ));
        // The same vertical displacement fits a square view, but not a short one.
        let fits = |aspect| {
            source_contains_hull(
                point(0.0),
                point(0.03),
                point(0.0),
                point(0.0),
                1.0,
                1.08,
                aspect,
            )
        };
        assert!(fits(1.0));
        assert!(!fits(0.5625));
        assert!(!fits(0.0));
        assert!(!fits(f64::INFINITY));
        assert!(!source_contains_hull(
            point(0.0),
            point(0.0),
            point(0.0),
            point(0.0),
            f64::MAX,
            f64::MAX,
            f64::MAX,
        ));
    }

    #[test]
    fn bounded_hull_subdivision_proves_coverage_between_samples() {
        fn prove(
            real: BoundedCubic,
            imaginary: BoundedCubic,
            aspect: f64,
            depth: u8,
        ) -> Option<usize> {
            let covered_by = |index| {
                source_contains_hull(
                    real.hull(),
                    imaginary.hull(),
                    real.controls[index],
                    imaginary.controls[index],
                    1.0,
                    1.08,
                    aspect,
                )
            };
            if covered_by(0) || covered_by(3) {
                return Some(1);
            }
            if depth == 0 {
                return None;
            }
            let (left_real, right_real) = real.split();
            let (left_imaginary, right_imaginary) = imaginary.split();
            Some(
                prove(left_real, left_imaginary, aspect, depth - 1)?
                    + prove(right_real, right_imaginary, aspect, depth - 1)?,
            )
        }

        let real = BoundedCubic::new(Cubic::from_hermite(0.0, 0.3, 0.5, 0.1));
        let imaginary = BoundedCubic::new(Cubic::from_hermite(0.0, 0.1, 0.2, 0.0));
        for aspect in [0.5625, 1.0, 1.777_777_777_777_777_7] {
            assert_eq!(prove(real, imaginary, aspect, 0), None);
            let intervals = prove(real, imaginary, aspect, 16).unwrap();
            assert!(intervals > 1, "the whole route should not fit one source");
        }
    }

    #[test]
    fn simultaneous_flight_schedules_cover_shallow_and_sub_ulp_deep_views() {
        let base = MandelbrotParams::default();
        for (start_depth, target_depth, center_delta) in [
            (1.0, 2.0, 0.4),
            (2.0, 1.0, 0.4),
            (1.0e16, 2.0e16, 1.0e-17),
            (1.0e20, 7.0e19, 1.0e-21),
        ] {
            let start = WaypointCandidate {
                center_real: -0.743_643_887_037_151,
                center_imaginary: 0.131_825_904_205_33,
                depth: start_depth,
                ..WaypointCandidate::default()
            };
            let target = WaypointCandidate {
                center_real_low: center_delta,
                center_imaginary_low: center_delta * 0.4,
                depth: target_depth,
                ..start
            };
            let center = CenterCurve::new(
                start,
                target,
                [center_delta * 0.5, center_delta * 0.2],
                [center_delta * 0.4, center_delta * 0.1],
            );
            let step = (target_depth / start_depth).ln();
            let curve = FlightCurve::new(center, step, step);
            for aspect in [0.5625, 1.0, 1.777_777_777_777_777_7] {
                let schedule =
                    CoverageScheduler::schedule(curve, base.view_width, aspect, 0.08, 5, 256)
                        .expect("test flight fits the bounded schedule");
                assert!(schedule.len() >= 5);
                assert_eq!(schedule.first(), Some(&0.0));
                assert_eq!(schedule.last(), Some(&1.0));
                assert!(schedule.windows(2).all(|pair| pair[0] < pair[1]));
                for interval in schedule.windows(2) {
                    let source = |progress| {
                        let mut params = curve
                            .sample(progress)
                            .to_params_for_mode(base, 0.0, AnimationMode::Deep)
                            .unwrap();
                        params.view_width *= 1.08;
                        params
                    };
                    let left = source(interval[0]);
                    let right = source(interval[1]);
                    for index in 0..=32 {
                        let progress =
                            interval[0] + (interval[1] - interval[0]) * f64::from(index) / 32.0;
                        let current = curve
                            .sample(progress)
                            .to_params_for_mode(base, 0.0, AnimationMode::Deep)
                            .unwrap();
                        assert!(pair_contains_full_frame(left, right, current, aspect));
                    }
                }
            }
            assert!(
                CoverageScheduler::schedule(curve, base.view_width, 0.5625, 0.08, 5, 4).is_none()
            );
        }
    }

    #[test]
    fn schedule_honors_non_power_of_two_minimum_without_weakening_bounds() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let center = CenterCurve::new(start, start, [0.0, 0.0], [0.0, 0.0]);
        let flight = FlightCurve::new(center, 0.0, 0.0);
        for minimum in [2, 5, 6, 9] {
            let schedule = CoverageScheduler::schedule(flight, 3.5, 0.5625, 0.08, minimum, minimum)
                .expect("stationary flight needs only the requested minimum");
            assert_eq!(schedule.len(), minimum);
        }
        assert!(CoverageScheduler::schedule(flight, 3.5, f64::NAN, 0.08, 2, 2).is_none());
    }

    #[test]
    fn log_depth_tangents_are_continuous_and_do_not_overshoot() {
        for knots in [
            [0.0, 0.2, 1.3, 1.4],
            [3.0, 2.0, 1.0, 0.0],
            [0.0, 1.0, 0.5, 2.0],
            [0.0, 0.0, 0.0, 1.0],
        ] {
            let start_tangent = monotone_tangent(knots[0], knots[1], knots[2]);
            let end_tangent = monotone_tangent(knots[1], knots[2], knots[3]);
            let curve = Cubic::from_hermite(knots[1], knots[2], start_tangent, end_tangent);
            let mut last = curve.sample(0.0);
            for index in 1..=1000 {
                let next = curve.sample(f64::from(index) / 1000.0);
                assert!(
                    (knots[1].min(knots[2]) - 1e-12..=knots[1].max(knots[2]) + 1e-12)
                        .contains(&next)
                );
                if knots[2] >= knots[1] {
                    assert!(next >= last - 1e-12);
                } else {
                    assert!(next <= last + 1e-12);
                }
                last = next;
            }
            let following_tangent = monotone_tangent(knots[2], knots[3], knots[3] + 1.0);
            let following = Cubic::from_hermite(knots[2], knots[3], end_tangent, following_tangent);
            let left_derivative = 3.0 * (curve.controls[3] - curve.controls[2]);
            let right_derivative = 3.0 * (following.controls[1] - following.controls[0]);
            assert!((left_derivative - right_derivative).abs() < 1e-12);
        }
    }

    #[test]
    fn monotone_depth_cubics_stay_within_seeded_knot_ranges() {
        let mut rng = SplitMix64::new(0x82d0_4381);
        for _ in 0..5000 {
            let knots = [(); 4].map(|()| 100.0 * rng.next_unit_f64() - 50.0);
            let curve = Cubic::from_hermite(
                knots[1],
                knots[2],
                monotone_tangent(knots[0], knots[1], knots[2]),
                monotone_tangent(knots[1], knots[2], knots[3]),
            );
            let mut last = knots[1];
            for index in 1..=32 {
                let value = curve.sample(f64::from(index) / 32.0);
                assert!(
                    (knots[1].min(knots[2]) - 1e-12..=knots[1].max(knots[2]) + 1e-12)
                        .contains(&value)
                );
                if knots[2] >= knots[1] {
                    assert!(value >= last - 1e-12);
                } else {
                    assert!(value <= last + 1e-12);
                }
                last = value;
            }
        }
    }

    #[test]
    fn center_tangents_are_shared_and_bounded_at_each_knot() {
        let point = |x, y| WaypointCandidate {
            center_real: x,
            center_imaginary: y,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let outer_before = point(-1.6, -0.2);
        let [a, b, c, d] = [
            point(-1.0, 0.0),
            point(-0.2, 0.3),
            point(0.5, 0.1),
            point(0.7, -0.5),
        ];
        let outer_after = point(1.4, -0.9);
        let shortest_chord = |window: &[WaypointCandidate; 5]| {
            window
                .windows(2)
                .map(|pair| center_delta(pair[0], pair[1]))
                .map(|delta| delta[0].hypot(delta[1]))
                .filter(|length| *length > 0.0)
                .fold(f64::INFINITY, f64::min)
        };
        let window_b = [outer_before, a, b, c, d];
        let window_c = [a, b, c, d, outer_after];
        for lateral in [-1.0, -0.2, 0.0, 0.7, 1.0] {
            let tangent_b = center_tangent(&window_b, lateral);
            let tangent_c = center_tangent(&window_c, -lateral);
            let left = CenterCurve::new(b, c, tangent_b, tangent_c);
            let right = CenterCurve::new(c, d, tangent_c, [0.0, 0.0]);
            assert!(
                tangent_b[0].hypot(tangent_b[1]) / 3.0 <= 0.22 * shortest_chord(&window_b) + 1e-15
            );
            assert!(
                tangent_c[0].hypot(tangent_c[1]) / 3.0 <= 0.22 * shortest_chord(&window_c) + 1e-15
            );
            for (left_axis, right_axis) in
                [(left.real, right.real), (left.imaginary, right.imaginary)]
            {
                let left_derivative = 3.0 * (left_axis.controls[3] - left_axis.controls[2]);
                let right_derivative = 3.0 * (right_axis.controls[1] - right_axis.controls[0]);
                assert!((left_derivative - right_derivative).abs() < 1e-14);
            }
            assert_eq!(left.sample(1.0), right.sample(0.0));
        }
    }

    #[test]
    fn center_curve_retains_sub_ulp_motion() {
        let start = WaypointCandidate {
            center_real: -0.743_643_887_037_151,
            center_imaginary: 0.131_825_904_205_33,
            depth: 1.0e18,
            ..WaypointCandidate::default()
        };
        let target = WaypointCandidate {
            center_real_low: 8.0e-19,
            center_imaginary_low: -4.0e-19,
            ..start
        };
        let tangent = [8.0e-19, -4.0e-19];
        let curve = CenterCurve::new(start, target, tangent, tangent);
        let midpoint = curve.sample(0.5);
        assert_eq!(midpoint.center_real, start.center_real);
        assert!((midpoint.center_real_low - 4.0e-19).abs() < 1e-32);
        assert!((midpoint.center_imaginary_low + 2.0e-19).abs() < 1e-32);
        assert_eq!(curve.sample(0.0), start);
        assert_eq!(curve.sample(1.0), target);
    }

    #[test]
    fn center_hulls_enclose_high_low_reconstruction_at_deep_scales() {
        fn check(
            curve: CenterCurve,
            bounds: EvaluatedCenterBounds,
            start: f64,
            end: f64,
            depth: u8,
        ) {
            let (real_hull, imaginary_hull) = bounds.hull();
            for progress in [start, (start + end) * 0.5, end] {
                let sampled = curve.sample(progress);
                let real = relative_coordinate(
                    sampled.center_real,
                    sampled.center_real_low,
                    curve.start.center_real,
                    curve.start.center_real_low,
                );
                let imaginary = relative_coordinate(
                    sampled.center_imaginary,
                    sampled.center_imaginary_low,
                    curve.start.center_imaginary,
                    curve.start.center_imaginary_low,
                );
                assert!(real.lower >= real_hull.lower && real.upper <= real_hull.upper);
                assert!(
                    imaginary.lower >= imaginary_hull.lower
                        && imaginary.upper <= imaginary_hull.upper
                );
            }
            if depth > 0 {
                let middle = (start + end) * 0.5;
                let (left, right) = bounds.split();
                check(curve, left, start, middle, depth - 1);
                check(curve, right, middle, end, depth - 1);
            }
        }

        for delta in [1.0, 1.0e-16, 1.0e-20, 1.0e-30] {
            let start = WaypointCandidate {
                center_real: -0.743_643_887_037_151,
                center_real_low: 1.0e-18,
                center_imaginary: 0.131_825_904_205_33,
                center_imaginary_low: -1.0e-18,
                depth: 1.0e18,
            };
            let target = WaypointCandidate {
                center_real_low: start.center_real_low + delta,
                center_imaginary_low: start.center_imaginary_low - delta * 0.5,
                ..start
            };
            let curve = CenterCurve::new(start, target, [delta, 0.0], [0.0, -delta * 0.5]);
            check(
                curve,
                EvaluatedCenterBounds::new(curve).unwrap(),
                0.0,
                1.0,
                8,
            );
        }
    }

    #[test]
    fn shared_progress_advances_center_and_depth_together() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 2.0,
            ..WaypointCandidate::default()
        };
        let target = WaypointCandidate {
            center_real: 0.1,
            center_imaginary: 0.2,
            depth: 4.0,
            ..WaypointCandidate::default()
        };
        let center = CenterCurve::new(start, target, [0.2, 0.05], [0.2, 0.05]);
        let flight = FlightCurve::new(center, 0.4, 0.4);
        let effort = EffortTable::new(flight, 0.5625, 3.5, 64.0_f64.ln()).unwrap();
        let mut last_progress = 0.0;
        for index in 1..100 {
            let progress = effort.progress_at_effort(
                effort.total() * f64::from(index) / 100.0,
                effort.first_step(),
                effort.last_step(),
            );
            assert!(progress > last_progress && progress < 1.0);
            let view = flight.sample(progress);
            assert!(view.center_real > start.center_real && view.center_real < target.center_real);
            assert!(view.depth > start.depth && view.depth < target.depth);
            last_progress = progress;
        }
        assert_eq!(flight.sample(0.0), start);
        assert_eq!(flight.sample(1.0), target);
    }

    #[test]
    fn effort_clock_keeps_fly_through_velocity_at_segment_boundary() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 2.0,
            ..WaypointCandidate::default()
        };
        let joint = WaypointCandidate {
            center_real: -0.2,
            center_imaginary: 0.1,
            depth: 4.0,
            ..WaypointCandidate::default()
        };
        let end = WaypointCandidate {
            center_real: 0.2,
            center_imaginary: 0.4,
            depth: 8.0,
            ..WaypointCandidate::default()
        };
        let tangent = [0.1, 0.05];
        let log_tangent = 0.3;
        let left = FlightCurve::new(
            CenterCurve::new(start, joint, [0.2, 0.05], tangent),
            0.4,
            log_tangent,
        );
        let right = FlightCurve::new(
            CenterCurve::new(joint, end, tangent, [0.2, 0.1]),
            log_tangent,
            0.4,
        );
        let left_table = EffortTable::new(left, 0.5625, 3.5, 64.0_f64.ln()).unwrap();
        let right_table = EffortTable::new(right, 0.5625, 3.5, 64.0_f64.ln()).unwrap();
        let delta = 1.0e-6;
        let before = left.sample(left_table.progress_at_effort(
            left_table.total() - delta,
            left_table.first_step(),
            right_table.first_step(),
        ));
        let after = right.sample(right_table.progress_at_effort(
            delta,
            left_table.last_step(),
            right_table.last_step(),
        ));
        for (a, b, c) in [
            (before.center_real, joint.center_real, after.center_real),
            (
                before.center_imaginary,
                joint.center_imaginary,
                after.center_imaginary,
            ),
            (before.depth.ln(), joint.depth.ln(), after.depth.ln()),
        ] {
            let left_velocity = (b - a) / delta;
            let right_velocity = (c - b) / delta;
            assert!(
                (left_velocity - right_velocity).abs() < 0.01,
                "velocity mismatch: {left_velocity} vs {right_velocity}"
            );
        }
    }

    #[test]
    fn generated_route_keeps_screen_space_velocity_across_segment_boundaries() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let aspect = 1080.0 / 1920.0;
        let mut route = OrganicRoute::new(42, AnimationMode::Deep, start, aspect).unwrap();
        let delta = Duration::from_millis(5);
        let delta_seconds = delta.as_secs_f64();
        let mut elapsed = Duration::ZERO;
        let base_width = MandelbrotParams::default().view_width;

        for expected_segment in 0..8 {
            let boundary = elapsed + route.current.duration;
            let before = route.sample(boundary - delta).unwrap();
            let at = route.sample(boundary).unwrap();
            let after = route.sample(boundary + delta).unwrap();
            assert_eq!(before.segment_index, expected_segment);
            assert_eq!(at.segment_index, expected_segment + 1);
            assert_eq!(at.geometric_progress, 0.0);
            assert_eq!(at.waypoint, route.current.curve.center.start);

            let left_delta = center_delta(before.waypoint, at.waypoint);
            let right_delta = center_delta(at.waypoint, after.waypoint);
            let scale = at.waypoint.depth / base_width;
            let left_velocity = [
                left_delta[0] * scale / delta_seconds,
                left_delta[1] * scale / aspect / delta_seconds,
                (at.waypoint.depth.ln() - before.waypoint.depth.ln()) / delta_seconds,
            ];
            let right_velocity = [
                right_delta[0] * scale / delta_seconds,
                right_delta[1] * scale / aspect / delta_seconds,
                (after.waypoint.depth.ln() - at.waypoint.depth.ln()) / delta_seconds,
            ];
            for axis in 0..3 {
                let tolerance =
                    0.05 + 0.25 * left_velocity[axis].abs().max(right_velocity[axis].abs());
                assert!(
                    (left_velocity[axis] - right_velocity[axis]).abs() <= tolerance,
                    "segment {expected_segment} axis {axis}: {:?} vs {:?}",
                    left_velocity,
                    right_velocity
                );
            }
            elapsed = boundary;
        }
    }

    #[test]
    fn effort_clock_maps_keyframe_progress_back_to_virtual_time() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 2.0,
            ..WaypointCandidate::default()
        };
        let target = WaypointCandidate {
            center_real: 0.1,
            center_imaginary: 0.2,
            depth: 4.0,
            ..WaypointCandidate::default()
        };
        let curve = FlightCurve::new(
            CenterCurve::new(start, target, [0.2, 0.05], [0.2, 0.05]),
            0.4,
            0.4,
        );
        let table = EffortTable::new(curve, 0.5625, 3.5, 64.0_f64.ln()).unwrap();
        let previous = table.first_step();
        let next = table.last_step();
        let mut last_time = 0.0;
        for index in 0..=1000 {
            let progress = f64::from(index) / 1000.0;
            let time = table.time_fraction_at_progress(progress, previous, next);
            assert!(time >= last_time);
            let replay = table.progress_at_effort(time * table.total(), previous, next);
            assert!((progress - replay).abs() < 1e-10);
            last_time = time;
        }
        assert_eq!(table.time_fraction_at_progress(0.0, previous, next), 0.0);
        assert_eq!(table.time_fraction_at_progress(1.0, previous, next), 1.0);
    }

    #[test]
    fn effort_clock_scales_with_screen_distance_and_depth_change() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let pan = |distance| {
            let target = WaypointCandidate {
                center_real: start.center_real + distance,
                ..start
            };
            let center = CenterCurve::new(start, target, [distance, 0.0], [distance, 0.0]);
            EffortTable::new(
                FlightCurve::new(center, 0.0, 0.0),
                0.5625,
                3.5,
                64.0_f64.ln(),
            )
            .unwrap()
            .total()
        };
        assert!((pan(0.8) / pan(0.2) - 4.0).abs() < 1e-10);

        let zoom = |depth: f64| {
            let target = WaypointCandidate { depth, ..start };
            let center = CenterCurve::new(start, target, [0.0, 0.0], [0.0, 0.0]);
            let step = depth.ln();
            EffortTable::new(
                FlightCurve::new(center, step, step),
                0.5625,
                3.5,
                64.0_f64.ln(),
            )
            .unwrap()
            .total()
        };
        assert!((zoom(4.0) / zoom(2.0) - 2.0).abs() < 1e-10);
    }

    #[test]
    fn knot_lookahead_is_seeded_and_independent_of_sampling_cadence() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let mut ahead = KnotGenerator::new(42, AnimationMode::Shallow, start).unwrap();
        let mut incrementally = KnotGenerator::new(42, AnimationMode::Shallow, start).unwrap();
        assert_eq!(ahead.start, incrementally.start);
        let expected = (0..8).map(|_| ahead.next().unwrap()).collect::<Vec<_>>();
        let mut previous = start;
        for expected_knot in expected {
            let actual = incrementally.next().unwrap();
            assert_eq!(actual, expected_knot);
            let octaves = (actual.waypoint.depth / previous.depth).log2().abs();
            assert!((0.25 - 1e-12..=1.0 + 1e-12).contains(&octaves));
            assert!((-1.0..=1.0).contains(&actual.lateral_unit));
            previous = actual.waypoint;
        }
    }

    #[test]
    fn episode_length_override_is_validated_and_controls_new_knots() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let mut generator =
            KnotGenerator::new_with_episode_range(42, AnimationMode::Shallow, start, 2, 2).unwrap();
        for expected_remaining in [1, 0, 1, 0, 1, 0] {
            generator.next().unwrap();
            assert_eq!(generator.episodes.remaining, expected_remaining);
        }
        assert!(
            KnotGenerator::new_with_episode_range(42, AnimationMode::Shallow, start, 0, 2).is_err()
        );
        let route = OrganicRoute::new(42, AnimationMode::Shallow, start, 0.5625).unwrap();
        assert_eq!(route.generator.episodes.minimum_legs, 3);
        assert_eq!(route.generator.episodes.maximum_legs, 6);
    }

    #[test]
    fn organic_route_rejects_invalid_inputs_before_lookahead() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        assert!(OrganicRoute::new(42, AnimationMode::Shallow, start, 0.0).is_err());
        assert!(OrganicRoute::new(42, AnimationMode::Shallow, start, f64::NAN).is_err());
        for invalid in [
            WaypointCandidate {
                center_real: f64::NAN,
                ..start
            },
            WaypointCandidate {
                center_real_low: f64::NAN,
                ..start
            },
            WaypointCandidate {
                center_imaginary_low: f64::INFINITY,
                ..start
            },
            WaypointCandidate {
                depth: 0.0,
                ..start
            },
        ] {
            assert!(OrganicRoute::new(42, AnimationMode::Shallow, invalid, 0.5625).is_err());
        }
    }

    #[test]
    fn refinement_retries_ranked_candidates_without_changing_requested_depth() {
        let candidates = (0..12)
            .map(|index| ScoredWaypointCandidate {
                candidate: WaypointCandidate {
                    center_real: f64::from(index),
                    depth: 100.0,
                    ..WaypointCandidate::default()
                },
                interest_score: 1.0,
                novelty_score: 1.0,
                selection_score: 1.0,
            })
            .collect::<Vec<_>>();
        let mut attempts = 0;
        let chosen = choose_refined_candidate(&candidates, 100.0, |mut candidate| {
            attempts += 1;
            if attempts == 1 {
                candidate.depth = 32.0;
            } else {
                candidate.center_real_low = 1e-20;
            }
            Ok(candidate)
        })
        .unwrap()
        .unwrap();
        assert_eq!(attempts, 2);
        assert_eq!(chosen.center_real, 1.0);
        assert_eq!(chosen.center_real_low, 1e-20);
        assert_eq!(chosen.depth, 100.0);

        let mut attempts = 0;
        let unavailable = choose_refined_candidate(&candidates, 100.0, |mut candidate| {
            attempts += 1;
            candidate.depth = 32.0;
            Ok(candidate)
        })
        .unwrap();
        assert!(unavailable.is_none());
        assert_eq!(attempts, 8);
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn local_deep_refinement_preserves_depth_and_sub_ulp_bracket() {
        use super::refine_local_deep_candidates;

        let candidate = |real, low| ScoredWaypointCandidate {
            candidate: WaypointCandidate {
                center_real: real,
                center_real_low: low,
                depth: 1.0e20,
                ..WaypointCandidate::default()
            },
            interest_score: 1.0,
            novelty_score: 1.0,
            selection_score: 1.0,
        };
        let candidates = [candidate(-2.0, -1.0e-20), candidate(-2.0, 1.0e-20)];
        let refined = refine_local_deep_candidates(&candidates, candidates[1].candidate, 1.0e20)
            .unwrap()
            .expect("the local high/low bracket crosses the boundary");
        assert_eq!(refined.depth, 1.0e20);
        assert_eq!(refined.center_real, -2.0);
        assert!(refined.center_real_low.abs() <= 1.0e-20);
        let outside = [candidate(3.0, 0.0), candidate(4.0, 0.0)];
        assert!(
            refine_local_deep_candidates(&outside, outside[0].candidate, 1.0e20)
                .unwrap()
                .is_none()
        );
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn deep_knots_remain_local_and_keep_episode_step_sizes() {
        let start = WaypointCandidate {
            center_real: -2.0,
            depth: 1.0e20,
            ..WaypointCandidate::default()
        };
        let mut generator = KnotGenerator::new(42, AnimationMode::Deep, start).unwrap();
        assert!(!generator.start.refined_or_shallow);
        let mut previous = start;
        for _ in 0..2 {
            let next = generator.next().unwrap().waypoint;
            let octaves = (next.depth / previous.depth).log2().abs();
            assert!((0.25 - 1e-12..=1.0 + 1e-12).contains(&octaves));
            let radius = 0.5 * MandelbrotParams::default().view_width / previous.depth;
            let delta = center_delta(previous, next);
            assert!(delta[0].abs() <= radius * (1.0 + 1e-12));
            assert!(delta[1].abs() <= radius * (1.0 + 1e-12));
            previous = next;
        }
    }

    #[test]
    fn missing_local_deep_boundary_retreats_without_claiming_refinement() {
        let start = WaypointCandidate {
            center_real: 3.0,
            center_imaginary: 3.0,
            depth: 1.0e10,
            ..WaypointCandidate::default()
        };
        let mut generator = KnotGenerator::new(42, AnimationMode::Deep, start).unwrap();
        let knot = generator.next().unwrap();
        assert!(!knot.refined_or_shallow);
        assert_eq!(knot.waypoint.center_real, start.center_real);
        assert_eq!(knot.waypoint.center_imaginary, start.center_imaginary);
        assert!(knot.waypoint.depth < start.depth);
        let octaves = (knot.waypoint.depth / start.depth).log2().abs();
        assert!((0.25 - 1e-12..=1.0 + 1e-12).contains(&octaves));
        assert_eq!(generator.episodes.direction, -1.0);
        assert!(generator.episodes.remaining <= 5);
        for _ in 0..6 {
            let previous_remaining = generator.episodes.remaining;
            let previous_direction = generator.episodes.direction;
            let next = generator.next().unwrap();
            assert!(!next.refined_or_shallow);
            if previous_direction < 0.0 && previous_remaining > 0 {
                assert_eq!(generator.episodes.remaining, previous_remaining - 1);
            }
        }
    }

    #[test]
    fn missing_shallow_boundary_retreats_and_distant_shallow_start_recovers() {
        let interior = WaypointCandidate {
            center_real: 0.0,
            depth: 64.0,
            ..WaypointCandidate::default()
        };
        let mut interior_route = KnotGenerator::new(42, AnimationMode::Shallow, interior).unwrap();
        let retreat = interior_route.next().unwrap();
        assert!(!retreat.refined_or_shallow);
        assert_eq!(center_delta(interior, retreat.waypoint), [0.0, 0.0]);
        assert!(retreat.waypoint.depth < interior.depth);
        let octaves = (retreat.waypoint.depth / interior.depth).log2().abs();
        assert!((0.25 - 1e-12..=1.0 + 1e-12).contains(&octaves));

        let distant = WaypointCandidate {
            center_real: 100.0,
            center_imaginary: 100.0,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let mut distant_route = KnotGenerator::new(42, AnimationMode::Shallow, distant).unwrap();
        let next = distant_route.next().unwrap().waypoint;
        assert!(
            (next.center_real + 0.5).hypot(next.center_imaginary)
                < (distant.center_real + 0.5).hypot(distant.center_imaginary)
        );
    }

    /// Scale-invariant sharpness metrics for one leg's flight curve.
    /// Curvature is multiplied by the leg chord length so routes of different
    /// scales remain comparable. The heading window and deviation window are
    /// fixed fractions of the leg, so they measure turn tightness independent
    /// of leg length.
    fn probe_leg_sharpness(curve: &FlightCurve) -> [f64; 3] {
        const SAMPLES: usize = 256;
        const WINDOW: usize = 8;
        let start = curve.center.start;
        let target = curve.center.target;
        let chord = [
            (target.center_real + target.center_real_low)
                - (start.center_real + start.center_real_low),
            (target.center_imaginary + target.center_imaginary_low)
                - (start.center_imaginary + start.center_imaginary_low),
        ];
        let chord_length = chord[0].hypot(chord[1]);
        let mut points = Vec::with_capacity(SAMPLES + 1);
        for index in 0..=SAMPLES {
            let sample = curve.sample(index as f64 / SAMPLES as f64);
            points.push([
                sample.center_real + sample.center_real_low,
                sample.center_imaginary + sample.center_imaginary_low,
            ]);
        }
        let mut max_curvature = 0.0_f64;
        for pair in points.windows(3) {
            let incoming = [pair[1][0] - pair[0][0], pair[1][1] - pair[0][1]];
            let outgoing = [pair[2][0] - pair[1][0], pair[2][1] - pair[1][1]];
            let incoming_length = incoming[0].hypot(incoming[1]);
            let outgoing_length = outgoing[0].hypot(outgoing[1]);
            if incoming_length == 0.0 || outgoing_length == 0.0 || chord_length == 0.0 {
                continue;
            }
            let cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0];
            let curvature = 2.0 * cross.abs() / (incoming_length * outgoing_length);
            max_curvature = max_curvature.max(curvature * chord_length);
        }
        let direction = |index: usize| {
            let next = points[index + 1];
            let previous = points[index];
            [next[0] - previous[0], next[1] - previous[1]]
        };
        let mut max_heading_change = 0.0_f64;
        for index in 0..=SAMPLES.saturating_sub(WINDOW + 1) {
            let before = direction(index);
            let after = direction(index + WINDOW);
            let before_length = before[0].hypot(before[1]);
            let after_length = after[0].hypot(after[1]);
            if before_length == 0.0 || after_length == 0.0 {
                continue;
            }
            let dot =
                (before[0] * after[0] + before[1] * after[1]) / (before_length * after_length);
            max_heading_change = max_heading_change.max(dot.clamp(-1.0, 1.0).acos());
        }
        let mut max_deviation = 0.0_f64;
        if chord_length > 0.0 {
            for point in &points {
                let relative = [point[0] - points[0][0], point[1] - points[0][1]];
                let perpendicular = (relative[0] * chord[1] - relative[1] * chord[0]).abs();
                max_deviation = max_deviation.max(perpendicular / chord_length);
            }
        }
        [max_curvature, max_heading_change, max_deviation]
    }

    fn probe_route_sharpness(mode: AnimationMode) -> Vec<[f64; 3]> {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let mut route = OrganicRoute::new(42, mode, start, 0.5625).unwrap();
        let mut metrics = Vec::new();
        let mut elapsed = Duration::ZERO;
        while metrics.len() < 12 {
            metrics.push(probe_leg_sharpness(&route.current.curve));
            elapsed += route.current.duration;
            route.sample(elapsed).unwrap();
        }
        metrics
    }

    #[test]
    fn probe_chord_turning_angles_at_knots() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        for mode in [AnimationMode::Shallow, AnimationMode::Deep] {
            let mut generator =
                KnotGenerator::new_with_episode_range(42, mode, start, 3, 6).unwrap();
            let mut knots = vec![generator.start.waypoint];
            for _ in 0..13 {
                knots.push(generator.next().unwrap().waypoint);
            }
            for index in 1..knots.len().saturating_sub(1) {
                let incoming = [
                    knots[index].center_real + knots[index].center_real_low
                        - knots[index - 1].center_real
                        - knots[index - 1].center_real_low,
                    knots[index].center_imaginary + knots[index].center_imaginary_low
                        - knots[index - 1].center_imaginary
                        - knots[index - 1].center_imaginary_low,
                ];
                let outgoing = [
                    knots[index + 1].center_real + knots[index + 1].center_real_low
                        - knots[index].center_real
                        - knots[index].center_real_low,
                    knots[index + 1].center_imaginary + knots[index + 1].center_imaginary_low
                        - knots[index].center_imaginary
                        - knots[index].center_imaginary_low,
                ];
                let incoming_length = incoming[0].hypot(incoming[1]);
                let outgoing_length = outgoing[0].hypot(outgoing[1]);
                if incoming_length == 0.0 || outgoing_length == 0.0 {
                    continue;
                }
                let dot = (incoming[0] * outgoing[0] + incoming[1] * outgoing[1])
                    / (incoming_length * outgoing_length);
                eprintln!(
                    "mode={mode:?} knot={index} turn_deg={:.1}",
                    dot.clamp(-1.0, 1.0).acos().to_degrees()
                );
            }
        }
    }

    #[test]
    fn probe_turning_sharpness_is_deterministic_and_finite() {
        for mode in [AnimationMode::Shallow, AnimationMode::Deep] {
            let metrics = probe_route_sharpness(mode);
            let repeated = probe_route_sharpness(mode);
            assert_eq!(metrics, repeated, "mode={mode:?}");
            for (index, metric) in metrics.iter().enumerate() {
                for (label, value) in [
                    ("curvature", metric[0]),
                    ("heading", metric[1]),
                    ("deviation", metric[2]),
                ] {
                    assert!(
                        value.is_finite(),
                        "mode={mode:?} leg={index} {label}={value}"
                    );
                }
                eprintln!(
                    "mode={mode:?} leg={index} curvature_scaled={:.4} heading_deg={:.2} deviation={:.4}",
                    metric[0],
                    metric[1].to_degrees(),
                    metric[2]
                );
            }
        }
    }

    #[test]
    fn reviewed_seed_scouts_keep_a_nearby_boundary_at_sampled_times() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        for mode in [AnimationMode::Shallow, AnimationMode::Deep] {
            let mut route = OrganicRoute::new(42, mode, start, 0.5625).unwrap();
            for second in (0..=60).step_by(5) {
                let sample = route.sample(Duration::from_secs(second)).unwrap();
                let scout = sample.waypoint.interest_map().unwrap();
                assert!(
                    scout.escaped_fraction() > 0.1,
                    "mode={mode:?} time={second}"
                );
                assert!(
                    scout
                        .nearest_boundary_distance()
                        .is_some_and(|distance| distance < 0.25),
                    "mode={mode:?} time={second}"
                );
            }
        }
    }

    #[test]
    fn local_candidate_budget_scales_with_view_and_keeps_sub_ulp_offsets() {
        use super::super::{INTEREST_CANDIDATES_PER_WAYPOINT, WaypointCandidateStream};

        for depth in [1.0, 64.0, 1.0e20] {
            let current = WaypointCandidate {
                center_real: -0.743_643_887_037_151,
                center_imaginary: 0.131_825_904_205_33,
                depth,
                ..WaypointCandidate::default()
            };
            let mut first = WaypointCandidateStream::new(42, AnimationMode::Deep);
            let mut repeated = WaypointCandidateStream::new(42, AnimationMode::Deep);
            let ranked = ranked_local_candidates(&mut first, &[current], current, depth).unwrap();
            let replay =
                ranked_local_candidates(&mut repeated, &[current], current, depth).unwrap();
            assert_eq!(ranked, replay);
            assert_eq!(ranked.len(), INTEREST_CANDIDATES_PER_WAYPOINT);
            let radius = 0.5 * MandelbrotParams::default().view_width / depth;
            for candidate in &ranked {
                let delta = center_delta(current, candidate.candidate);
                assert!(delta[0].abs() <= radius * (1.0 + 1e-14));
                assert!(delta[1].abs() <= radius * (1.0 + 1e-14));
                assert_eq!(candidate.candidate.depth, depth);
            }
            if depth == 1.0e20 {
                assert!(ranked.iter().any(|entry| {
                    entry.candidate.center_real == current.center_real
                        && entry.candidate.center_real_low != current.center_real_low
                }));
            }
        }
    }

    #[test]
    fn generated_knots_share_center_and_depth_tangents() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let mut generator = KnotGenerator::new(42, AnimationMode::Shallow, start).unwrap();
        let mut knots = vec![generator.start];
        for _ in 0..6 {
            knots.push(generator.next().unwrap());
        }
        let left = flight_between(&[knots[0], knots[1], knots[2], knots[3], knots[4], knots[5]]);
        let right = flight_between(&[knots[1], knots[2], knots[3], knots[4], knots[5], knots[6]]);
        assert_eq!(left.sample(1.0), right.sample(0.0));
        for (left_axis, right_axis) in [
            (left.center.real, right.center.real),
            (left.center.imaginary, right.center.imaginary),
            (left.log_depth, right.log_depth),
        ] {
            let left_velocity = 3.0 * (left_axis.controls[3] - left_axis.controls[2]);
            let right_velocity = 3.0 * (right_axis.controls[1] - right_axis.controls[0]);
            assert!((left_velocity - right_velocity).abs() < 1e-12);
        }
        let left_effort = EffortTable::new(left, 0.5625, 3.5, 64.0_f64.ln()).unwrap();
        let right_effort = EffortTable::new(right, 0.5625, 3.5, 64.0_f64.ln()).unwrap();
        assert!(left_effort.total() > 0.0 && right_effort.total() > 0.0);
    }

    #[test]
    fn organic_route_replays_across_different_sampling_cadences() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let mut frequent = OrganicRoute::new(42, AnimationMode::Shallow, start, 0.5625).unwrap();
        let mut sparse = OrganicRoute::new(42, AnimationMode::Shallow, start, 0.5625).unwrap();
        let mut boundary = Duration::ZERO;
        for expected_segment in 0..6 {
            let duration = frequent.current.duration;
            let midpoint = boundary + duration / 2;
            let frequent_midpoint = frequent.sample(midpoint).unwrap();
            let sparse_midpoint = sparse.sample(midpoint).unwrap();
            assert_eq!(frequent_midpoint.segment_index, expected_segment);
            assert_eq!(frequent_midpoint.waypoint, sparse_midpoint.waypoint);
            assert_eq!(
                frequent_midpoint.geometric_progress,
                sparse_midpoint.geometric_progress
            );
            assert!((0.0..1.0).contains(&frequent_midpoint.geometric_progress));
            frequent.sample(midpoint + duration / 4).unwrap();
            boundary += duration;
            let frequent_boundary = frequent.sample(boundary).unwrap();
            let sparse_boundary = sparse.sample(boundary).unwrap();
            assert_eq!(frequent_boundary.segment_index, expected_segment + 1);
            assert_eq!(frequent_boundary.waypoint, sparse_boundary.waypoint);
            assert_eq!(frequent_boundary.geometric_progress, 0.0);
        }
        assert!(frequent.sample(Duration::ZERO).is_err());
    }

    #[test]
    #[ignore = "offline route-quality diagnostic"]
    fn route_boundary_quality_probe() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        for mode in [AnimationMode::Shallow, AnimationMode::Deep] {
            let mut route = OrganicRoute::new(42, mode, start, 1080.0 / 1920.0).unwrap();
            for second in (0..=60).step_by(5) {
                let sample = route.sample(Duration::from_secs(second)).unwrap();
                let scout = sample.waypoint.interest_map().unwrap();
                println!(
                    "mode={mode:?} time={second}s segment={} depth={:.6} scout_depth={:.6} escaped={:.3} boundary_distance={:?}",
                    sample.segment_index,
                    sample.waypoint.depth,
                    sample.waypoint.depth.min(super::MAX_F64_DEPTH),
                    scout.escaped_fraction(),
                    scout.nearest_boundary_distance(),
                );
            }
        }
    }

    #[test]
    fn keyframe_preparation_does_not_change_the_generated_route() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let mut cached = OrganicRoute::new(42, AnimationMode::Shallow, start, 0.5625).unwrap();
        let mut direct = OrganicRoute::new(42, AnimationMode::Shallow, start, 0.5625).unwrap();
        let mut elapsed = Duration::ZERO;
        for _ in 0..4 {
            let curve = cached.current.curve;
            let _schedule = CoverageScheduler::schedule(curve, 3.5, 0.5625, 0.08, 5, 256)
                .expect("the local test segment fits the keyframe budget");
            // A smaller budget also exercises the direct-render fallback case.
            let _capped = CoverageScheduler::schedule(curve, 3.5, 0.5625, 0.08, 5, 4);
            elapsed += cached.current.duration / 2;
            let cached_view = cached.sample(elapsed).unwrap();
            let direct_view = direct.sample(elapsed).unwrap();
            assert_eq!(cached_view.segment_index, direct_view.segment_index);
            assert_eq!(cached_view.waypoint, direct_view.waypoint);
            elapsed = cached.segment_started_at + cached.current.duration;
            assert_eq!(
                cached.sample(elapsed).unwrap().waypoint,
                direct.sample(elapsed).unwrap().waypoint
            );
        }
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn organic_route_samples_deep_high_low_knots() {
        let start = WaypointCandidate {
            center_real: -2.0,
            depth: 1.0e20,
            ..WaypointCandidate::default()
        };
        let mut route = OrganicRoute::new(42, AnimationMode::Deep, start, 0.5625).unwrap();
        let half = route.current.duration / 2;
        let sample = route.sample(half).unwrap();
        assert!((1.0..=1.0e20).contains(&sample.waypoint.depth));
        assert_eq!(sample.segment_index, 0);
        assert!((0.0..1.0).contains(&sample.geometric_progress));
        assert!(sample.waypoint.center_real_low.is_finite());
    }

    #[test]
    fn generated_shallow_route_segments_have_coverage_safe_schedules() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let mut route = OrganicRoute::new(42, AnimationMode::Shallow, start, 0.5625).unwrap();
        let base = MandelbrotParams::default();
        let mut elapsed = Duration::ZERO;
        for expected_segment in 0..4 {
            let curve = route.current.curve;
            let progresses =
                CoverageScheduler::schedule(curve, base.view_width, 0.5625, 0.08, 5, 256)
                    .expect("generated local segment fits the coverage budget");
            assert!(progresses.len() <= 256);
            for pair in progresses.windows(2) {
                let source = |progress| {
                    let mut view = curve
                        .sample(progress)
                        .to_params_for_mode(base, 0.0, AnimationMode::Shallow)
                        .unwrap();
                    view.view_width *= 1.08;
                    view
                };
                let left = source(pair[0]);
                let right = source(pair[1]);
                for step in 0..=16 {
                    let progress = pair[0] + (pair[1] - pair[0]) * f64::from(step) / 16.0;
                    let current = curve
                        .sample(progress)
                        .to_params_for_mode(base, 0.0, AnimationMode::Shallow)
                        .unwrap();
                    assert!(pair_contains_full_frame(left, right, current, 0.5625));
                }
            }
            elapsed += route.current.duration;
            assert_eq!(
                route.sample(elapsed).unwrap().segment_index,
                expected_segment + 1
            );
        }
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn generated_deep_route_segments_have_coverage_safe_schedules() {
        let start = WaypointCandidate {
            center_real: -2.0,
            depth: 1.0e20,
            ..WaypointCandidate::default()
        };
        let mut route = OrganicRoute::new(42, AnimationMode::Deep, start, 0.5625).unwrap();
        let base = MandelbrotParams::default();
        let mut elapsed = Duration::ZERO;
        for expected_segment in 0..3 {
            let curve = route.current.curve;
            let progresses =
                CoverageScheduler::schedule(curve, base.view_width, 0.5625, 0.08, 5, 256)
                    .expect("generated deep segment fits the coverage budget");
            for pair in progresses.windows(2) {
                let source = |progress| {
                    let mut view = curve
                        .sample(progress)
                        .to_params_for_mode(base, 0.0, AnimationMode::Deep)
                        .unwrap();
                    view.view_width *= 1.08;
                    view
                };
                let left = source(pair[0]);
                let right = source(pair[1]);
                for step in 0..=16 {
                    let progress = pair[0] + (pair[1] - pair[0]) * f64::from(step) / 16.0;
                    let current = curve
                        .sample(progress)
                        .to_params_for_mode(base, 0.0, AnimationMode::Deep)
                        .unwrap();
                    assert!(pair_contains_full_frame(left, right, current, 0.5625));
                }
            }
            elapsed += route.current.duration;
            assert_eq!(
                route.sample(elapsed).unwrap().segment_index,
                expected_segment + 1
            );
        }
    }

    #[test]
    fn episodes_are_seeded_bounded_and_use_full_octave_steps() {
        for max_octaves in [6.0_f64, 20.0, 1.0e20_f64.log2()] {
            let maximum = max_octaves * std::f64::consts::LN_2;
            let mut first = DepthEpisodes::new(42, 3, 6).unwrap();
            let mut repeated = DepthEpisodes::new(42, 3, 6).unwrap();
            let mut current = 0.0;
            for _ in 0..1000 {
                let previous_remaining = first.remaining;
                let previous_direction = first.direction;
                let next = first.next(current, maximum).unwrap();
                assert_eq!(next, repeated.next(current, maximum).unwrap());
                assert!((0.0..=maximum).contains(&next));
                let octaves = (next - current).abs() / std::f64::consts::LN_2;
                assert!((0.25 - 1e-12..=1.0 + 1e-12).contains(&octaves));
                if previous_remaining == 0 {
                    assert!((2..=5).contains(&first.remaining));
                } else {
                    assert_eq!(first.remaining, previous_remaining - 1);
                    if first.direction != previous_direction {
                        assert!(!(0.0..=maximum).contains(
                            &(current + previous_direction * octaves * std::f64::consts::LN_2)
                        ));
                    }
                }
                current = next;
            }
        }
        assert!(DepthEpisodes::new(0, 0, 6).is_err());
        assert!(DepthEpisodes::new(0, 6, 3).is_err());
    }
}
