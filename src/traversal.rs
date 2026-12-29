use std::time::Duration;

use anyhow::Result;

use crate::{
    animation::{AnimationMode, DEFAULT_LOOP_SECONDS, MAX_F64_DEPTH, iteration_budget_for_depth},
    mandelbrot::{EscapeMap, MandelbrotParams},
};

pub(crate) mod organic;

const REAL_MIN: f64 = -2.25;
const REAL_MAX: f64 = 1.25;
const IMAGINARY_MIN: f64 = -1.4;
const IMAGINARY_MAX: f64 = 1.4;
const INTEREST_PREVIEW_WIDTH: u32 = 32;
const INTEREST_PREVIEW_HEIGHT: u32 = 18;
// Fixed work and RNG budgets keep target selection deterministic and bounded.
const INTEREST_CANDIDATES_PER_WAYPOINT: usize = 48;
const TRANSIT_ASPECT_RATIO: f64 = 4.0;
const TRANSIT_VIEW_MARGIN: f64 = 1.25;
const MAX_ROUTE_SECTIONS: usize = 128;
const EXTRA_ROUTE_SECTIONS: usize = 2;
const MAX_HOP_VIEW_WIDTHS: f64 = 0.6;
const MAX_LATERAL_DEVIATION: f64 = 0.22;
const CURVE_SAMPLES_PER_SECTION: usize = 16;
const MIN_ROUTE_EFFORT: f64 = 0.05;
const CURVE_RNG_SALT: u64 = 0xa076_1d64_78bd_642f;
const DEEP_REFINEMENT_RNG_SALT: u64 = 0xe703_7ed1_a0b4_28db;
#[cfg(feature = "cpu-deep-zoom-prototype")]
const MAX_DEEP_BOUNDARY_BRACKET_ATTEMPTS: usize = 8;
#[cfg(feature = "cpu-deep-zoom-prototype")]
const MAX_DEEP_BOUNDARY_REFINEMENT_STEPS: u32 = 72;
#[cfg(feature = "cpu-deep-zoom-prototype")]
const DEEP_CENTER_TOLERANCE_VIEW_DENOMINATOR: f64 = 1024.0;

/// A seeded candidate destination for the randomized traversal.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaypointCandidate {
    pub center_real: f64,
    /// Low-order residual retained for deep targets below the f64 ULP.
    pub center_real_low: f64,
    pub center_imaginary: f64,
    /// Low-order residual retained for deep targets below the f64 ULP.
    pub center_imaginary_low: f64,
    /// Absolute zoom multiplier relative to the default view.
    pub depth: f64,
}

/// A candidate annotated with its deterministic low-resolution visual-interest score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoredWaypointCandidate {
    pub candidate: WaypointCandidate,
    pub interest_score: f64,
    pub novelty_score: f64,
    pub selection_score: f64,
}

/// A continuously traversed leg from the current view to a selected waypoint.
#[derive(Clone, Debug, PartialEq)]
pub struct WaypointSegment {
    start: WaypointCandidate,
    target: WaypointCandidate,
    travel_depth: f64,
    curve: TravelCurve,
    linearized_pan: bool,
    phase_fractions: [f64; 3],
    duration: Duration,
    organic: Option<organic::OrganicSegment>,
}

#[derive(Clone, Debug, PartialEq)]
struct TravelCurve {
    points: Vec<[f64; 2]>,
    path_parameters: Vec<f64>,
    path_points: Vec<[f64; 2]>,
    cumulative_lengths: Vec<f64>,
    length: f64,
    bounds: [f64; 4],
}

/// The sampled view plus the stable segment information needed by renderers.
#[derive(Clone, Debug)]
pub(crate) struct WaypointSample {
    pub waypoint: WaypointCandidate,
    pub segment_index: u64,
    pub segment_progress: f64,
    pub segment_duration: Duration,
    pub segment: WaypointSegment,
}

/// Stateful, deterministic stream of continuous waypoint segments.
pub struct WaypointRoute {
    stream: WaypointCandidateStream,
    curve_rng: SplitMix64,
    refinement_rng: SplitMix64,
    recent: Vec<WaypointCandidate>,
    segment: WaypointSegment,
    segment_index: u64,
    segment_started_at: Duration,
    last_elapsed: Duration,
    mode: AnimationMode,
}

const MAX_RECENT_WAYPOINTS: usize = 8;

impl WaypointSegment {
    pub fn new(start: WaypointCandidate, target: WaypointCandidate) -> Result<Self> {
        validate_segment_waypoints(start, target)?;
        Self::build(
            start,
            target,
            AnimationMode::Deep,
            TravelCurve::straight(start, target),
        )
    }

    fn new_seeded(
        start: WaypointCandidate,
        target: WaypointCandidate,
        mode: AnimationMode,
        rng: &mut SplitMix64,
    ) -> Result<Self> {
        validate_segment_waypoints(start, target)?;
        let estimated_travel_depth = calculate_travel_depth(start, target);
        let estimated_view_width = MandelbrotParams::default().view_width / estimated_travel_depth;
        let curve = TravelCurve::seeded(start, target, estimated_view_width, rng);
        Self::build(start, target, mode, curve)
    }

    fn build(
        start: WaypointCandidate,
        target: WaypointCandidate,
        mode: AnimationMode,
        curve: TravelCurve,
    ) -> Result<Self> {
        if !curve.length.is_finite() {
            anyhow::bail!("waypoint path length must be finite");
        }
        let minimum_endpoint_depth = start.depth.min(target.depth);
        let travel_depth = calculate_travel_depth_for_bounds(
            minimum_endpoint_depth,
            curve.bounds,
            (target.center_real_low - start.center_real_low).abs(),
            (target.center_imaginary_low - start.center_imaginary_low).abs(),
        );
        let zoom_out_effort = if start.depth > travel_depth {
            zoom_effort(travel_depth, start.depth, mode)
        } else {
            0.0
        };
        let center_residual_distance = (target.center_real_low - start.center_real_low)
            .hypot(target.center_imaginary_low - start.center_imaginary_low);
        let pan_effort = (curve.length + center_residual_distance)
            / (MandelbrotParams::default().view_width / travel_depth);
        let zoom_in_effort = if target.depth > travel_depth {
            zoom_effort(travel_depth, target.depth, mode)
        } else {
            0.0
        };
        let total_effort = zoom_out_effort + pan_effort + zoom_in_effort;
        if !total_effort.is_finite() {
            anyhow::bail!("waypoint path effort must be finite");
        }
        let phase_fractions = if total_effort > 0.0 {
            [
                zoom_out_effort / total_effort,
                pan_effort / total_effort,
                zoom_in_effort / total_effort,
            ]
        } else {
            [0.0; 3]
        };
        // Constant effort assigns one reference interval per full-mode
        // log-depth range or one view-width of pan. The app route clock applies
        // the route-speed multiplier uniformly to every segment.
        let duration_seconds = DEFAULT_LOOP_SECONDS * total_effort.max(MIN_ROUTE_EFFORT);
        Ok(Self {
            start,
            target,
            travel_depth,
            curve,
            linearized_pan: mode.is_deep(),
            phase_fractions,
            duration: Duration::from_secs_f64(duration_seconds),
            organic: None,
        })
    }

    fn from_organic(segment: organic::OrganicSegment) -> Result<Self> {
        let mut result = Self::new(segment.start(), segment.target())?;
        result.duration = segment.duration();
        result.organic = Some(segment);
        Ok(result)
    }

    pub(crate) fn is_organic(&self) -> bool {
        self.organic.is_some()
    }

    pub(crate) fn time_fraction_at_progress(&self, progress: f64) -> f64 {
        self.organic.as_ref().map_or(progress, |segment| {
            segment.time_fraction_at_progress(progress)
        })
    }

    pub(crate) fn organic_coverage_progresses(
        &self,
        aspect: f64,
        base_view_width: f64,
        view_margin: f64,
        minimum_count: usize,
        maximum_count: usize,
    ) -> Option<Vec<f64>> {
        self.organic.as_ref()?.coverage_progresses(
            aspect,
            base_view_width,
            view_margin,
            minimum_count,
            maximum_count,
        )
    }

    /// Fly through a seeded curved path. Distant endpoints zoom out to a shared
    /// travel scale, pan through bounded intermediate points, then zoom in.
    /// Phase allocation follows the selected timing mode.
    /// Progress outside 0..=1 clamps to the segment endpoints.
    pub fn sample(&self, progress: f64) -> Result<WaypointCandidate> {
        if !progress.is_finite() {
            anyhow::bail!("waypoint progress must be finite");
        }
        if let Some(segment) = &self.organic {
            return Ok(segment.sample(progress));
        }
        if progress <= 0.0 {
            return Ok(self.start);
        }
        if progress >= 1.0 {
            return Ok(self.target);
        }

        let mut phase_start = 0.0;
        let [zoom_out_fraction, pan_fraction, zoom_in_fraction] = self.phase_fractions;
        if zoom_out_fraction > 0.0 {
            let phase_end = phase_start + zoom_out_fraction;
            if progress <= phase_end {
                let phase_progress = (progress - phase_start) / zoom_out_fraction;
                return Ok(WaypointCandidate {
                    depth: interpolate_depth(self.start.depth, self.travel_depth, phase_progress),
                    ..self.start
                });
            }
            phase_start = phase_end;
        }

        if pan_fraction > 0.0 {
            let phase_end = phase_start + pan_fraction;
            if progress <= phase_end {
                let phase_progress = (progress - phase_start) / pan_fraction;
                let eased = eased_progress(phase_progress);
                let [center_real, center_imaginary] = self.curve.sample(eased, self.linearized_pan);
                return Ok(WaypointCandidate {
                    center_real,
                    center_real_low: interpolate_linear(
                        self.start.center_real_low,
                        self.target.center_real_low,
                        eased,
                    ),
                    center_imaginary,
                    center_imaginary_low: interpolate_linear(
                        self.start.center_imaginary_low,
                        self.target.center_imaginary_low,
                        eased,
                    ),
                    depth: self.travel_depth,
                });
            }
            phase_start = phase_end;
        }

        if zoom_in_fraction > 0.0 {
            let phase_progress = (progress - phase_start) / zoom_in_fraction;
            return Ok(WaypointCandidate {
                depth: interpolate_depth(self.travel_depth, self.target.depth, phase_progress),
                ..self.target
            });
        }

        Ok(self.target)
    }

    /// Progress values that make every keyframe pair safe by construction.
    /// Zoom phases use bounded log-depth steps while keeping the center fixed.
    /// During the fixed-depth pan phase, screen-space path length per pair is
    /// at most 80% of the added keyframe width. Every point on that path is
    /// therefore within 40% of the added width of one endpoint, less than the
    /// 50% half-width margin available on each side.
    pub(crate) fn coverage_safe_keyframe_progresses(
        &self,
        aspect: f64,
        base_view_width: f64,
        view_margin: f64,
        max_log_depth_step: f64,
    ) -> Result<Vec<f64>> {
        if !aspect.is_finite()
            || aspect <= 0.0
            || !base_view_width.is_finite()
            || base_view_width <= 0.0
            || !view_margin.is_finite()
            || view_margin <= 0.0
            || !max_log_depth_step.is_finite()
            || max_log_depth_step <= 0.0
        {
            anyhow::bail!("coverage-safe keyframe bounds must be finite and positive");
        }

        const PAN_COVERAGE_SAFETY: f64 = 0.8;
        let [zoom_out_fraction, pan_fraction, zoom_in_fraction] = self.phase_fractions;
        let mut progresses = vec![0.0];

        if zoom_out_fraction > 0.0 {
            let count = bounded_zoom_steps(self.start.depth, self.travel_depth, max_log_depth_step);
            append_eased_phase_progresses(&mut progresses, 0.0, zoom_out_fraction, count);
        }

        let pan_start = zoom_out_fraction;
        let pan_end = pan_start + pan_fraction;
        if pan_fraction > 0.0 {
            let view_width = base_view_width / self.travel_depth;
            let max_screen_distance = view_width * view_margin * PAN_COVERAGE_SAFETY;
            if !view_width.is_finite()
                || view_width <= 0.0
                || !max_screen_distance.is_finite()
                || max_screen_distance <= 0.0
            {
                anyhow::bail!("coverage-safe pan view width must be finite and positive");
            }
            let low_residual_distance = (self.target.center_real_low - self.start.center_real_low)
                .hypot(
                    (self.target.center_imaginary_low - self.start.center_imaginary_low) / aspect,
                );
            let screen_cumulative = self.curve.screen_cumulative_lengths(aspect);
            let total_screen_distance =
                screen_cumulative.last().copied().unwrap_or(0.0) + low_residual_distance;
            if !total_screen_distance.is_finite() {
                anyhow::bail!("coverage-safe pan distance must be finite");
            }
            let count_f64 = (total_screen_distance / max_screen_distance)
                .ceil()
                .max(1.0);
            if !count_f64.is_finite() || count_f64 >= usize::MAX as f64 {
                anyhow::bail!("coverage-safe pan needs too many keyframes");
            }
            let count = count_f64 as usize;

            for index in 1..=count {
                let eased_progress = if index == count {
                    1.0
                } else {
                    let target_distance = total_screen_distance * index as f64 / count as f64;
                    inverse_pan_distance(
                        target_distance,
                        low_residual_distance,
                        &self.curve.cumulative_lengths,
                        &screen_cumulative,
                        self.curve.length,
                    )
                };
                let local_progress = inverse_eased_progress(eased_progress);
                push_increasing_progress(
                    &mut progresses,
                    pan_start + pan_fraction * local_progress,
                );
            }
        }

        if zoom_in_fraction > 0.0 {
            let count =
                bounded_zoom_steps(self.travel_depth, self.target.depth, max_log_depth_step);
            append_eased_phase_progresses(&mut progresses, pan_end, zoom_in_fraction, count);
        }

        if progresses.last().copied() != Some(1.0) {
            push_increasing_progress(&mut progresses, 1.0);
        }
        if progresses.len() == 1 {
            progresses.push(1.0);
        }
        Ok(progresses)
    }
}

fn bounded_zoom_steps(start_depth: f64, target_depth: f64, max_log_depth_step: f64) -> usize {
    ((target_depth.ln() - start_depth.ln()).abs() / max_log_depth_step)
        .ceil()
        .max(1.0) as usize
}

fn append_eased_phase_progresses(
    progresses: &mut Vec<f64>,
    phase_start: f64,
    phase_fraction: f64,
    count: usize,
) {
    for index in 1..=count {
        let eased_progress = index as f64 / count as f64;
        let local_progress = inverse_eased_progress(eased_progress);
        push_increasing_progress(progresses, phase_start + phase_fraction * local_progress);
    }
}

fn push_increasing_progress(progresses: &mut Vec<f64>, progress: f64) {
    if progresses
        .last()
        .is_none_or(|previous| progress > *previous)
    {
        progresses.push(progress);
    }
}

fn inverse_eased_progress(eased: f64) -> f64 {
    let eased = eased.clamp(0.0, 1.0);
    if eased == 0.0 || eased == 1.0 {
        return eased;
    }
    let mut lower = 0.0;
    let mut upper = 1.0;
    for _ in 0..56 {
        let middle = (lower + upper) * 0.5;
        if eased_progress(middle) < eased {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    (lower + upper) * 0.5
}

fn inverse_pan_distance(
    target_distance: f64,
    low_residual_distance: f64,
    euclidean_cumulative: &[f64],
    screen_cumulative: &[f64],
    curve_length: f64,
) -> f64 {
    let total = screen_cumulative.last().copied().unwrap_or(0.0) + low_residual_distance;
    if target_distance <= 0.0 || total <= 0.0 || curve_length <= 0.0 {
        return (target_distance / total.max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);
    }

    let mut lower = 0.0;
    let mut upper = 1.0;
    for _ in 0..56 {
        let middle = (lower + upper) * 0.5;
        let euclidean_distance = middle * curve_length;
        let screen_distance = screen_distance_at_euclidean_progress(
            euclidean_distance,
            euclidean_cumulative,
            screen_cumulative,
        ) + low_residual_distance * middle;
        if screen_distance < target_distance {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    (lower + upper) * 0.5
}

fn screen_distance_at_euclidean_progress(
    euclidean_distance: f64,
    euclidean_cumulative: &[f64],
    screen_cumulative: &[f64],
) -> f64 {
    if euclidean_cumulative.len() < 2 || screen_cumulative.len() != euclidean_cumulative.len() {
        return 0.0;
    }
    let total_euclidean = euclidean_cumulative.last().copied().unwrap_or(0.0);
    if total_euclidean <= 0.0 {
        return 0.0;
    }
    let cumulative_euclidean = euclidean_distance.clamp(0.0, total_euclidean);
    let upper = euclidean_cumulative
        .partition_point(|distance| *distance < cumulative_euclidean)
        .clamp(1, euclidean_cumulative.len() - 1);
    let start_euclidean = euclidean_cumulative[upper - 1];
    let end_euclidean = euclidean_cumulative[upper];
    let local = if end_euclidean > start_euclidean {
        (cumulative_euclidean - start_euclidean) / (end_euclidean - start_euclidean)
    } else {
        0.0
    };
    screen_cumulative[upper - 1] + (screen_cumulative[upper] - screen_cumulative[upper - 1]) * local
}

fn validate_segment_waypoints(start: WaypointCandidate, target: WaypointCandidate) -> Result<()> {
    for waypoint in [start, target] {
        if !waypoint.center_real.is_finite()
            || !waypoint.center_imaginary.is_finite()
            || !waypoint.depth.is_finite()
            || waypoint.depth < 1.0
        {
            anyhow::bail!(
                "waypoint coordinates and depth must be finite; depth must be at least 1"
            );
        }
    }
    Ok(())
}

fn calculate_travel_depth(start: WaypointCandidate, target: WaypointCandidate) -> f64 {
    let minimum_endpoint_depth = start.depth.min(target.depth);
    let bounds = [
        start.center_real.min(target.center_real),
        start.center_real.max(target.center_real),
        start.center_imaginary.min(target.center_imaginary),
        start.center_imaginary.max(target.center_imaginary),
    ];
    calculate_travel_depth_for_bounds(
        minimum_endpoint_depth,
        bounds,
        (target.center_real_low - start.center_real_low).abs(),
        (target.center_imaginary_low - start.center_imaginary_low).abs(),
    )
}

fn calculate_travel_depth_for_bounds(
    minimum_endpoint_depth: f64,
    bounds: [f64; 4],
    real_residual_span: f64,
    imaginary_residual_span: f64,
) -> f64 {
    let horizontal_span = bounds[1] - bounds[0] + real_residual_span;
    let vertical_span = bounds[3] - bounds[2] + imaginary_residual_span;
    let required_view_width =
        horizontal_span.max(TRANSIT_ASPECT_RATIO * vertical_span) * TRANSIT_VIEW_MARGIN;
    if required_view_width <= 0.0 {
        return minimum_endpoint_depth;
    }

    (MandelbrotParams::default().view_width / required_view_width)
        .clamp(1.0, minimum_endpoint_depth)
}

impl TravelCurve {
    fn straight(start: WaypointCandidate, target: WaypointCandidate) -> Self {
        Self::new(vec![
            [start.center_real, start.center_imaginary],
            [target.center_real, target.center_imaginary],
        ])
    }

    fn seeded(
        start: WaypointCandidate,
        target: WaypointCandidate,
        transit_view_width: f64,
        rng: &mut SplitMix64,
    ) -> Self {
        let start_center = [start.center_real, start.center_imaginary];
        let target_center = [target.center_real, target.center_imaginary];
        let delta = [
            target_center[0] - start_center[0],
            target_center[1] - start_center[1],
        ];
        let distance = delta[0].hypot(delta[1]);
        let maximum_hop = transit_view_width * MAX_HOP_VIEW_WIDTHS;
        if distance == 0.0 || maximum_hop <= 0.0 {
            return Self::straight(start, target);
        }

        let required_sections = (distance / maximum_hop).ceil().max(1.0) as usize;
        if required_sections <= 1 {
            return Self::straight(start, target);
        }

        let extra_sections = (rng.next_unit_f64() * (EXTRA_ROUTE_SECTIONS + 1) as f64) as usize;
        let section_count = (required_sections + extra_sections).clamp(2, MAX_ROUTE_SECTIONS);
        let normal = [-delta[1] / distance, delta[0] / distance];
        let max_deviation =
            (distance * MAX_LATERAL_DEVIATION).min(transit_view_width * MAX_LATERAL_DEVIATION);
        let mut points = Vec::with_capacity(section_count + 1);
        points.push(start_center);

        for section in 1..section_count {
            let progress = section as f64 / section_count as f64;
            let sign = if rng.next_unit_f64() < 0.5 { -1.0 } else { 1.0 };
            let strength = 0.35 + 0.65 * rng.next_unit_f64();
            let offset = sign * strength * max_deviation * (std::f64::consts::PI * progress).sin();
            points.push([
                start_center[0] + delta[0] * progress + normal[0] * offset,
                start_center[1] + delta[1] * progress + normal[1] * offset,
            ]);
        }
        points.push(target_center);
        Self::new(points)
    }

    fn new(points: Vec<[f64; 2]>) -> Self {
        let section_count = points.len() - 1;
        let sample_count = section_count * CURVE_SAMPLES_PER_SECTION;
        let path_parameters: Vec<_> = (0..=sample_count)
            .map(|sample_index| section_count as f64 * sample_index as f64 / sample_count as f64)
            .collect();
        let path_points: Vec<_> = path_parameters
            .iter()
            .map(|&parameter| curve_point(&points, parameter))
            .collect();
        let mut cumulative_lengths = Vec::with_capacity(path_points.len());
        let mut bounds = [
            path_points[0][0],
            path_points[0][0],
            path_points[0][1],
            path_points[0][1],
        ];
        let mut length = 0.0;
        cumulative_lengths.push(0.0);
        for pair in path_points.windows(2) {
            let current = pair[1];
            let previous = pair[0];
            length += (current[0] - previous[0]).hypot(current[1] - previous[1]);
            cumulative_lengths.push(length);
            bounds[0] = bounds[0].min(current[0]);
            bounds[1] = bounds[1].max(current[0]);
            bounds[2] = bounds[2].min(current[1]);
            bounds[3] = bounds[3].max(current[1]);
        }

        Self {
            points,
            path_parameters,
            path_points,
            cumulative_lengths,
            length,
            bounds,
        }
    }

    fn screen_cumulative_lengths(&self, aspect: f64) -> Vec<f64> {
        let mut cumulative = Vec::with_capacity(self.path_points.len());
        cumulative.push(0.0);
        for pair in self.path_points.windows(2) {
            let delta_real = pair[1][0] - pair[0][0];
            let delta_imaginary = (pair[1][1] - pair[0][1]) / aspect;
            cumulative.push(
                cumulative.last().copied().unwrap_or(0.0) + delta_real.hypot(delta_imaginary),
            );
        }
        cumulative
    }

    fn sample(&self, progress: f64, linearized: bool) -> [f64; 2] {
        if progress <= 0.0 {
            return self.path_points[0];
        }
        if progress >= 1.0 {
            return *self.path_points.last().expect("travel curve has endpoints");
        }
        if self.length == 0.0 {
            return self.path_points[0];
        }

        let distance = progress * self.length;
        let upper = self
            .cumulative_lengths
            .partition_point(|cumulative| *cumulative < distance)
            .clamp(1, self.cumulative_lengths.len() - 1);
        let start_distance = self.cumulative_lengths[upper - 1];
        let end_distance = self.cumulative_lengths[upper];
        let local_progress = if end_distance > start_distance {
            (distance - start_distance) / (end_distance - start_distance)
        } else {
            0.0
        };
        if !linearized {
            let start_parameter = self.path_parameters[upper - 1];
            let end_parameter = self.path_parameters[upper];
            return curve_point(
                &self.points,
                start_parameter + (end_parameter - start_parameter) * local_progress,
            );
        }
        let start = self.path_points[upper - 1];
        let end = self.path_points[upper];
        [
            start[0] + (end[0] - start[0]) * local_progress,
            start[1] + (end[1] - start[1]) * local_progress,
        ]
    }
}

fn curve_point(points: &[[f64; 2]], parameter: f64) -> [f64; 2] {
    let section_count = points.len() - 1;
    if section_count == 1 {
        let progress = parameter.clamp(0.0, 1.0);
        return [
            points[0][0] + (points[1][0] - points[0][0]) * progress,
            points[0][1] + (points[1][1] - points[0][1]) * progress,
        ];
    }

    let parameter = parameter.clamp(0.0, section_count as f64);
    let section = (parameter.floor() as usize).min(section_count - 1);
    let progress = parameter - section as f64;
    let p0 = points[section.saturating_sub(1)];
    let p1 = points[section];
    let p2 = points[section + 1];
    let p3 = points[(section + 2).min(section_count)];
    let coordinate = |axis: usize| {
        let progress_squared = progress * progress;
        let progress_cubed = progress_squared * progress;
        0.5 * (2.0 * p1[axis]
            + (-p0[axis] + p2[axis]) * progress
            + (2.0 * p0[axis] - 5.0 * p1[axis] + 4.0 * p2[axis] - p3[axis]) * progress_squared
            + (-p0[axis] + 3.0 * p1[axis] - 3.0 * p2[axis] + p3[axis]) * progress_cubed)
    };
    [coordinate(0), coordinate(1)]
}

fn eased_progress(progress: f64) -> f64 {
    let progress = progress.clamp(0.0, 1.0);
    progress * progress * (3.0 - 2.0 * progress)
}

fn interpolate_depth(start: f64, target: f64, progress: f64) -> f64 {
    let progress = eased_progress(progress);
    (start.ln() + (target.ln() - start.ln()) * progress).exp()
}

fn interpolate_linear(start: f64, target: f64, progress: f64) -> f64 {
    start + (target - start) * progress
}

fn zoom_effort(start_depth: f64, target_depth: f64, mode: AnimationMode) -> f64 {
    let lower_log_depth = start_depth.min(target_depth).ln();
    let upper_log_depth = start_depth.max(target_depth).ln();
    let depth_range = upper_log_depth - lower_log_depth;
    if depth_range <= 0.0 {
        return 0.0;
    }

    depth_range / mode.max_depth().ln()
}

impl WaypointRoute {
    pub fn new(seed: u64, mode: AnimationMode, start: WaypointCandidate) -> Result<Self> {
        if start.depth > mode.max_depth() {
            anyhow::bail!("starting waypoint depth exceeds the selected traversal range");
        }
        let mut stream = WaypointCandidateStream::new(seed, mode);
        let mut curve_rng = SplitMix64::new(seed ^ CURVE_RNG_SALT);
        let mut refinement_rng = SplitMix64::new(seed ^ DEEP_REFINEMENT_RNG_SALT);
        let recent = vec![start];
        let coarse_target = stream.next_interesting_candidate(&recent)?.candidate;
        let target = refine_deep_target(coarse_target, mode, &mut refinement_rng)?;
        let segment = WaypointSegment::new_seeded(start, target, mode, &mut curve_rng)?;
        Ok(Self {
            stream,
            curve_rng,
            refinement_rng,
            recent,
            segment,
            segment_index: 0,
            segment_started_at: Duration::ZERO,
            last_elapsed: Duration::ZERO,
            mode,
        })
    }

    /// Sample the route using virtual route time; skipped legs are still
    /// advanced in seed order.
    pub fn sample(&mut self, elapsed: Duration) -> Result<WaypointCandidate> {
        Ok(self.sample_context(elapsed)?.waypoint)
    }

    /// Sample the route and retain the active segment for cache construction.
    /// This does not consume RNG or alter segment boundaries beyond the normal
    /// virtual-time advance that direct rendering also performs.
    pub(crate) fn sample_context(&mut self, elapsed: Duration) -> Result<WaypointSample> {
        if elapsed < self.last_elapsed {
            anyhow::bail!("waypoint route time must be monotonic");
        }
        self.last_elapsed = elapsed;
        let cycle = elapsed.as_secs_f64() / DEFAULT_LOOP_SECONDS;
        if !cycle.is_finite() || cycle >= u64::MAX as f64 {
            anyhow::bail!("waypoint route elapsed time is too large");
        }
        loop {
            let next_boundary = self
                .segment_started_at
                .checked_add(self.segment.duration)
                .ok_or_else(|| anyhow::anyhow!("waypoint route duration overflowed"))?;
            if elapsed < next_boundary {
                break;
            }
            self.advance_segment(next_boundary)?;
        }
        let segment_elapsed = elapsed.saturating_sub(self.segment_started_at);
        let progress = segment_elapsed.as_secs_f64() / self.segment.duration.as_secs_f64();
        Ok(WaypointSample {
            waypoint: self.segment.sample(progress)?,
            segment_index: self.segment_index,
            segment_progress: progress,
            segment_duration: self.segment.duration,
            segment: self.segment.clone(),
        })
    }

    fn advance_segment(&mut self, started_at: Duration) -> Result<()> {
        let start = self.segment.target;
        self.recent.push(start);
        if self.recent.len() > MAX_RECENT_WAYPOINTS {
            self.recent.remove(0);
        }
        let coarse_target = self
            .stream
            .next_interesting_candidate(&self.recent)?
            .candidate;
        let target = refine_deep_target(coarse_target, self.mode, &mut self.refinement_rng)?;
        if target.depth > self.mode.max_depth() {
            anyhow::bail!("generated waypoint exceeds the selected traversal range");
        }
        let segment = WaypointSegment::new_seeded(start, target, self.mode, &mut self.curve_rng)?;
        let segment_index = self
            .segment_index
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("waypoint segment index overflowed"))?;
        self.segment = segment;
        self.segment_index = segment_index;
        self.segment_started_at = started_at;
        Ok(())
    }
}

#[cfg(feature = "cpu-deep-zoom-prototype")]
fn refine_deep_target(
    candidate: WaypointCandidate,
    mode: AnimationMode,
    rng: &mut SplitMix64,
) -> Result<WaypointCandidate> {
    if mode != AnimationMode::Deep || candidate.depth <= MAX_F64_DEPTH {
        return Ok(candidate);
    }

    let interest_map = candidate.interest_map()?;
    let boundary_pairs = interest_map.boundary_pairs();
    let local_interest = interest_map.boundary_pair_interest_scores();
    refine_deep_target_from_pairs(candidate, &boundary_pairs, &local_interest, rng)
}

#[cfg(feature = "cpu-deep-zoom-prototype")]
fn refine_deep_target_from_pairs(
    mut candidate: WaypointCandidate,
    boundary_pairs: &[[[f64; 2]; 2]],
    local_interest: &[f64],
    rng: &mut SplitMix64,
) -> Result<WaypointCandidate> {
    if boundary_pairs.is_empty() {
        candidate.depth = MAX_F64_DEPTH;
        return Ok(candidate);
    }
    if local_interest.len() != boundary_pairs.len() {
        anyhow::bail!("boundary bracket scores must match the candidate brackets");
    }

    let requested_params = candidate.to_params(MandelbrotParams::default(), 0.0)?;
    let requested_iterations = requested_params.max_iterations;
    let start_index = (rng.next_unit_f64() * boundary_pairs.len() as f64) as usize;
    let attempt_count = boundary_pairs.len().min(MAX_DEEP_BOUNDARY_BRACKET_ATTEMPTS);
    let mut attempt_indices = (0..boundary_pairs.len())
        .map(|offset| (start_index + offset) % boundary_pairs.len())
        .collect::<Vec<_>>();
    // Stable ordering preserves the seed-rotated order for equal local scores.
    attempt_indices.sort_by(|left, right| local_interest[*right].total_cmp(&local_interest[*left]));
    attempt_indices.truncate(attempt_count);
    let mut deepest_validated = None;
    for pair_index in attempt_indices {
        let Some(validated_iterations) = crate::perturbation::deepest_boundary_iterations(
            boundary_pairs[pair_index],
            requested_iterations,
        )?
        else {
            continue;
        };
        if deepest_validated
            .is_none_or(|(_, deepest_iterations)| validated_iterations > deepest_iterations)
        {
            deepest_validated = Some((pair_index, validated_iterations));
        }
        if validated_iterations == requested_iterations {
            break;
        }
    }

    let Some((pair_index, validated_iterations)) = deepest_validated else {
        // The coarse scout is the deepest view we can stand behind when none of
        // its bounded high-precision brackets validates.
        candidate.depth = MAX_F64_DEPTH;
        return Ok(candidate);
    };
    if validated_iterations < requested_iterations {
        let Some(fallback_depth) = depth_for_max_iterations(validated_iterations) else {
            candidate.depth = MAX_F64_DEPTH;
            return Ok(candidate);
        };
        candidate.depth = fallback_depth.min(candidate.depth);
    }

    let params = candidate.to_params(MandelbrotParams::default(), 0.0)?;
    if params.max_iterations != validated_iterations {
        candidate.depth = MAX_F64_DEPTH;
        return Ok(candidate);
    }
    let pair = boundary_pairs[pair_index];
    let Some([real_high, real_low, imaginary_high, imaginary_low]) =
        crate::perturbation::refine_boundary_pair(
            pair[0],
            pair[1],
            validated_iterations,
            boundary_refinement_steps(
                pair,
                params.view_width / DEEP_CENTER_TOLERANCE_VIEW_DENOMINATOR,
            ),
        )?
    else {
        candidate.depth = MAX_F64_DEPTH;
        return Ok(candidate);
    };
    candidate.center_real = real_high;
    candidate.center_real_low = real_low;
    candidate.center_imaginary = imaginary_high;
    candidate.center_imaginary_low = imaginary_low;
    Ok(candidate)
}

#[cfg(not(feature = "cpu-deep-zoom-prototype"))]
fn refine_deep_target(
    candidate: WaypointCandidate,
    _mode: AnimationMode,
    _rng: &mut SplitMix64,
) -> Result<WaypointCandidate> {
    Ok(candidate)
}

#[cfg(feature = "cpu-deep-zoom-prototype")]
fn boundary_refinement_steps(pair: [[f64; 2]; 2], center_tolerance: f64) -> u32 {
    let interval = (pair[0][0] - pair[1][0]).hypot(pair[0][1] - pair[1][1]);
    if !interval.is_finite() || interval <= center_tolerance {
        return 1;
    }
    (interval / center_tolerance)
        .log2()
        .ceil()
        .clamp(1.0, f64::from(MAX_DEEP_BOUNDARY_REFINEMENT_STEPS)) as u32
}

#[cfg(feature = "cpu-deep-zoom-prototype")]
fn depth_for_max_iterations(max_iterations: u32) -> Option<f64> {
    let base_iterations = MandelbrotParams::default().max_iterations;
    let extra_iterations = max_iterations.checked_sub(base_iterations)?;
    // Stay just below the next rounded iteration budget to use the deepest
    // depth that still maps to this validated limit.
    let log_depth = (f64::from(extra_iterations) + 0.5 - 1.0e-6) / 32.0;
    Some(
        2.0_f64
            .powf(log_depth)
            .min(crate::animation::MAX_DEEP_DEPTH),
    )
}

impl WaypointCandidate {
    pub fn to_params(self, base: MandelbrotParams, palette_phase: f64) -> Result<MandelbrotParams> {
        self.to_params_for_mode(base, palette_phase, AnimationMode::Shallow)
    }

    pub fn to_params_for_mode(
        self,
        base: MandelbrotParams,
        palette_phase: f64,
        mode: AnimationMode,
    ) -> Result<MandelbrotParams> {
        if !self.center_real.is_finite()
            || !self.center_imaginary.is_finite()
            || !self.depth.is_finite()
            || self.depth < 1.0
            || !palette_phase.is_finite()
        {
            anyhow::bail!("waypoint parameters must be finite and depth must be at least 1");
        }
        Ok(MandelbrotParams {
            center_real: self.center_real,
            center_real_low: self.center_real_low,
            center_imaginary: self.center_imaginary,
            center_imaginary_low: self.center_imaginary_low,
            view_width: base.view_width / self.depth,
            max_iterations: iteration_budget_for_depth(base.max_iterations, self.depth, mode),
            palette_phase,
            ..base
        })
    }

    /// Score local boundary density and escape-time variation. Deep candidates
    /// are scored at a shallow scout depth, where f64 coordinates remain useful.
    pub fn interest_score(self) -> Result<f64> {
        Ok(self.interest_map()?.interest_score())
    }

    fn interest_map(self) -> Result<EscapeMap> {
        let scout_depth = self.depth.min(MAX_F64_DEPTH);
        let default = MandelbrotParams::default();
        let params = MandelbrotParams {
            center_real: self.center_real,
            center_real_low: self.center_real_low,
            center_imaginary: self.center_imaginary,
            center_imaginary_low: self.center_imaginary_low,
            view_width: default.view_width / scout_depth,
            max_iterations: default
                .max_iterations
                .saturating_add((32.0 * scout_depth.log2()).round() as u32),
            ..default
        };
        EscapeMap::generate(INTEREST_PREVIEW_WIDTH, INTEREST_PREVIEW_HEIGHT, params)
    }

    /// Penalize destinations that overlap recent scout views, while allowing a
    /// deliberate revisit when the target depth differs by at least 2x.
    pub fn novelty_score(self, recent: &[Self]) -> f64 {
        if recent.is_empty() {
            return 1.0;
        }
        let scout_width = scout_view_width(self.depth);
        recent
            .iter()
            .map(|previous| {
                let separation = 0.5 * scout_width.max(scout_view_width(previous.depth));
                let center_distance = (self.center_real - previous.center_real
                    + self.center_real_low
                    - previous.center_real_low)
                    .hypot(
                        self.center_imaginary - previous.center_imaginary
                            + self.center_imaginary_low
                            - previous.center_imaginary_low,
                    );
                let spatial_novelty = (center_distance / separation).clamp(0.0, 1.0);
                let depth_novelty = ((self.depth / previous.depth).ln().abs()
                    / std::f64::consts::LN_2)
                    .clamp(0.0, 1.0);
                spatial_novelty.max(depth_novelty)
            })
            .fold(1.0, f64::min)
    }
}

fn scout_view_width(depth: f64) -> f64 {
    MandelbrotParams::default().view_width / depth.min(MAX_F64_DEPTH)
}

/// Stable stream of bounded center/depth candidates; visual scoring is separate.
pub struct WaypointCandidateStream {
    rng: SplitMix64,
    mode: AnimationMode,
}

impl WaypointCandidateStream {
    pub fn new(seed: u64, mode: AnimationMode) -> Self {
        Self {
            rng: SplitMix64::new(seed),
            mode,
        }
    }

    pub fn next_candidate(&mut self) -> WaypointCandidate {
        let depth = self.sample_depth();
        self.candidate_at_depth(depth)
    }

    /// Choose the most interesting and novel point from a fixed batch while sampling
    /// one depth per waypoint, preserving the log-uniform depth distribution.
    pub fn next_interesting_candidate(
        &mut self,
        recent: &[WaypointCandidate],
    ) -> Result<ScoredWaypointCandidate> {
        let depth = self.sample_depth();
        self.next_interesting_candidate_at_depth(recent, depth)
    }

    /// Retain the same bounded interest/novelty search for a route-supplied depth.
    fn next_interesting_candidate_at_depth(
        &mut self,
        recent: &[WaypointCandidate],
        depth: f64,
    ) -> Result<ScoredWaypointCandidate> {
        self.ranked_interesting_candidates_at_depth(recent, depth)?
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("waypoint candidate batch must not be empty"))
    }

    /// Keep a deterministic ranking from the same fixed-size scoring batch so
    /// deep refinement can try another candidate without expanding its budget.
    fn ranked_interesting_candidates_at_depth(
        &mut self,
        recent: &[WaypointCandidate],
        depth: f64,
    ) -> Result<Vec<ScoredWaypointCandidate>> {
        if !depth.is_finite() || !(1.0..=self.mode.max_depth()).contains(&depth) {
            anyhow::bail!("waypoint candidate depth exceeds the selected traversal range");
        }
        self.rank_candidate_batch(recent, |stream| stream.candidate_at_depth(depth))
    }

    fn rank_candidate_batch(
        &mut self,
        recent: &[WaypointCandidate],
        mut next_candidate: impl FnMut(&mut Self) -> WaypointCandidate,
    ) -> Result<Vec<ScoredWaypointCandidate>> {
        let mut candidates = Vec::with_capacity(INTEREST_CANDIDATES_PER_WAYPOINT);
        for _ in 0..INTEREST_CANDIDATES_PER_WAYPOINT {
            let candidate = next_candidate(self);
            let interest_score = candidate.interest_score()?;
            let novelty_score = candidate.novelty_score(recent);
            let selection_score = interest_score * novelty_score;
            candidates.push(ScoredWaypointCandidate {
                candidate,
                interest_score,
                novelty_score,
                selection_score,
            });
        }
        // Stable ordering retains the original first-candidate tie break.
        candidates.sort_by(|left, right| right.selection_score.total_cmp(&left.selection_score));
        Ok(candidates)
    }

    fn sample_depth(&mut self) -> f64 {
        (self.rng.next_unit_f64() * self.mode.max_depth().ln()).exp()
    }

    fn candidate_at_depth(&mut self, depth: f64) -> WaypointCandidate {
        WaypointCandidate {
            center_real: REAL_MIN + self.rng.next_unit_f64() * (REAL_MAX - REAL_MIN),
            center_real_low: 0.0,
            center_imaginary: IMAGINARY_MIN
                + self.rng.next_unit_f64() * (IMAGINARY_MAX - IMAGINARY_MIN),
            center_imaginary_low: 0.0,
            depth,
        }
    }
}

/// SplitMix64 v1, used for repeatable waypoint generation.
///
/// Keep this algorithm stable within a path-generator version so a seed maps to
/// the same sequence regardless of frame timing or rendering backend.
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn next_unit_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use crate::animation::AnimationMode;

    use super::{
        IMAGINARY_MAX, IMAGINARY_MIN, MAX_LATERAL_DEVIATION, MAX_ROUTE_SECTIONS, REAL_MAX,
        REAL_MIN, SplitMix64, WaypointCandidate, WaypointCandidateStream, WaypointRoute,
        WaypointSegment,
    };
    #[cfg(feature = "cpu-deep-zoom-prototype")]
    use super::{
        MAX_DEEP_BOUNDARY_BRACKET_ATTEMPTS, MAX_F64_DEPTH, depth_for_max_iterations,
        refine_deep_target, refine_deep_target_from_pairs,
    };
    use crate::mandelbrot::MandelbrotParams;

    #[test]
    fn splitmix64_v1_matches_its_reference_vector() {
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(rng.next_u64(), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(rng.next_u64(), 0x06c4_5d18_8009_454f);
    }

    #[test]
    fn equal_seeds_produce_equal_sequences_and_different_seeds_do_not() {
        let mut first = SplitMix64::new(42);
        let mut repeated = SplitMix64::new(42);
        let mut different = SplitMix64::new(43);
        for _ in 0..32 {
            let value = first.next_u64();
            assert_eq!(value, repeated.next_u64());
            assert_ne!(value, different.next_u64());
        }
    }

    #[test]
    fn candidate_stream_is_repeatable_and_mode_bounded() {
        use crate::animation::{AnimationMode, MAX_DEEP_DEPTH, MAX_SHALLOW_DEPTH};

        for (mode, max_depth) in [
            (AnimationMode::Shallow, MAX_SHALLOW_DEPTH),
            (AnimationMode::Deep, MAX_DEEP_DEPTH),
        ] {
            let mut first = WaypointCandidateStream::new(7, mode);
            let mut repeated = WaypointCandidateStream::new(7, mode);
            let mut changed_seed = WaypointCandidateStream::new(8, mode);
            let mut logarithmic_depth_sum = 0.0;
            let sample_count = 1024;

            for _ in 0..sample_count {
                let candidate = first.next_candidate();
                assert_eq!(candidate, repeated.next_candidate());
                assert_ne!(candidate, changed_seed.next_candidate());
                assert!((REAL_MIN..=REAL_MAX).contains(&candidate.center_real));
                assert!((IMAGINARY_MIN..=IMAGINARY_MAX).contains(&candidate.center_imaginary));
                assert!((1.0..=max_depth).contains(&candidate.depth));
                logarithmic_depth_sum += candidate.depth.ln();
            }

            let mean_log_depth = logarithmic_depth_sum / sample_count as f64;
            assert!(
                (mean_log_depth - max_depth.ln() * 0.5).abs() < max_depth.ln() * 0.02,
                "log-depth mean {mean_log_depth} differs from expected {} for {mode:?}",
                max_depth.ln() * 0.5
            );
        }
    }

    #[test]
    fn interest_search_accepts_supplied_depth_without_changing_existing_sequence() {
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        for mode in [AnimationMode::Shallow, AnimationMode::Deep] {
            let mut original = WaypointCandidateStream::new(42, mode);
            let mut explicit = WaypointCandidateStream::new(42, mode);
            let depth = explicit.sample_depth();
            assert_eq!(
                original.next_interesting_candidate(&[start]).unwrap(),
                explicit
                    .next_interesting_candidate_at_depth(&[start], depth)
                    .unwrap()
            );
            assert_eq!(original.next_candidate(), explicit.next_candidate());

            let chosen = explicit
                .next_interesting_candidate_at_depth(&[start], 2.0)
                .unwrap();
            assert_eq!(chosen.candidate.depth, 2.0);
            assert!(
                explicit
                    .next_interesting_candidate_at_depth(&[start], mode.max_depth() * 2.0)
                    .is_err()
            );
        }
    }

    #[test]
    fn ranked_candidates_preserve_the_original_fixed_budget_and_tie_break() {
        use super::{INTEREST_CANDIDATES_PER_WAYPOINT, ScoredWaypointCandidate};

        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        for seed in [1, 42, 0x5eed] {
            let mut reference = WaypointCandidateStream::new(seed, AnimationMode::Shallow);
            let mut ranked = WaypointCandidateStream::new(seed, AnimationMode::Shallow);
            let depth = reference.sample_depth();
            assert_eq!(depth, ranked.sample_depth());
            let mut best: Option<ScoredWaypointCandidate> = None;
            for _ in 0..INTEREST_CANDIDATES_PER_WAYPOINT {
                let candidate = reference.candidate_at_depth(depth);
                let interest_score = candidate.interest_score().unwrap();
                let novelty_score = candidate.novelty_score(&[start]);
                let selection_score = interest_score * novelty_score;
                if best.is_none_or(|value| selection_score > value.selection_score) {
                    best = Some(ScoredWaypointCandidate {
                        candidate,
                        interest_score,
                        novelty_score,
                        selection_score,
                    });
                }
            }
            let candidates = ranked
                .ranked_interesting_candidates_at_depth(&[start], depth)
                .unwrap();
            assert_eq!(candidates.len(), INTEREST_CANDIDATES_PER_WAYPOINT);
            assert_eq!(Some(candidates[0]), best);
            assert!(
                candidates
                    .windows(2)
                    .all(|pair| { pair[0].selection_score >= pair[1].selection_score })
            );
            assert_eq!(reference.next_candidate(), ranked.next_candidate());
        }
    }

    #[test]
    fn interest_score_rejects_smooth_views_and_rewards_boundaries() {
        let smooth = WaypointCandidate {
            center_real: 0.0,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            depth: 32.0,
        };
        let detailed = WaypointCandidate {
            center_real: -0.743_643_887_037_151,
            center_real_low: 0.0,
            center_imaginary: 0.131_825_904_205_33,
            center_imaginary_low: 0.0,
            depth: 32.0,
        };
        let smooth_score = smooth.interest_score().unwrap();
        let detailed_score = detailed.interest_score().unwrap();
        assert_eq!(smooth_score, 0.0);
        assert!(detailed_score > smooth_score);
        assert!((0.0..=1.0).contains(&detailed_score));
    }

    #[test]
    fn waypoint_conversion_builds_the_requested_absolute_view() {
        let base = MandelbrotParams::default();
        let waypoint = WaypointCandidate {
            center_real: -0.743_643_887_037_151,
            center_real_low: 1.0e-20,
            center_imaginary: 0.131_825_904_205_33,
            center_imaginary_low: -2.0e-20,
            depth: 32.0,
        };
        let params = waypoint.to_params(base, 0.2).unwrap();

        assert_eq!(params.center_real, waypoint.center_real);
        assert_eq!(params.center_real_low, waypoint.center_real_low);
        assert_eq!(params.center_imaginary, waypoint.center_imaginary);
        assert_eq!(params.center_imaginary_low, waypoint.center_imaginary_low);
        assert!((params.view_width - base.view_width / waypoint.depth).abs() < 1e-12);
        assert_eq!(params.palette_phase, 0.2);
        assert_eq!(
            params.max_iterations,
            base.max_iterations + (32.0 * waypoint.depth.log2()).round() as u32
        );
    }

    #[test]
    fn deep_waypoint_conversion_uses_the_full_iteration_budget() {
        let candidate = WaypointCandidate {
            center_real: -0.75,
            center_imaginary: 0.1,
            depth: 1.0e10,
            ..WaypointCandidate::default()
        };
        let base = MandelbrotParams::default();
        let shallow = candidate.to_params(base, 0.0).unwrap();
        let deep = candidate
            .to_params_for_mode(base, 0.0, AnimationMode::Deep)
            .unwrap();

        assert_eq!(deep.view_width, shallow.view_width);
        assert_eq!(deep.max_iterations, shallow.max_iterations);
    }

    #[test]
    fn interesting_candidate_selection_is_repeatable() {
        let mut first = WaypointCandidateStream::new(0x5eed, AnimationMode::Deep);
        let mut repeated = WaypointCandidateStream::new(0x5eed, AnimationMode::Deep);
        let selected = first.next_interesting_candidate(&[]).unwrap();
        assert_eq!(selected, repeated.next_interesting_candidate(&[]).unwrap());
        assert!(selected.interest_score > 0.0);
    }

    #[test]
    fn novelty_penalizes_nearby_repeats_but_allows_a_deeper_return() {
        let previous = WaypointCandidate {
            center_real: -0.75,
            center_real_low: 0.0,
            center_imaginary: 0.1,
            center_imaginary_low: 0.0,
            depth: 32.0,
        };
        let nearby = WaypointCandidate {
            center_real: -0.75,
            center_real_low: 0.0,
            center_imaginary: 0.1,
            center_imaginary_low: 0.0,
            depth: 32.0,
        };
        let deeper = WaypointCandidate {
            depth: 64.0,
            ..nearby
        };
        let distant = WaypointCandidate {
            center_real: 0.5,
            center_real_low: 0.0,
            center_imaginary: -1.0,
            center_imaginary_low: 0.0,
            depth: 32.0,
        };

        assert_eq!(nearby.novelty_score(&[previous]), 0.0);
        assert_eq!(deeper.novelty_score(&[previous]), 1.0);
        assert_eq!(distant.novelty_score(&[previous]), 1.0);
        assert_eq!(nearby.novelty_score(&[]), 1.0);
    }

    #[test]
    fn novelty_guides_candidate_selection_away_from_a_recent_exact_target() {
        let mut baseline = WaypointCandidateStream::new(0x5eed, AnimationMode::Deep);
        let selected = baseline.next_interesting_candidate(&[]).unwrap();
        let mut replay = WaypointCandidateStream::new(0x5eed, AnimationMode::Deep);
        let novel = replay
            .next_interesting_candidate(&[selected.candidate])
            .unwrap();

        assert_ne!(novel.candidate, selected.candidate);
        assert!(novel.novelty_score > 0.0);
    }

    #[test]
    fn novelty_is_repeatable_across_a_long_seeded_sequence() {
        fn seeded_route(seed: u64) -> Vec<WaypointCandidate> {
            let mut stream = WaypointCandidateStream::new(seed, AnimationMode::Shallow);
            let mut recent = Vec::new();
            let mut route = Vec::new();
            for _ in 0..64 {
                let selected = stream.next_interesting_candidate(&recent).unwrap();
                assert!(selected.novelty_score > 0.0);
                assert_eq!(
                    selected.selection_score,
                    selected.interest_score * selected.novelty_score
                );
                route.push(selected.candidate);
                recent.push(selected.candidate);
                if recent.len() > 8 {
                    recent.remove(0);
                }
            }
            route
        }

        assert_eq!(seeded_route(1234), seeded_route(1234));
        assert_ne!(seeded_route(1234), seeded_route(5678));
    }

    #[test]
    fn same_center_segment_interpolates_continuously_in_log_depth() {
        let start = WaypointCandidate {
            center_real: -0.5,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            depth: 1.0,
        };
        let middle = WaypointCandidate {
            center_real: -0.5,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            depth: 10.0,
        };
        let target = WaypointCandidate {
            center_real: -0.5,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            depth: 100.0,
        };
        let segment = WaypointSegment::new(start, target).unwrap();

        assert_eq!(segment.sample(0.0).unwrap(), start);
        assert_eq!(segment.sample(1.0).unwrap(), target);
        assert_eq!(segment.sample(-1.0).unwrap(), start);
        assert_eq!(segment.sample(2.0).unwrap(), target);
        let midpoint = segment.sample(0.5).unwrap();
        assert_eq!(midpoint.center_real, start.center_real);
        assert_eq!(midpoint.center_imaginary, start.center_imaginary);
        assert!((midpoint.depth - 10.0).abs() < 1e-12);

        let first = WaypointSegment::new(start, middle).unwrap();
        let second = WaypointSegment::new(middle, target).unwrap();
        assert_eq!(first.sample(1.0).unwrap(), second.sample(0.0).unwrap());
        assert!(segment.sample(f64::NAN).is_err());
        assert!(
            WaypointSegment::new(
                start,
                WaypointCandidate {
                    depth: 0.5,
                    ..target
                }
            )
            .is_err()
        );
    }

    #[test]
    fn distant_segment_zooms_out_before_panning_and_zooming_in() {
        let start = WaypointCandidate {
            center_real: -0.5,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            depth: 1.0e3,
        };
        let target = WaypointCandidate {
            center_real: 0.5,
            center_real_low: 0.0,
            center_imaginary: 0.5,
            center_imaginary_low: 0.0,
            depth: 1.0e6,
        };
        let segment = WaypointSegment::new(start, target).unwrap();
        let required_width = (target.center_real - start.center_real)
            .abs()
            .max(4.0 * (target.center_imaginary - start.center_imaginary).abs())
            * 1.25;

        assert!(segment.travel_depth >= 1.0);
        assert!(segment.travel_depth <= start.depth.min(target.depth));
        assert!(MandelbrotParams::default().view_width / segment.travel_depth >= required_width);
        let [zoom_out_fraction, pan_fraction, zoom_in_fraction] = segment.phase_fractions;
        assert!(zoom_out_fraction > 0.0);
        assert!(pan_fraction > 0.0);
        assert!(zoom_in_fraction > 0.0);

        let travel_start = segment.sample(zoom_out_fraction).unwrap();
        assert_eq!(travel_start.center_real, start.center_real);
        assert_eq!(travel_start.center_imaginary, start.center_imaginary);
        assert!((travel_start.depth - segment.travel_depth).abs() < 1e-12);

        let pan_midpoint = segment
            .sample(zoom_out_fraction + pan_fraction * 0.5)
            .unwrap();
        assert!((pan_midpoint.center_real - 0.0).abs() < 1e-12);
        assert!((pan_midpoint.center_imaginary - 0.25).abs() < 1e-12);
        assert!((pan_midpoint.depth - segment.travel_depth).abs() < 1e-12);

        let pan_end = zoom_out_fraction + pan_fraction;
        let travel_end = segment.sample(pan_end).unwrap();
        assert_eq!(travel_end.center_real, target.center_real);
        assert_eq!(travel_end.center_imaginary, target.center_imaginary);
        assert!((travel_end.depth - segment.travel_depth).abs() < 1e-12);
        let zoom_in_midpoint = segment.sample(pan_end + zoom_in_fraction * 0.5).unwrap();
        assert_eq!(zoom_in_midpoint.center_real, target.center_real);
        assert_eq!(zoom_in_midpoint.center_imaginary, target.center_imaginary);
        assert!(zoom_in_midpoint.depth > segment.travel_depth);

        for boundary in [zoom_out_fraction, pan_end] {
            let before = segment.sample(boundary - 1e-6).unwrap();
            let at = segment.sample(boundary).unwrap();
            let after = segment.sample(boundary + 1e-6).unwrap();
            assert!((before.center_real - at.center_real).abs() < 1e-8);
            assert!((after.center_real - at.center_real).abs() < 1e-8);
            assert!((before.depth - at.depth).abs() < 1e-8);
            assert!((after.depth - at.depth).abs() < 1e-8);
        }
    }

    #[test]
    fn seeded_distant_segment_has_a_bounded_curved_route_and_longer_duration() {
        let start = WaypointCandidate {
            center_real: -2.0,
            center_real_low: 0.0,
            center_imaginary: -1.2,
            center_imaginary_low: 0.0,
            depth: 1.0e3,
        };
        let target = WaypointCandidate {
            center_real: 1.0,
            center_real_low: 0.0,
            center_imaginary: 1.2,
            center_imaginary_low: 0.0,
            depth: 1.0e6,
        };
        let direct = WaypointSegment::new(start, target).unwrap();
        let mut first_rng = SplitMix64::new(0x5eed);
        let mut replay_rng = SplitMix64::new(0x5eed);
        let mut changed_rng = SplitMix64::new(0x5eee);
        let curved =
            WaypointSegment::new_seeded(start, target, AnimationMode::Deep, &mut first_rng)
                .unwrap();
        let replay =
            WaypointSegment::new_seeded(start, target, AnimationMode::Deep, &mut replay_rng)
                .unwrap();
        let changed =
            WaypointSegment::new_seeded(start, target, AnimationMode::Deep, &mut changed_rng)
                .unwrap();

        assert_eq!(curved, replay);
        assert_ne!(curved.curve.points, changed.curve.points);
        assert!(curved.curve.points.len() > 2);
        assert!(curved.curve.points.len() <= MAX_ROUTE_SECTIONS + 1);
        assert!(curved.curve.length > direct.curve.length);
        assert!(curved.duration > direct.duration);
        assert!(curved.duration > Duration::from_secs(30));
        let interior = curved.curve.points[1];
        let departure = [
            interior[0] - start.center_real,
            interior[1] - start.center_imaginary,
        ];
        let whole_leg = [
            target.center_real - start.center_real,
            target.center_imaginary - start.center_imaginary,
        ];
        assert!((departure[0] * whole_leg[1] - departure[1] * whole_leg[0]).abs() > 1e-6);
        let corridor_margin = whole_leg[0].hypot(whole_leg[1]) * MAX_LATERAL_DEVIATION;
        assert!(curved.curve.points.iter().all(|point| {
            (start.center_real.min(target.center_real) - corridor_margin
                ..=start.center_real.max(target.center_real) + corridor_margin)
                .contains(&point[0])
                && (start.center_imaginary.min(target.center_imaginary) - corridor_margin
                    ..=start.center_imaginary.max(target.center_imaginary) + corridor_margin)
                    .contains(&point[1])
        }));
    }

    #[test]
    fn coverage_safe_progresses_bound_each_deep_pan_pair() {
        let start = WaypointCandidate {
            center_real: -2.0,
            center_imaginary: -1.2,
            depth: 1.0e3,
            ..WaypointCandidate::default()
        };
        let target = WaypointCandidate {
            center_real: 1.0,
            center_imaginary: 1.2,
            depth: 1.0e6,
            center_real_low: 2.0e-15,
            center_imaginary_low: -1.0e-15,
        };
        let mut rng = SplitMix64::new(0x5eed);
        let segment =
            WaypointSegment::new_seeded(start, target, AnimationMode::Deep, &mut rng).unwrap();
        assert!(segment.linearized_pan);

        let [zoom_out_fraction, pan_fraction, _] = segment.phase_fractions;
        assert!(pan_fraction > 0.0);
        let pan_end = zoom_out_fraction + pan_fraction;
        let view_width = MandelbrotParams::default().view_width / segment.travel_depth;
        let maximum_path_step = view_width * 0.08 * 0.8;

        for aspect in [0.5625, 1.0, 1.777_777_777_777_777_7] {
            let progresses = segment
                .coverage_safe_keyframe_progresses(aspect, 3.5, 0.08, std::f64::consts::LN_2)
                .unwrap();
            let screen_cumulative = segment.curve.screen_cumulative_lengths(aspect);
            let low_distance = (target.center_real_low - start.center_real_low)
                .hypot((target.center_imaginary_low - start.center_imaginary_low) / aspect);
            let screen_distance_at = |global_progress: f64| {
                let local = (global_progress - zoom_out_fraction) / pan_fraction;
                let eased = super::eased_progress(local);
                super::screen_distance_at_euclidean_progress(
                    eased * segment.curve.length,
                    &segment.curve.cumulative_lengths,
                    &screen_cumulative,
                ) + low_distance * eased
            };
            let mut pan_intervals = 0;
            for pair in progresses.windows(2) {
                if pair[0] < zoom_out_fraction || pair[1] > pan_end {
                    continue;
                }
                pan_intervals += 1;
                let screen_path_length = screen_distance_at(pair[1]) - screen_distance_at(pair[0]);
                assert!(
                    screen_path_length <= maximum_path_step * (1.0 + 1e-12),
                    "aspect {aspect}: {screen_path_length} > {maximum_path_step}"
                );
            }
            assert!(pan_intervals > 0);
        }
    }

    #[test]
    fn longer_transit_takes_more_virtual_time_at_the_same_speed() {
        let start = WaypointCandidate {
            center_real: -0.5,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            depth: 1.0,
        };
        let near_target = WaypointCandidate {
            center_real: -0.25,
            ..start
        };
        let far_target = WaypointCandidate {
            center_real: 1.0,
            ..start
        };
        let near = WaypointSegment::new(start, near_target).unwrap();
        let far = WaypointSegment::new(start, far_target).unwrap();

        assert!(far.duration > near.duration);
        assert!((far.duration.as_secs_f64() / near.duration.as_secs_f64() - 6.0).abs() < 1e-9);
    }

    #[test]
    fn waypoint_duration_uses_one_additive_constant_effort_policy() {
        let start = WaypointCandidate {
            center_real: -0.5,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            depth: 1.0,
        };
        let near = WaypointCandidate {
            center_real: -0.25,
            ..start
        };
        let far = WaypointCandidate {
            center_real: 1.0,
            center_imaginary: 1.2,
            depth: 1.0e20,
            ..start
        };
        let build = |target, mode| {
            WaypointSegment::build(
                start,
                target,
                mode,
                super::TravelCurve::straight(start, target),
            )
            .unwrap()
        };

        let near_segment = build(near, AnimationMode::Shallow);
        let far_segment = build(far, AnimationMode::Deep);
        assert!(far_segment.duration > near_segment.duration);
        assert_eq!(
            super::zoom_effort(
                1.0,
                crate::animation::MAX_SHALLOW_DEPTH,
                AnimationMode::Shallow
            ),
            1.0
        );
        assert_eq!(
            super::zoom_effort(1.0, crate::animation::MAX_DEEP_DEPTH, AnimationMode::Deep),
            1.0
        );
    }

    #[test]
    fn seeded_curve_preserves_a_valid_start_outside_the_candidate_region() {
        let start = WaypointCandidate {
            center_real: 100.0,
            center_real_low: 0.0,
            center_imaginary: -100.0,
            center_imaginary_low: 0.0,
            depth: 1.0e4,
        };
        let target = WaypointCandidate {
            center_real: -1.0,
            center_real_low: 0.0,
            center_imaginary: 0.5,
            center_imaginary_low: 0.0,
            depth: 1.0e6,
        };
        let mut rng = SplitMix64::new(0x5eed);
        let segment =
            WaypointSegment::new_seeded(start, target, AnimationMode::Deep, &mut rng).unwrap();

        assert_eq!(segment.sample(0.0).unwrap(), start);
        assert_eq!(
            segment.curve.sample(0.0, true),
            [start.center_real, start.center_imaginary]
        );
        let early_zoom_out = segment.sample(segment.phase_fractions[0] * 0.5).unwrap();
        assert_eq!(early_zoom_out.center_real, start.center_real);
        assert_eq!(early_zoom_out.center_imaginary, start.center_imaginary);
    }

    #[test]
    fn route_advances_from_the_current_target_independent_of_sample_cadence() {
        let start = WaypointCandidate {
            center_real: -0.5,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            depth: 1.0,
        };
        let mut frequent = WaypointRoute::new(0x1234, AnimationMode::Shallow, start).unwrap();
        let mut sparse = WaypointRoute::new(0x1234, AnimationMode::Shallow, start).unwrap();

        assert_eq!(frequent.sample(Duration::ZERO).unwrap(), start);
        let first_boundary = frequent.segment.duration;
        let first_target = frequent.sample(first_boundary).unwrap();
        assert_ne!(first_target, start);
        let second_boundary = first_boundary + frequent.segment.duration;
        let second_target = frequent.sample(second_boundary).unwrap();
        assert_ne!(second_target, first_target);
        let sample_time = second_boundary + frequent.segment.duration / 2;
        let frequent_midpoint = frequent.sample(sample_time).unwrap();

        assert_eq!(sparse.sample(Duration::ZERO).unwrap(), start);
        sparse.sample(first_boundary / 2).unwrap();
        sparse
            .sample(second_boundary + frequent.segment.duration / 3)
            .unwrap();
        let sparse_midpoint = sparse.sample(sample_time).unwrap();
        assert_eq!(frequent_midpoint, sparse_midpoint);
    }

    #[test]
    fn waypoint_route_replays_the_same_seeded_path_and_varies_by_seed() {
        fn path(seed: u64) -> Vec<WaypointCandidate> {
            let start = WaypointCandidate {
                center_real: -0.5,
                center_real_low: 0.0,
                center_imaginary: 0.0,
                center_imaginary_low: 0.0,
                depth: 1.0,
            };
            let mut route = WaypointRoute::new(seed, AnimationMode::Shallow, start).unwrap();
            let mut elapsed = Duration::ZERO;
            let mut waypoints = vec![start];
            for _ in 0..4 {
                elapsed += route.segment.duration;
                waypoints.push(route.sample(elapsed).unwrap());
            }
            waypoints
        }

        let seeded_path = path(0x5eed);
        assert_eq!(seeded_path, path(0x5eed));
        assert_ne!(&seeded_path[1..], &path(0x5eee)[1..]);
    }

    #[test]
    fn deep_interest_scoring_uses_the_deterministic_shallow_scout_depth() {
        let candidate = WaypointCandidate {
            center_real: -0.743_643_887_037_151,
            center_real_low: 0.0,
            center_imaginary: 0.131_825_904_205_33,
            center_imaginary_low: 0.0,
            depth: 1.0e20,
        };
        let shallow_scout = WaypointCandidate {
            depth: 32.0,
            ..candidate
        };
        assert_eq!(
            candidate.interest_score().unwrap(),
            shallow_scout.interest_score().unwrap()
        );
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn deep_boundary_local_interest_scores_match_coarse_brackets() {
        let candidate = WaypointCandidate {
            center_real: -0.743_643_887_037_151,
            center_real_low: 0.0,
            center_imaginary: 0.131_825_904_205_33,
            center_imaginary_low: 0.0,
            depth: 1.0e20,
        };
        let map = candidate.interest_map().unwrap();
        let pairs = map.boundary_pairs();
        let scores = map.boundary_pair_interest_scores();

        assert!(!pairs.is_empty());
        assert_eq!(pairs.len(), scores.len());
        assert!(scores.iter().all(|score| (0.0..=1.0).contains(score)));
        assert_eq!(scores, map.boundary_pair_interest_scores());
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn deep_target_refinement_uses_a_high_precision_boundary_center() {
        use std::collections::BTreeSet;

        let candidate = WaypointCandidate {
            center_real: -0.743_643_887_037_151,
            center_real_low: 0.0,
            center_imaginary: 0.131_825_904_205_33,
            center_imaginary_low: 0.0,
            depth: 10_000.0,
        };
        let mut rng = SplitMix64::new(0x5eed);
        let target = refine_deep_target(candidate, AnimationMode::Deep, &mut rng).unwrap();
        assert_eq!(target.depth, candidate.depth);
        assert!(
            target.center_real != candidate.center_real
                || target.center_real_low != 0.0
                || target.center_imaginary != candidate.center_imaginary
                || target.center_imaginary_low != 0.0
        );

        let params = target.to_params(MandelbrotParams::default(), 0.0).unwrap();
        let (width, height) = (24, 14);
        let mut pixels = vec![0; width * height * 4];
        crate::perturbation::generate_image(&mut pixels, width as u32, height as u32, params)
            .unwrap();
        let colors = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| [pixel[0], pixel[1], pixel[2]])
            .collect::<BTreeSet<_>>();
        assert!(colors.len() > 5, "refined edge rendered only {colors:?}");
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn deep_route_applies_the_seeded_boundary_refinement_to_its_target() {
        let start = WaypointCandidate {
            center_real: -0.743_643_887_037_151,
            center_real_low: 0.0,
            center_imaginary: 0.131_825_904_205_33,
            center_imaginary_low: 0.0,
            depth: 10_000.0,
        };
        let route = WaypointRoute::new(4_242, AnimationMode::Deep, start).unwrap();
        let target = route.segment.target;

        assert!(target.depth > MAX_F64_DEPTH);
        assert!(target.center_real_low != 0.0 || target.center_imaginary_low != 0.0);
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn deep_route_refinement_is_independent_of_sample_cadence() {
        fn second_target(seed: u64, sample_intermediate_times: bool) -> WaypointCandidate {
            let start = WaypointCandidate {
                center_real: -0.743_643_887_037_151,
                center_real_low: 0.0,
                center_imaginary: 0.131_825_904_205_33,
                center_imaginary_low: 0.0,
                depth: 10_000.0,
            };
            let mut route = WaypointRoute::new(seed, AnimationMode::Deep, start).unwrap();
            let first_boundary = route.segment.duration;
            if sample_intermediate_times {
                for numerator in 1..4 {
                    route
                        .sample(first_boundary.mul_f64(f64::from(numerator) / 4.0))
                        .unwrap();
                }
            }
            route.sample(first_boundary).unwrap();
            route.segment.target
        }

        assert_eq!(second_target(4_242, false), second_target(4_242, true));
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn deep_boundary_refinement_is_repeatable_for_a_seed() {
        fn first_deep_target(seed: u64) -> WaypointCandidate {
            let start = WaypointCandidate {
                center_real: -0.743_643_887_037_151,
                center_real_low: 0.0,
                center_imaginary: 0.131_825_904_205_33,
                center_imaginary_low: 0.0,
                depth: 10_000.0,
            };
            WaypointRoute::new(seed, AnimationMode::Deep, start)
                .unwrap()
                .segment
                .target
        }

        assert_eq!(first_deep_target(4_242), first_deep_target(4_242));
        assert_ne!(first_deep_target(4_242), first_deep_target(4_243));
    }

    #[cfg(feature = "gpu-deep-zoom-prototype")]
    #[test]
    fn deep_boundary_refinement_supports_the_deep_limit() {
        let candidate = WaypointCandidate {
            center_real: -0.743_643_887_037_151,
            center_real_low: 0.0,
            center_imaginary: 0.131_825_904_205_33,
            center_imaginary_low: 0.0,
            depth: 1.0e20,
        };
        let mut rng = SplitMix64::new(0x5eed);
        let target = refine_deep_target(candidate, AnimationMode::Deep, &mut rng).unwrap();

        assert_eq!(target.depth, candidate.depth);
        assert!(target.center_real_low != 0.0 || target.center_imaginary_low != 0.0);
        assert!(
            target
                .to_params(MandelbrotParams::default(), 0.0)
                .unwrap()
                .max_iterations
                < crate::gpu_perturbation::MAX_PROTOTYPE_ITERATIONS
        );
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn deep_target_refinement_falls_back_to_the_deepest_validated_depth() {
        let candidate = WaypointCandidate {
            center_real: -0.5,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            depth: 1.0e20,
        };
        let boundary_pair = [[0.25001, 0.0], [0.25002, 0.0]];
        let requested_iterations = candidate
            .to_params(MandelbrotParams::default(), 0.0)
            .unwrap()
            .max_iterations;
        let deepest_iterations =
            crate::perturbation::deepest_boundary_iterations(boundary_pair, requested_iterations)
                .unwrap()
                .expect("the pair has a validated lower-depth edge");
        let mut rng = SplitMix64::new(0x5eed);
        let target =
            refine_deep_target_from_pairs(candidate, &[boundary_pair], &[0.0], &mut rng).unwrap();
        let params = target.to_params(MandelbrotParams::default(), 0.0).unwrap();

        assert!(target.depth < candidate.depth);
        assert!(target.depth > MAX_F64_DEPTH);
        assert_eq!(params.max_iterations, deepest_iterations);
        assert!(target.center_real_low != 0.0 || target.center_imaginary_low != 0.0);
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn deep_target_refinement_caps_unvalidated_search_at_the_scout_depth() {
        let candidate = WaypointCandidate {
            center_real: -0.5,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            depth: 1.0e20,
        };
        let same_escape_pair = [[3.0, 0.0], [4.0, 0.0]];
        let mut rng = SplitMix64::new(0x5eed);
        let target =
            refine_deep_target_from_pairs(candidate, &[same_escape_pair], &[0.0], &mut rng)
                .unwrap();

        assert_eq!(target.depth, MAX_F64_DEPTH);
        assert_eq!(target.center_real, candidate.center_real);
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn deep_target_refinement_prefers_the_more_detailed_coarse_boundary() {
        let candidate = WaypointCandidate {
            center_real: -0.5,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            depth: 10_000.0,
        };
        let boundary_pairs = [[[0.0, 0.0], [3.0, 0.0]], [[0.0, 0.0], [3.0, 0.4]]];
        let local_interest = [0.0, 1.0];
        let mut rng = SplitMix64::new(0x5eed);

        let target =
            refine_deep_target_from_pairs(candidate, &boundary_pairs, &local_interest, &mut rng)
                .unwrap();

        assert_eq!(target.depth, candidate.depth);
        assert!(target.center_imaginary > 0.0);
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn deep_target_refinement_uses_a_fixed_boundary_search_budget() {
        let candidate = WaypointCandidate {
            center_real: -0.5,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            depth: 1.0e20,
        };
        let seed = 0x5eed;
        let pair_count = MAX_DEEP_BOUNDARY_BRACKET_ATTEMPTS + 1;
        let mut index_rng = SplitMix64::new(seed);
        let first_index = (index_rng.next_unit_f64() * pair_count as f64) as usize;
        let untried_index = (first_index + MAX_DEEP_BOUNDARY_BRACKET_ATTEMPTS) % pair_count;
        let same_escape_pair = [[3.0, 0.0], [4.0, 0.0]];
        let validated_at_lower_depth = [[0.25001, 0.0], [0.25002, 0.0]];
        let mut boundary_pairs = vec![same_escape_pair; pair_count];
        boundary_pairs[untried_index] = validated_at_lower_depth;
        let local_interest = vec![0.0; pair_count];
        let mut rng = SplitMix64::new(seed);

        let target =
            refine_deep_target_from_pairs(candidate, &boundary_pairs, &local_interest, &mut rng)
                .unwrap();

        assert_eq!(target.depth, MAX_F64_DEPTH);
    }

    #[cfg(feature = "cpu-deep-zoom-prototype")]
    #[test]
    fn iteration_budget_fallback_depths_preserve_their_iteration_limits() {
        let base_iterations = MandelbrotParams::default().max_iterations;
        let maximum_iterations = WaypointCandidate {
            depth: crate::animation::MAX_DEEP_DEPTH,
            ..WaypointCandidate::default()
        }
        .to_params(MandelbrotParams::default(), 0.0)
        .unwrap()
        .max_iterations;
        for max_iterations in base_iterations..=maximum_iterations {
            let depth = depth_for_max_iterations(max_iterations).unwrap();
            let candidate = WaypointCandidate {
                depth,
                ..WaypointCandidate::default()
            };

            assert_eq!(
                candidate
                    .to_params(MandelbrotParams::default(), 0.0)
                    .unwrap()
                    .max_iterations,
                max_iterations
            );
            assert!(depth <= crate::animation::MAX_DEEP_DEPTH);
        }
    }
}
