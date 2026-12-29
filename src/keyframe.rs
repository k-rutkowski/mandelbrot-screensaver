use std::time::Duration;

use anyhow::{Result, anyhow};

use crate::{
    animation::AnimationConfig,
    mandelbrot::{MandelbrotParams, PixelStyle, scaled_dimensions},
    traversal::{WaypointSample, WaypointSegment},
};

pub(crate) const KEYFRAME_PLAN_COUNT: usize = 9;
pub(crate) const DEEP_KEYFRAME_PLAN_COUNT: usize = 5;
pub(crate) const KEYFRAME_CACHE_LIMIT_BYTES: usize = 256 * 1024 * 1024;
/// Extra view width for each keyframe. Adjacent panning windows otherwise leave
/// uncovered corners where both reprojections fall just outside their bounds.
pub(crate) const KEYFRAME_VIEW_MARGIN: f64 = 0.08;
/// Limit zoom-only source-to-view scale changes to avoid extreme resampling.
const MAX_KEYFRAME_ZOOM_RATIO: f64 = 2.0;
const KEYFRAME_COVERAGE_SAMPLES: usize = 16;

/// Views along one waypoint segment for keyframe morphing. The geometry comes
/// from the same seeded segment used by direct rendering, so building or
/// discarding this plan never advances the route.
#[derive(Clone, Debug)]
pub(crate) struct KeyframePlan {
    pub segment_index: u64,
    /// Normalized progress of the frame that requested this plan.
    pub progress: f64,
    segment: WaypointSegment,
    base: MandelbrotParams,
    animation: AnimationConfig,
    palette_elapsed: Duration,
    reference_progress: f64,
    segment_duration: Duration,
    requested_count: usize,
}

/// A per-output keyframe schedule plus its cache memory accounting.
pub(crate) struct KeyframeCachePlan {
    pub frame_bytes: usize,
    pub progresses: Vec<f64>,
    pub views: Vec<MandelbrotParams>,
}

impl KeyframePlan {
    pub(crate) fn from_waypoint_sample(
        sample: &WaypointSample,
        base: MandelbrotParams,
        animation: AnimationConfig,
        palette_elapsed: Duration,
        requested_count: usize,
    ) -> Result<Self> {
        if requested_count < 2 {
            return Err(anyhow!("a keyframe plan needs at least two samples"));
        }
        Ok(Self {
            segment_index: sample.segment_index,
            progress: sample.segment_progress.clamp(0.0, 1.0),
            segment: sample.segment.clone(),
            base,
            animation,
            palette_elapsed,
            reference_progress: sample.segment_progress,
            segment_duration: sample.segment_duration,
            requested_count,
        })
    }

    pub(crate) const fn requested_count(&self) -> usize {
        self.requested_count
    }

    pub(crate) fn uses_coverage_safe_keyframes(&self) -> bool {
        self.animation.mode.is_deep() || self.segment.is_organic()
    }

    /// Deep keyframes follow the segment's phase-aware coverage schedule. Pan
    /// intervals are bounded in screen-space path length; zoom intervals are
    /// centered and capped to a two-times scale ratio for image quality.
    pub(crate) fn coverage_safe_views(
        &self,
        aspect: f64,
        max_count: usize,
    ) -> Result<Option<(Vec<f64>, Vec<MandelbrotParams>)>> {
        let progresses = if self.segment.is_organic() {
            let Some(progresses) = self.segment.organic_coverage_progresses(
                aspect,
                self.base.view_width,
                KEYFRAME_VIEW_MARGIN,
                self.requested_count,
                max_count,
            ) else {
                return Ok(None);
            };
            progresses
        } else {
            let mut progresses = self.segment.coverage_safe_keyframe_progresses(
                aspect,
                self.base.view_width,
                KEYFRAME_VIEW_MARGIN,
                MAX_KEYFRAME_ZOOM_RATIO.ln(),
            )?;
            while progresses.len() < self.requested_count {
                let Some((index, interval)) = progresses
                    .windows(2)
                    .enumerate()
                    .map(|(index, pair)| (index, pair[1] - pair[0]))
                    .max_by(|left, right| left.1.total_cmp(&right.1))
                else {
                    break;
                };
                let middle = progresses[index] + interval * 0.5;
                if middle <= progresses[index] || middle >= progresses[index + 1] {
                    break;
                }
                progresses.insert(index + 1, middle);
            }
            progresses
        };
        if progresses.len() > max_count {
            return Ok(None);
        }
        let views = progresses
            .iter()
            .map(|&progress| {
                let waypoint = self.segment.sample(progress)?;
                let mut params = waypoint.to_params_for_mode(
                    self.base,
                    self.palette_phase_at(progress),
                    self.animation.mode,
                )?;
                params.view_width *= 1.0 + KEYFRAME_VIEW_MARGIN;
                Ok(params)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some((progresses, views)))
    }

    /// Evenly spaced views over the segment. Choosing a smaller count to fit the
    /// memory budget keeps the same progress mapping, so pair selection remains
    /// `progress * (count - 1)`.
    pub(crate) fn views(&self, count: usize) -> Result<Vec<MandelbrotParams>> {
        if count < 2 {
            return Err(anyhow!("a keyframe plan needs at least two samples"));
        }
        let mut views = Vec::with_capacity(count);
        for index in 0..count {
            let progress = index as f64 / (count - 1) as f64;
            let waypoint = self.segment.sample(progress)?;
            let mut params = waypoint.to_params_for_mode(
                self.base,
                self.palette_phase_at(progress),
                self.animation.mode,
            )?;
            params.view_width *= 1.0 + KEYFRAME_VIEW_MARGIN;
            views.push(params);
        }
        Ok(views)
    }

    /// Legacy uniformly spaced views accepted by the sampled coverage probe.
    /// Deep keyframes use `coverage_safe_views` instead, which constructs a
    /// phase-aware schedule with a continuous geometric coverage bound.
    pub(crate) fn covered_views(
        &self,
        count: usize,
        aspect: f64,
    ) -> Result<Option<Vec<MandelbrotParams>>> {
        let views = self.views(count)?;
        if self.views_cover(&views, aspect)? {
            Ok(Some(views))
        } else {
            Ok(None)
        }
    }

    fn views_cover(&self, views: &[MandelbrotParams], aspect: f64) -> Result<bool> {
        if !aspect.is_finite() || aspect <= 0.0 {
            return Err(anyhow!("keyframe aspect ratio must be positive"));
        }
        let count = views.len();
        for index in 0..count - 1 {
            let start = index as f64 / (count - 1) as f64;
            let end = (index + 1) as f64 / (count - 1) as f64;
            for step in 0..=KEYFRAME_COVERAGE_SAMPLES {
                let progress =
                    start + (end - start) * step as f64 / KEYFRAME_COVERAGE_SAMPLES as f64;
                let current = self.segment.sample(progress)?.to_params_for_mode(
                    self.base,
                    0.0,
                    self.animation.mode,
                )?;
                if !pair_covers(views[index], views[index + 1], current, aspect) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn palette_phase_at(&self, view_progress: f64) -> f64 {
        let palette_speed = self.animation.effective_palette_speed();
        if palette_speed <= 0.0 {
            return 0.0;
        }
        let zoom_speed = self.animation.effective_zoom_speed();
        let seconds = if zoom_speed > 0.0 {
            // The palette clock runs independently of zoom. Extrapolating from
            // the requesting frame gives the exact palette phase for each sample
            // after mapping geometric progress back to virtual zoom time.
            // Morphing between adjacent keyframes still approximates the colors
            // between them; see the project note for the measured drift.
            self.palette_elapsed.as_secs_f64()
                + (self.segment.time_fraction_at_progress(view_progress)
                    - self
                        .segment
                        .time_fraction_at_progress(self.reference_progress))
                    * self.segment_duration.as_secs_f64()
                    * palette_speed
                    / zoom_speed
        } else {
            self.palette_elapsed.as_secs_f64()
        };
        self.animation.palette_phase_at_seconds(seconds)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct KeyframePair {
    pub lower: usize,
    pub upper: usize,
    pub interpolation: f32,
}

#[cfg(test)]
pub(crate) fn keyframe_pair_at(progress: f64, keyframe_count: usize) -> Option<KeyframePair> {
    if keyframe_count < 2 {
        return None;
    }
    let position = progress.clamp(0.0, 1.0) * (keyframe_count - 1) as f64;
    let lower = (position.floor() as usize).min(keyframe_count - 1);
    Some(KeyframePair {
        lower,
        upper: (lower + 1).min(keyframe_count - 1),
        interpolation: (position - lower as f64) as f32,
    })
}

pub(crate) fn uniform_keyframe_progresses(keyframe_count: usize) -> Vec<f64> {
    if keyframe_count < 2 {
        return Vec::new();
    }
    (0..keyframe_count)
        .map(|index| index as f64 / (keyframe_count - 1) as f64)
        .collect()
}

pub(crate) fn keyframe_pair_at_progress(
    progress: f64,
    keyframe_progresses: &[f64],
) -> Option<KeyframePair> {
    if keyframe_progresses.len() < 2 {
        return None;
    }
    let progress = progress.clamp(0.0, 1.0);
    if progress <= keyframe_progresses[0] {
        return Some(KeyframePair {
            lower: 0,
            upper: 0,
            interpolation: 0.0,
        });
    }
    let last = keyframe_progresses.len() - 1;
    if progress >= keyframe_progresses[last] {
        return Some(KeyframePair {
            lower: last,
            upper: last,
            interpolation: 0.0,
        });
    }

    let upper = keyframe_progresses.partition_point(|keyframe| *keyframe <= progress);
    let lower = upper - 1;
    let interval = keyframe_progresses[upper] - keyframe_progresses[lower];
    Some(KeyframePair {
        lower,
        upper,
        interpolation: ((progress - keyframe_progresses[lower]) / interval) as f32,
    })
}

/// Reduced render size for keyframe textures. Pixel art renders one sample per
/// output block, matching the direct path.
pub(crate) fn keyframe_render_size(
    output_size: (u32, u32),
    resolution_scale: f64,
    pixel_style: PixelStyle,
) -> Result<(u32, u32)> {
    let scaled_size = scaled_dimensions(output_size.0, output_size.1, resolution_scale)?;
    if pixel_style.size > 1 {
        let block_size = f64::from(pixel_style.size);
        let block_width = (f64::from(output_size.0) / block_size).round() as u32;
        let block_height = (f64::from(output_size.1) / block_size).round() as u32;
        Ok((
            scaled_size.0.min(block_width.max(1)),
            scaled_size.1.min(block_height.max(1)),
        ))
    } else {
        Ok(scaled_size)
    }
}

pub(crate) fn keyframe_cache_capacity(
    render_size: (u32, u32),
    requested_count: usize,
) -> Result<Option<(usize, usize)>> {
    let frame_bytes = usize::try_from(render_size.0)
        .ok()
        .and_then(|width| {
            usize::try_from(render_size.1)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| anyhow!("keyframe dimensions are too large"))?;
    if frame_bytes == 0 {
        anyhow::bail!("keyframe dimensions must be nonzero");
    }
    let max_count = KEYFRAME_CACHE_LIMIT_BYTES / frame_bytes;
    if requested_count < 2 || max_count < 2 {
        return Ok(None);
    }
    Ok(Some((frame_bytes, requested_count.min(max_count))))
}

/// Sample-based shallow coverage heuristic: the frame's center and corners
/// must each be inside at least one endpoint rectangle. This does not prove that
/// the entire frame or the continuous path between samples is covered.
pub(crate) fn pair_covers(
    lower: MandelbrotParams,
    upper: MandelbrotParams,
    current: MandelbrotParams,
    aspect: f64,
) -> bool {
    let half_width = current.view_width * 0.5;
    let half_height = half_width * aspect;
    [
        (0.0, 0.0),
        (-half_width, -half_height),
        (half_width, -half_height),
        (-half_width, half_height),
        (half_width, half_height),
    ]
    .into_iter()
    .all(|(offset_real, offset_imaginary)| {
        point_in_view(lower, current, offset_real, offset_imaginary, aspect)
            || point_in_view(upper, current, offset_real, offset_imaginary, aspect)
    })
}

/// True when one expanded keyframe rectangle contains the entire current view.
/// This is the coverage invariant used for deep keyframe motion: unlike a
/// corner/center probe, it proves every point in the rectangular view is valid.
pub(crate) fn view_contains_full_frame(
    source: MandelbrotParams,
    current: MandelbrotParams,
    aspect: f64,
) -> bool {
    if !aspect.is_finite()
        || aspect <= 0.0
        || !source.view_width.is_finite()
        || !current.view_width.is_finite()
        || source.view_width <= 0.0
        || current.view_width <= 0.0
    {
        return false;
    }

    let (offset_real, offset_imaginary) = relative_center(current, source);
    offset_real.abs() + current.view_width * 0.5 <= source.view_width * 0.5
        && offset_imaginary.abs() + current.view_width * aspect * 0.5
            <= source.view_width * aspect * 0.5
}

/// True when at least one source texture can provide every pixel of the current
/// view. The deep path constructs intervals so this holds by design.
pub(crate) fn pair_contains_full_frame(
    lower: MandelbrotParams,
    upper: MandelbrotParams,
    current: MandelbrotParams,
    aspect: f64,
) -> bool {
    view_contains_full_frame(lower, current, aspect)
        || view_contains_full_frame(upper, current, aspect)
}

fn point_in_view(
    container: MandelbrotParams,
    current: MandelbrotParams,
    offset_real: f64,
    offset_imaginary: f64,
    aspect: f64,
) -> bool {
    let (center_real, center_imaginary) = relative_center(current, container);
    let container_half_width = container.view_width * 0.5;
    let container_half_height = container_half_width * aspect;
    (center_real + offset_real).abs() <= container_half_width + f64::EPSILON
        && (center_imaginary + offset_imaginary).abs() <= container_half_height + f64::EPSILON
}

/// Difference between two centers with high/low components kept separate so
/// deep views retain their sub-ULP residual.
pub(crate) fn relative_center(
    current: MandelbrotParams,
    container: MandelbrotParams,
) -> (f64, f64) {
    (
        (current.center_real - container.center_real)
            + (current.center_real_low - container.center_real_low),
        (current.center_imaginary - container.center_imaginary)
            + (current.center_imaginary_low - container.center_imaginary_low),
    )
}

/// Normalized relative transform used by both shallow and deep GPU morphing.
pub(crate) fn gpu_keyframe_transform(
    current: MandelbrotParams,
    source: MandelbrotParams,
    aspect: f64,
) -> [f32; 4] {
    let (real, imaginary) = relative_center(current, source);
    [
        (real / source.view_width) as f32,
        (-imaginary / (source.view_width * aspect)) as f32,
        (current.view_width / source.view_width) as f32,
        0.0,
    ]
}

/// Fail closed unless the f32 shader transform has room for the whole frame.
/// The small UV guard covers normalization and multiply/add rounding in the
/// shader; the geometric interval proof is still required separately.
pub(crate) fn gpu_transform_contains_full_frame(transform: [f32; 4]) -> bool {
    const UV_GUARD: f64 = 64.0 * f32::EPSILON as f64;
    if transform[..3].iter().any(|value| !value.is_finite()) || transform[2] <= 0.0 {
        return false;
    }
    let extent = f64::from(transform[2]) * (0.5 + UV_GUARD);
    f64::from(transform[0]).abs() + extent <= 0.5 - UV_GUARD
        && f64::from(transform[1]).abs() + extent <= 0.5 - UV_GUARD
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{
        KEYFRAME_CACHE_LIMIT_BYTES, KEYFRAME_VIEW_MARGIN, KeyframePlan, gpu_keyframe_transform,
        gpu_transform_contains_full_frame, keyframe_cache_capacity, keyframe_pair_at,
        keyframe_render_size, pair_contains_full_frame, pair_covers, view_contains_full_frame,
    };
    use crate::animation::{AnimationConfig, AnimationMode};
    use crate::mandelbrot::{MandelbrotParams, PixelStyle};
    use crate::traversal::{WaypointCandidate, WaypointSample, WaypointSegment};

    #[test]
    fn gpu_coverage_guard_reserves_f32_edge_margin() {
        assert!(gpu_transform_contains_full_frame([0.0, 0.0, 0.9, 0.0]));
        assert!(!gpu_transform_contains_full_frame([0.0, 0.0, 1.0, 0.0]));
        assert!(!gpu_transform_contains_full_frame([
            f32::NAN,
            0.0,
            0.9,
            0.0
        ]));
        assert!(!gpu_transform_contains_full_frame([0.0, 0.0, 0.0, 0.0]));
        let current = MandelbrotParams {
            center_real: -2.0,
            center_real_low: 1.0e-20,
            view_width: 2.0e-20,
            ..MandelbrotParams::default()
        };
        let source = MandelbrotParams {
            center_real_low: 0.0,
            view_width: 4.0e-20,
            ..current
        };
        let transform = gpu_keyframe_transform(current, source, 0.5625);
        assert!((transform[0] - 0.25).abs() < 1e-6);
        assert!(!gpu_transform_contains_full_frame(transform));
    }

    fn sample(progress: f64) -> WaypointSample {
        let start = WaypointCandidate {
            center_real: -0.5,
            center_real_low: 0.0,
            center_imaginary: 0.0,
            center_imaginary_low: 0.0,
            depth: 1.0,
        };
        let target = WaypointCandidate {
            center_real: 0.2,
            center_real_low: 0.0,
            center_imaginary: 0.1,
            center_imaginary_low: 0.0,
            depth: 8.0,
        };
        let segment = WaypointSegment::new(start, target).unwrap();
        WaypointSample {
            waypoint: segment.sample(progress).unwrap(),
            segment_index: 7,
            segment_progress: progress,
            segment_duration: Duration::from_secs(10),
            segment,
        }
    }

    #[test]
    fn pair_selection_handles_boundaries() {
        assert_eq!(keyframe_pair_at(0.0, 9).unwrap().lower, 0);
        assert_eq!(
            keyframe_pair_at(0.3125, 9).unwrap(),
            super::KeyframePair {
                lower: 2,
                upper: 3,
                interpolation: 0.5,
            }
        );
        assert_eq!(keyframe_pair_at(1.0, 9).unwrap().lower, 8);
        assert_eq!(keyframe_pair_at(1.0, 9).unwrap().upper, 8);
        assert_eq!(keyframe_pair_at(-0.5, 9), keyframe_pair_at(0.0, 9));
        assert_eq!(keyframe_pair_at(1.5, 9), keyframe_pair_at(1.0, 9));
        assert_eq!(keyframe_pair_at(0.0, 1), None);
    }

    #[test]
    fn nonuniform_pair_selection_uses_keyframe_progress_positions() {
        let progresses = [0.0, 0.1, 0.7, 1.0];
        assert_eq!(
            super::keyframe_pair_at_progress(0.4, &progresses),
            Some(super::KeyframePair {
                lower: 1,
                upper: 2,
                interpolation: 0.5,
            })
        );
        assert_eq!(
            super::keyframe_pair_at_progress(0.7, &progresses),
            Some(super::KeyframePair {
                lower: 2,
                upper: 3,
                interpolation: 0.0,
            })
        );
        assert_eq!(
            super::keyframe_pair_at_progress(1.0, &progresses)
                .unwrap()
                .lower,
            3
        );
    }

    #[test]
    fn plan_is_deterministic_and_uses_segment_progress() {
        let sample = sample(0.4);
        let animation = AnimationConfig {
            mode: AnimationMode::Shallow,
            zoom_speed: 1.0,
            palette_speed: 0.5,
            ..AnimationConfig::default()
        };
        let first = KeyframePlan::from_waypoint_sample(
            &sample,
            MandelbrotParams::default(),
            animation,
            Duration::from_secs(3),
            9,
        )
        .unwrap();
        let repeated = KeyframePlan::from_waypoint_sample(
            &sample,
            MandelbrotParams::default(),
            animation,
            Duration::from_secs(3),
            9,
        )
        .unwrap();
        assert_eq!(first.segment_index, 7);
        assert_eq!(first.progress, 0.4);
        assert_eq!(first.views(9).unwrap(), repeated.views(9).unwrap());
        let views = first.views(9).unwrap();
        let margin = 1.0 + super::KEYFRAME_VIEW_MARGIN;
        assert!(
            (views[0].view_width - MandelbrotParams::default().view_width * margin).abs() < 1e-12
        );
        assert!(
            (views[8].view_width - MandelbrotParams::default().view_width / 8.0 * margin).abs()
                < 1e-12
        );
        assert!(views[0].palette_phase != views[8].palette_phase);
    }

    #[test]
    fn fewer_views_keep_even_spacing() {
        let plan = KeyframePlan::from_waypoint_sample(
            &sample(0.4),
            MandelbrotParams::default(),
            AnimationConfig {
                zoom_speed: 1.0,
                ..AnimationConfig::default()
            },
            Duration::ZERO,
            9,
        )
        .unwrap();
        let views = plan.views(2).unwrap();
        let margin = 1.0 + super::KEYFRAME_VIEW_MARGIN;
        assert!(
            (views[0].view_width - MandelbrotParams::default().view_width * margin).abs() < 1e-12
        );
        assert!(
            (views[1].view_width - MandelbrotParams::default().view_width / 8.0 * margin).abs()
                < 1e-12
        );
        assert_eq!(views[0].center_real, -0.5);
        assert_eq!(views[1].center_real, 0.2);
    }

    #[test]
    fn coverage_detection_rejects_extreme_zoom_legs() {
        let moderate = KeyframePlan::from_waypoint_sample(
            &sample(0.4),
            MandelbrotParams::default(),
            AnimationConfig {
                zoom_speed: 1.0,
                ..AnimationConfig::default()
            },
            Duration::ZERO,
            9,
        )
        .unwrap();
        assert!(moderate.covered_views(9, 0.5625).unwrap().is_some());

        let segment = WaypointSegment::new(
            WaypointCandidate {
                center_real: -0.5,
                depth: 1.0e10,
                ..WaypointCandidate::default()
            },
            WaypointCandidate {
                center_real: 0.5,
                depth: 1.0e10,
                ..WaypointCandidate::default()
            },
        )
        .unwrap();
        let extreme = KeyframePlan::from_waypoint_sample(
            &WaypointSample {
                waypoint: segment.sample(0.0).unwrap(),
                segment_index: 9,
                segment_progress: 0.0,
                segment_duration: Duration::from_secs(10),
                segment,
            },
            MandelbrotParams::default(),
            AnimationConfig {
                zoom_speed: 1.0,
                ..AnimationConfig::default()
            },
            Duration::ZERO,
            5,
        )
        .unwrap();
        assert!(extreme.covered_views(5, 0.5625).unwrap().is_none());
    }

    #[test]
    fn coverage_safe_schedule_covers_a_seeded_deep_route() {
        use crate::traversal::WaypointRoute;

        let (_, max_count) = keyframe_cache_capacity((1105, 622), usize::MAX)
            .unwrap()
            .expect("deep test output has room for a keyframe pair");
        for seed in [1, 42, 2_799_733_433_676_917_194] {
            let start = WaypointCandidate {
                center_real: -0.5,
                center_imaginary: 0.0,
                depth: 1.0,
                ..WaypointCandidate::default()
            };
            let mut route = WaypointRoute::new(seed, AnimationMode::Deep, start).unwrap();
            let sample = route.sample_context(Duration::ZERO).unwrap();
            let animation = AnimationConfig {
                mode: AnimationMode::Deep,
                zoom_speed: 1.0,
                ..AnimationConfig::default()
            };
            let plan = KeyframePlan::from_waypoint_sample(
                &sample,
                MandelbrotParams::default(),
                animation,
                Duration::ZERO,
                super::DEEP_KEYFRAME_PLAN_COUNT,
            )
            .unwrap();
            for aspect in [0.5625, 1.0, 1.777_777_777_777_777_7] {
                let (progresses, views) = plan
                    .coverage_safe_views(aspect, max_count)
                    .unwrap()
                    .expect("deep schedule fits the test cache capacity");
                assert_eq!(progresses.first(), Some(&0.0));
                assert_eq!(progresses.last(), Some(&1.0));
                assert!(progresses.windows(2).all(|pair| pair[0] < pair[1]));
                assert!(views.windows(2).all(|pair| {
                    (pair[0].view_width / pair[1].view_width)
                        .max(pair[1].view_width / pair[0].view_width)
                        <= 2.0 * (1.0 + 1e-12)
                }));

                for index in 0..progresses.len() - 1 {
                    for step in 0..=32 {
                        let progress = progresses[index]
                            + (progresses[index + 1] - progresses[index]) * step as f64 / 32.0;
                        let current = sample
                            .segment
                            .sample(progress)
                            .unwrap()
                            .to_params_for_mode(
                                MandelbrotParams::default(),
                                0.0,
                                AnimationMode::Deep,
                            )
                            .unwrap();
                        assert!(
                            pair_contains_full_frame(
                                views[index],
                                views[index + 1],
                                current,
                                aspect
                            ),
                            "seed {seed}, aspect {aspect}, interval {index} failed at progress {progress}"
                        );
                    }
                }
            }

            assert!(plan.coverage_safe_views(0.5625, 1).unwrap().is_none());
        }
    }

    #[test]
    fn deep_minimum_count_preflight_on_seed_42_route() {
        use crate::traversal::WaypointRoute;

        // The previous live review used the first two segments of this route.
        // Compare the actual schedules before spending time on a live A/B.
        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let mut route = WaypointRoute::new(42, AnimationMode::Deep, start).unwrap();
        let animation = AnimationConfig {
            mode: AnimationMode::Deep,
            zoom_speed: 1.0,
            ..AnimationConfig::default()
        };
        let (_, max_count) = keyframe_cache_capacity((1105, 622), usize::MAX)
            .unwrap()
            .unwrap();
        let mut elapsed = Duration::ZERO;
        for expected_segment in 0..2 {
            let sample = route.sample_context(elapsed).unwrap();
            assert_eq!(sample.segment_index, expected_segment);
            let schedule = |minimum| {
                KeyframePlan::from_waypoint_sample(
                    &sample,
                    MandelbrotParams::default(),
                    animation,
                    Duration::ZERO,
                    minimum,
                )
                .unwrap()
                .coverage_safe_views(1440.0 / 2560.0, max_count)
                .unwrap()
                .expect("the prior output's schedule fits the cache")
                .0
            };
            let five = schedule(5);
            let nine = schedule(9);
            println!(
                "segment {expected_segment}: minimum 5 -> {} keys, minimum 9 -> {} keys",
                five.len(),
                nine.len()
            );
            if five.len() >= 9 {
                assert_eq!(five, nine);
            } else {
                assert_eq!(nine.len(), 9);
            }
            elapsed += sample.segment_duration;
        }
    }

    #[test]
    fn organic_shallow_plan_uses_safe_schedule_and_effort_palette_time() {
        use crate::traversal::organic::OrganicRoute;

        let start = WaypointCandidate {
            center_real: -0.5,
            depth: 1.0,
            ..WaypointCandidate::default()
        };
        let mut route = OrganicRoute::new(42, AnimationMode::Shallow, start, 0.5625).unwrap();
        let sample = route.sample_context(Duration::from_secs(1)).unwrap();
        let animation = AnimationConfig {
            mode: AnimationMode::Shallow,
            zoom_speed: 1.0,
            palette_speed: 1.0,
            ..AnimationConfig::default()
        };
        let plan = KeyframePlan::from_waypoint_sample(
            &sample,
            MandelbrotParams::default(),
            animation,
            Duration::from_secs(1),
            5,
        )
        .unwrap();
        assert!(plan.uses_coverage_safe_keyframes());
        assert_eq!(
            sample.segment.sample(sample.segment_progress).unwrap(),
            sample.waypoint
        );
        let (progresses, views) = plan.coverage_safe_views(0.5625, 256).unwrap().unwrap();
        for (index, pair) in progresses.windows(2).enumerate() {
            for step in 0..=16 {
                let progress = pair[0] + (pair[1] - pair[0]) * f64::from(step) / 16.0;
                let current = sample
                    .segment
                    .sample(progress)
                    .unwrap()
                    .to_params_for_mode(MandelbrotParams::default(), 0.0, AnimationMode::Shallow)
                    .unwrap();
                assert!(pair_contains_full_frame(
                    views[index],
                    views[index + 1],
                    current,
                    0.5625
                ));
            }
        }
        let key_progress = progresses[1];
        let expected_time = 1.0
            + (sample.segment.time_fraction_at_progress(key_progress)
                - sample
                    .segment
                    .time_fraction_at_progress(sample.segment_progress))
                * sample.segment_duration.as_secs_f64();
        assert!(
            (plan.palette_phase_at(key_progress)
                - animation.palette_phase_at_seconds(expected_time))
            .abs()
                < 1e-12
        );
    }

    #[test]
    fn coverage_safe_pan_schedule_includes_sub_ulp_center_residuals() {
        let start = WaypointCandidate {
            center_real: -0.743643887037151,
            depth: 1.0e16,
            ..WaypointCandidate::default()
        };
        let target = WaypointCandidate {
            center_real_low: 3.5e-17,
            ..start
        };
        let segment = WaypointSegment::new(start, target).unwrap();
        let sample = WaypointSample {
            waypoint: segment.sample(0.0).unwrap(),
            segment_index: 0,
            segment_progress: 0.0,
            segment_duration: Duration::from_secs(1),
            segment,
        };
        let plan = KeyframePlan::from_waypoint_sample(
            &sample,
            MandelbrotParams::default(),
            AnimationConfig {
                mode: AnimationMode::Deep,
                zoom_speed: 1.0,
                ..AnimationConfig::default()
            },
            Duration::ZERO,
            super::DEEP_KEYFRAME_PLAN_COUNT,
        )
        .unwrap();
        let (_, max_count) = keyframe_cache_capacity((1105, 622), usize::MAX)
            .unwrap()
            .unwrap();

        for aspect in [0.5625, 1.777_777_777_777_777_7] {
            let (progresses, views) = plan
                .coverage_safe_views(aspect, max_count)
                .unwrap()
                .unwrap();
            assert!(progresses.len() >= 5);
            for index in 0..progresses.len() - 1 {
                for step in 0..=16 {
                    let progress = progresses[index]
                        + (progresses[index + 1] - progresses[index]) * step as f64 / 16.0;
                    let current = sample
                        .segment
                        .sample(progress)
                        .unwrap()
                        .to_params_for_mode(MandelbrotParams::default(), 0.0, AnimationMode::Deep)
                        .unwrap();
                    assert!(pair_contains_full_frame(
                        views[index],
                        views[index + 1],
                        current,
                        aspect,
                    ));
                }
            }
        }
    }

    #[test]
    fn palette_phase_is_zero_without_palette_animation() {
        let plan = KeyframePlan::from_waypoint_sample(
            &sample(0.4),
            MandelbrotParams::default(),
            AnimationConfig {
                zoom_speed: 1.0,
                ..AnimationConfig::default()
            },
            Duration::from_secs(5),
            9,
        )
        .unwrap();
        assert!(
            plan.views(3)
                .unwrap()
                .iter()
                .all(|view| view.palette_phase == 0.0)
        );
    }

    #[test]
    fn coverage_accepts_a_view_inside_either_pair_endpoint() {
        let plan = KeyframePlan::from_waypoint_sample(
            &sample(0.4),
            MandelbrotParams::default(),
            AnimationConfig {
                zoom_speed: 1.0,
                ..AnimationConfig::default()
            },
            Duration::ZERO,
            9,
        )
        .unwrap();
        let views = plan.views(9).unwrap();
        let current = sample(0.4)
            .waypoint
            .to_params(MandelbrotParams::default(), 0.0)
            .unwrap();
        assert!(pair_covers(views[3], views[4], current, 0.5625));
        let outside = MandelbrotParams {
            center_real: 50.0,
            ..current
        };
        assert!(!pair_covers(views[3], views[4], outside, 0.5625));
    }

    #[test]
    fn expanded_source_contains_full_frame_within_its_geometric_margin() {
        let current = MandelbrotParams {
            center_real: -0.5,
            center_imaginary: 0.25,
            view_width: 3.5,
            ..MandelbrotParams::default()
        };
        let source = MandelbrotParams {
            view_width: current.view_width * (1.0 + KEYFRAME_VIEW_MARGIN),
            ..current
        };
        let aspect = 0.5625;
        let horizontal_margin = current.view_width * KEYFRAME_VIEW_MARGIN * 0.5;
        let vertical_margin = horizontal_margin * aspect;
        let within_margin = MandelbrotParams {
            center_real: current.center_real + horizontal_margin * 0.99,
            center_imaginary: current.center_imaginary - vertical_margin * 0.99,
            ..current
        };
        assert!(view_contains_full_frame(source, within_margin, aspect));
        assert!(pair_contains_full_frame(
            source,
            source,
            within_margin,
            aspect
        ));

        let outside_vertical_margin = MandelbrotParams {
            center_imaginary: current.center_imaginary - vertical_margin * 1.01,
            ..current
        };
        assert!(!view_contains_full_frame(
            source,
            outside_vertical_margin,
            aspect
        ));
    }

    #[test]
    fn full_frame_containment_uses_high_low_center_differences_at_deep_scale() {
        let current = MandelbrotParams {
            view_width: 3.5e-16,
            center_real: -0.743643887037151,
            center_real_low: 0.0,
            ..MandelbrotParams::default()
        };
        let source = MandelbrotParams {
            view_width: current.view_width * (1.0 + KEYFRAME_VIEW_MARGIN),
            center_real_low: -current.view_width * KEYFRAME_VIEW_MARGIN * 0.25,
            ..current
        };
        assert!(view_contains_full_frame(source, current, 0.5625));
    }

    #[test]
    fn memory_capacity_preserves_endpoints_and_rejects_tiny_caches() {
        let (_, count) = keyframe_cache_capacity((2560, 1440), 9).unwrap().unwrap();
        assert_eq!(count, 9);
        let (frame_bytes, count) = keyframe_cache_capacity((7680, 4320), 9).unwrap().unwrap();
        assert_eq!(count, 2);
        assert!(frame_bytes * count <= KEYFRAME_CACHE_LIMIT_BYTES);
        assert!(
            keyframe_cache_capacity((20_000, 20_000), 9)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn keyframe_render_size_matches_pixel_blocks() {
        assert_eq!(
            keyframe_render_size((96, 72), 1.0, PixelStyle::default()).unwrap(),
            (96, 72)
        );
        assert_eq!(
            keyframe_render_size(
                (96, 72),
                1.0,
                PixelStyle {
                    size: 12,
                    rounded: false,
                }
            )
            .unwrap(),
            (8, 6)
        );
        assert_eq!(
            keyframe_render_size((1920, 1080), 0.5, PixelStyle::default()).unwrap(),
            (960, 540)
        );
    }
}
