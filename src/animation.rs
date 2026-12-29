use std::time::Duration;

use anyhow::{Result, bail};

use crate::mandelbrot::MandelbrotParams;

pub const MIN_SPEED: f64 = 0.1;
pub const MAX_SPEED: f64 = 10.0;
pub const MAX_SHALLOW_DEPTH: f64 = 64.0;
/// Deepest view still handled by the ordinary f64 scout/refinement path.
pub(crate) const MAX_F64_DEPTH: f64 = 32.0;
pub const MAX_DEEP_DEPTH: f64 = 1.0e20;
pub(crate) const DEFAULT_LOOP_SECONDS: f64 = 30.0;
const SHALLOW_ITERATIONS_PER_OCTAVE: f64 = 32.0;
/// Deep traversal retains the full iteration growth used by shallow rendering.
pub(crate) const DEEP_ITERATIONS_PER_OCTAVE: f64 = 32.0;

pub(crate) fn iteration_budget_for_depth(
    base_iterations: u32,
    depth: f64,
    mode: AnimationMode,
) -> u32 {
    let iterations_per_octave = if mode.is_deep() {
        DEEP_ITERATIONS_PER_OCTAVE
    } else {
        SHALLOW_ITERATIONS_PER_OCTAVE
    };
    base_iterations.saturating_add((iterations_per_octave * depth.log2()).round() as u32)
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum AnimationMode {
    #[default]
    Shallow,
    Deep,
}

impl AnimationMode {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Shallow => "shallow",
            Self::Deep => "deep",
        }
    }

    pub const fn max_depth(self) -> f64 {
        match self {
            Self::Shallow => MAX_SHALLOW_DEPTH,
            Self::Deep => MAX_DEEP_DEPTH,
        }
    }

    pub const fn is_deep(self) -> bool {
        matches!(self, Self::Deep)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimationConfig {
    pub mode: AnimationMode,
    /// Requested zoom-loop rate multiplier applied to the shared virtual clock.
    pub zoom_speed: f64,
    /// Independent palette-phase loop rate multiplier.
    pub palette_speed: f64,
    /// Maximum compositor frames to render per second.
    pub fps: u32,
    /// Starting center and zoom depth; depth is relative to the default view.
    pub start_real: f64,
    pub start_imaginary: f64,
    pub start_depth: f64,
}

impl Default for AnimationConfig {
    fn default() -> Self {
        Self {
            mode: AnimationMode::Shallow,
            zoom_speed: 1.0,
            palette_speed: 0.0,
            fps: 60,
            start_real: -0.5,
            start_imaginary: 0.0,
            start_depth: 1.0,
        }
    }
}

impl AnimationConfig {
    pub fn validate(self) -> Result<()> {
        validate_speed("--route-speed", self.zoom_speed)?;
        validate_speed("--color-speed", self.palette_speed)?;
        if !self.start_real.is_finite()
            || !self.start_imaginary.is_finite()
            || self.start_real.abs() > 100.0
            || self.start_imaginary.abs() > 100.0
        {
            bail!("--start coordinates must be finite and within -100..100");
        }
        if !self.start_depth.is_finite()
            || !(1.0..=self.mode.max_depth()).contains(&self.start_depth)
        {
            bail!(
                "--start depth must be between 1 and {} for {} traversal",
                self.mode.max_depth(),
                self.mode.name()
            );
        }
        Ok(())
    }

    /// Pause between presented frames. `fps == 0` means unlimited: a zero
    /// interval never holds a frame back.
    pub fn frame_interval(self) -> Duration {
        if self.fps == 0 {
            return Duration::ZERO;
        }
        Duration::from_secs_f64(1.0 / f64::from(self.fps))
    }

    pub fn effective_zoom_speed(self) -> f64 {
        effective_speed(self.zoom_speed)
    }

    pub fn effective_palette_speed(self) -> f64 {
        effective_speed(self.palette_speed)
    }

    pub fn progress(self, elapsed: Duration) -> f64 {
        self.progress_at_speed(elapsed, self.effective_zoom_speed())
    }

    pub(crate) fn progress_at_speed(self, elapsed: Duration, speed: f64) -> f64 {
        let phase = std::f64::consts::TAU * cycle_fraction(elapsed, speed);
        (1.0 - phase.cos()) * 0.5
    }

    pub(crate) fn sample_at_elapsed(
        self,
        base: MandelbrotParams,
        zoom_elapsed: Duration,
        palette_elapsed: Duration,
    ) -> MandelbrotParams {
        let progress = self.progress_at_speed(zoom_elapsed, 1.0);
        let palette_phase = palette_phase_at_speed(palette_elapsed, 1.0);
        self.sample_with_progress(base, progress, palette_phase)
    }

    pub(crate) fn palette_phase_at_elapsed(self, elapsed: Duration) -> f64 {
        palette_phase_at_speed(elapsed, 1.0)
    }

    /// Palette phase at a signed elapsed time. Keyframe plans extrapolate from
    /// the current palette clock to their sampled segment positions.
    pub(crate) fn palette_phase_at_seconds(self, seconds: f64) -> f64 {
        let phase = std::f64::consts::TAU * (seconds / DEFAULT_LOOP_SECONDS).rem_euclid(1.0);
        0.35 * phase.sin()
    }

    pub fn sample(self, base: MandelbrotParams, elapsed: Duration) -> MandelbrotParams {
        let progress = self.progress(elapsed);
        let palette_phase = palette_phase_at_speed(elapsed, self.effective_palette_speed());
        self.sample_with_progress(base, progress, palette_phase)
    }

    #[cfg(test)]
    pub(crate) fn sample_at_progress(
        self,
        base: MandelbrotParams,
        progress: f64,
    ) -> MandelbrotParams {
        self.sample_with_progress(base, progress.clamp(0.0, 1.0), 0.0)
    }

    fn sample_with_progress(
        self,
        base: MandelbrotParams,
        progress: f64,
        palette_phase: f64,
    ) -> MandelbrotParams {
        let mut frame = MandelbrotParams {
            palette_phase,
            ..base
        };

        let relative_depth = self.mode.max_depth() / self.start_depth;
        let depth = self.start_depth * relative_depth.powf(progress);
        frame.center_real = self.start_real;
        frame.center_imaginary = self.start_imaginary;
        frame.view_width = base.view_width / depth;
        frame.max_iterations = iteration_budget_for_depth(base.max_iterations, depth, self.mode);
        frame
    }
}

fn validate_speed(name: &str, speed: f64) -> Result<()> {
    if !speed.is_finite() || !(0.0..=MAX_SPEED).contains(&speed) {
        bail!("{name} must be between 0 and {MAX_SPEED}");
    }
    Ok(())
}

fn effective_speed(speed: f64) -> f64 {
    if speed <= 0.0 {
        0.0
    } else {
        speed.max(MIN_SPEED)
    }
}

fn cycle_fraction(elapsed: Duration, speed: f64) -> f64 {
    if speed <= 0.0 {
        return 0.0;
    }
    (elapsed.as_secs_f64() * speed / DEFAULT_LOOP_SECONDS).rem_euclid(1.0)
}

fn palette_phase_at_speed(elapsed: Duration, speed: f64) -> f64 {
    let phase = std::f64::consts::TAU * cycle_fraction(elapsed, speed);
    0.35 * phase.sin()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{
        AnimationConfig, AnimationMode, DEEP_ITERATIONS_PER_OCTAVE, MAX_DEEP_DEPTH,
        MAX_SHALLOW_DEPTH, MAX_SPEED, MIN_SPEED, SHALLOW_ITERATIONS_PER_OCTAVE,
    };
    use crate::mandelbrot::MandelbrotParams;

    #[test]
    fn shallow_and_deep_modes_keep_their_depth_limits() {
        assert_eq!(AnimationConfig::default().mode, AnimationMode::Shallow);
        assert_eq!(AnimationMode::Shallow.max_depth(), MAX_SHALLOW_DEPTH);
        assert_eq!(AnimationMode::Deep.max_depth(), MAX_DEEP_DEPTH);
        assert!(AnimationMode::Deep.is_deep());
        assert!(!AnimationMode::Shallow.is_deep());
    }

    #[test]
    fn zero_speeds_are_static_at_any_elapsed_time() {
        let base = MandelbrotParams::default();
        let config = AnimationConfig {
            zoom_speed: 0.0,
            ..AnimationConfig::default()
        };
        assert_eq!(config.mode, AnimationMode::Shallow);
        assert_eq!(config.zoom_speed, 0.0);
        assert_eq!(config.palette_speed, 0.0);
        assert_eq!(config.sample(base, Duration::ZERO), base);
        assert_eq!(config.sample(base, Duration::from_secs(90)), base);
    }

    #[test]
    fn start_coordinates_and_depth_set_the_initial_view() {
        let base = MandelbrotParams::default();
        let config = AnimationConfig {
            start_real: -0.75,
            start_imaginary: 0.1,
            start_depth: 8.0,
            ..AnimationConfig::default()
        };
        let start = config.sample(base, Duration::ZERO);

        assert_eq!(start.center_real, -0.75);
        assert_eq!(start.center_imaginary, 0.1);
        assert!((start.view_width - base.view_width / 8.0).abs() < 1e-12);
        assert_eq!(
            start.max_iterations,
            base.max_iterations + (32.0 * 8.0_f64.log2()).round() as u32
        );
    }

    #[test]
    fn palette_speed_animates_colors_without_changing_the_view() {
        let base = MandelbrotParams::default();
        let config = AnimationConfig {
            zoom_speed: 0.0,
            palette_speed: 1.0,
            ..AnimationConfig::default()
        };
        let start = config.sample(base, Duration::ZERO);
        let quarter = config.sample(base, Duration::from_millis(7_500));
        let end = config.sample(base, Duration::from_secs(30));
        assert_eq!(start.view_width, base.view_width);
        assert_eq!(quarter.view_width, base.view_width);
        assert!(quarter.palette_phase > 0.3);
        assert!((start.palette_phase - end.palette_phase).abs() < 1e-12);
    }

    #[test]
    fn zoom_and_palette_speeds_advance_independently() {
        let base = MandelbrotParams::default();
        let config = AnimationConfig {
            zoom_speed: 0.0,
            palette_speed: 1.0,
            ..AnimationConfig::default()
        };
        let frame = config.sample(base, Duration::from_millis(7_500));
        assert_eq!(frame.view_width, base.view_width);
        assert!(frame.palette_phase > 0.3);

        let faster_zoom = AnimationConfig {
            zoom_speed: 2.0,
            palette_speed: 0.5,
            ..AnimationConfig::default()
        };
        let frame = faster_zoom.sample(base, Duration::from_millis(7_500));
        assert!((frame.view_width - base.view_width / MAX_SHALLOW_DEPTH).abs() < 1e-12);
        assert!((frame.palette_phase - 0.35 * (std::f64::consts::PI / 4.0).sin()).abs() < 1e-12);
    }

    #[test]
    fn shallow_traversal_returns_to_its_start_and_reaches_its_depth_limit() {
        let base = MandelbrotParams::default();
        let config = AnimationConfig {
            zoom_speed: 1.0,
            ..AnimationConfig::default()
        };
        let start = config.sample(base, Duration::ZERO);
        let deepest = config.sample(base, Duration::from_secs(15));
        let end = config.sample(base, Duration::from_secs(30));
        assert_eq!(start.view_width, base.view_width);
        assert!((deepest.view_width - base.view_width / MAX_SHALLOW_DEPTH).abs() < 1e-12);
        assert_eq!(deepest.center_real, config.start_real);
        assert_eq!(deepest.center_imaginary, config.start_imaginary);
        assert!((start.view_width - end.view_width).abs() < 1e-12);
        assert_eq!(deepest.palette_phase, 0.0);
        assert!(deepest.max_iterations > base.max_iterations);
    }

    #[test]
    fn deep_traversal_reaches_the_deep_limit_without_changing_center() {
        let base = MandelbrotParams::default();
        let config = AnimationConfig {
            mode: AnimationMode::Deep,
            zoom_speed: 1.0,
            ..AnimationConfig::default()
        };
        let deepest = config.sample(base, Duration::from_secs(15));
        assert!(
            (deepest.view_width - base.view_width / MAX_DEEP_DEPTH).abs() / deepest.view_width
                < 1e-12
        );
        assert_eq!(deepest.center_real, config.start_real);
        assert_eq!(deepest.center_imaginary, config.start_imaginary);
    }

    #[test]
    fn deep_iteration_budget_matches_shallow_rate() {
        let base = MandelbrotParams::default();
        let depth = 1.0e10;
        let config = AnimationConfig {
            mode: AnimationMode::Deep,
            start_depth: depth,
            ..AnimationConfig::default()
        };
        let deep = config.sample(base, Duration::ZERO);
        let shallow_budget =
            base.max_iterations + (SHALLOW_ITERATIONS_PER_OCTAVE * depth.log2()).round() as u32;
        assert_eq!(
            deep.max_iterations,
            base.max_iterations + (DEEP_ITERATIONS_PER_OCTAVE * depth.log2()).round() as u32
        );
        assert_eq!(deep.max_iterations, shallow_budget);
    }

    #[test]
    fn keyframe_progress_samples_match_plain_zoom_geometry() {
        let base = MandelbrotParams::default();
        let config = AnimationConfig {
            zoom_speed: 1.0,
            ..AnimationConfig::default()
        };
        for (progress, elapsed) in [
            (0.0, Duration::ZERO),
            (0.25, Duration::from_secs_f64(30.0 / 6.0)),
            (0.5, Duration::from_secs_f64(7.5)),
            (1.0, Duration::from_secs(15)),
        ] {
            let sampled = config.sample_at_progress(base, progress);
            let animated = config.sample(base, elapsed);
            assert!((sampled.view_width - animated.view_width).abs() < 1e-12);
            assert!((sampled.center_real - animated.center_real).abs() < 1e-12);
            assert!((sampled.center_imaginary - animated.center_imaginary).abs() < 1e-12);
            assert_eq!(sampled.max_iterations, animated.max_iterations);
        }
    }

    #[test]
    fn zoom_speed_scales_zoom_loop_duration() {
        let base = MandelbrotParams::default();
        let standard = AnimationConfig {
            zoom_speed: 1.0,
            ..AnimationConfig::default()
        };
        assert_eq!(standard.zoom_speed, 1.0);
        let standard_midpoint = standard.sample(base, Duration::from_secs(15));

        for (zoom_speed, elapsed) in [
            (2.0, Duration::from_millis(7_500)),
            (0.5, Duration::from_secs(30)),
        ] {
            let config = AnimationConfig {
                zoom_speed,
                ..standard
            };
            let midpoint = config.sample(base, elapsed);
            assert!((midpoint.view_width - standard_midpoint.view_width).abs() < 1e-12);
            assert!((midpoint.center_real - standard_midpoint.center_real).abs() < 1e-12);
        }
    }

    #[test]
    fn fps_zero_means_unlimited_and_any_positive_rate_is_accepted() {
        for fps in [0, 120, 121, 240, u32::MAX] {
            assert!(
                AnimationConfig {
                    fps,
                    ..AnimationConfig::default()
                }
                .validate()
                .is_ok(),
                "fps {fps} should validate"
            );
        }
        assert_eq!(
            AnimationConfig {
                fps: 0,
                ..AnimationConfig::default()
            }
            .frame_interval(),
            Duration::ZERO
        );
        assert_eq!(
            AnimationConfig {
                fps: 60,
                ..AnimationConfig::default()
            }
            .frame_interval(),
            Duration::from_secs_f64(1.0 / 60.0)
        );
    }

    #[test]
    fn rejects_out_of_range_animation_controls() {
        assert!(
            AnimationConfig {
                start_depth: MAX_SHALLOW_DEPTH,
                ..AnimationConfig::default()
            }
            .validate()
            .is_ok()
        );
        assert!(
            AnimationConfig {
                start_depth: MAX_SHALLOW_DEPTH + 1.0,
                ..AnimationConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            AnimationConfig {
                mode: AnimationMode::Deep,
                start_depth: MAX_DEEP_DEPTH,
                ..AnimationConfig::default()
            }
            .validate()
            .is_ok()
        );
        assert!(
            AnimationConfig {
                mode: AnimationMode::Deep,
                start_depth: MAX_DEEP_DEPTH * 2.0,
                ..AnimationConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            AnimationConfig {
                zoom_speed: f64::NAN,
                ..AnimationConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            AnimationConfig {
                zoom_speed: 0.01,
                ..AnimationConfig::default()
            }
            .validate()
            .is_ok()
        );
        assert!(
            AnimationConfig {
                zoom_speed: -0.01,
                ..AnimationConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            AnimationConfig {
                zoom_speed: 10.1,
                ..AnimationConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            AnimationConfig {
                palette_speed: f64::INFINITY,
                ..AnimationConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            AnimationConfig {
                palette_speed: -0.1,
                ..AnimationConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            AnimationConfig {
                start_real: f64::NAN,
                ..AnimationConfig::default()
            }
            .validate()
            .is_err()
        );
        for speed in [0.0, MIN_SPEED, MAX_SPEED] {
            assert!(
                AnimationConfig {
                    zoom_speed: speed,
                    palette_speed: speed,
                    ..AnimationConfig::default()
                }
                .validate()
                .is_ok()
            );
        }
        assert_eq!(
            AnimationConfig {
                zoom_speed: 0.01,
                ..AnimationConfig::default()
            }
            .effective_zoom_speed(),
            MIN_SPEED
        );
        assert_eq!(
            AnimationConfig {
                palette_speed: 0.01,
                ..AnimationConfig::default()
            }
            .effective_palette_speed(),
            MIN_SPEED
        );
    }
}
