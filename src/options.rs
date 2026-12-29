use std::{
    env,
    ffi::OsStr,
    fs,
    io::{Read, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    str::FromStr,
};

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;

use crate::{
    animation::{AnimationConfig, AnimationMode, MIN_SPEED},
    mandelbrot::{
        ColorScheme, CrtSettings, FilmGrainSettings, MAX_FILM_GRAIN_STRENGTH, MAX_PIXEL_SIZE,
        MAX_RESOLUTION_SCALE, MIN_PIXEL_SIZE, MIN_RESOLUTION_SCALE, PixelStyle, RenderOptions,
        ScreenDistortionSettings, validate_pixel_style,
    },
    traversal::SplitMix64,
};

pub const MIN_DETAIL_LEVEL: u32 = 1;
pub const MAX_DETAIL_LEVEL: u32 = 100;
const MAX_FILM_GRAIN_INTENSITY: u32 = 100;
const MIN_FILM_GRAIN_SIZE: u32 = 1;
const MAX_FILM_GRAIN_SIZE: u32 = 17;
const MAX_FILM_GRAIN_COLOR: u32 = 100;
const MAX_CRT_SETTING: u32 = 100;
const MAX_DISTORTION_STRENGTH: u32 = 100;
/// Equivalent to smooth quality 25; caps deep-mode resolution for throughput.
const DEEP_PERFORMANCE_MAX_SCALE: f64 = 0.431_818_181_818_181_8;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RendererMode {
    #[default]
    Auto,
    Cpu,
    Gpu,
    DeepGpu,
    /// Deep GPU traversal with the experimental scaled-f32 inner loop.
    DeepGpuFast,
}

/// Permanent CLI-only output selector; intentionally not config- or feature-gated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TestScreenSelection {
    Number(NonZeroUsize),
    All,
}

impl TestScreenSelection {
    fn parse(value: &str) -> Result<Self> {
        if value == "all" {
            return Ok(Self::All);
        }
        let number = value
            .parse::<NonZeroUsize>()
            .map_err(|_| anyhow!("--test-screen must be a positive display number or 'all'"))?;
        Ok(Self::Number(number))
    }
}

impl RendererMode {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "cpu" => Some(Self::Cpu),
            "gpu" => Some(Self::Gpu),
            "deep-gpu" => Some(Self::DeepGpu),
            "deep-gpu-fast" => Some(Self::DeepGpuFast),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::DeepGpu => "deep-gpu",
            Self::DeepGpuFast => "deep-gpu-fast",
        }
    }

    const fn animation_mode(self) -> AnimationMode {
        if matches!(self, Self::DeepGpu | Self::DeepGpuFast) {
            AnimationMode::Deep
        } else {
            AnimationMode::Shallow
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RenderPreset {
    #[default]
    Smooth,
    Retro,
    RetroRounded,
}

impl RenderPreset {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "smooth" => Some(Self::Smooth),
            "retro" => Some(Self::Retro),
            "retro-rounded" => Some(Self::RetroRounded),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Smooth => "smooth",
            Self::Retro => "retro",
            Self::RetroRounded => "retro-rounded",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub headless: bool,
    pub color_scheme: ColorScheme,
    pub animation: AnimationConfig,
    pub renderer: RendererMode,
    pub preset: RenderPreset,
    pub detail_level: u32,
    pub fxaa: bool,
    pub show_fps: bool,
    pub test_mode: bool,
    pub test_screen: Option<TestScreenSelection>,
    pub film_grain: FilmGrainOptions,
    pub crt: CrtOptions,
    pub screen_distortion: ScreenDistortionOptions,
    pub seed: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilmGrainOptions {
    pub enabled: bool,
    pub intensity: u32,
    pub size: u32,
    pub color: u32,
    random_seed: Option<u32>,
}

impl Default for FilmGrainOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            intensity: 25,
            size: 1,
            color: 20,
            random_seed: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrtOptions {
    pub enabled: bool,
    pub scanlines: u32,
    pub vignette: u32,
}

impl Default for CrtOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            scanlines: 35,
            vignette: 20,
        }
    }
}

impl CrtOptions {
    fn validate(self) -> Result<()> {
        if self.scanlines > MAX_CRT_SETTING {
            bail!("--crt-scanlines must be between 0 and {MAX_CRT_SETTING}");
        }
        if self.vignette > MAX_CRT_SETTING {
            bail!("--crt-vignette must be between 0 and {MAX_CRT_SETTING}");
        }
        Ok(())
    }

    fn render_settings(self) -> Option<CrtSettings> {
        self.enabled.then_some(CrtSettings {
            scanlines: self.scanlines as f32 / MAX_CRT_SETTING as f32,
            vignette: self.vignette as f32 / MAX_CRT_SETTING as f32,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenDistortionOptions {
    pub enabled: bool,
    pub strength: u32,
    random_seed: Option<u32>,
}

impl Default for ScreenDistortionOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            strength: 35,
            random_seed: None,
        }
    }
}

impl ScreenDistortionOptions {
    fn validate(self) -> Result<()> {
        if self.strength > MAX_DISTORTION_STRENGTH {
            bail!("--distortion-strength must be between 0 and {MAX_DISTORTION_STRENGTH}");
        }
        Ok(())
    }

    fn render_settings(self) -> Option<ScreenDistortionSettings> {
        self.enabled.then_some(ScreenDistortionSettings {
            strength: self.strength as f32 / MAX_DISTORTION_STRENGTH as f32,
            random_seed: self.random_seed.unwrap_or_default(),
        })
    }
}

impl FilmGrainOptions {
    fn validate(self) -> Result<()> {
        if self.intensity > MAX_FILM_GRAIN_INTENSITY {
            bail!("--film-grain-intensity must be between 0 and {MAX_FILM_GRAIN_INTENSITY}");
        }
        if !(MIN_FILM_GRAIN_SIZE..=MAX_FILM_GRAIN_SIZE).contains(&self.size) {
            bail!(
                "--film-grain-size must be between {MIN_FILM_GRAIN_SIZE} and {MAX_FILM_GRAIN_SIZE}"
            );
        }
        if self.color > MAX_FILM_GRAIN_COLOR {
            bail!("--film-grain-color must be between 0 and {MAX_FILM_GRAIN_COLOR}");
        }
        Ok(())
    }

    fn render_settings(self) -> Option<FilmGrainSettings> {
        self.enabled.then_some(FilmGrainSettings {
            strength: self.intensity as f32 * (MAX_FILM_GRAIN_STRENGTH as f32 / 100.0),
            size: self.size - MIN_FILM_GRAIN_SIZE,
            color: self.color as f32 / 100.0,
            random_seed: self.random_seed.unwrap_or_default(),
        })
    }
}

impl Default for Options {
    fn default() -> Self {
        Self {
            headless: false,
            color_scheme: ColorScheme::default(),
            animation: AnimationConfig::default(),
            renderer: RendererMode::default(),
            preset: RenderPreset::default(),
            detail_level: MAX_DETAIL_LEVEL,
            fxaa: false,
            show_fps: false,
            test_mode: false,
            test_screen: None,
            film_grain: FilmGrainOptions::default(),
            crt: CrtOptions::default(),
            screen_distortion: ScreenDistortionOptions::default(),
            seed: None,
        }
    }
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    palette: Option<String>,
    renderer: Option<String>,
    preset: Option<String>,
    quality: Option<u32>,
    fxaa: Option<bool>,
    show_fps: Option<bool>,
    route_speed: Option<f64>,
    color_speed: Option<f64>,
    fps_limit: Option<u32>,
    start: Option<Vec<f64>>,
    film_grain: Option<FileFilmGrain>,
    crt: Option<FileCrt>,
    screen_distortion: Option<FileScreenDistortion>,
    seed: Option<u64>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileFilmGrain {
    enabled: Option<bool>,
    intensity: Option<u32>,
    size: Option<u32>,
    color: Option<u32>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileCrt {
    enabled: Option<bool>,
    scanlines: Option<u32>,
    vignette: Option<u32>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileScreenDistortion {
    enabled: Option<bool>,
    strength: Option<u32>,
}

impl Options {
    pub fn initialize_random_seeds(&mut self) -> Result<()> {
        if self.seed.is_none() && self.animation.effective_zoom_speed() > 0.0 {
            self.seed = Some(os_random_seed()?);
        }
        if self.film_grain.enabled
            && self.film_grain.intensity > 0
            && self.film_grain.random_seed.is_none()
        {
            self.film_grain.random_seed = Some(os_random_seed()? as u32);
        }
        if self.screen_distortion.enabled
            && self.screen_distortion.strength > 0
            && self.screen_distortion.random_seed.is_none()
        {
            self.screen_distortion.random_seed = Some(os_random_seed()? as u32);
        }
        Ok(())
    }

    pub fn render_options(&self) -> RenderOptions {
        let detail = self.detail_level.clamp(MIN_DETAIL_LEVEL, MAX_DETAIL_LEVEL);
        let fraction =
            f64::from(detail - MIN_DETAIL_LEVEL) / f64::from(MAX_DETAIL_LEVEL - MIN_DETAIL_LEVEL);

        let mut render_options = match self.preset {
            RenderPreset::Smooth => RenderOptions {
                resolution_scale: MIN_RESOLUTION_SCALE
                    + fraction * (MAX_RESOLUTION_SCALE - MIN_RESOLUTION_SCALE),
                fxaa: self.fxaa,
                pixel_style: PixelStyle::default(),
                film_grain: self.film_grain.render_settings(),
                crt: self.crt.render_settings(),
                screen_distortion: self.screen_distortion.render_settings(),
            },
            RenderPreset::Retro | RenderPreset::RetroRounded => {
                let min_log = f64::from(MIN_PIXEL_SIZE).ln();
                let max_log = f64::from(MAX_PIXEL_SIZE).ln();
                let pixel_size = (max_log + fraction * (min_log - max_log)).exp().round() as u32;
                RenderOptions {
                    resolution_scale: MAX_RESOLUTION_SCALE,
                    fxaa: self.fxaa,
                    pixel_style: PixelStyle {
                        size: pixel_size,
                        rounded: self.preset == RenderPreset::RetroRounded
                            && pixel_size > MIN_PIXEL_SIZE,
                    },
                    film_grain: self.film_grain.render_settings(),
                    crt: self.crt.render_settings(),
                    screen_distortion: self.screen_distortion.render_settings(),
                }
            }
        };
        if self.animation.mode.is_deep() {
            render_options.resolution_scale = render_options
                .resolution_scale
                .min(DEEP_PERFORMANCE_MAX_SCALE);
        }
        render_options
    }
}

pub fn parse() -> Result<Option<Options>> {
    let (args, specified_config_path) = extract_config_path(env::args().skip(1).collect())?;
    let missing_is_default = specified_config_path.is_none();
    let config_path = specified_config_path.or_else(default_config_path);
    parse_with_config(args, config_path.as_deref(), missing_is_default)
}

fn extract_config_path(args: Vec<String>) -> Result<(Vec<String>, Option<PathBuf>)> {
    let mut remaining = Vec::with_capacity(args.len());
    let mut config_path = None;
    let mut index = 0;
    while index < args.len() {
        let raw = args[index].as_str();
        let (key, inline_value) = if raw.starts_with("--") {
            raw.split_once('=')
                .map_or((raw, None), |(key, value)| (key, Some(value)))
        } else {
            (raw, None)
        };
        if matches!(key, "-h" | "--help") {
            remaining.extend(args[index..].iter().cloned());
            break;
        }
        if key == "--config" {
            let value = match inline_value {
                Some(value) => value,
                None => {
                    index += 1;
                    args.get(index)
                        .map(String::as_str)
                        .ok_or_else(|| anyhow!("--config needs a path"))?
                }
            };
            if value.is_empty() {
                bail!("--config needs a non-empty path");
            }
            config_path = Some(PathBuf::from(value));
        } else {
            remaining.push(raw.to_owned());
        }
        index += 1;
    }
    Ok((remaining, config_path))
}

fn default_config_path() -> Option<PathBuf> {
    let xdg_config_home = env::var_os("XDG_CONFIG_HOME");
    let home = env::var_os("HOME");
    config_path_from_env(xdg_config_home.as_deref(), home.as_deref())
}

fn config_path_from_env(xdg_config_home: Option<&OsStr>, home: Option<&OsStr>) -> Option<PathBuf> {
    let config_home = xdg_config_home
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| {
            let home = PathBuf::from(home?);
            home.is_absolute().then(|| home.join(".config"))
        })?;
    Some(
        config_home
            .join("mandelbrot-screensaver")
            .join("config.toml"),
    )
}

fn load_config(path: &Path) -> Result<Options> {
    let contents = match fs::read_to_string(path) {
        Ok(contents) => contents,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            create_default_config(path)?;
            fs::read_to_string(path)
                .with_context(|| format!("reading generated config file {}", path.display()))?
        }
        Err(error) => {
            return Err(error).with_context(|| format!("reading config file {}", path.display()));
        }
    };
    parse_config(&contents).with_context(|| format!("loading config file {}", path.display()))
}

fn create_default_config(path: &Path) -> Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .with_context(|| format!("creating config directory {}", parent.display()))?;

    let mut file = match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
    {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => return Ok(()),
        Err(error) => {
            return Err(error).with_context(|| format!("creating config file {}", path.display()));
        }
    };
    file.write_all(include_bytes!("../config.example.toml"))
        .with_context(|| format!("writing config file {}", path.display()))?;
    file.sync_all()
        .with_context(|| format!("syncing config file {}", path.display()))
}

fn load_config_with_missing_default(path: &Path, missing_is_default: bool) -> Result<Options> {
    if missing_is_default {
        return load_config(path);
    }
    let contents = match fs::read_to_string(path) {
        Ok(contents) => contents,
        Err(error) => {
            return Err(error).with_context(|| format!("reading config file {}", path.display()));
        }
    };
    parse_config(&contents).with_context(|| format!("loading config file {}", path.display()))
}

fn parse_config(contents: &str) -> Result<Options> {
    let config: FileConfig = toml::from_str(contents).context("parsing TOML values")?;
    let mut options = Options::default();

    if let Some(value) = config.palette {
        options.color_scheme = parse_color_scheme(&value).context("config key `palette`")?;
    }
    if let Some(value) = config.renderer {
        options.renderer = RendererMode::parse(&value).ok_or_else(|| {
            anyhow!(
                "config key `renderer`: unknown renderer '{value}' (choose from auto, cpu, gpu, deep-gpu, deep-gpu-fast)"
            )
        })?;
        options.animation.mode = options.renderer.animation_mode();
    }
    if let Some(value) = config.preset {
        options.preset = RenderPreset::parse(&value).ok_or_else(|| {
            anyhow!(
                "config key `preset`: unknown preset '{value}' (choose from smooth, retro, retro-rounded)"
            )
        })?;
    }
    if let Some(value) = config.quality {
        options.detail_level = value;
    }
    if let Some(value) = config.fxaa {
        options.fxaa = value;
    }
    if let Some(value) = config.show_fps {
        options.show_fps = value;
    }
    if let Some(value) = config.route_speed {
        options.animation.zoom_speed = normalize_speed(value);
    }
    if let Some(value) = config.color_speed {
        options.animation.palette_speed = normalize_speed(value);
    }
    if let Some(value) = config.fps_limit {
        options.animation.fps = value;
    }
    if let Some(start) = config.start {
        if !(2..=3).contains(&start.len()) {
            bail!("config key `start` must contain REAL, IMAGINARY[, DEPTH]");
        }
        options.animation.start_real = start[0];
        options.animation.start_imaginary = start[1];
        if let Some(depth) = start.get(2) {
            options.animation.start_depth = *depth;
        }
    }
    if let Some(film_grain) = config.film_grain {
        if let Some(value) = film_grain.enabled {
            options.film_grain.enabled = value;
        }
        if let Some(value) = film_grain.intensity {
            options.film_grain.intensity = value;
        }
        if let Some(value) = film_grain.size {
            options.film_grain.size = value;
        }
        if let Some(value) = film_grain.color {
            options.film_grain.color = value;
        }
    }
    if let Some(crt) = config.crt {
        if let Some(value) = crt.enabled {
            options.crt.enabled = value;
        }
        if let Some(value) = crt.scanlines {
            options.crt.scanlines = value;
        }
        if let Some(value) = crt.vignette {
            options.crt.vignette = value;
        }
    }
    if let Some(screen_distortion) = config.screen_distortion {
        if let Some(value) = screen_distortion.enabled {
            options.screen_distortion.enabled = value;
        }
        if let Some(value) = screen_distortion.strength {
            options.screen_distortion.strength = value;
        }
    }
    options.seed = config.seed;
    Ok(options)
}

fn parse_from(args: impl IntoIterator<Item = String>) -> Result<Option<Options>> {
    parse_from_with_options(args, Options::default())
}

fn parse_with_config(
    args: Vec<String>,
    config_path: Option<&Path>,
    missing_is_default: bool,
) -> Result<Option<Options>> {
    if args.iter().any(|arg| {
        matches!(
            arg.split_once('=').map_or(arg.as_str(), |(key, _)| key),
            "-h" | "--help"
        )
    }) {
        return parse_from(args);
    }

    let defaults = match config_path {
        Some(path) if missing_is_default => load_config(path)?,
        Some(path) => load_config_with_missing_default(path, false)?,
        None => Options::default(),
    };
    parse_from_with_options(args, defaults)
}

fn parse_from_with_options(
    args: impl IntoIterator<Item = String>,
    mut out: Options,
) -> Result<Option<Options>> {
    let args: Vec<String> = args.into_iter().collect();
    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (key, inline_value) = if raw.starts_with("--") {
            raw.split_once('=')
                .map_or((raw, None), |(key, value)| (key, Some(value)))
        } else {
            (raw, None)
        };
        match key {
            "-h" | "--help" => return Ok(None),
            "--headless" => {
                reject_inline_value(key, inline_value)?;
                out.headless = true;
            }
            "--fxaa" => {
                reject_inline_value(key, inline_value)?;
                out.fxaa = true;
            }
            "--no-fxaa" => {
                reject_inline_value(key, inline_value)?;
                out.fxaa = false;
            }
            "--show-fps" => {
                reject_inline_value(key, inline_value)?;
                out.show_fps = true;
            }
            "--no-show-fps" => {
                reject_inline_value(key, inline_value)?;
                out.show_fps = false;
            }
            "--test-mode" => {
                reject_inline_value(key, inline_value)?;
                out.test_mode = true;
            }
            "--test-screen" => {
                let value = take_value(&args, &mut i, inline_value, key)?;
                out.test_screen = Some(TestScreenSelection::parse(&value)?);
            }
            "--film-grain" => {
                reject_inline_value(key, inline_value)?;
                out.film_grain.enabled = true;
            }
            "--no-film-grain" => {
                reject_inline_value(key, inline_value)?;
                out.film_grain.enabled = false;
            }
            "--film-grain-intensity" => {
                let value = take_value(&args, &mut i, inline_value, key)?;
                out.film_grain.intensity = parse_value(key, &value)?;
            }
            "--film-grain-size" => {
                let value = take_value(&args, &mut i, inline_value, key)?;
                out.film_grain.size = parse_value(key, &value)?;
            }
            "--film-grain-color" => {
                let value = take_value(&args, &mut i, inline_value, key)?;
                out.film_grain.color = parse_value(key, &value)?;
            }
            "--crt" => {
                reject_inline_value(key, inline_value)?;
                out.crt.enabled = true;
            }
            "--no-crt" => {
                reject_inline_value(key, inline_value)?;
                out.crt.enabled = false;
            }
            "--crt-scanlines" => {
                let value = take_value(&args, &mut i, inline_value, key)?;
                out.crt.scanlines = parse_value(key, &value)?;
            }
            "--crt-vignette" => {
                let value = take_value(&args, &mut i, inline_value, key)?;
                out.crt.vignette = parse_value(key, &value)?;
            }
            "--screen-distortion" => {
                reject_inline_value(key, inline_value)?;
                out.screen_distortion.enabled = true;
            }
            "--no-screen-distortion" => {
                reject_inline_value(key, inline_value)?;
                out.screen_distortion.enabled = false;
            }
            "--distortion-strength" => {
                let value = take_value(&args, &mut i, inline_value, key)?;
                out.screen_distortion.strength = parse_value(key, &value)?;
            }
            "--seed" => {
                let value = take_value(&args, &mut i, inline_value, key)?;
                out.seed = Some(parse_value(key, &value)?);
            }
            "--palette" => {
                let value = take_value(&args, &mut i, inline_value, "--palette")?;
                out.color_scheme = parse_color_scheme(&value)?;
            }
            "--preset" => {
                let value = take_value(&args, &mut i, inline_value, key)?;
                out.preset = RenderPreset::parse(&value).ok_or_else(|| {
                    anyhow!("unknown preset '{value}' (choose from smooth, retro, retro-rounded)")
                })?;
            }
            "--quality" => {
                let value = take_value(&args, &mut i, inline_value, "--quality")?;
                out.detail_level = parse_value("--quality", &value)?;
            }
            "--renderer" => {
                let value = take_value(&args, &mut i, inline_value, key)?;
                out.renderer = RendererMode::parse(&value).ok_or_else(|| {
                    anyhow!(
                        "unknown renderer '{value}' (choose from auto, cpu, gpu, deep-gpu, deep-gpu-fast)"
                    )
                })?;
                out.animation.mode = out.renderer.animation_mode();
            }
            "--route-speed" => {
                let value = take_value(&args, &mut i, inline_value, key)?;
                out.animation.zoom_speed = normalize_speed(parse_value(key, &value)?);
            }
            "--color-speed" => {
                let value = take_value(&args, &mut i, inline_value, "--color-speed")?;
                out.animation.palette_speed =
                    normalize_speed(parse_value("--color-speed", &value)?);
            }
            "--start" => {
                let value = take_value(&args, &mut i, inline_value, key)?;
                parse_start(&value, &mut out.animation)?;
            }
            "--fps-limit" => {
                let value = take_value(&args, &mut i, inline_value, "--fps-limit")?;
                out.animation.fps = parse_value("--fps-limit", &value)?;
            }
            _ => bail!("unknown arg {raw}"),
        }
        i += 1;
    }
    out.animation.validate()?;
    out.film_grain.validate()?;
    out.crt.validate()?;
    out.screen_distortion.validate()?;
    if out.headless && out.show_fps {
        bail!("--show-fps requires a Wayland display");
    }
    if out.headless && out.test_mode {
        bail!("--test-mode requires a Wayland display");
    }
    if out.headless && out.test_screen.is_some() {
        bail!("--test-screen requires a Wayland display");
    }
    if matches!(
        out.renderer,
        RendererMode::DeepGpu | RendererMode::DeepGpuFast
    ) {
        #[cfg(not(feature = "gpu-deep-zoom-prototype"))]
        bail!(
            "--renderer=deep-gpu/deep-gpu-fast requires a build with the gpu-deep-zoom Cargo feature"
        );
    }
    validate_detail_level(out.detail_level)?;
    validate_pixel_style(out.render_options().pixel_style)?;
    Ok(Some(out))
}

fn validate_detail_level(level: u32) -> Result<()> {
    if !(MIN_DETAIL_LEVEL..=MAX_DETAIL_LEVEL).contains(&level) {
        bail!("--quality must be between {MIN_DETAIL_LEVEL} and {MAX_DETAIL_LEVEL}");
    }
    Ok(())
}

fn os_random_seed() -> Result<u64> {
    let mut bytes = [0; 8];
    std::fs::File::open("/dev/urandom")
        .context("opening OS random seed source")?
        .read_exact(&mut bytes)
        .context("reading OS random seed")?;
    Ok(SplitMix64::new(u64::from_ne_bytes(bytes)).next_u64())
}

fn parse_start(value: &str, animation: &mut AnimationConfig) -> Result<()> {
    let coordinates: Vec<_> = value.split(',').map(str::trim).collect();
    if !(2..=3).contains(&coordinates.len()) {
        bail!("--start must be REAL,IMAGINARY[,DEPTH]");
    }
    let real = parse_value("--start real coordinate", coordinates[0])?;
    let imaginary = parse_value("--start imaginary coordinate", coordinates[1])?;
    let depth = if let Some(depth) = coordinates.get(2) {
        parse_value("--start depth", depth)?
    } else {
        animation.start_depth
    };
    animation.start_real = real;
    animation.start_imaginary = imaginary;
    animation.start_depth = depth;
    Ok(())
}

fn take_value(
    args: &[String],
    index: &mut usize,
    inline: Option<&str>,
    name: &str,
) -> Result<String> {
    if let Some(value) = inline {
        return Ok(value.to_owned());
    }
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| anyhow!("{name} needs a value"))
}

fn parse_value<T>(name: &str, value: &str) -> Result<T>
where
    T: FromStr,
    T::Err: std::fmt::Display,
{
    value
        .parse()
        .map_err(|error| anyhow!("{name} has invalid value '{value}': {error}"))
}

fn parse_color_scheme(value: &str) -> Result<ColorScheme> {
    ColorScheme::parse(value).ok_or_else(|| {
        anyhow::anyhow!(
            "unknown palette '{value}' (choose from {})",
            ColorScheme::names()
        )
    })
}

fn normalize_speed(speed: f64) -> f64 {
    if speed > 0.0 && speed < MIN_SPEED {
        MIN_SPEED
    } else {
        speed
    }
}

fn reject_inline_value(name: &str, value: Option<&str>) -> Result<()> {
    if value.is_some() {
        bail!("{name} does not take a value");
    }
    Ok(())
}

pub fn print_help() {
    print!(
        r#"mandelbrot-screensaver — Explore the Mandelbrot set

Usage:
  mandelbrot-screensaver [options]

Configuration
  --config PATH             Use a different settings file
  -h, --help                Show this help

Appearance
  --palette NAME            deep-blue, fire, ice, forest, sunset, purple, grayscale,
                            neon, amber, green (default: deep-blue)
  --preset NAME             smooth, retro, retro-rounded (default: smooth)
  --quality N               1–100 (default: 100)
  --fxaa                    Enable edge smoothing
  --no-fxaa                 Disable edge smoothing

Effects
  --film-grain              Enable film grain (default: off)
  --no-film-grain           Disable film grain
  --film-grain-intensity N  0–100% (default: 25)
  --film-grain-size N       1–17 pixels (default: 1)
  --film-grain-color N      0–100% color (default: 20; 0=monochrome)

  --crt                     Enable scanlines and vignette (default: off)
  --no-crt                  Disable CRT effect
  --crt-scanlines N         0–100% (default: 35)
  --crt-vignette N          0–100% (default: 20)

  --screen-distortion       Enable occasional screen glitch bursts (default: off)
  --no-screen-distortion    Disable screen distortion
  --distortion-strength N   0–100% (default: 35)

Animation
  --start X,Y[,Z]           Starting point and zoom (default: -0.5,0,1)
  --route-speed N           Route speed; 0 turns traversal off (default: 1)
  --color-speed N           Color animation speed; 0 turns it off (default: 0)
  --seed N                  Use a repeatable route (random by default)

Advanced
  --renderer MODE           auto, cpu, gpu, deep-gpu, deep-gpu-fast (default: auto)
  --fps-limit N             Frame-rate limit in Hz; 0 means unlimited (default: 60)
  --show-fps                Show the FPS counter
  --no-show-fps             Hide the FPS counter

Testing
  --headless                Run a render test without opening a window
  --test-mode               Ignore input except Q or Esc
  --test-screen <n|all>     Select display(s) for testing; 1 is the default output
"#
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestConfig {
        root: PathBuf,
        path: PathBuf,
    }

    impl TestConfig {
        fn new(contents: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};

            static NEXT_CONFIG: AtomicU64 = AtomicU64::new(0);
            let root = env::temp_dir().join(format!(
                "mandelbrot-screensaver-config-test-{}-{}",
                std::process::id(),
                NEXT_CONFIG.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&root).unwrap();
            let path = root.join("config.toml");
            fs::write(&path, contents).unwrap();
            Self { root, path }
        }
    }

    impl Drop for TestConfig {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn config_path_prefers_absolute_xdg_and_falls_back_to_home() {
        assert_eq!(
            config_path_from_env(Some(OsStr::new("/xdg")), Some(OsStr::new("/home/user"))),
            Some(PathBuf::from("/xdg/mandelbrot-screensaver/config.toml"))
        );
        assert_eq!(
            config_path_from_env(Some(OsStr::new("relative")), Some(OsStr::new("/home/user"))),
            Some(PathBuf::from(
                "/home/user/.config/mandelbrot-screensaver/config.toml"
            ))
        );
        assert_eq!(config_path_from_env(None, None), None);
    }

    #[test]
    fn config_argument_accepts_inline_and_separate_paths() {
        let (args, path) =
            extract_config_path(vec!["--headless".into(), "--config=other.toml".into()]).unwrap();
        assert_eq!(args, ["--headless"]);
        assert_eq!(path, Some(PathBuf::from("other.toml")));

        let (args, path) =
            extract_config_path(vec!["--config".into(), "another.toml".into()]).unwrap();
        assert!(args.is_empty());
        assert_eq!(path, Some(PathBuf::from("another.toml")));
        assert!(extract_config_path(vec!["--config".into()]).is_err());
        assert!(extract_config_path(vec!["--config=".into()]).is_err());
    }

    #[test]
    fn config_values_load_and_cli_values_override_them() {
        let config = TestConfig::new(
            r#"
palette = "fire"
renderer = "cpu"
preset = "retro-rounded"
quality = 40
fxaa = true
show_fps = true
route_speed = 0.05
color_speed = 0.5
fps_limit = 30
start = [-0.7, 0.2, 6.0]
seed = 123

[film_grain]
enabled = true
intensity = 45
size = 2
color = 70

[crt]
enabled = true
scanlines = 42
vignette = 15

[screen_distortion]
enabled = true
strength = 42
"#,
        );

        let configured = parse_with_config(Vec::new(), Some(&config.path), true)
            .unwrap()
            .unwrap();
        assert_eq!(configured.color_scheme, ColorScheme::Fire);
        assert_eq!(configured.renderer, RendererMode::Cpu);
        assert_eq!(configured.animation.mode, AnimationMode::Shallow);
        assert_eq!(configured.preset, RenderPreset::RetroRounded);
        assert_eq!(configured.detail_level, 40);
        assert!(configured.fxaa);
        assert!(configured.show_fps);
        assert_eq!(configured.animation.zoom_speed, MIN_SPEED);
        assert_eq!(configured.animation.palette_speed, 0.5);
        assert_eq!(configured.animation.fps, 30);
        assert_eq!(configured.animation.start_real, -0.7);
        assert_eq!(configured.animation.start_imaginary, 0.2);
        assert_eq!(configured.animation.start_depth, 6.0);
        assert!(configured.film_grain.enabled);
        assert_eq!(configured.film_grain.intensity, 45);
        assert_eq!(configured.film_grain.size, 2);
        assert_eq!(configured.film_grain.color, 70);
        assert!(configured.crt.enabled);
        assert_eq!(configured.crt.scanlines, 42);
        assert_eq!(configured.crt.vignette, 15);
        assert!(configured.screen_distortion.enabled);
        assert_eq!(configured.screen_distortion.strength, 42);
        assert_eq!(configured.seed, Some(123));
        let overridden = parse_with_config(
            [
                "--palette=ice".into(),
                "--quality=60".into(),
                "--no-fxaa".into(),
                "--no-show-fps".into(),
                "--no-film-grain".into(),
                "--film-grain-intensity=50".into(),
                "--no-crt".into(),
                "--crt-scanlines=55".into(),
                "--crt-vignette=80".into(),
                "--no-screen-distortion".into(),
                "--distortion-strength=75".into(),
                "--route-speed=2".into(),
                "--start=-0.6,0.3".into(),
                "--seed=999".into(),
            ]
            .into(),
            Some(&config.path),
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(overridden.color_scheme, ColorScheme::Ice);
        assert_eq!(overridden.detail_level, 60);
        assert!(!overridden.fxaa);
        assert!(!overridden.show_fps);
        assert!(!overridden.film_grain.enabled);
        assert_eq!(overridden.film_grain.intensity, 50);
        assert!(!overridden.crt.enabled);
        assert_eq!(overridden.crt.scanlines, 55);
        assert_eq!(overridden.crt.vignette, 80);
        assert!(!overridden.screen_distortion.enabled);
        assert_eq!(overridden.screen_distortion.strength, 75);
        assert_eq!(overridden.animation.zoom_speed, 2.0);
        assert_eq!(overridden.animation.start_real, -0.6);
        assert_eq!(overridden.animation.start_imaginary, 0.3);
        assert_eq!(overridden.animation.start_depth, 6.0);
        assert_eq!(overridden.seed, Some(999));
    }

    #[test]
    fn missing_default_config_is_created_but_existing_config_is_preserved() {
        let config = TestConfig::new("");
        fs::remove_file(&config.path).unwrap();

        let defaults = parse_with_config(Vec::new(), Some(&config.path), true)
            .unwrap()
            .unwrap();
        assert_eq!(defaults.color_scheme, ColorScheme::DeepBlue);
        assert_eq!(
            fs::read_to_string(&config.path).unwrap(),
            include_str!("../config.example.toml")
        );

        fs::write(&config.path, "palette = \"fire\"\n").unwrap();
        let existing = parse_with_config(Vec::new(), Some(&config.path), true)
            .unwrap()
            .unwrap();
        assert_eq!(existing.color_scheme, ColorScheme::Fire);
        assert_eq!(
            fs::read_to_string(&config.path).unwrap(),
            "palette = \"fire\"\n"
        );
    }

    #[test]
    fn invalid_config_is_reported_but_help_does_not_read_it() {
        let config = TestConfig::new("travel_timing = \"fixed-duration\"\n");
        let error = parse_with_config(Vec::new(), Some(&config.path), true).unwrap_err();
        assert!(format!("{error:#}").contains("unknown field `travel_timing`"));

        let help = parse_with_config(vec!["--help".into()], Some(&config.path), true).unwrap();
        assert!(help.is_none());

        let error = parse_config("headless = true\n").unwrap_err();
        assert!(format!("{error:#}").contains("unknown field `headless`"));

        let error = parse_config("color_scheme = \"fire\"\n").unwrap_err();
        assert!(format!("{error:#}").contains("unknown field `color_scheme`"));

        let error = parse_config("traversal = \"deep\"\n").unwrap_err();
        assert!(format!("{error:#}").contains("unknown field `traversal`"));

        let error = parse_config("zoom_speed = 1.0\n").unwrap_err();
        assert!(format!("{error:#}").contains("unknown field `zoom_speed`"));

        let error = parse_config("[keyframe_morph]\nenabled = false\n").unwrap_err();
        assert!(format!("{error:#}").contains("unknown field `keyframe_morph`"));

        let error = parse_config("[film_grain]\nseed = 5\n").unwrap_err();
        assert!(format!("{error:#}").contains("unknown field `seed`"));

        let missing = config.root.join("missing.toml");
        let error = parse_with_config(Vec::new(), Some(&missing), false).unwrap_err();
        assert!(format!("{error:#}").contains("reading config file"));
    }

    #[cfg(feature = "gpu-deep-zoom-prototype")]
    #[test]
    fn deep_mode_uses_gpu_and_accepts_the_deep_start_range() {
        let options = parse_from(["--renderer=deep-gpu".into(), "--start=-2,0.1,1e20".into()])
            .unwrap()
            .unwrap();
        assert_eq!(options.renderer, RendererMode::DeepGpu);
        assert_eq!(options.animation.mode, AnimationMode::Deep);
        assert_eq!(options.animation.start_real, -2.0);
        assert_eq!(options.animation.start_imaginary, 0.1);
        assert_eq!(options.animation.start_depth, 1.0e20);
        let config = TestConfig::new("renderer = \"deep-gpu\"\nstart = [-2, 0.1, 1e20]\n");
        let configured = parse_with_config(Vec::new(), Some(&config.path), true)
            .unwrap()
            .unwrap();
        assert_eq!(configured.renderer, RendererMode::DeepGpu);
        assert_eq!(configured.animation.mode, AnimationMode::Deep);
        assert_eq!(configured.animation.start_depth, 1.0e20);
        assert!(parse_from(["--renderer=deep-gpu".into(), "--start=0,0,32".into()]).is_ok());
        assert!(parse_from(["--renderer=cpu".into(), "--start=0,0,1e20".into()]).is_err());
        assert!(parse_from(["--renderer=deep-gpu".into(), "--start=0,0,1e21".into()]).is_err());
    }

    #[cfg(feature = "gpu-deep-zoom-prototype")]
    #[test]
    fn deep_gpu_fast_mode_selects_the_scaled_f32_prototype() {
        let options = parse_from(["--renderer=deep-gpu-fast".into()])
            .unwrap()
            .unwrap();
        assert_eq!(options.renderer, RendererMode::DeepGpuFast);
        assert_eq!(options.animation.mode, AnimationMode::Deep);
        let f64 = parse_from(["--renderer=deep-gpu".into()]).unwrap().unwrap();
        assert_eq!(f64.renderer, RendererMode::DeepGpu);
        assert_eq!(f64.animation.mode, AnimationMode::Deep);
        let config = TestConfig::new("renderer = \"deep-gpu-fast\"\n");
        let configured = parse_with_config(Vec::new(), Some(&config.path), true)
            .unwrap()
            .unwrap();
        assert_eq!(configured.renderer, RendererMode::DeepGpuFast);
        assert_eq!(configured.animation.mode, AnimationMode::Deep);
    }

    #[test]
    fn start_accepts_two_or_three_comma_separated_values() {
        let default_depth = parse_from(["--start=-0.7,0.2".into()]).unwrap().unwrap();
        assert_eq!(default_depth.animation.start_real, -0.7);
        assert_eq!(default_depth.animation.start_imaginary, 0.2);
        assert_eq!(default_depth.animation.start_depth, 1.0);

        let explicit_depth = parse_from(["--start".into(), "-0.7,0.2,8".into()])
            .unwrap()
            .unwrap();
        assert_eq!(explicit_depth.animation.start_depth, 8.0);
    }

    #[cfg(not(feature = "gpu-deep-zoom-prototype"))]
    #[test]
    fn deep_traversal_requires_the_feature() {
        let error = parse_from(["--renderer=deep-gpu".into()]).unwrap_err();
        assert!(error.to_string().contains("gpu-deep-zoom"));
    }

    #[test]
    fn parses_headless_defaults() {
        let options = parse_from(["--headless".into()])
            .unwrap()
            .expect("unexpected help");
        assert!(options.headless);
        assert_eq!(options.animation.mode, AnimationMode::Shallow);
        assert_eq!(options.animation.start_real, -0.5);
        assert_eq!(options.animation.start_imaginary, 0.0);
        assert_eq!(options.animation.start_depth, 1.0);
        assert_eq!(options.seed, None);
        assert_eq!(options.preset, RenderPreset::Smooth);
        assert_eq!(options.detail_level, MAX_DETAIL_LEVEL);
        assert!(!options.fxaa);
        assert!(!options.show_fps);
        assert!(!options.test_mode);
        let render_options = options.render_options();
        assert_eq!(render_options.resolution_scale, 1.0);
        assert_eq!(render_options.pixel_style.size, MIN_PIXEL_SIZE);
        assert!(!render_options.pixel_style.rounded);
    }

    #[test]
    fn parses_palette_both_value_styles() {
        let options = parse_from(["--palette".into(), "fire".into()])
            .unwrap()
            .expect("unexpected help");
        assert_eq!(options.color_scheme, ColorScheme::Fire);

        let options = parse_from(["--palette=neon".into()])
            .unwrap()
            .expect("unexpected help");
        assert_eq!(options.color_scheme, ColorScheme::Neon);

        for (palette, expected) in [("amber", ColorScheme::Amber), ("green", ColorScheme::Green)] {
            let options = parse_from([format!("--palette={palette}")])
                .unwrap()
                .expect("unexpected help");
            assert_eq!(options.color_scheme, expected);
        }
    }

    #[test]
    fn old_option_names_are_rejected() {
        for option in [
            "--color-scheme=fire",
            "--detail-level=40",
            "--animation=shallow",
            "--palette-speed=0.5",
            "--waypoint-timing=fixed-duration",
            "--fps=15",
        ] {
            let error = parse_from([option.to_owned()]).unwrap_err();
            assert!(error.to_string().contains("unknown arg"), "{option}");
        }
    }

    #[test]
    fn film_grain_cli_controls_configurable_settings() {
        let defaults = parse_from(Vec::<String>::new()).unwrap().unwrap();
        assert!(!defaults.film_grain.enabled);

        let options = parse_from([
            "--film-grain".into(),
            "--film-grain-intensity=35".into(),
            "--film-grain-size=3".into(),
            "--film-grain-color=70".into(),
        ])
        .unwrap()
        .unwrap();
        assert!(options.film_grain.enabled);
        assert_eq!(options.film_grain.intensity, 35);
        assert_eq!(options.film_grain.size, 3);
        assert_eq!(options.film_grain.color, 70);
        let render_grain = options.render_options().film_grain.unwrap();
        assert!((render_grain.strength - 11.2).abs() < 1e-5);
        assert_eq!(render_grain.size, 2);
        assert_eq!(render_grain.color, 0.7);

        let disabled = parse_from(["--film-grain".into(), "--no-film-grain".into()])
            .unwrap()
            .unwrap();
        assert!(!disabled.film_grain.enabled);
        assert!(disabled.render_options().film_grain.is_none());

        for option in [
            "--film-grain-intensity=101",
            "--film-grain-size=0",
            "--film-grain-size=18",
            "--film-grain-color=101",
        ] {
            assert!(parse_from([option.to_owned()]).is_err(), "{option}");
        }
        assert!(parse_from(["--debug-film-grain=1,0,2,5".into()]).is_err());
    }

    #[test]
    fn film_grain_pattern_is_randomized_once_per_run() {
        let mut options = parse_from(["--film-grain".into()]).unwrap().unwrap();
        assert_eq!(options.film_grain.random_seed, None);

        options.initialize_random_seeds().unwrap();
        let seed = options.film_grain.random_seed;
        assert!(seed.is_some());
        assert_eq!(
            options.render_options().film_grain.unwrap().random_seed,
            seed.unwrap()
        );

        options.initialize_random_seeds().unwrap();
        assert_eq!(options.film_grain.random_seed, seed);
    }

    #[test]
    fn crt_cli_controls_and_ranges_are_checked() {
        let defaults = parse_from(Vec::<String>::new()).unwrap().unwrap();
        assert!(!defaults.crt.enabled);
        assert!(defaults.render_options().crt.is_none());

        let options = parse_from([
            "--crt".into(),
            "--crt-scanlines=35".into(),
            "--crt-vignette=20".into(),
        ])
        .unwrap()
        .unwrap();
        assert!(options.crt.enabled);
        assert_eq!(options.crt.scanlines, 35);
        assert_eq!(options.crt.vignette, 20);
        assert_eq!(
            options.render_options().crt,
            Some(crate::mandelbrot::CrtSettings {
                scanlines: 0.35,
                vignette: 0.2,
            })
        );

        let disabled = parse_from(["--crt".into(), "--no-crt".into()])
            .unwrap()
            .unwrap();
        assert!(!disabled.crt.enabled);
        assert!(disabled.render_options().crt.is_none());

        for option in ["--crt-scanlines=101", "--crt-vignette=101"] {
            assert!(parse_from([option.to_owned()]).is_err(), "{option}");
        }
    }

    #[test]
    fn screen_distortion_cli_controls_and_ranges_are_checked() {
        let defaults = parse_from(Vec::<String>::new()).unwrap().unwrap();
        assert!(!defaults.screen_distortion.enabled);
        assert_eq!(defaults.screen_distortion.strength, 35);
        assert!(defaults.render_options().screen_distortion.is_none());

        let mut options = parse_from([
            "--screen-distortion".into(),
            "--distortion-strength=60".into(),
        ])
        .unwrap()
        .unwrap();
        assert!(options.screen_distortion.enabled);
        assert_eq!(options.screen_distortion.strength, 60);
        assert_eq!(
            options.render_options().screen_distortion,
            Some(crate::mandelbrot::ScreenDistortionSettings {
                strength: 0.6,
                random_seed: 0,
            })
        );

        options.initialize_random_seeds().unwrap();
        let seed = options.screen_distortion.random_seed;
        assert!(seed.is_some());
        assert_eq!(
            options
                .render_options()
                .screen_distortion
                .unwrap()
                .random_seed,
            seed.unwrap()
        );
        options.initialize_random_seeds().unwrap();
        assert_eq!(options.screen_distortion.random_seed, seed);

        let disabled = parse_from([
            "--screen-distortion".into(),
            "--no-screen-distortion".into(),
        ])
        .unwrap()
        .unwrap();
        assert!(!disabled.screen_distortion.enabled);
        assert!(disabled.render_options().screen_distortion.is_none());

        assert!(parse_from(["--distortion-strength=101".into()]).is_err());
    }

    #[test]
    fn parses_render_presets() {
        for (value, expected) in [
            ("smooth", RenderPreset::Smooth),
            ("retro", RenderPreset::Retro),
            ("retro-rounded", RenderPreset::RetroRounded),
        ] {
            let options = parse_from([format!("--preset={value}")])
                .unwrap()
                .expect("unexpected help");
            assert_eq!(options.preset, expected);
            assert_eq!(options.preset.name(), value);
        }
    }

    #[test]
    fn render_presets_map_detail_to_resolution_and_pixel_size() {
        let smooth_low = parse_from(["--preset=smooth".into(), "--quality=1".into()])
            .unwrap()
            .unwrap()
            .render_options();
        assert_eq!(smooth_low.resolution_scale, MIN_RESOLUTION_SCALE);
        assert_eq!(smooth_low.pixel_style.size, MIN_PIXEL_SIZE);

        let smooth_middle = parse_from(["--preset=smooth".into(), "--quality=50".into()])
            .unwrap()
            .unwrap()
            .render_options();
        let expected_middle =
            MIN_RESOLUTION_SCALE + (49.0 / 99.0) * (MAX_RESOLUTION_SCALE - MIN_RESOLUTION_SCALE);
        assert!((smooth_middle.resolution_scale - expected_middle).abs() < f64::EPSILON);

        let retro_low = parse_from(["--preset=retro".into(), "--quality=1".into()])
            .unwrap()
            .unwrap()
            .render_options();
        assert_eq!(retro_low.resolution_scale, MAX_RESOLUTION_SCALE);
        assert_eq!(retro_low.pixel_style.size, MAX_PIXEL_SIZE);
        assert!(!retro_low.pixel_style.rounded);

        let retro_middle = parse_from(["--preset=retro".into(), "--quality=50".into()])
            .unwrap()
            .unwrap()
            .render_options();
        assert_eq!(retro_middle.pixel_style.size, 8);

        let rounded_low = parse_from(["--preset=retro-rounded".into(), "--quality=1".into()])
            .unwrap()
            .unwrap()
            .render_options();
        assert_eq!(rounded_low.pixel_style.size, MAX_PIXEL_SIZE);
        assert!(rounded_low.pixel_style.rounded);

        let rounded_high = parse_from(["--preset=retro-rounded".into(), "--quality=100".into()])
            .unwrap()
            .unwrap()
            .render_options();
        assert_eq!(rounded_high.pixel_style.size, MIN_PIXEL_SIZE);
        assert!(!rounded_high.pixel_style.rounded);

        let mut previous = MAX_PIXEL_SIZE + 1;
        for detail in MIN_DETAIL_LEVEL..=MAX_DETAIL_LEVEL {
            let render_options =
                parse_from(["--preset=retro".into(), format!("--quality={detail}")])
                    .unwrap()
                    .unwrap()
                    .render_options();
            assert!(render_options.pixel_style.size <= previous);
            previous = render_options.pixel_style.size;
        }
    }

    #[test]
    fn deep_mode_caps_resolution_for_performance_without_changing_shallow() {
        let shallow = Options::default();
        assert_eq!(
            shallow.render_options().resolution_scale,
            MAX_RESOLUTION_SCALE
        );

        let mut deep = Options::default();
        deep.animation.mode = AnimationMode::Deep;
        assert_eq!(
            deep.render_options().resolution_scale,
            DEEP_PERFORMANCE_MAX_SCALE
        );

        deep.detail_level = 10;
        assert!(deep.render_options().resolution_scale < DEEP_PERFORMANCE_MAX_SCALE);

        deep.preset = RenderPreset::Retro;
        assert_eq!(
            deep.render_options().resolution_scale,
            DEEP_PERFORMANCE_MAX_SCALE
        );
    }

    #[test]
    fn parses_renderer_start_and_independent_speeds() {
        let options = parse_from([
            "--renderer=auto".into(),
            "--route-speed".into(),
            "2.0".into(),
            "--color-speed".into(),
            "0.5".into(),
            "--fps-limit=15".into(),
            "--start=-0.7,0.2,6".into(),
            "--preset=retro-rounded".into(),
            "--quality".into(),
            "40".into(),
            "--fxaa".into(),
        ])
        .unwrap()
        .expect("unexpected help");
        assert_eq!(options.animation.mode, AnimationMode::Shallow);
        assert_eq!(options.animation.zoom_speed, 2.0);
        assert_eq!(options.animation.palette_speed, 0.5);
        assert_eq!(options.animation.fps, 15);
        assert_eq!(options.animation.start_real, -0.7);
        assert_eq!(options.animation.start_imaginary, 0.2);
        assert_eq!(options.animation.start_depth, 6.0);
        assert_eq!(options.preset, RenderPreset::RetroRounded);
        assert_eq!(options.detail_level, 40);
        assert!(options.fxaa);
        let render_options = options.render_options();
        assert!(render_options.pixel_style.rounded);
        assert!(render_options.fxaa);
    }

    #[test]
    fn seed_is_optional_and_replayable() {
        let explicit = parse_from(["--seed=123456789".into()]).unwrap().unwrap();
        assert_eq!(explicit.seed, Some(123_456_789));

        let explicit_separate = parse_from(["--seed".into(), "42".into()]).unwrap().unwrap();
        assert_eq!(explicit_separate.seed, Some(42));

        let mut static_options = parse_from(["--route-speed=0".into()]).unwrap().unwrap();
        static_options.initialize_random_seeds().unwrap();
        assert_eq!(static_options.seed, None);

        let mut animated_options = parse_from(["--route-speed=1".into()]).unwrap().unwrap();
        animated_options.initialize_random_seeds().unwrap();
        let generated = animated_options.seed.expect("active traversal has a seed");
        animated_options.initialize_random_seeds().unwrap();
        assert_eq!(animated_options.seed, Some(generated));

        let mut seeded_options = parse_from(["--route-speed=1".into(), "--seed=42".into()])
            .unwrap()
            .unwrap();
        seeded_options.initialize_random_seeds().unwrap();
        assert_eq!(seeded_options.seed, Some(42));
    }

    #[test]
    fn show_fps_is_opt_in_and_requires_wayland() {
        let options = parse_from(["--show-fps".into()]).unwrap().unwrap();
        assert!(options.show_fps);

        let error = parse_from(["--headless".into(), "--show-fps".into()]).unwrap_err();
        assert!(error.to_string().contains("requires a Wayland display"));
    }

    #[test]
    fn test_mode_is_opt_in_and_requires_wayland() {
        let options = parse_from(Vec::<String>::new()).unwrap().unwrap();
        assert!(!options.test_mode);

        let options = parse_from(["--test-mode".into()]).unwrap().unwrap();
        assert!(options.test_mode);

        let error = parse_from(["--headless".into(), "--test-mode".into()]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("--test-mode requires a Wayland display")
        );
    }

    #[test]
    fn test_screen_selects_positive_numbers_or_all_without_config_support() {
        assert_eq!(
            parse_from(Vec::<String>::new())
                .unwrap()
                .unwrap()
                .test_screen,
            None
        );
        assert_eq!(
            parse_from(["--test-screen=1".into()])
                .unwrap()
                .unwrap()
                .test_screen,
            Some(TestScreenSelection::Number(NonZeroUsize::new(1).unwrap()))
        );
        assert_eq!(
            parse_from(["--test-screen".into(), "3".into()])
                .unwrap()
                .unwrap()
                .test_screen,
            Some(TestScreenSelection::Number(NonZeroUsize::new(3).unwrap()))
        );
        assert_eq!(
            parse_from(["--test-screen=all".into()])
                .unwrap()
                .unwrap()
                .test_screen,
            Some(TestScreenSelection::All)
        );

        for value in ["0", "-1", "primary", "ALL", ""] {
            assert!(
                parse_from([format!("--test-screen={value}")]).is_err(),
                "accepted invalid screen selector {value:?}"
            );
        }
        assert!(parse_from(["--test-screen".into()]).is_err());

        let error = parse_from(["--headless".into(), "--test-screen=1".into()]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("--test-screen requires a Wayland display")
        );

        assert!(parse_config("test_screen = 'all'").is_err());
    }

    #[test]
    fn removed_temporary_episode_leg_tuner_is_rejected() {
        let error = parse_from(["--test-depth-episode-legs=2,2".into()]).unwrap_err();
        assert!(error.to_string().contains("unknown arg"));

        let error = parse_from(["--test-depth-episode-legs".into(), "2,2".into()]).unwrap_err();
        assert!(error.to_string().contains("unknown arg"));

        let error = parse_config("test_depth_episode_legs = [2, 5]").unwrap_err();
        assert!(
            format!("{error:#}").contains("unknown field `test_depth_episode_legs`"),
            "{error:#}"
        );
    }

    #[test]
    fn removed_keyframe_morph_flags_are_rejected() {
        for flag in ["--keyframe-morph", "--no-keyframe-morph"] {
            let error = parse_from([flag.to_owned()]).unwrap_err();
            assert!(error.to_string().contains(&format!("unknown arg {flag}")));
        }
    }

    #[test]
    fn removed_keyframe_experiment_flag_is_rejected() {
        let error = parse_from(["--debug-keyframe-morph".into()]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("unknown arg --debug-keyframe-morph")
        );
    }

    #[test]
    fn parses_renderer_modes() {
        for (value, expected) in [
            ("auto", RendererMode::Auto),
            ("cpu", RendererMode::Cpu),
            ("gpu", RendererMode::Gpu),
        ] {
            let options = parse_from([format!("--renderer={value}")])
                .unwrap()
                .expect("unexpected help");
            assert_eq!(options.renderer, expected);
            assert_eq!(options.animation.mode, AnimationMode::Shallow);
        }
        #[cfg(feature = "gpu-deep-zoom-prototype")]
        {
            let options = parse_from(["--renderer=deep-gpu".into()])
                .unwrap()
                .expect("unexpected help");
            assert_eq!(options.renderer, RendererMode::DeepGpu);
            assert_eq!(options.animation.mode, AnimationMode::Deep);
            let f32 = parse_from(["--renderer=deep-gpu-fast".into()])
                .unwrap()
                .expect("unexpected help");
            assert_eq!(f32.renderer, RendererMode::DeepGpuFast);
            assert_eq!(f32.animation.mode, AnimationMode::Deep);
        }
        #[cfg(not(feature = "gpu-deep-zoom-prototype"))]
        {
            assert!(parse_from(["--renderer=deep-gpu".into()]).is_err());
            assert!(parse_from(["--renderer=deep-gpu-fast".into()]).is_err());
        }
        assert!(parse_from(["--renderer=metal".into()]).is_err());
    }

    #[test]
    fn rejects_removed_modes_options_and_invalid_controls() {
        assert!(parse_from(["force".into()]).is_err());
        assert!(parse_from(["--force".into()]).is_err());
        assert!(parse_from(["--traversal=deep".into()]).is_err());
        assert!(parse_from(["--traversal=shallow".into()]).is_err());
        assert!(parse_from(["--travel-timing=constant-rate".into()]).is_err());
        assert!(parse_from(["--seed".into()]).is_err());
        assert!(parse_from(["--seed=-1".into()]).is_err());
        assert!(parse_from(["--seed=not-a-number".into()]).is_err());
        assert!(parse_from(["--deep-zoom=1000".into()]).is_err());
        assert!(parse_from(["--zoom-factor=4".into()]).is_err());
        assert!(parse_from(["--focus-real=-0.7".into()]).is_err());
        assert!(parse_from(["--focus-imaginary=0.2".into()]).is_err());
        assert!(parse_from(["--fps-limit=0".into()]).is_ok());
        assert!(parse_from(["--fps-limit=121".into()]).is_ok());
        assert!(parse_from(["--fps-limit=240".into()]).is_ok());
        assert!(parse_from(["--animation-speed=1.0".into()]).is_err());
        assert!(parse_from(["--target-speed=1.0".into()]).is_err());
        assert!(parse_from(["--route-speed=NaN".into()]).is_err());
        assert!(parse_from(["--route-speed=-0.1".into()]).is_err());
        let small_speed = parse_from(["--route-speed=0.01".into()])
            .unwrap()
            .unwrap()
            .animation
            .zoom_speed;
        assert_eq!(small_speed, MIN_SPEED);
        let small_color_speed = parse_from(["--color-speed=0.01".into()])
            .unwrap()
            .unwrap()
            .animation
            .palette_speed;
        assert_eq!(small_color_speed, MIN_SPEED);
        let stopped = parse_from(["--route-speed=0".into()]).unwrap().unwrap();
        assert_eq!(stopped.animation.mode, AnimationMode::Shallow);
        assert_eq!(stopped.animation.zoom_speed, 0.0);
        assert!(parse_from(["--route-speed=10.1".into()]).is_err());
        assert!(parse_from(["--route-speed=0.1".into()]).is_ok());
        assert!(parse_from(["--route-speed=10.0".into()]).is_ok());
        assert!(parse_from(["--zoom-speed=1".into()]).is_err());
        assert!(parse_from(["--color-speed=10.1".into()]).is_err());
        assert!(parse_from(["--color-speed=10.0".into()]).is_ok());
        assert!(parse_from(["--start".into()]).is_err());
        assert!(parse_from(["--start=0".into()]).is_err());
        assert!(parse_from(["--start=0,0,1,2".into()]).is_err());
        assert!(parse_from(["--start=NaN,0".into()]).is_err());
        assert!(parse_from(["--start=0,0,0.9".into()]).is_err());
        assert!(parse_from(["--start=0,0,65".into()]).is_err());
    }

    #[test]
    fn rejects_unknown_presets_and_invalid_quality_levels() {
        assert!(parse_from(["--preset".into()]).is_err());
        assert!(parse_from(["--preset=cinematic".into()]).is_err());
        assert!(parse_from(["--quality".into()]).is_err());
        assert!(parse_from(["--quality=0".into()]).is_err());
        assert!(parse_from(["--quality=101".into()]).is_err());
        assert!(parse_from(["--quality=NaN".into()]).is_err());
        assert!(parse_from(["--quality=100".into()]).is_ok());
    }

    #[test]
    fn rejects_removed_render_overrides() {
        for arg in [
            "--resolution-scale=0.5",
            "--pixel-size=4",
            "--rounded-pixels",
        ] {
            let error = parse_from([arg.to_owned()]).unwrap_err();
            assert!(error.to_string().contains(&format!("unknown arg {arg}")));
        }
    }

    #[test]
    fn rejects_invalid_or_missing_palette() {
        assert!(parse_from(["--palette".into()]).is_err());
        let error = parse_from(["--palette=orange".into()]).unwrap_err();
        assert!(error.to_string().contains(ColorScheme::names()));
    }

    #[test]
    fn rejects_grid_size_overrides() {
        for arg in ["--cols", "--rows"] {
            let error = parse_from([arg.to_owned()]).unwrap_err();
            assert!(error.to_string().contains(&format!("unknown arg {arg}")));
        }
    }
}
