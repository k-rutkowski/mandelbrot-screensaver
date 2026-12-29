use std::{
    fs,
    process::{Command, Stdio},
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

fn binary() -> Command {
    static TEST_CONFIG_HOME: OnceLock<std::path::PathBuf> = OnceLock::new();
    let config_home = TEST_CONFIG_HOME
        .get_or_init(|| {
            let root =
                std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-xdg-config");
            let app_config = root.join("mandelbrot-screensaver");
            fs::create_dir_all(&app_config).unwrap();
            fs::write(app_config.join("config.toml"), "").unwrap();
            root
        })
        .clone();
    let mut command = Command::new(env!("CARGO_BIN_EXE_mandelbrot-screensaver"));
    command.env("XDG_CONFIG_HOME", config_home);
    command
}

struct TestConfigHome(std::path::PathBuf);

impl TestConfigHome {
    fn new(contents: &str) -> Self {
        static NEXT_CONFIG: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "mandelbrot-screensaver-cli-config-{}-{}",
            std::process::id(),
            NEXT_CONFIG.fetch_add(1, Ordering::Relaxed)
        ));
        let app_config = root.join("mandelbrot-screensaver");
        fs::create_dir_all(&app_config).unwrap();
        fs::write(app_config.join("config.toml"), contents).unwrap();
        Self(root)
    }
}

impl Drop for TestConfigHome {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn xdg_toml_config_is_loaded_and_cli_options_override_it() {
    let config = TestConfigHome::new(
        r#"
palette = "fire"
preset = "retro"
quality = 40
fxaa = true
show_fps = true
route_speed = 0.5
color_speed = 0.25
fps_limit = 15
start = [-0.7, 0.2, 6.0]
seed = 42

[film_grain]
enabled = true
intensity = 45
size = 2
color = 70
"#,
    );
    let output = binary()
        .env("XDG_CONFIG_HOME", &config.0)
        .args([
            "--headless",
            "--palette=ice",
            "--quality=60",
            "--no-fxaa",
            "--no-show-fps",
            "--no-film-grain",
            "--film-grain-intensity=55",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("color_scheme=ice"));
    assert!(stdout.contains("route_speed=0.5 palette_speed=0.25 start_depth=6 fps=15"));
    assert!(stdout.contains("preset=retro detail_level=60"));
    assert!(stdout.contains("fxaa=false"));
    assert!(String::from_utf8_lossy(&output.stderr).contains("traversal seed=42"));
}

#[test]
fn explicit_config_path_replaces_the_default_xdg_file() {
    let config_home = TestConfigHome::new("palette = \"fire\"\npreset = \"retro\"\n");
    let explicit_path = config_home.0.join("alternate.toml");
    fs::write(&explicit_path, "palette = \"sunset\"\n").unwrap();
    let explicit_path = explicit_path.to_str().unwrap();
    let output = binary()
        .env("XDG_CONFIG_HOME", &config_home.0)
        .args(["--config", explicit_path, "--headless"])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("color_scheme=sunset"));
    assert!(stdout.contains("preset=smooth detail_level=100"));
}

#[test]
fn config_errors_include_the_invalid_key_cause() {
    let config_home = TestConfigHome::new("color_scheme = \"fire\"\n");
    let output = binary()
        .env("XDG_CONFIG_HOME", &config_home.0)
        .arg("--headless")
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("loading config file"));
    assert!(stderr.contains("unknown field `color_scheme`"));
}

#[test]
fn first_run_generates_the_default_xdg_config_file() {
    let config_home = TestConfigHome::new("");
    let config_path = config_home
        .0
        .join("mandelbrot-screensaver")
        .join("config.toml");
    fs::remove_file(&config_path).unwrap();

    let output = binary()
        .env("XDG_CONFIG_HOME", &config_home.0)
        .arg("--headless")
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        fs::read_to_string(config_path).unwrap(),
        include_str!("../config.example.toml")
    );
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
#[test]
fn renderer_mode_validates_start_depth_and_selects_traversal() {
    let output = binary()
        .args(["--headless", "--renderer=auto", "--start=0,0,64"])
        .output()
        .unwrap();
    assert!(output.status.success());

    let output = binary()
        .args(["--headless", "--renderer=auto", "--start=0,0,65"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));

    let output = binary()
        .args(["--headless", "--renderer=deep-gpu", "--start=-2,0.1,1e20"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let output = binary()
        .args(["--headless", "--renderer=cpu", "--start=-2,0.1,1e20"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--start depth must be between 1 and 64")
    );

    let output = binary()
        .args(["--headless", "--renderer=deep-gpu", "--start=0,0,1e21"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
}

#[test]
fn test_mode_requires_a_wayland_display() {
    let output = binary()
        .args(["--headless", "--test-mode"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--test-mode requires a Wayland display")
    );
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
#[test]
#[ignore = "requires a Vulkan adapter with SHADER_F64"]
fn deep_traversal_headless_runs_the_gpu_renderer_with_effects() {
    for (preset, detail) in [("smooth", "1"), ("retro", "1"), ("retro-rounded", "1")] {
        let output = binary()
            .args([
                "--headless",
                "--renderer=deep-gpu",
                "--start=-0.743643887037151,0.13182590420533,10000",
                "--preset",
                preset,
                "--quality",
                detail,
                "--fxaa",
                "--crt",
                "--crt-scanlines=35",
                "--crt-vignette=20",
                "--palette=amber",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("renderer=deep-gpu"));
        assert!(stdout.contains("color_scheme=amber"));
        assert!(stdout.contains(&format!("preset={preset} detail_level={detail}")));
        assert!(stdout.contains("fxaa=true"));
        assert!(stdout.contains("backend=vulkan-offscreen"));
    }
}

#[test]
fn removed_debug_and_keyframe_flags_are_rejected() {
    for arg in [
        "--debug-deep-zoom=1000",
        "--debug-bla",
        "--debug-auto-bla",
        "--debug-high-performance",
        "--debug-output=x.ppm",
        "--debug-keyframe-morph",
        "--keyframe-morph",
        "--no-keyframe-morph",
        "--debug-film-grain=1,0,2,5",
    ] {
        let output = binary().args(["--headless", arg]).output().unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("unknown arg"));
    }
}

#[cfg(feature = "gpu-deep-zoom-prototype")]
#[test]
fn deep_traversal_fails_clearly_without_vulkan() {
    let output = binary()
        .args(["--headless", "--renderer=deep-gpu"])
        .env("VK_DRIVER_FILES", "/dev/null/not-a-vulkan-icd.json")
        .env("VK_ICD_FILENAMES", "/dev/null/not-a-vulkan-icd.json")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("Vulkan GPU adapter"));
}

#[cfg(not(feature = "gpu-deep-zoom-prototype"))]
#[test]
fn deep_traversal_without_feature_has_clear_error() {
    let output = binary()
        .args(["--headless", "--renderer=deep-gpu"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("gpu-deep-zoom"));
}

#[test]
fn help_is_concise_sectioned_and_user_focused() {
    let output = binary().arg("--help").output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("mandelbrot-screensaver — Explore the Mandelbrot set"));
    for section in [
        "Configuration",
        "Appearance",
        "Animation",
        "Advanced",
        "Testing",
    ] {
        assert!(stdout.contains(&format!("\n{section}\n")));
    }
    for option in [
        "--config PATH",
        "--palette NAME",
        "--preset NAME",
        "--quality N",
        "--start X,Y[,Z]",
        "--route-speed N",
        "--color-speed N",
        "--seed N",
        "--renderer MODE",
        "--fps-limit N",
        "--show-fps",
        "--no-show-fps",
        "--fxaa",
        "--no-fxaa",
        "--film-grain",
        "--no-film-grain",
        "--film-grain-intensity N",
        "--film-grain-size N",
        "--film-grain-color N",
        "--crt",
        "--no-crt",
        "--crt-scanlines N",
        "--crt-vignette N",
        "--screen-distortion",
        "--no-screen-distortion",
        "--distortion-strength N",
        "--headless",
        "--test-mode",
        "--test-screen <n|all>",
    ] {
        assert!(stdout.contains(option), "missing help option {option}");
    }
    assert!(stdout.contains("auto, cpu, gpu, deep-gpu"));
    assert!(stdout.contains("0 turns traversal off"));
    assert!(stdout.contains("random by default"));
    assert!(stdout.contains("1 is the default output"));
    assert!(!stdout.contains("--debug-keyframe-morph"));
    assert!(!stdout.contains("--keyframe-morph"));
    assert!(!stdout.contains("--no-keyframe-morph"));
    for legacy_name in [
        "--color-scheme",
        "--detail-level",
        "--animation MODE",
        "--palette-speed",
        "--traversal MODE",
        "--zoom-speed N",
        "--travel-timing MODE",
        "--waypoint-timing MODE",
        "--fps N",
    ] {
        assert!(
            !stdout.contains(legacy_name),
            "unexpected legacy name {legacy_name}"
        );
    }
    assert!(!stdout.contains("--animation-speed"));
    assert!(!stdout.contains("XDG_CONFIG_HOME"));
    assert!(!stdout.contains("heuristic"));
    assert!(!stdout.contains("shared-memory"));
    assert!(!stdout.contains("--resolution-scale"));
    assert!(!stdout.contains("--pixel-size"));
    assert!(!stdout.contains("--rounded-pixels"));
    assert!(!stdout.contains("--deep-zoom"));
    assert!(!stdout.contains("--zoom-factor"));
    assert!(!stdout.contains("--focus-real"));
    assert!(!stdout.contains("--focus-imaginary"));
}

#[test]
fn pre_release_option_renames_do_not_keep_old_aliases() {
    for option in [
        "--color-scheme=fire",
        "--detail-level=40",
        "--animation=shallow",
        "--palette-speed=0.5",
        "--traversal=deep",
        "--zoom-speed=1",
        "--travel-timing=fixed-duration",
        "--waypoint-timing=fixed-duration",
        "--fps=15",
    ] {
        let output = binary().args(["--headless", option]).output().unwrap();
        assert_eq!(output.status.code(), Some(2), "{option}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("unknown arg"),
            "{option}"
        );
    }
}

#[test]
fn headless_render_generates_mandelbrot_pixels() {
    let output = binary().arg("--headless").output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains(
        "effect=mandelbrot color_scheme=deep-blue animation=shallow route_speed=1 palette_speed=0 start_depth=1 fps=60 renderer=cpu preset=smooth detail_level=100 resolution_scale=1 fxaa=false pixel_size=1 rounded_pixels=false size=160x90"
    ));
    assert!(stdout.contains("backend=rust"));
    let colored_pixels = stdout
        .split("colored_pixels=")
        .nth(1)
        .and_then(|value| value.split_whitespace().next())
        .and_then(|value| value.parse::<usize>().ok())
        .expect("headless renderer reports colored pixel count");
    assert!(colored_pixels > 0);
    assert!(colored_pixels < 160 * 90);
}

#[test]
fn headless_smooth_preset_maps_detail_to_resolution() {
    let output = binary()
        .args(["--headless", "--preset=smooth", "--quality=1"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("preset=smooth detail_level=1 resolution_scale=0.25"));
    assert!(stdout.contains("pixel_size=1 rounded_pixels=false"));
}

#[test]
fn headless_fxaa_can_be_enabled() {
    let output = binary().args(["--headless", "--fxaa"]).output().unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("fxaa=true"));
}

#[test]
fn film_grain_can_be_enabled_and_tuned_headless() {
    let output = binary()
        .args([
            "--headless",
            "--film-grain",
            "--film-grain-intensity=35",
            "--film-grain-size=3",
            "--film-grain-color=70",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn crt_scanlines_and_vignette_can_be_enabled_headless() {
    let output = binary()
        .args([
            "--headless",
            "--crt",
            "--crt-scanlines=45",
            "--crt-vignette=25",
            "--palette=amber",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn screen_distortion_can_be_enabled_headless() {
    let output = binary()
        .args([
            "--headless",
            "--screen-distortion",
            "--distortion-strength=60",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn live_fps_counter_is_rejected_for_headless_rendering() {
    let output = binary()
        .args(["--headless", "--show-fps"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--show-fps requires a Wayland display")
    );
}

#[test]
fn test_screen_selection_is_rejected_for_headless_rendering() {
    let output = binary()
        .args(["--headless", "--test-screen", "1"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("--test-screen requires a Wayland display")
    );
}

#[test]
fn headless_retro_presets_map_detail_to_pixel_blocks() {
    let output = binary()
        .args(["--headless", "--preset=retro", "--quality=1"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("preset=retro detail_level=1 resolution_scale=1"));
    assert!(stdout.contains("pixel_size=64 rounded_pixels=false"));
}

#[test]
fn retro_rounded_uses_rounded_blocks_only_when_size_exceeds_one() {
    let output = binary()
        .args(["--headless", "--preset=retro-rounded", "--quality=1"])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("pixel_size=64 rounded_pixels=true"));

    let output = binary()
        .args(["--headless", "--preset=retro-rounded", "--quality=100"])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("pixel_size=1 rounded_pixels=false"));
}

#[test]
fn removed_render_override_flags_are_rejected() {
    for arg in [
        "--resolution-scale=0.5",
        "--pixel-size=4",
        "--rounded-pixels",
    ] {
        let output = binary().args(["--headless", arg]).output().unwrap();
        assert_eq!(output.status.code(), Some(2), "{arg}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(&format!("unknown arg {arg}")),
            "{arg}"
        );
    }
}

#[test]
fn headless_renderer_selection_is_explicit() {
    for mode in ["auto", "cpu"] {
        let output = binary()
            .args(["--headless", "--renderer", mode])
            .output()
            .unwrap();
        assert!(output.status.success());
        assert!(String::from_utf8_lossy(&output.stdout).contains("renderer=cpu"));
    }

    let output = binary()
        .args(["--headless", "--renderer=gpu"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("requires a Wayland display"));
}

#[test]
fn headless_render_accepts_all_palettes() {
    for scheme in [
        "deep-blue",
        "fire",
        "ice",
        "forest",
        "sunset",
        "purple",
        "grayscale",
        "neon",
        "amber",
        "green",
    ] {
        let output = binary()
            .args(["--headless", "--palette", scheme])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{scheme}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            String::from_utf8_lossy(&output.stdout).contains(&format!("color_scheme={scheme}"))
        );
    }
}

#[test]
fn headless_render_accepts_traversal_start_and_independent_speeds() {
    let output = binary()
        .args([
            "--headless",
            "--renderer=auto",
            "--route-speed",
            "2.0",
            "--color-speed",
            "0.5",
            "--fps-limit=15",
            "--start=-0.7,0.2,6",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("animation=shallow route_speed=2 palette_speed=0.5 start_depth=6 fps=15")
    );
    assert!(stdout.contains("start_depth=6"));
}

#[test]
fn animation_speeds_zero_are_static_and_small_positive_values_clamp_quietly() {
    let output = binary()
        .args(["--headless", "--route-speed=0", "--color-speed=0"])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stdout)
            .contains("animation=shallow route_speed=0 palette_speed=0")
    );

    let output = binary()
        .args(["--headless", "--route-speed=0.01", "--color-speed=0.02"])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("route_speed=0.1 palette_speed=0.1"));
    let stderr = String::from_utf8_lossy(&output.stderr);
    let seed = stderr
        .split("traversal seed=")
        .nth(1)
        .and_then(|value| value.trim().parse::<u64>().ok());
    assert!(
        seed.is_some(),
        "expected a replayable random seed: {stderr}"
    );

    let output = binary().args(["--headless", "--seed=42"]).output().unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("traversal seed=42"));

    let output = binary()
        .args(["--headless", "--traversal=off"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("unknown arg --traversal=off"));
}

#[test]
fn shallow_start_depth_accepts_its_cap_and_rejects_larger_values() {
    let output = binary()
        .args(["--headless", "--renderer=auto", "--start=-0.75,0.1,64"])
        .output()
        .unwrap();
    assert!(output.status.success());

    let output = binary()
        .args(["--headless", "--renderer=auto", "--start=-0.75,0.1,65"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--start depth must be between 1 and 64")
    );
}

#[test]
fn unknown_palette_is_rejected_with_choices() {
    let output = binary()
        .args(["--headless", "--palette", "orange"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("unknown palette 'orange'"));
    assert!(
        stderr.contains(
            "deep-blue, fire, ice, forest, sunset, purple, grayscale, neon, amber, green"
        )
    );
}

#[test]
fn headless_render_survives_closed_standard_streams() {
    let status = binary()
        .arg("--headless")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
fn grid_size_overrides_are_rejected() {
    for arg in ["--cols", "--rows"] {
        let output = binary().arg(arg).output().unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains(&format!("unknown arg {arg}")));
    }
}

#[test]
fn invalid_argument_returns_usage_error() {
    let output = binary().arg("--not-an-option").output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("unknown arg --not-an-option"));
}
