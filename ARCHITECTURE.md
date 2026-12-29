# Architecture

This document describes the structure and data flow of the
`mandelbrot-screensaver` crate as of commit `a669090` on `master`.

## 1. Purpose and scope

The program draws an animated Mandelbrot set on one or more Wayland outputs as a
full-screen layer-shell overlay. It is both a library and a binary:

- The library exports option parsing, animation/traversal sampling, the CPU
  renderer, the Wayland runner, and the experimental perturbation renderers.
- The binary is a thin front end that chooses between a headless render test and
  the interactive overlay.

The default feature set enables the GPU deep-zoom path. The ordinary shallow
renderer works without it.

## 2. At a glance

| Concern | Implementation |
| --- | --- |
| CLI / TOML configuration | `src/options.rs` |
| Animation clocks and iteration budgets | `src/animation.rs` |
| Seeded waypoint routes | `src/traversal.rs` |
| Keyframe plans and cache sizing | `src/keyframe.rs` |
| Wayland surfaces and scheduling | `src/wayland.rs` |
| CPU/deep render worker | `src/render_worker.rs` |
| CPU fractal kernel and effects | `src/mandelbrot.rs` |
| Direct GPU renderer | `src/gpu_renderer.rs` |
| GPU deep-zoom perturbation | `src/gpu_perturbation.rs` |
| CPU 256-bit perturbation helpers | `src/perturbation.rs` |
| FPS overlay | `src/fps_overlay.rs` |
| Locking, cursor hiding, launcher quirk | `src/launch.rs` |

Rendering backends:

- **CPU direct** — runtime-detected AVX2 `f64` rows with a scalar fallback,
  parallelized across rows. This is the reference path for exact pixels.
- **GPU direct** — `wgpu`/Vulkan, `f32` fractal shader, WGSL blit/effects pass,
  presented directly to the Wayland surface.
- **GPU deep zoom** — feature-gated compute shader using shader `f64` and a
  CPU-side 256-bit reference. With a presenting adapter, direct frames and
  keyframe morphs remain on the GPU. Without a presenting `f64` adapter,
  shared memory is used instead. The experimental `deep-gpu-fast` renderer
  runs the inner delta loop in `f32` and removes the `SHADER_F64` adapter
  requirement (see section 9).
- **CPU deep-zoom prototype** — feature-gated, not used by the normal
  application; it supplies the 256-bit helpers used by the deep path and can be
  called directly by library users. The probe example exercises the GPU deep
  path instead.

## 3. Process and module map

### `src/main.rs`

The binary entry point:

1. Calls `options::parse()`; `None` means help was printed.
2. Calls `Options::initialize_random_seeds()` to fill in the route, film-grain,
   and distortion seeds when animation needs them.
3. Prints the selected traversal seed to stderr.
4. Dispatches to one of two modes:
   - `run_headless` for `--headless`;
   - `run_overlay` for the normal Wayland overlay.

`run_overlay` acquires the single-instance lock, checks `WAYLAND_DISPLAY` or
`WAYLAND_SOCKET`, quiets Walker, installs the signal flag, and hides the cursor
for the lifetime of the run. The deep renderer values `deep-gpu` and
`deep-gpu-fast` select the deep path and set the internal `AnimationMode::Deep`;
`auto`, `cpu`, and `gpu` select shallow mode.

`run_headless` renders a fixed `160x90` frame. It rejects `--renderer gpu` (a
Wayland surface is required) but supports the deep renderer values through the
feature-gated `render_deep_zoom_image` helper. It prints one machine-readable
line containing the chosen palette, animation, start depth, FPS limit, preset,
quality, scale, effects, size, and colored-pixel count.

### `src/lib.rs`

Declares the library surface:

- Public: `animation`, `launch`, `mandelbrot`, `options`, `traversal`,
  `wayland`.
- Crate-private: `fps_overlay`, `keyframe`, `render_worker`, `gpu_renderer`.
- Feature-gated public: `gpu_perturbation` and `render_deep_zoom_image` under
  `gpu-deep-zoom-prototype`; `perturbation` under
  `cpu-deep-zoom-prototype`.

### `src/options.rs`

Owns the complete configuration surface:

- Command-line parsing, including `--key=value` and `--key value`.
- TOML loading with `deny_unknown_fields`.
- Validation and normalization.
- Preset/quality-to-render-option derivation.
- Random-seed initialization from `/dev/urandom`.
- Help text.

The default config path is
`${XDG_CONFIG_HOME:-$HOME/.config}/mandelbrot-screensaver/config.toml`. If the
default file is missing, it is created from `config.example.toml`; a missing
file explicitly selected with `--config` is an error. Command-line values
override file values, which override defaults.

TOML keys are `palette`, `renderer`, `preset`, `quality`, `fxaa`,
`show_fps`, `route_speed`, `color_speed`, `fps_limit`, `start`,
`seed`, plus the `[film_grain]`, `[crt]`, and `[screen_distortion]` tables.
`--headless`, `--test-mode`, and `--config` are CLI-only; the effect tables
carry `enabled` plus their numeric settings.

Key defaults and derived values:

- `fps_limit` defaults to `60`; `0` means unlimited and there is no upper
  bound.
- `quality = 100`, allowed range `1..=100`.
- Route speed defaults to `1` (traversal on); color speed defaults to `0`. A
  route or color speed of `0` disables that clock; a positive speed below
  `0.1` is clamped to `0.1`; the maximum is `10`.
- `smooth` maps quality linearly to `resolution_scale` in `0.25..=1.0`.
- `retro` renders at full resolution and maps quality to a log-spaced pixel
  block size in `1..=64`; `retro-rounded` additionally rounds blocks when the
  size is greater than one.
- `renderer` accepts `auto`, `cpu`, `gpu`, `deep-gpu`, or `deep-gpu-fast`.
  The deep modes select deep traversal; the others select shallow mode.
  `auto` selects a shallow backend automatically; `cpu` and `gpu` are
  explicit.
- Deep mode caps the internal scale at `0.431_818...`, the smooth
  quality-25 equivalent, regardless of the preset.
- `--renderer=deep-gpu`/`deep-gpu-fast` requires the `gpu-deep-zoom` feature. The obsolete
  `--traversal` flag and TOML `traversal` key are rejected without aliases.

### `src/animation.rs`

`AnimationConfig` contains the mode selected by `renderer`, route/palette rates, FPS limit, and
start center/depth. The startup validation lives here as well.

Two independent virtual clocks are maintained by the Wayland app:

- **Route clock** — advances only when effective route speed is positive and
  drives the shared center/log-depth route.
- **Palette clock** — advances only when effective palette speed is positive.

Both use a 30-second loop. At speed 1, zoom progress oscillates `0 -> 1 -> 0`
with a cosine ease and palette phase follows `0.35 * sin(2πt)`. The clocks are
separate so color can animate while the view is static.

`AnimationConfig::sample_with_progress` derives a frame:

- `view_width = base.view_width / depth`;
- `depth` follows the eased progress between `start_depth` and the mode
  maximum, rising and then falling each loop;
- iterations grow by `32` per zoom octave in both shallow and deep modes;
- the palette phase is applied independently.

Mode depth limits are `64` for shallow and `1e20` for deep. Deep traversal
keeps its existing depth-`32` f64 scout/refinement threshold, so doubling the
shallow limit does not change deep behavior.

### `src/traversal.rs`

Organic waypoint traversal is active when effective route speed is positive.
`OrganicRoute` is built from a mandatory seed, selected mode, starting
`WaypointCandidate` (center plus low-order residuals plus depth), and a stable
reference aspect.

Route generation is deterministic:

1. Seeded depth-direction episodes choose 3–6 legs with log-depth steps from
   0.25–1.0 octaves, reversing before either depth limit.
2. The fixed 48-candidate local batch is scored for visual interest, novelty,
   and proximity of a scout boundary to the view center. Deep targets preserve
   high/low precision and use bounded local bracket refinement.
3. Each leg uses one shared progress value for a bounded Catmull–Rom-style
   center curve and monotone cubic log-depth interpolation. Neighboring-knot
   lookahead gives adjacent legs shared tangents independently of sampling or
   cache readiness.
4. A deterministic cumulative effort table combines aspect-aware screen-space
   pan distance with normalized log-depth change. Route speed scales the shared
   virtual clock; this is the only supported waypoint timing policy.

`OrganicRoute::sample_context` advances monotonically in virtual route time,
skips whole legs when time jumps, and returns the active segment, progress,
duration, and index. The segment is cloned into keyframe plans, so cache
construction cannot advance the route RNG.

`SplitMix64` is intentionally a stable, versioned generator: a seed must replay
the same route regardless of frame timing or renderer.

### `src/keyframe.rs`

Keyframes turn a continuous waypoint leg into a small set of cached views:

- Shallow routes request 9 views; deep routes request 5.
- Every keyframe gets an 8% wider field of view.
- Shallow routes retain uniform keyframes and the sampled center/corner coverage
  heuristic (`covered_views`). This is not a full-area or continuous-time proof.
- Deep routes use phase-aware keyframes: zoom-only phases are centered and split
  so adjacent depth ratios are at most 2:1; pan intervals are split so their
  screen-space path length is at most 80% of the added keyframe width. Any point
  on a pan interval is therefore within 40% of that width of one endpoint,
  inside the 50% half-width margin. The vertical screen metric includes the
  output aspect ratio and high/low center residuals. Thus at least one source
  rectangle contains the whole current frame throughout every deep interval.
- Deep keyframe schedules are nonuniform and use `keyframe_pair_at_progress`.
  `keyframe_cache_capacity` caps each cache at 256 MiB; only a schedule that
  cannot fit falls back to direct rendering. Coverage does not depend on a
  runtime probe.
- `keyframe_render_size` reduces the keyframe resolution and, for pixel-art
  styles, limits it to one sample per output pixel block.

Geometry comparison uses `relative_center`, which preserves high/low center
components instead of collapsing deep coordinates to one `f64`.

## 4. Startup and configuration flow

```text
main
  -> options::parse
     -> CLI args
     -> TOML (explicit --config or XDG default)
     -> validate + normalize
  -> initialize_random_seeds
  -> --headless ? run_headless
                : run_overlay
                   -> acquire_lock
                   -> require Wayland
                   -> termination flag + cursor guard
                   -> animation.mode.is_deep ?
                        run_deep_zoom (feature gated)
                      : wayland::run
```

The overlay is a `wlr-layer-shell` surface on the `Overlay` layer with the
namespace `org.mandelbrot.screensaver`. It anchors to all four edges, uses an
exclusive zone of `-1`, and requests exclusive keyboard interactivity.

Signals `SIGINT`, `SIGTERM`, `SIGHUP`, and `SIGQUIT` set an `AtomicBool`. The
event loop polls it at least every 8 ms and on every dispatch wakeup. The cursor
guard restores the cursor on drop, including the signal path.

The single-instance lock is `${XDG_RUNTIME_DIR:-/tmp}/mandelbrot-screensaver.lock`.
If another instance holds it, the new process exits successfully. If the lock
file cannot be opened, the process uses `/dev/null` and continues.

## 5. Wayland outputs and scheduling

`src/wayland.rs` owns the event loop, the per-output state, and presentation.

### Per-output state

Each discovered `wl_output` gets an `OutputSurface` containing:

- its layer surface and logical size/scale;
- its physical pixel size, computed as logical size times scale; render sizes
  are derived from that;
- a `generation` counter that invalidates late asynchronous results;
- `dirty`, `frame_ready`, and `render_in_flight` flags;
- `next_frame_at`, the FPS deadline;
- an optional GPU output or CPU request channel;
- for deep mode, a GPU output that can present directly plus its own worker
  channel; otherwise the worker uses shared-memory presentation;
- an optional shared-memory buffer and opaque region;
- an optional FPS counter;
- optional diagnostic timing state.

A `GpuContext` is shared by all outputs; each output has its own `GpuOutput`.
Configuration or scale changes bump the generation, clear keyframes, mark the
surface dirty, and reconfigure the renderer on the next tick.

### Frame callback and FPS pacing

Both backends are gated by the compositor's frame callback and the configured
FPS interval:

- `frame_ready` becomes true only when the compositor delivers the callback.
- `next_frame_at = presented_at + frame_interval`; with `fps_limit = 0` the
  interval is `Duration::ZERO`, so the deadline never holds a frame back and
  presentation is gated only by the compositor callback.
- The event loop wakes at the earliest pending deadline, capped at 8 ms so
  signals are not delayed.
- GPU frames render synchronously on the event-loop thread after a callback and
  deadline. The callback for the next frame is queued after surface acquisition
  and before presentation.
- CPU and deep frames are prepared asynchronously by a worker. A prepared frame
  may wait in `pending_worker_frame`; it is presented only when both
  `frame_ready` and the FPS deadline allow it. There is no queue of multiple
  pending frames per output.
- Deep frames on a presenting `f64` adapter run the GPU blit directly from
  perturbation textures, including a GPU keyframe morph. The next frame callback
  is queued before presentation.
- Stale generations are discarded when worker results arrive.

Presentation uses `wgpu` surface presentation (`Fifo`, maximum frame latency 1)
for the direct GPU path and for deep frames when the compute adapter can
present. CPU frames and deep frames without a presenting `f64` adapter copy the
BGRA buffer into a `wl_shm` slot and present it with damage and opaque-region
updates.

### Animation tick

Each tick:

1. Collects finished worker frames.
2. Presents any due worker frame through the GPU or shared memory.
3. Advances distortion time and the zoom/palette virtual clocks.
4. Samples the route or static animation.
5. Builds a keyframe plan when a route segment is active.
6. Schedules a render for every output that is configured, frame-ready, not
   already rendering, and due.

When zoom speed is zero but palette speed is positive, the worker enables the
escape-map cache. The expensive iteration map is reused and only the coloring
pass runs; this is why static-view color animation is cheaper than zooming.

Frame data flow:

```text
                 +----------------------+
 route/clock --->| MandelbrotParams +   |
                 | optional KeyframePlan|
                 +----------+-----------+
                            |
          +-----------------+------------------+
          |                 |                  |
          v                 v                  v
   GpuFrameRequest    RenderRequest      RenderRequest
          |            (CPU worker)       (deep worker)
          v                 |                  |
   GpuOutput::render        v                  v
   (fractal + blit)   CPU render +       GPU perturbation +
          |           post-process       direct or keyframe texture
          v                 |                  |
     wl_surface             v                  +--> GpuOutput::present_texture
                     pending_worker_frame ->       (upscale + effects)
                       wl_shm presentation                |
                                                    wl_surface
                                        (or wl_shm when no presenting
                                         adapter supports f64)
```

## 6. CPU rendering

### Kernel

`src/mandelbrot.rs` is the reference implementation.

- Pixel buffers are opaque little-endian BGRA bytes (documented as the Wayland
  `ARGB8888` layout).
- The scalar kernel uses `f64` centers and view geometry.
- On `x86_64`, AVX2 is detected at runtime. The AVX2 path evaluates four `f64`
  lanes per iteration, masks lanes as they escape, and handles the row remainder
  with the scalar kernel.
- The main cardioid and period-2 bulb are rejected before iteration.
- Interior pixels are written as opaque black.
- The AVX2 `f64` path is tested to match the scalar path exactly, pixel for
  pixel. A separate `f32` AVX2 experiment exists only in `#[cfg(test)]` and was
  rejected for production because it changed pixel classifications.

### Parallelism and adaptive AA

- Renders below 64 Ki pixels stay single-threaded.
- Larger renders use `available_parallelism()`, capped at 8 workers and by the
  image height. Rows are split into contiguous blocks and rendered with scoped
  `std::thread` workers.
- When the internal resolution differs from the output and the pixel style is
  one pixel per block, the renderer uses adaptive anti-aliasing:
  1. Build a smooth-iteration `EscapeMap`.
  2. Mark boundary pixels using distance-to-escape and neighboring
     escape-status variation.
  3. Generate four sub-samples for those edge pixels.
  4. Colorize with averaged edge samples, then bilinearly upscale.
- `EscapeMap` stores the smooth iteration map and optional edge samples. Its
  `matches` check covers geometry, iteration budget, and adaptive-AA mode so a
  cached map is only reused when it represents the same view.

### Post-processing order

`render_worker::finish_render` applies, in order:

1. Pixelation (for pixel-art presets) or bilinear upscale.
2. Screen distortion.
3. FXAA, if enabled.
4. CRT scanlines/vignette, if enabled.
5. Film grain, if enabled.

The pixel-art path supersedes bilinear upscaling; otherwise a reduced internal
resolution is upscaled to the native output size.

## 7. Render worker (CPU and deep)

`src/render_worker.rs` owns one worker thread per output. The Wayland thread
sends `RenderRequest` values and receives `RenderedFrame` values over channels.

A request carries the output geometry, generation, render options, Mandelbrot
parameters, optional keyframe plan, distortion time, and whether the escape map
may be cached. The worker owns:

- the previous `EscapeMap`;
- the keyframe cache;
- a lazily created deep-zoom renderer when deep mode is active.

For each request:

- If a keyframe plan exists, the worker builds or reuses a cache whose
  generation, segment index, render size, and pixel style match.
- The shallow CPU cache uses the requested count and the 256 MiB limit.
- The deep cache builds a coverage-safe schedule in a single pass:
  `coverage_safe_views` grows the keyframe count from the plan's requested
  count until the segment is covered, bounded only by the 256 MiB budget.
- If the cache cannot fit or cover the segment, the worker logs once for that
  segment and renders the request directly.
- Without a plan, it renders directly.

The worker returns the BGRA frame, frame dimensions, keyframe readiness count,
a fallback flag, and any error. Raw deep frames also return their internal
render size so the presenter can upscale them. When deep presentation is
available, the worker is created from the presenting device and returns GPU
textures for direct frames and keyframe pairs; otherwise it owns its adapter
and returns full-size post-processed frames for shared memory. It is also the
integration point for the headless deep render helper.

## 8. GPU direct rendering

`src/gpu_renderer.rs` implements the normal GPU path.

### Context and output

- `GpuContext` creates a Vulkan-only `wgpu` instance and requests a low-power
  adapter that can present to the Wayland surface.
- `GpuOutput` owns the surface, swapchain configuration, internal fractal
  texture, sampler, uniform buffers, and keyframe textures for one output.
- The fractal shader is WGSL and evaluates the set in `f32`. It supports smooth
  coloring, palette modes, and an adaptive-AA flag.
- The shallow direct path's fractal pass writes escape data rather than final
  color: an `Rgba32Float` internal-resolution texture stores per-pixel
  sub-sample smooth iterations (non-AA pixels `(s, s, s, -2.0)`; adaptive-AA
  pixels carry their four sub-sample iterations). The blit pass applies the
  palette to that escape data; reconstruction is fused with scaling, since the
  manual bilinear samples the escape texture directly at output resolution.
  Keyframe textures keep baked `Rgba8` colors, so the morph path is unchanged.
- A `FractalViewKey` (center, view width, max iterations, adaptive-AA flag,
  render size, pixel style) records the last direct fractal render. A matching
  key lets a palette-only or distortion-only frame re-run only the blit and
  skip the fractal pass; resize and view-parameter changes invalidate it.
- The render pass draws the fractal into the internal-resolution texture. A
  second full-screen blit pass scales that texture to the output and applies
  pixel style, FXAA, film grain, CRT, screen distortion, keyframe morphing,
  and the FPS overlay. On the direct path the blit first reconstructs color
  from the cached escape data (fused with the bilinear scale); keyframe and
  master-reference blits sample baked colors without reconstruction.

### Keyframes

- The GPU keeps one `GpuKeyframeCache` per output with a texture per view.
- Cache invalidation covers generation, segment, output size, render size, and
  pixel style.
- Shallow coverage retries keyframe counts up to 18 views within the cache
  budget; deep coverage-safe schedules are computed in a single pass. Uncovered
  or oversized segments use direct rendering and are reported to the Wayland
  layer.
- Morphing samples the lower and upper keyframe textures in the blit shader,
  using per-frame view rectangles and the pair interpolation factor.

### Presentation

The GPU path acquires the surface texture, renders, submits, and presents on the
event-loop thread. It does not render ahead. A failed or unavailable GPU falls
back to the CPU worker in `RendererMode::Auto`; an explicitly requested GPU is a
fatal error. The GPU device is created once and reused across outputs.

### Deep frame presentation

When the deep path runs, `GpuContext::new_deep` requests a high-performance
presenting adapter with `SHADER_F64` and falls back to the other power
preference if needed. The deep worker shares that device and queue. Direct and
keyframe images are converted from the packed compute buffer into GPU textures;
the blit shader samples and morphs cached keyframe pairs. Center differences are
computed using high/low `f64` components before conversion to relative `f32` UV
transforms, avoiding absolute `f32` center collapse at deep zoom. Upscaling,
pixel style, FXAA, film grain,
CRT, distortion, and the FPS overlay stay on the GPU. The next frame callback is
queued before presentation. If no presenting adapter supports `SHADER_F64`, or
the worker cannot start, deep mode falls back to the offscreen GPU worker plus
shared memory, including with an explicitly requested GPU.

## 9. Deep zoom

Deep traversal uses the perturbation renderer in both its production and offscreen paths:

- `src/gpu_perturbation.rs` compiles GLSL with `GL_ARB_gpu_shader_fp64` to
  SPIR-V through Naga. The default f64 path requires an adapter exposing
  `wgpu::Features::SHADER_F64`.
- The experimental scaled-`f32` prototype (`GpuPerturbationOptions::scaled_f32`,
  selected by `--renderer=deep-gpu-fast` or config `renderer = "deep-gpu-fast"`)
  runs the inner delta loop entirely in
  f32 for full FP32 throughput: the reference orbit, pixel offsets, and BLA
  records are converted CPU-side to f32 layouts (each reference low residual
  absorbs the f32 rounding error of its hi component, so the sub-ULP escape
  path keeps the full displacement from ±2), and the f32 shader contains no
  f64 types, including layout-compatible vec2 stand-ins for the two f64 center
  uniforms. This removes the hard `SHADER_F64` requirement on the new path:
  offscreen adapter selection, the device feature request, and the deep
  presentation adapter selection all skip it, so non-f64-capable presenting
  adapters can take the deep path behind the mode. Margins are widened for
  f32 rounding (absolute escape margin 1e-14 → 1e-5; relative sub-ULP margin
  1e-14 → 1e-6). Ambiguous pixels (paths 3/4/5) follow the existing output
  scoping: readback frames (headless and the shared-memory fallback) repair
  them with exact 256-bit CPU arithmetic, while interactive deep frames
  (compact output, no readback) leave them black — the widened margins add
  black boundary pixels on that path. The tradeoff is a higher black/repair
  count and ~24-bit delta noise versus f64's ~53 bits. The f64 path stays the
  default until the prototype is proven. Pixel offsets are CPU-converted with
  range guards mirroring the f64 path (bail on f32 overflow or underflow to
  zero); at the production cap `MAX_DEEP_DEPTH` (1e20) the smallest offset
  (~7e-24 at 2560 px width) sits over 13 orders of magnitude inside the f32
  normal range (1.18e-38).
- `src/perturbation.rs` builds a 256-bit reference orbit with `astro-float`,
  converts it to high/low `f64` pairs for the shader, prepares per-pixel
  offsets, refines boundary targets, and repairs ambiguous GPU pixels with
  exact 256-bit arithmetic.
- The shader renders tiles. Tiles are dispatched in batches of up to 16 tiles
  per encoder and submit, so the work coordinator yields between batches
  instead of between tiles. In pixel mode each batch is polled once before the
  readback; in texture mode no batch is polled — queue ordering places the
  texture conversion pass after all tile dispatches. Buffers and bind groups
  persist across frames and grow on demand; their contents are rewritten per
  frame. The reference orbit is cached by center and iteration budget: a cached
  orbit is reused when it covers the iteration budget and the center
  displacement stays within a safe radius (a fixed fraction, 0.25, of the view
  width), with every pixel offset shifted CPU-side to remain relative to the
  cached center; larger displacement or a larger budget recomputes the orbit.
- Glitches trigger GPU rebases. Ambiguous escape tests and out-of-range deltas
  fall back to the CPU's 256-bit arithmetic. Reference-limit and precision
  events are counted in the statistics.
- BLA is an optional heuristic hierarchy: a geometric ladder of
  linearization levels (8, 16, 32, ... recurrence steps per level) lets large
  iteration spans be skipped in a single affine step. Each level is composed
  from the level below with a conservative radius, and the GPU receives one
  packed record per reference index (the highest valid level's entry plus the
  level-0 entry), so one load decides the skip; the bounded CPU pilot simulates
  the same selection. `enable_bla` forces it; automatic BLA runs a bounded
  pilot and enables it only when the predicted skip fraction is worthwhile.
  The probe exposes these as `--bla` and `--auto-bla`. Both are explicitly
  documented as heuristics, not rigorous error bounds.
- Frames and keyframes on a presenting device are converted into textures
  without readback. Their ambiguous or out-of-range pixels remain black rather
  than receiving the 256-bit CPU repairs used by readback. Headless rendering
  and the shared-memory fallback still read back compact color/path data and
  perform those repairs, with CPU keyframe morphing in the fallback.

The application's deep configuration uses the high-performance adapter,
automatic BLA, compact output, and no profiling. Deep mode caps resolution at
the quality-25 smooth equivalent and retains 32 iterations per octave, matching
shallow mode. CPU rendering is rejected for deep traversal because the
implementation depends on the GPU path.

The standalone `perturbation::generate_image` CPU renderer is feature-gated and
is not called by normal CPU, GPU, headless, or Wayland rendering. It exists for
the prototype and for the shared 256-bit helpers.

## 10. Headless mode

`--headless` is a smoke test and scripting surface:

- Fixed `160x90` output.
- Shallow path uses the CPU renderer with all configured effects and prints a
  single summary line.
- `--renderer deep-gpu` uses `render_deep_zoom_image` and prints the deep backend summary.
- `--renderer gpu` is rejected because no Wayland surface exists.
- It samples at elapsed zero, so it exercises the start view and configured
  effects rather than the animation over time.

## 11. Cargo features and build layout

From `Cargo.toml`:

| Feature | Effect |
| --- | --- |
| `default = ["gpu-deep-zoom"]` | Enables deep traversal in normal builds. |
| `cpu-deep-zoom-prototype` | Enables `perturbation` and pulls in `astro-float`. |
| `gpu-deep-zoom-prototype` | Enables `gpu_perturbation`, the public deep render helper, Naga, and `wgpu/spirv`. Depends on `cpu-deep-zoom-prototype`. |
| `gpu-deep-zoom` | Convenience feature that enables `gpu-deep-zoom-prototype`; used by option validation and `main`. |

The release profile uses thin LTO, one codegen unit, and stripped binaries.
`Makefile` wraps the common commands:

```text
make            cargo build --release
make check      cargo test --all-features && cargo check
make benchmark  cargo bench --bench render
make run        build and launch
make install    install to $(PREFIX)/bin and seed a user config
```

The Makefile exports `CARGO_TARGET_DIR=build/rust` by default.

## 12. Tests, benchmarks, and diagnostics

### Tests

- Unit tests live inline in the modules. They cover option parsing and
  validation, config precedence, animation sampling, route determinism,
  keyframe coverage/capacity helpers, CPU/SIMD equivalence, adaptive AA, worker
  behavior, GPU helper logic, and Wayland scheduling predicates.
- `tests/cli.rs` spawns the real binary and covers config loading and creation,
  CLI overrides, all palettes and presets, headless effects, removed flags,
  help text, renderer selection, deep-feature errors, and closed standard
  streams.
- `cargo test --all-features` is the broad gate; `make check` runs it followed
  by `cargo check`.

### Test display selection

- The permanent CLI-only `--test-screen <number|all>` selector is included in
  the default build, not gated by a Cargo feature, and is not persisted in
  config. Without it, normal rendering continues on every active output; `all`
  is an explicit equivalent.
- Wayland output discovery has no portable primary-output selector in this
  client path, so the first output reported at startup is test screen 1 (the
  default). Later outputs receive monotonically increasing numbers. Existing
  connected outputs are never renumbered when another output is added or
  removed; a disconnected selected output is not silently replaced.
- The number-to-output mapping is printed when selection is enabled. Numbered
  selection and `all` are covered by parser/filter tests; hotplug stability is
  covered by the output-number mapping tests.

### Benchmarks

- `benches/render.rs` is a custom `harness = false` binary. It renders
  `1280x720` frames, measures palette-only updates, CRT and screen-distortion
  overhead, and counts allocations with a global counting allocator.
- `mandelbrot.rs` contains ignored manual benchmarks for worker scaling, SIMD
  kernels, adaptive AA stages, upscaling, and the rejected `f32` comparison.
  They are run with `--ignored` and print machine-readable results.
- `examples/gpu_deep_zoom_probe.rs` is an offscreen deep-zoom probe with
  profiling, adapter selection, BLA, compact output, and optional PPM output.

### Diagnostic environment variables

| Variable | Purpose |
| --- | --- |
| `SSAVER_BENCHMARK` | Print frame/keyframe timing and per-output benchmark summaries. |
| `SSAVER_BENCHMARK_GPU_SYNC` | Wait for queued GPU keyframe work to finish for diagnostics. |
| `SSAVER_GPU_PROFILE` | Enable GPU timestamp queries when supported. |
| `SSAVER_GPU_HOST_PROFILE` | Print host-side GPU timing distributions. |
| `SSAVER_GPU_HOST_PROFILE_OUTPUT` | Restrict host profiling to one output name. |

These are diagnostic only; blocking GPU synchronization must not be used for
end-to-end FPS measurements.

## 13. Invariants and design constraints

- **Exact CPU pixels are a compatibility contract.** The production CPU path is
  `f64`; AVX2 must match scalar output exactly. The `f32` SIMD experiment stays
  out of production.
- **Routes are seeded and replayable.** `SplitMix64` sequences, candidate
  batches, segment curves, and timing are deterministic for a given generator
  version.
- **Keyframe plans never advance the route.** They clone the active segment;
  building, discarding, or resizing a cache does not change future waypoints.
- **Waypoint segments always request keyframes, but direct fallback is valid.**
  A segment that cannot fit in 256 MiB or cannot be covered by a keyframe pair
  is rendered directly.
- **Deep mode retains full iteration growth but still trades spatial detail for
  speed.** Resolution is capped and BLA may skip work. Normal scheduling does not
  wait on a worker before continuing to dispatch events. Optional profiling may
  block deliberately.
- **Presentation is always callback-gated and FPS-gated.** Render-ahead for CPU
  and deep paths never bypasses the compositor callback.
- **GPU failure is recoverable only in `auto` mode.** Explicit `--renderer gpu`
  surfaces the error.
- **The default FPS cap is 60.** `0` means unlimited; any positive rate is
  accepted with no upper bound.
- **Deep traversal is selected by the deep renderer values.** `deep-gpu` and
  `deep-gpu-fast` use the GPU path; a build without `gpu-deep-zoom` reports a
  clear feature error. `cpu` and `gpu` select shallow mode.
- **User-facing keyframe/tuning selectors are intentionally absent.** Keyframe
  count, cache size, coverage attempts, and morphing are internal policy.
- **Unknown configuration is an error.** TOML tables reject unknown fields so
  typos are not silently ignored.

## 14. Where to make changes

- **Add an option** — extend `Options`/`FileConfig` and the CLI match in
  `options.rs`, then thread it through `RunOptions` or `RenderOptions`.
- **Change test output selection** — keep the CLI-only option in `options.rs`
  and the stable output-number mapping/filter in `wayland.rs`; do not add a
  persisted config key.
- **Change animation or traversal policy** — start in `animation.rs` and
  `traversal.rs`; update the keyframe count or timing assumptions only if the
  route geometry changes.
- **Change pixel output or effects** — update the CPU post-processing in
  `render_worker.rs`/`mandelbrot.rs` and the GPU blit shader in
  `gpu_renderer.rs` together, then add a headless CLI test.
- **Add a renderer** — implement the per-output request/response contract in
  `wayland.rs` and keep frame callback, FPS deadline, and generation checks
  unchanged.
- **Change deep-zoom behavior** — keep the CPU 256-bit fallback in
  `perturbation.rs` aligned with the GPU shader's rebase rules and re-run the
  probe and deep headless test.
