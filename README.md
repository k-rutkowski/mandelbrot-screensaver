# mandelbrot-screensaver

An animated Mandelbrot screensaver for Wayland. It drifts smoothly across the
fractal on every connected display, zooming in deep and easing back out.

https://github.com/user-attachments/assets/2d051fba-bb03-438d-b3a9-97097864e2fa

## Highlights

- 🌀 **Endless journey** - seeded, organic routes that wander along the set's
  boundary, diving to mind-bending depths (10²⁰× zoom) and drifting back out.
- 🖥️ **Multi-monitor** - every active output gets its own animated view.
- 🎨 **10 color palettes** - deep-blue, fire, ice, forest, sunset, purple,
  grayscale, neon, amber, green.
- 🕹️ **Retro modes** - pixel-art presets that render the fractal in chunky
  8-bit style blocks.
- ✨ **Optional effects** - film grain, CRT scanlines and vignette, and
  occasional screen-glitch distortion bursts.
- 🎬 **Reproducible flights** - every route is driven by a seed; save a seed
  and fly the exact same route again.
- ⚡ **Fast** - GPU rendering by default, with a precise CPU fallback.

## Install

You'll need Rust and a Wayland session (Hyprland, Sway, etc.).

```sh
make          # build a release binary
make install  # install to /usr/local/bin and create a default config
```

Or without installing:

```sh
make run
```

The first launch creates a config file at
`~/.config/mandelbrot-screensaver/config.toml`

## Take it for a spin

```sh
mandelbrot-screensaver                     # the default deep-blue flight
mandelbrot-screensaver --palette fire      # warmer colors
mandelbrot-screensaver --preset retro      # chunky pixel-art look
mandelbrot-screensaver --crt --film-grain  # old-monitor vibes
mandelbrot-screensaver --seed 42           # replay one specific journey
mandelbrot-screensaver --test-screen 2     # show it on your second monitor
```

## Make it yours

Settings live in `~/.config/mandelbrot-screensaver/config.toml`:

```toml
palette = "sunset"
preset = "smooth"        # smooth | retro | retro-rounded
quality = 100            # 1–100
route_speed = 1.0        # how fast the journey moves; 0 = stay put
color_speed = 0.5        # colors slowly shift; 0 = frozen colors
fps_limit = 60           # 0 = unlimited

[crt]
enabled = true
scanlines = 35
vignette = 20

[film_grain]
enabled = true
intensity = 25

[screen_distortion]
enabled = true
strength = 35
```

## Development

```sh
make check       # run all tests
make benchmark   # rendering benchmarks
```

## License

[MIT](LICENSE)
