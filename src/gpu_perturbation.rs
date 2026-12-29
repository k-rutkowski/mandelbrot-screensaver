//! GPU perturbation renderer using Vulkan shader `f64`, with an experimental
//! scaled-`f32` inner-loop prototype (`GpuPerturbationOptions::scaled_f32`).
//!
//! This path is separate from the direct Wayland GPU renderer. The default
//! f64 path requires the adapter's native `SHADER_F64` capability and therefore
//! is intentionally feature-gated and non-portable. The `scaled_f32` prototype
//! runs the inner delta loop entirely in f32 (reference, pixel offsets, and BLA
//! coefficients converted CPU-side) and removes the hard `SHADER_F64`
//! requirement, trading ~24-bit delta precision for full FP32 throughput; the
//! reference orbit stays f64 on the CPU and ambiguous pixels still fall back to
//! 256-bit CPU repair. Glitches rebase on the GPU. Readback frames repair
//! ambiguous escape tests and out-of-range deltas with 256-bit CPU arithmetic;
//! GPU-resident frames leave these pixels black. The escape margin, GPU
//! rebasing, and BLA are heuristics rather than rigorous error bounds.

use std::{
    borrow::Cow,
    sync::{Mutex, mpsc},
    time::Instant,
};

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use futures_executor::block_on;

use crate::{
    mandelbrot::{MandelbrotParams, image_geometry},
    perturbation::{gpu_input_with_reference, gpu_reference_f64, repair_gpu_pixels},
};

/// Optional controls for the GPU perturbation renderer.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuPerturbationOptions {
    /// Request the high-performance Vulkan adapter instead of the low-power one.
    pub high_performance: bool,
    /// Timestamp each tile and report readback separately when supported.
    pub profile: bool,
    /// Try a guarded hierarchical linear approximation; experimental and heuristic.
    pub enable_bla: bool,
    /// Pilot a sample and enable BLA only when skipping appears worthwhile.
    /// Mutually exclusive with `enable_bla`; this selector is also experimental.
    pub auto_bla: bool,
    /// Read back only packed color/path data. Per-pixel iteration counters are
    /// unavailable, reducing transfer cost for the interactive deep renderer.
    pub compact_output: bool,
    /// Experimental scaled-`f32` inner perturbation loop. The delta recurrence,
    /// escape and glitch tests, rebase arithmetic, and BLA application run in
    /// f32 with widened CPU-repair margins; the reference orbit is still built
    /// in 256-bit precision on the CPU and converted CPU-side. Removes the hard
    /// `SHADER_F64` requirement on the new path. The f64 path stays the default
    /// until the prototype is proven.
    pub scaled_f32: bool,
}

/// Reusable GPU perturbation resources. The shader, device, buffers, and bind
/// groups are retained across frames. The high-precision reference is cached
/// by center and iteration budget; a cached orbit is reused when it covers the
/// iteration budget and the center displacement stays within the safe reuse
/// radius, with the pixel offsets shifted CPU-side to remain relative to the
/// cached center. Pixel offsets and per-frame buffer contents are rewritten in
/// place.
pub struct GpuPerturbationRenderer {
    pipeline: wgpu::ComputePipeline,
    texture_pipeline: wgpu::ComputePipeline,
    queue: wgpu::Queue,
    device: wgpu::Device,
    adapter_info: wgpu::AdapterInfo,
    timestamp_supported: bool,
    options: GpuPerturbationOptions,
    reference_cache: Mutex<Option<CachedReference>>,
    resources: Mutex<GpuResources>,
    // Drop GPU resources before their instance.
    _instance: Option<wgpu::Instance>,
}

struct CachedReference {
    center: [f64; 4],
    iteration_limit: u32,
    values: Vec<[f64; 4]>,
}

/// Fraction of the view width within which a cached reference orbit is shifted
/// to a new center instead of recomputed.
///
/// Derivation: the reference orbit depends only on the center and the iteration
/// budget, not on the view geometry, so reuse needs only that the center
/// displacement is small relative to the pixel scale. Displacing the center by
/// a fraction f of the view width moves every pixel's `dc` by that amount; the
/// f64 perturbation recurrence's own rounding noise is orders of magnitude
/// larger at deep zoom (the reference magnitudes reach ~2.0, whose f64 ulp is
/// ~4e-16, while a sub-ULP center shift at 1e16 depth is ~1e-20), and the
/// 1/16-magnitude glitch guard rebases any pixel whose physical value drifts
/// far from the reference. Empirical calibration on the stress landmark and
/// endpoint views keeps f = 0.25 with rare glitch rebasing while covering
/// multi-frame center drift during waypoint traversal; larger displacements and
/// growing iteration budgets recompute, as before. The shifted recurrence is
/// algebraically exact, so this radius bounds delta growth relative to the
/// reference (glitch-rebase frequency and the BLA linearization regime), not
/// perturbation error itself; it is relative to the current frame's view width,
/// so zoomed-out frames may reuse across large absolute displacements — correct
/// but rebase-prone.
const REFERENCE_REUSE_RADIUS_FRACTION: f64 = 0.25;

/// Displacement from the cached reference center to the current center, or
/// `None` when it exceeds the safe reuse radius. The high/low components are
/// differenced separately so sub-ULP residuals survive: Sterbenz's lemma makes
/// the high differences exact for same-sign nearby centers; sign-straddling or
/// shallow-zoom displacements can differ by at most the ulp of the high
/// component — negligible against the reuse radius — and the low differences
/// preserve the residual.
fn reference_reuse_shift(cached_center: [f64; 4], params: &MandelbrotParams) -> Option<[f64; 2]> {
    let shift = [
        (params.center_real - cached_center[0]) + (params.center_real_low - cached_center[1]),
        (params.center_imaginary - cached_center[2])
            + (params.center_imaginary_low - cached_center[3]),
    ];
    let radius = REFERENCE_REUSE_RADIUS_FRACTION * params.view_width;
    (shift[0].hypot(shift[1]) <= radius).then_some(shift)
}

/// GPU buffers and bindings that persist across frames. Storage buffers grow
/// on demand and are rewritten with `queue.write_buffer`; bind groups are
/// rebuilt only when a bound buffer is recreated. Each renderer belongs to a
/// single worker thread, so this mutex never contends in practice; it only
/// guards the state for `&self` rendering.
#[derive(Default)]
struct GpuResources {
    reference: Option<GpuStorage>,
    horizontal: Option<GpuStorage>,
    vertical: Option<GpuStorage>,
    bla: Option<GpuStorage>,
    output: Option<GpuStorage>,
    output_readback: Option<GpuStorage>,
    uniform_slots: Vec<GpuUniformSlot>,
    timestamp_query: Option<wgpu::QuerySet>,
    timestamp_resolved: Option<GpuStorage>,
    timestamp_readback: Option<GpuStorage>,
}

/// A buffer paired with its allocated capacity in bytes.
struct GpuStorage {
    buffer: wgpu::Buffer,
    capacity: u64,
}

/// One tile's uniform buffer and the bind group that feeds it to a pass.
struct GpuUniformSlot {
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// Grow `slot` to at least `needed` bytes, reusing it when capacity suffices.
/// Returns the buffer and whether it was created or recreated.
fn ensure_storage(
    slot: &mut Option<GpuStorage>,
    device: &wgpu::Device,
    label: &str,
    usage: wgpu::BufferUsages,
    needed: u64,
) -> Result<(wgpu::Buffer, bool)> {
    if let Some(existing) = slot {
        if existing.capacity >= needed {
            return Ok((existing.buffer.clone(), false));
        }
    }
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: needed,
        usage,
        mapped_at_creation: false,
    });
    *slot = Some(GpuStorage {
        buffer: buffer.clone(),
        capacity: needed,
    });
    Ok((buffer, true))
}

fn tile_bind_group(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    uniform: &wgpu::Buffer,
    reference: &wgpu::Buffer,
    horizontal: &wgpu::Buffer,
    vertical: &wgpu::Buffer,
    output: &wgpu::Buffer,
    bla: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("GPU f64 perturbation tile bindings"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: reference.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: horizontal.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: vertical.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: output.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: bla.as_entire_binding(),
            },
        ],
    })
}

/// Ensure one uniform slot per tile and rebuild every slot bind group when a
/// shared buffer was recreated. Slot buffers themselves persist and are
/// rewritten per frame.
fn ensure_uniform_slots(
    resources: &mut GpuResources,
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    reference: &wgpu::Buffer,
    horizontal: &wgpu::Buffer,
    vertical: &wgpu::Buffer,
    output: &wgpu::Buffer,
    bla: &wgpu::Buffer,
    tile_count: usize,
    shared_recreated: bool,
) {
    if shared_recreated {
        for slot in &mut resources.uniform_slots {
            slot.bind_group = tile_bind_group(
                device,
                pipeline,
                &slot.buffer,
                reference,
                horizontal,
                vertical,
                output,
                bla,
            );
        }
    }
    while resources.uniform_slots.len() < tile_count {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GPU f64 perturbation tile uniforms"),
            size: u64::try_from(std::mem::size_of::<Uniforms>()).expect("uniforms fit u64"),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = tile_bind_group(
            device,
            pipeline,
            &buffer,
            reference,
            horizontal,
            vertical,
            output,
            bla,
        );
        resources.uniform_slots.push(GpuUniformSlot { buffer, bind_group });
    }
}

impl GpuPerturbationRenderer {
    pub fn new(options: GpuPerturbationOptions) -> Result<Self> {
        if options.enable_bla && options.auto_bla {
            bail!("forced and automatic BLA are mutually exclusive");
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let preferred = if options.high_performance {
            wgpu::PowerPreference::HighPerformance
        } else {
            wgpu::PowerPreference::LowPower
        };
        let request_adapter = |power_preference| {
            block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
        };
        let first = request_adapter(preferred).context("no Vulkan GPU adapter for deep zoom")?;
        let has_f64 = first.features().contains(wgpu::Features::SHADER_F64);
        let adapter = if options.scaled_f32 || has_f64 {
            first
        } else {
            let other = if options.high_performance {
                wgpu::PowerPreference::LowPower
            } else {
                wgpu::PowerPreference::HighPerformance
            };
            let fallback = request_adapter(other)
                .context("no Vulkan GPU adapter with shader f64 for deep zoom")?;
            if !fallback.features().contains(wgpu::Features::SHADER_F64) {
                bail!(
                    "preferred Vulkan GPU adapters do not support shader f64 required for deep zoom"
                );
            }
            fallback
        };
        let adapter_info = adapter.get_info();
        let timestamp_supported =
            options.profile && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let required_features = if options.scaled_f32 {
            // The f32 prototype contains no f64 types, so shader f64 is not
            // required on this path.
            if timestamp_supported {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            }
        } else {
            wgpu::Features::SHADER_F64
                | if timestamp_supported {
                    wgpu::Features::TIMESTAMP_QUERY
                } else {
                    wgpu::Features::empty()
                }
        };
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Mandelbrot f64 perturbation prototype device"),
            required_features,
            ..Default::default()
        }))
        .context("creating GPU f64 perturbation device")?;
        eprintln!(
            "GPU f64 perturbation adapter={} backend={:?}",
            adapter_info.name, adapter_info.backend
        );
        let mut renderer = Self::from_device(device, queue, adapter_info, options)?;
        renderer._instance = Some(instance);
        Ok(renderer)
    }

    /// Build the compute pipeline on an existing device, so a presentation
    /// surface and the perturbation compute can share one adapter.
    pub(crate) fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_info: wgpu::AdapterInfo,
        options: GpuPerturbationOptions,
    ) -> Result<Self> {
        if options.enable_bla && options.auto_bla {
            bail!("forced and automatic BLA are mutually exclusive");
        }
        if !options.scaled_f32 && !device.features().contains(wgpu::Features::SHADER_F64) {
            bail!("GPU deep zoom requires shader f64");
        }
        let timestamp_supported =
            options.profile && device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (shader_source, shader_label, pipeline_label) = if options.scaled_f32 {
            (
                GLSL_F32,
                "scaled f32 Mandelbrot perturbation SPIR-V",
                "scaled f32 Mandelbrot perturbation pipeline",
            )
        } else {
            (GLSL, "f64 Mandelbrot perturbation SPIR-V", "f64 Mandelbrot perturbation pipeline")
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(shader_label),
            source: wgpu::ShaderSource::SpirV(Cow::Owned(compile_shader(shader_source)?)),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(pipeline_label),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let texture_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GPU perturbation packed color conversion"),
            source: wgpu::ShaderSource::Wgsl(TEXTURE_CONVERSION_SHADER.into()),
        });
        let texture_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("GPU perturbation texture conversion pipeline"),
            layout: None,
            module: &texture_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            _instance: None,
            device,
            queue,
            pipeline,
            texture_pipeline,
            adapter_info,
            timestamp_supported,
            options,
            reference_cache: Mutex::new(None),
            resources: Mutex::new(GpuResources::default()),
        })
    }

    /// Return the reference orbit for `params` and how it was produced.
    ///
    /// The second element is `Some(shift)` when a cached orbit is reused,
    /// carrying the displacement from the cached center to the current center
    /// (zero for an exact center match), or `None` when the orbit was
    /// recomputed. Reuse requires the cached orbit to cover the iteration
    /// budget and the center displacement to stay within the safe radius;
    /// `gpu_input_with_reference` applies the shift to every pixel offset so
    /// the offsets remain relative to the cached center.
    fn reference_for(&self, params: MandelbrotParams) -> Result<(Vec<[f64; 4]>, Option<[f64; 2]>)> {
        let center = [
            params.center_real,
            params.center_real_low,
            params.center_imaginary,
            params.center_imaginary_low,
        ];
        let mut cache = self
            .reference_cache
            .lock()
            .map_err(|_| anyhow!("GPU reference cache lock poisoned"))?;
        let reuse_shift = match cache.as_ref() {
            Some(entry) if entry.iteration_limit >= params.max_iterations => {
                reference_reuse_shift(entry.center, &params)
            }
            _ => None,
        };
        if reuse_shift.is_none() {
            // Prefetch a modest number of orbit iterations to cover a smoothly
            // increasing animation budget. Never make a previously valid view
            // fail merely because an unused prefetched iteration failed.
            let target = params
                .max_iterations
                .div_ceil(128)
                .saturating_mul(128)
                .min(MAX_PROTOTYPE_ITERATIONS);
            let (values, iteration_limit) = match gpu_reference_f64(params, target) {
                Ok(values) => (values, target),
                Err(_) if target > params.max_iterations => (
                    gpu_reference_f64(params, params.max_iterations)?,
                    params.max_iterations,
                ),
                Err(error) => return Err(error),
            };
            *cache = Some(CachedReference {
                center,
                iteration_limit,
                values,
            });
        }
        let cached = cache
            .as_ref()
            .expect("GPU reference cache was populated");
        let length = cached.values.len().min(params.max_iterations as usize + 1);
        Ok((cached.values[..length].to_vec(), reuse_shift))
    }

    /// Render one frame while reusing device and pipeline resources.
    pub fn generate_image(
        &self,
        width: u32,
        height: u32,
        params: MandelbrotParams,
    ) -> Result<(Vec<u8>, GpuPerturbationStats)> {
        render_with_reference_limit(self, width, height, params, None, None)
    }

    /// Render to a texture without mapping GPU pixels back to the CPU.
    /// Ambiguous pixels remain black instead of receiving 256-bit CPU repairs.
    pub(crate) fn generate_texture(
        &self,
        width: u32,
        height: u32,
        params: MandelbrotParams,
    ) -> Result<wgpu::Texture> {
        match render_impl(
            self,
            width,
            height,
            params,
            None,
            None,
            RenderOutputMode::Texture(None),
        )? {
            RenderOutput::Texture(texture) => Ok(texture),
            RenderOutput::Pixels(_, _) => unreachable!("texture output was requested"),
        }
    }

    pub(crate) fn generate_texture_for_render(
        &self,
        width: u32,
        height: u32,
        params: MandelbrotParams,
        work_coordinator: &crate::render_worker::DeepGpuWorkCoordinator,
    ) -> Result<wgpu::Texture> {
        self.generate_texture_with_priority(width, height, params, work_coordinator, true)
    }

    pub(crate) fn generate_texture_for_cache(
        &self,
        width: u32,
        height: u32,
        params: MandelbrotParams,
        work_coordinator: &crate::render_worker::DeepGpuWorkCoordinator,
    ) -> Result<wgpu::Texture> {
        self.generate_texture_with_priority(width, height, params, work_coordinator, false)
    }

    fn generate_texture_with_priority(
        &self,
        width: u32,
        height: u32,
        params: MandelbrotParams,
        work_coordinator: &crate::render_worker::DeepGpuWorkCoordinator,
        render_priority: bool,
    ) -> Result<wgpu::Texture> {
        match render_impl(
            self,
            width,
            height,
            params,
            None,
            None,
            RenderOutputMode::Texture(Some(GpuTextureWorkPriority {
                coordinator: work_coordinator,
                render: render_priority,
            })),
        )? {
            RenderOutput::Texture(texture) => Ok(texture),
            RenderOutput::Pixels(_, _) => unreachable!("texture output was requested"),
        }
    }
}

enum RenderOutput {
    Pixels(Vec<u8>, Box<GpuPerturbationStats>),
    Texture(wgpu::Texture),
}

#[derive(Clone, Copy)]
enum RenderOutputMode<'a> {
    Pixels,
    Texture(Option<GpuTextureWorkPriority<'a>>),
}

#[derive(Clone, Copy)]
struct GpuTextureWorkPriority<'a> {
    coordinator: &'a crate::render_worker::DeepGpuWorkCoordinator,
    render: bool,
}

// Packed compute output stores BGRA in the low three bytes and a diagnostic
// path in the high byte. Always write opaque alpha; the path is not a color.
const TEXTURE_CONVERSION_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> pixels: array<u32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(output);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let packed = pixels[id.y * size.x + id.x];
    let rgb = vec3<f32>(f32((packed >> 16u) & 255u),
                        f32((packed >> 8u) & 255u), f32(packed & 255u)) / 255.0;
    textureStore(output, vec2<i32>(id.xy), vec4<f32>(rgb, 1.0));
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    size: [u32; 2],
    max_iterations: u32,
    reference_length: u32,
    center_real: f64,
    center_imaginary: f64,
    hue_offset: f32,
    brightness: f32,
    palette_phase: f32,
    palette_mode: u32,
    enable_bla: u32,
    compact_output: u32,
    tile_origin: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReferenceEntry {
    real: f64,
    imaginary: f64,
    real_low: f64,
    imaginary_low: f64,
}

/// f32 reference entry for the scaled-f32 prototype. The CPU-side conversion
/// folds each f32 rounding error of a hi component into the matching low
/// residual (`low + (hi_f64 - f32(hi_f64))`), so the shader's sub-ULP escape
/// path still sees the full displacement from +-2 and the glitch rebase keeps
/// the rounded-away part.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct F32ReferenceEntry {
    real: f32,
    imaginary: f32,
    real_low: f32,
    imaginary_low: f32,
}

/// f32 BLA entry for the scaled-f32 prototype.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct BlaEntryF32 {
    ar: f32,
    ai: f32,
    br: f32,
    bi: f32,
    radius_squared: f32,
}

/// f32 BLA record for the scaled-f32 prototype: same selection semantics as
/// the packed 88-byte f64 [`BlaRecord`], but 48 bytes and free of f64 types.
/// A separate layout is justified because (a) an adapter without SHADER_F64
/// must be able to run the f32 path, (b) record bandwidth halves, and (c) the
/// single address-known load that decides the skip is preserved.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct BlaRecordF32 {
    best: u32,
    // Unused; kept for layout symmetry with the f64 BlaRecord.
    pad: u32,
    top: BlaEntryF32,
    base: BlaEntryF32,
}

/// Build the f32 reference payload from the f64 CPU reference orbit.
fn f32_reference_entries(reference: &[[f64; 4]]) -> Vec<F32ReferenceEntry> {
    reference
        .iter()
        .map(|point| {
            let real = point[0] as f32;
            let imaginary = point[1] as f32;
            F32ReferenceEntry {
                real,
                imaginary,
                // `f32(point[0])` stays within (1 ± 2^-24) of `point[0]`, so
                // `point[0] - f64::from(real)` is exact by Sterbenz; when the
                // conversion rounds a tiny `point[0]` to zero the subtraction
                // is trivially exact. The folded sum re-rounds once in f64
                // and once in f32; a residual smaller than the correction's
                // f64 ulp (at most ~3e-23 at reference magnitudes near 2) can
                // round away — inherent, and negligible against the f32
                // decision margins. The unit test's 1e-15 tolerance covers
                // the f32 rounding of the folded value.
                real_low: (point[2] + (point[0] - f64::from(real))) as f32,
                imaginary_low: (point[3] + (point[1] - f64::from(imaginary))) as f32,
            }
        })
        .collect()
}

/// Convert pixel offsets to f32 for the scaled-f32 path, mirroring the CPU
/// path's range guards in `gpu_input_with_reference`: bail on overflow to
/// infinity and on underflow to zero instead of letting the conversion
/// saturate or flush silently. Production deep traversal is capped at
/// `MAX_DEEP_DEPTH` (1e20), where even the smallest offset sits far inside
/// the f32 normal range (see the `GLSL_F32` documentation), so the guards
/// only fire on views outside the prototype's supported depth range.
fn f32_offsets(values: &[f64], axis: &str) -> Result<Vec<f32>> {
    values
        .iter()
        .copied()
        .map(|value| {
            let converted = value as f32;
            if !converted.is_finite() {
                bail!("{axis} GPU pixel offset is outside the f32 range");
            }
            if converted == 0.0 && value != 0.0 {
                bail!("{axis} GPU pixel offset underflowed f32");
            }
            Ok(converted)
        })
        .collect()
}

/// Convert f64 BLA records to the f32 prototype layout once per frame. The
/// selection logic in the shader is identical; only the coefficients are
/// rounded. Radii keep the f64 table's conservative values up to f32 rounding.
fn f32_bla_records(bla: &[BlaRecord]) -> Vec<BlaRecordF32> {
    bla.iter()
        .map(|record| BlaRecordF32 {
            best: record.best,
            pad: 0,
            top: BlaEntryF32 {
                ar: record.top.a[0] as f32,
                ai: record.top.a[1] as f32,
                br: record.top.b[0] as f32,
                bi: record.top.b[1] as f32,
                radius_squared: record.top.radius_squared as f32,
            },
            base: BlaEntryF32 {
                ar: record.base.a[0] as f32,
                ai: record.base.a[1] as f32,
                br: record.base.b[0] as f32,
                bi: record.base.b[1] as f32,
                radius_squared: record.base.radius_squared as f32,
            },
        })
        .collect()
}

/// Per-frame GPU payload for one converted input buffer. The f64 path uploads
/// the CPU values directly (borrowed, no per-frame copy); the scaled-f32
/// prototype uploads CPU-side f32 conversions of them. Separate layouts keep
/// the f32 shader free of f64 types so adapters without SHADER_F64 can run it.
enum GpuInputPayload<'a> {
    ReferenceF64(Vec<ReferenceEntry>),
    ReferenceF32(Vec<F32ReferenceEntry>),
    ScalarsF64(&'a [f64]),
    ScalarsF32(Vec<f32>),
    BlaF64(Vec<BlaRecord>),
    BlaF32(Vec<BlaRecordF32>),
}

impl<'a> GpuInputPayload<'a> {
    fn len_bytes(&self) -> Result<u64> {
        let (count, size) = match self {
            Self::ReferenceF64(values) => (values.len(), std::mem::size_of::<ReferenceEntry>()),
            Self::ReferenceF32(values) => (values.len(), std::mem::size_of::<F32ReferenceEntry>()),
            Self::ScalarsF64(values) => (values.len(), std::mem::size_of::<f64>()),
            Self::ScalarsF32(values) => (values.len(), std::mem::size_of::<f32>()),
            Self::BlaF64(values) => (values.len(), std::mem::size_of::<BlaRecord>()),
            Self::BlaF32(values) => (values.len(), std::mem::size_of::<BlaRecordF32>()),
        };
        u64::try_from(count)
            .ok()
            .and_then(|count| count.checked_mul(size as u64))
            .context("GPU perturbation buffer is too large")
    }

    fn write(&self, queue: &wgpu::Queue, buffer: &wgpu::Buffer) {
        match self {
            Self::ReferenceF64(values) => queue.write_buffer(buffer, 0, bytemuck::cast_slice(values)),
            Self::ReferenceF32(values) => {
                queue.write_buffer(buffer, 0, bytemuck::cast_slice(values))
            }
            Self::ScalarsF64(values) => queue.write_buffer(buffer, 0, bytemuck::cast_slice(values)),
            Self::ScalarsF32(values) => queue.write_buffer(buffer, 0, bytemuck::cast_slice(values)),
            Self::BlaF64(values) => queue.write_buffer(buffer, 0, bytemuck::cast_slice(values)),
            Self::BlaF32(values) => queue.write_buffer(buffer, 0, bytemuck::cast_slice(values)),
        }
    }
}

/// One fixed-length linear approximation: delta' = A * delta + B * dc.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct BlaEntry {
    a: [f64; 2],
    b: [f64; 2],
    radius_squared: f64,
}

/// First (smallest) BLA skip length. Level L linearizes `BLA_BASE_STEP << L`
/// recurrence steps into one affine step, so a geometric ladder of levels lets
/// large iteration spans be skipped in a single step.
const BLA_BASE_STEP: usize = 8;
/// Bound on the ladder: levels 0..BLA_MAX_LEVELS, i.e. steps 8..4096. Bounding
/// the count keeps the table build and the shader's selection cheap.
const BLA_MAX_LEVELS: usize = 10;

/// Internal hierarchical BLA table used by the CPU pilot.
///
/// Entries are stored level-major: level L occupies
/// `entries[L * reference_len..(L + 1) * reference_len]`, one [`BlaEntry`] per
/// reference index. `best[i]` stores the highest valid level at index i plus
/// one (zero means no valid level); validity is downward closed, because a
/// higher level is composed from two lower ones.
struct BlaTable {
    entries: Vec<BlaEntry>,
    best: Vec<u32>,
}

/// GPU-resident BLA selection record, one per reference index. `top` is the
/// entry of the highest valid level (skipping `BLA_BASE_STEP << (best - 1)`
/// steps) and `base` is the level-0 entry (skipping `BLA_BASE_STEP` steps).
/// Packing them into one record lets the shader decide from a single
/// address-known load instead of a dependent best-then-entry chain.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct BlaRecord {
    best: u32,
    pad: u32,
    top: BlaEntry,
    base: BlaEntry,
}
// Tiles bound the work of one dispatch so a full frame cannot monopolize the
// GPU, and batches bound the work between coordinator yields. This is a work
// bound, not a wall-clock timeout guarantee.
const TILE_WIDTH: u32 = 512;
const TILE_HEIGHT: u32 = 512;
/// Tiles submitted and waited together as one encoder batch. Bounding the batch
/// keeps live-frame priority and cache yielding at batch granularity while a
/// typical deep frame (a dozen tiles or fewer) fits in a single submit.
const TILE_BATCH_LIMIT: u32 = 16;
/// Prototype safeguard; normal application rendering is unaffected.
pub const MAX_PROTOTYPE_ITERATIONS: u32 = 65_536;
const QUERY_STRIDE: u64 = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
const INTEGRATED_TILE_WORK: u64 = 32 * 1024 * 1024;
const DISCRETE_TILE_WORK: u64 = 256 * 1024 * 1024;

fn tile_size_for(max_iterations: u32, discrete: bool) -> [u32; 2] {
    let budget = if discrete {
        DISCRETE_TILE_WORK
    } else {
        INTEGRATED_TILE_WORK
    };
    let mut edge = TILE_WIDTH;
    while edge > 8 && u64::from(edge) * u64::from(edge) * (u64::from(max_iterations) + 1) > budget {
        edge /= 2;
    }
    [edge, edge.min(TILE_HEIGHT)]
}
// Deliberately performance-oriented and not a rigorous floating-point bound.
const BLA_EPSILON: f64 = 1.0e-7;
// Small renders are unlikely to recoup even the bounded selection overhead.
const BLA_AUTO_MIN_PIXELS: usize = 65_536;
const BLA_AUTO_SKIP_FRACTION: u64 = 5; // Enable at >= 1/5 estimated steps skipped.

fn complex_product(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// Build the hierarchical BLA table. Level 0 is constructed directly over each
/// window; each higher level composes two entries of the level below
/// (affine composition: A = A2 * A1, B = A2 * B1 + B2), so the whole ladder
/// costs linear work per level. The composed radius keeps the first window's
/// guarantee and delivers a delta inside the second window's radius at its
/// start, which makes it at least as conservative as a direct build over the
/// full window.
fn bla_table(reference: &[[f64; 4]], dc_bound: f64) -> BlaTable {
    let n = reference.len();
    let mut levels = 0usize;
    let mut step = BLA_BASE_STEP;
    while levels < BLA_MAX_LEVELS && step < n {
        levels += 1;
        step *= 2;
    }
    let mut best = vec![0u32; n.max(1)];
    if levels == 0 {
        return BlaTable {
            entries: vec![BlaEntry::default(); n.max(1)],
            best,
        };
    }
    // Z_0 = 0 makes the first step nonlinear; do not skip it.
    let mut prev: Vec<Option<([f64; 2], [f64; 2], f64)>> = vec![None; n];
    for (start, slot) in prev.iter_mut().enumerate().skip(1) {
        if start + BLA_BASE_STEP >= n {
            break;
        }
        let mut a = [1.0_f64, 0.0];
        let mut b = [0.0_f64, 0.0];
        let mut radius = f64::INFINITY;
        for point in &reference[start..start + BLA_BASE_STEP] {
            let z = [point[0], point[1]];
            let z_abs = z[0].hypot(z[1]);
            // Keep each intermediate orbit strictly inside the escape circle.
            let local_radius = (2.0 * BLA_EPSILON * z_abs).min(1.99 - z_abs);
            let a_abs = a[0].hypot(a[1]);
            let b_abs = b[0].hypot(b[1]);
            if !local_radius.is_finite() || local_radius <= 0.0 || a_abs == 0.0 {
                radius = 0.0;
                break;
            }
            radius = radius.min((local_radius - b_abs * dc_bound) / a_abs);
            if radius <= 0.0 || !radius.is_finite() {
                radius = 0.0;
                break;
            }
            let factor = [2.0 * z[0], 2.0 * z[1]];
            a = complex_product(factor, a);
            b = complex_product(factor, b);
            b[0] += 1.0;
        }
        if radius.is_finite()
            && radius > 0.0
            && a.iter().chain(&b).all(|value| value.is_finite())
        {
            *slot = Some((a, b, radius));
        }
    }
    let mut entries: Vec<BlaEntry> = Vec::with_capacity(levels * n);
    push_bla_level(&mut entries, &prev);
    for (index, slot) in prev.iter().enumerate() {
        if slot.is_some() {
            best[index] = 1;
        }
    }
    for level in 1..levels {
        let step_len = BLA_BASE_STEP << level;
        let half = step_len / 2;
        let mut cur: Vec<Option<([f64; 2], [f64; 2], f64)>> = vec![None; n];
        for index in 0..n.saturating_sub(step_len) {
            // Both half-window entries must be valid; validity of the higher
            // one implies the composed window fits inside the reference.
            let Some(&(a1, b1, r1)) = prev[index].as_ref() else {
                continue;
            };
            let Some(&(a2, b2, r2)) = prev[index + half].as_ref() else {
                continue;
            };
            let a = complex_product(a2, a1);
            let b1_term = complex_product(a2, b1);
            let b = [b1_term[0] + b2[0], b1_term[1] + b2[1]];
            let a1_abs = a1[0].hypot(a1[1]);
            let b1_abs = b1[0].hypot(b1[1]);
            // Keep window 1 valid and land the approximated delta inside
            // window 2's radius at its start.
            let radius = if a1_abs == 0.0 {
                if b1_abs * dc_bound < r2 {
                    r1
                } else {
                    0.0
                }
            } else {
                r1.min((r2 - b1_abs * dc_bound) / a1_abs)
            };
            if radius.is_finite()
                && radius > 0.0
                && a.iter().chain(&b).all(|value| value.is_finite())
            {
                cur[index] = Some((a, b, radius));
            }
        }
        push_bla_level(&mut entries, &cur);
        for (index, slot) in cur.iter().enumerate() {
            if slot.is_some() {
                best[index] = (level + 1) as u32;
            }
        }
        prev = cur;
    }
    BlaTable {
        entries,
        best,
    }
}

fn push_bla_level(entries: &mut Vec<BlaEntry>, level: &[Option<([f64; 2], [f64; 2], f64)>]) {
    entries.extend(level.iter().copied().map(|slot| match slot {
        Some((a, b, radius)) => BlaEntry {
            a,
            b,
            radius_squared: radius * radius,
        },
        None => BlaEntry::default(),
    }));
}

/// Flatten the ladder into one [`BlaRecord`] per reference index for the GPU:
/// the highest valid level's entry and the level-0 entry.
fn bla_records(table: &BlaTable, reference_len: usize) -> Vec<BlaRecord> {
    (0..reference_len)
        .map(|index| {
            let best = table.best[index];
            let top = if best > 0 {
                table.entries[(best as usize - 1) * reference_len + index]
            } else {
                BlaEntry::default()
            };
            BlaRecord {
                best,
                pad: 0,
                top,
                base: table.entries[index],
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, Default)]
struct BlaPilot {
    advanced: u64,
    skipped: u64,
    truncated: u32,
}

impl BlaPilot {
    fn worthwhile(self) -> bool {
        self.truncated == 0
            && self.advanced > 0
            && self.skipped.saturating_mul(BLA_AUTO_SKIP_FRACTION) >= self.advanced
    }
}

// Approximate the shader's decisions on a fixed grid, with bounded CPU work.
// This predicts performance, not accuracy; BLA retains its existing guards.
// The simulation picks the same hierarchical level the shader would, so
// automatic selection stays honest about the ladder of step sizes.
fn bla_pilot(
    reference: &[[f64; 4]],
    table: &BlaTable,
    horizontal: &[f64],
    vertical: &[f64],
    max_iterations: u32,
) -> BlaPilot {
    const GRID: usize = 8;
    const VISIT_LIMIT: usize = 2048;
    let mut result = BlaPilot::default();
    let nx = horizontal.len().min(GRID);
    let ny = vertical.len().min(GRID);
    for y in 0..ny {
        for x in 0..nx {
            let dc = [
                horizontal[(2 * x + 1) * horizontal.len() / (2 * nx)],
                vertical[(2 * y + 1) * vertical.len() / (2 * ny)],
            ];
            let mut delta = [0.0, 0.0];
            let mut index = 0usize;
            let mut iteration = 0u32;
            let mut visits = 0usize;
            while iteration < max_iterations && visits < VISIT_LIMIT {
                visits += 1;
                let Some(reference_point) = reference.get(index) else {
                    break;
                };
                let r = [reference_point[0], reference_point[1]];
                let z = [r[0] + delta[0], r[1] + delta[1]];
                let mag = z[0] * z[0] + z[1] * z[1];
                if !mag.is_finite() || mag > 4.0 || (mag - 4.0).abs() < 1.0e-14 {
                    break;
                }
                let ref_mag = r[0] * r[0] + r[1] * r[1];
                let glitch = ref_mag > 1.0e-20 && mag < ref_mag * 0.0625;
                if glitch || index + 1 >= reference.len() {
                    if reference.len() < 2 {
                        break;
                    }
                    let shifted = [z[0] + reference_point[2], z[1] + reference_point[3]];
                    let square = complex_product(shifted, shifted);
                    delta = [square[0] + dc[0], square[1] + dc[1]];
                    index = 1;
                } else {
                    // Mirror the shader's single record decision: use the
                    // highest valid level's entry when its longer step fits the
                    // remaining budget and its radius contains delta, else fall
                    // back to the level-0 entry (the old fixed-step behavior).
                    let best = *table.best.get(index).unwrap_or(&0);
                    let remaining = max_iterations - iteration;
                    let mut bla_applied = false;
                    if best != 0 && remaining >= 8 {
                        let n = reference.len();
                        let delta_squared = delta[0] * delta[0] + delta[1] * delta[1];
                        let top_level = (best - 1) as usize;
                        let top_step = BLA_BASE_STEP << top_level;
                        let top_ok = table
                            .entries
                            .get(top_level * n + index)
                            .is_some_and(|entry| {
                                entry.radius_squared > 0.0 && delta_squared < entry.radius_squared
                            });
                        let use_top =
                            top_step <= remaining as usize && index + top_step < n && top_ok;
                        let use_base = !use_top
                            && index + BLA_BASE_STEP < n
                            && table.entries.get(index).is_some_and(|entry| {
                                entry.radius_squared > 0.0 && delta_squared < entry.radius_squared
                            });
                        if use_top || use_base {
                            let (entry, step) = if use_top {
                                (table.entries[top_level * n + index], top_step)
                            } else {
                                (table.entries[index], BLA_BASE_STEP)
                            };
                            let a = complex_product(entry.a, delta);
                            let b = complex_product(entry.b, dc);
                            delta = [a[0] + b[0], a[1] + b[1]];
                            index += step;
                            iteration += step as u32;
                            result.advanced += step as u64;
                            result.skipped += step as u64;
                            bla_applied = true;
                        }
                    }
                    if bla_applied {
                        continue;
                    }
                    let linear = complex_product(r, delta);
                    let square = complex_product(delta, delta);
                    delta = [
                        2.0 * linear[0] + square[0] + dc[0],
                        2.0 * linear[1] + square[1] + dc[1],
                    ];
                    index += 1;
                }
                if !delta[0].is_finite() || !delta[1].is_finite() {
                    break;
                }
                iteration += 1;
                result.advanced += 1;
            }
            if visits == VISIT_LIMIT && iteration < max_iterations {
                result.truncated += 1;
            }
        }
    }
    result
}

/// Counters from one offscreen GPU perturbation dispatch.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GpuPerturbationStats {
    pub pixels: usize,
    pub perturbed_pixels: u32,
    /// Pixels completed on the GPU after at least one glitch rebase.
    pub glitch_rebases: u32,
    /// Pixels completed on the GPU after a reference-limit rebase but no glitch rebase.
    pub reference_limit_rebases: u32,
    /// Pixels repaired on the CPU because the GPU delta was non-finite.
    pub delta_range_rebases: u32,
    /// Escape-circle comparisons delegated to the 256-bit CPU path.
    pub precision_rebases: u32,
    /// Pixels repaired on the CPU because the reference could not be restarted.
    pub reference_limit_repairs: u32,
    pub reference_orbit_iterations: usize,
    /// Shader loop visits, including the terminal escape/interior check.
    pub loop_visits: u64,
    /// Total GPU rebase events, including repeated rebases of the same pixel.
    pub rebase_events: u64,
    /// Recurrence steps advanced using an approximation.
    pub skipped_iterations: u64,
    /// Whether loop, rebase-event, and skipped-iteration counters are populated.
    pub diagnostics_collected: bool,
    /// Whether this render actually enabled BLA after any automatic selection.
    pub bla_enabled: bool,
    /// Estimated recurrence steps advanced and skipped in the bounded CPU pilot.
    pub bla_pilot_advanced: u64,
    pub bla_pilot_skipped: u64,
    /// Samples stopped at the pilot work limit; automatic selection then disables BLA.
    pub bla_pilot_truncated: u32,
    /// Time spent preparing the BLA table and (if requested) running the pilot.
    pub bla_selection_time: std::time::Duration,
    /// CPU-side 256-bit orbit construction/conversion and pixel-offset preparation.
    pub reference_setup: std::time::Duration,
    pub offsets_setup: std::time::Duration,
    /// True when a cached reference orbit was reused — an exact center match or
    /// a within-safe-radius reuse carrying the offset shift; false means the
    /// 256-bit reference was recomputed for this frame. The benchmark log label
    /// `reference_cached` reports this flag.
    pub reference_cache_hit: bool,
    /// Sum of timestamp-query durations across tiles, when supported and requested.
    pub gpu_compute: Option<std::time::Duration>,
    /// Longest timestamped tile dispatch, when supported and requested.
    pub max_gpu_dispatch: Option<std::time::Duration>,
    pub gpu_dispatches: u32,
    /// Wall time for readback after waiting for compute; only when profiling.
    pub readback: Option<std::time::Duration>,
    /// Wall time for decoding the readback and performing CPU repairs.
    pub cpu_processing: std::time::Duration,
    /// Per-frame reference, table, and buffer preparation; standalone renders
    /// also include one-time adapter, device, and pipeline creation.
    pub setup: std::time::Duration,
    pub elapsed: std::time::Duration,
}

/// Render one raw BGRA image with the opt-in hybrid perturbation prototype.
///
/// Requires Cargo feature `gpu-deep-zoom-prototype` and an adapter exposing
/// `wgpu::Features::SHADER_F64`. The application selects it with `--renderer=deep-gpu`;
/// ordinary rendering remains unchanged. The elapsed statistic includes
/// dispatch, readback, and CPU repair, but excludes setup.
pub fn generate_image(
    width: u32,
    height: u32,
    params: MandelbrotParams,
) -> Result<(Vec<u8>, GpuPerturbationStats)> {
    generate_image_with_options(width, height, params, GpuPerturbationOptions::default())
}

/// Render with optional adapter selection and profiling, still offscreen only.
pub fn generate_image_with_options(
    width: u32,
    height: u32,
    params: MandelbrotParams,
    options: GpuPerturbationOptions,
) -> Result<(Vec<u8>, GpuPerturbationStats)> {
    generate_image_with_reference_limit(width, height, params, None, options, None)
}

fn generate_image_with_reference_limit(
    width: u32,
    height: u32,
    params: MandelbrotParams,
    reference_limit: Option<usize>,
    options: GpuPerturbationOptions,
    tile_size_override: Option<[u32; 2]>,
) -> Result<(Vec<u8>, GpuPerturbationStats)> {
    validate_gpu_request(width, height, params, options, tile_size_override)?;
    let started = Instant::now();
    let renderer = GpuPerturbationRenderer::new(options)?;
    let context_setup = started.elapsed();
    let (pixels, mut stats) = render_with_reference_limit(
        &renderer,
        width,
        height,
        params,
        reference_limit,
        tile_size_override,
    )?;
    stats.setup += context_setup;
    Ok((pixels, stats))
}

fn validate_gpu_request(
    width: u32,
    height: u32,
    params: MandelbrotParams,
    options: GpuPerturbationOptions,
    tile_size_override: Option<[u32; 2]>,
) -> Result<()> {
    if options.enable_bla && options.auto_bla {
        bail!("forced and automatic BLA are mutually exclusive");
    }
    if params.max_iterations > MAX_PROTOTYPE_ITERATIONS {
        bail!("experimental GPU iteration limit exceeds {MAX_PROTOTYPE_ITERATIONS}");
    }
    if tile_size_override.is_some_and(|size| size.contains(&0)) {
        bail!("GPU tile dimensions must be nonzero");
    }
    image_geometry(width, height, params)?;
    Ok(())
}

fn render_with_reference_limit(
    renderer: &GpuPerturbationRenderer,
    width: u32,
    height: u32,
    params: MandelbrotParams,
    reference_limit: Option<usize>,
    tile_size_override: Option<[u32; 2]>,
) -> Result<(Vec<u8>, GpuPerturbationStats)> {
    match render_impl(
        renderer,
        width,
        height,
        params,
        reference_limit,
        tile_size_override,
        RenderOutputMode::Pixels,
    )? {
        RenderOutput::Pixels(pixels, stats) => Ok((pixels, *stats)),
        RenderOutput::Texture(_) => unreachable!("pixel output was requested"),
    }
}

fn render_impl(
    renderer: &GpuPerturbationRenderer,
    width: u32,
    height: u32,
    params: MandelbrotParams,
    reference_limit: Option<usize>,
    tile_size_override: Option<[u32; 2]>,
    output_mode: RenderOutputMode<'_>,
) -> Result<RenderOutput> {
    let (texture_output, work_priority) = match output_mode {
        RenderOutputMode::Pixels => (false, None),
        RenderOutputMode::Texture(priority) => (true, priority),
    };
    let options = renderer.options;
    validate_gpu_request(width, height, params, options, tile_size_override)?;
    let setup_started = Instant::now();
    let (pixel_count, _, _, _, _) = image_geometry(width, height, params)?;
    let reference_started = Instant::now();
    let (reference, reference_shift) = renderer.reference_for(params)?;
    // Reuse semantics: Some(shift) marks a reused cached orbit (zero shift on an
    // exact center match; non-zero when the center moved within the safe radius);
    // None means a fresh 256-bit recomputation.
    let reference_cache_hit = reference_shift.is_some();
    let mut input = gpu_input_with_reference(
        width,
        height,
        params,
        reference,
        reference_started.elapsed(),
        reference_shift.unwrap_or([0.0; 2]),
    )?;
    if let Some(limit) = reference_limit {
        input.reference.truncate(limit);
    }
    if input.reference.is_empty() {
        bail!("GPU reference orbit is empty");
    }
    let selection_started = Instant::now();
    let mut pilot = BlaPilot::default();
    let consider_bla =
        options.enable_bla || (options.auto_bla && pixel_count >= BLA_AUTO_MIN_PIXELS);
    let (bla, bla_enabled) = if consider_bla {
        let dc_bound = input
            .horizontal_offsets
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0, f64::max)
            .hypot(
                input
                    .vertical_offsets
                    .iter()
                    .copied()
                    .map(f64::abs)
                    .fold(0.0, f64::max),
            );
        let table = bla_table(&input.reference, dc_bound);
        if options.auto_bla && table.best.iter().any(|&level| level > 0) {
            pilot = bla_pilot(
                &input.reference,
                &table,
                &input.horizontal_offsets,
                &input.vertical_offsets,
                params.max_iterations,
            );
        }
        let enabled = options.enable_bla || pilot.worthwhile();
        if enabled {
            (bla_records(&table, input.reference.len()), true)
        } else {
            (vec![BlaRecord::default()], false)
        }
    } else {
        (vec![BlaRecord::default()], false)
    };
    let bla_selection_time = selection_started.elapsed();
    let bla_payload = if options.scaled_f32 {
        GpuInputPayload::BlaF32(f32_bla_records(&bla))
    } else {
        GpuInputPayload::BlaF64(bla)
    };
    let reference_length =
        u32::try_from(input.reference.len()).context("GPU reference orbit is too long")?;
    let reference_iterations = input.reference.len().saturating_sub(1);
    let reference_payload = if options.scaled_f32 {
        GpuInputPayload::ReferenceF32(f32_reference_entries(&input.reference))
    } else {
        GpuInputPayload::ReferenceF64(
            input
                .reference
                .iter()
                .map(|point| ReferenceEntry {
                    real: point[0],
                    imaginary: point[1],
                    real_low: point[2],
                    imaginary_low: point[3],
                })
                .collect(),
        )
    };
    let horizontal_payload = if options.scaled_f32 {
        GpuInputPayload::ScalarsF32(f32_offsets(&input.horizontal_offsets, "horizontal")?)
    } else {
        GpuInputPayload::ScalarsF64(&input.horizontal_offsets)
    };
    let vertical_payload = if options.scaled_f32 {
        GpuInputPayload::ScalarsF32(f32_offsets(&input.vertical_offsets, "vertical")?)
    } else {
        GpuInputPayload::ScalarsF64(&input.vertical_offsets)
    };
    let (hue_offset, brightness, palette_mode) = params.color_scheme.gpu_palette();
    let mut uniforms = Uniforms {
        size: [width, height],
        max_iterations: params.max_iterations,
        reference_length,
        // The uniforms carry the CURRENT view center; the reference orbit may be
        // centered on a nearby cached center (offsets shifted to compensate).
        // The shader does not read these fields today — do not treat them as the
        // reference orbit's center without re-checking.
        center_real: input.center[0],
        center_imaginary: input.center[1],
        hue_offset,
        brightness,
        palette_phase: params.palette_phase as f32,
        palette_mode,
        enable_bla: u32::from(bla_enabled),
        compact_output: u32::from(options.compact_output || texture_output),
        tile_origin: [0; 2],
    };

    let tile_size = tile_size_override.unwrap_or_else(|| {
        tile_size_for(
            params.max_iterations,
            renderer.adapter_info.device_type == wgpu::DeviceType::DiscreteGpu,
        )
    });
    let device = &renderer.device;
    let queue = &renderer.queue;
    let pipeline = &renderer.pipeline;

    let mut resources = renderer
        .resources
        .lock()
        .map_err(|_| anyhow!("GPU perturbation resource lock poisoned"))?;

    // The reference buffer over-allocates; the reference_length uniform gates
    // the valid prefix, so a shorter orbit reuses the buffer as-is.
    let (reference_buffer, reference_recreated) = ensure_storage(
        &mut resources.reference,
        device,
        "GPU reference orbit",
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        reference_payload.len_bytes()?,
    )?;
    let (horizontal_buffer, horizontal_recreated) = ensure_storage(
        &mut resources.horizontal,
        device,
        "GPU horizontal offsets",
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        horizontal_payload.len_bytes()?,
    )?;
    let (vertical_buffer, vertical_recreated) = ensure_storage(
        &mut resources.vertical,
        device,
        "GPU vertical offsets",
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        vertical_payload.len_bytes()?,
    )?;
    let (bla_buffer, bla_recreated) = ensure_storage(
        &mut resources.bla,
        device,
        "GPU perturbation BLA table",
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        bla_payload.len_bytes()?,
    )?;
    let output_stride = if options.compact_output || texture_output {
        1
    } else {
        4
    };
    let output_bytes = u64::try_from(pixel_count)
        .ok()
        .and_then(|pixels| {
            pixels.checked_mul(output_stride as u64 * std::mem::size_of::<u32>() as u64)
        })
        .ok_or_else(|| anyhow!("GPU perturbation output is too large"))?;
    // Allocate the larger stride case so compact and full output share one
    // buffer; the shader indexes through params.compact_output and the readback
    // copies only the active stride's prefix.
    let output_capacity = u64::try_from(pixel_count)
        .ok()
        .and_then(|pixels| {
            pixels.checked_mul(4 * std::mem::size_of::<u32>() as u64)
        })
        .ok_or_else(|| anyhow!("GPU perturbation output is too large"))?;
    let (output_buffer, output_recreated) = ensure_storage(
        &mut resources.output,
        device,
        "GPU perturbation output",
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        output_capacity,
    )?;

    let tiles_x = width.div_ceil(tile_size[0]);
    let tiles_y = height.div_ceil(tile_size[1]);
    let tile_count = tiles_x.checked_mul(tiles_y).context("too many GPU tiles")?;
    // Every queue write issued before a submit lands when that submit runs, so
    // per-tile uniform updates cannot share one buffer across the passes of a
    // single batched encoder. Each tile keeps its own persistent uniform slot;
    // its contents are rewritten per frame before the batch submit.
    let shared_recreated = reference_recreated
        || horizontal_recreated
        || vertical_recreated
        || bla_recreated
        || output_recreated;
    ensure_uniform_slots(
        &mut resources,
        device,
        pipeline,
        &reference_buffer,
        &horizontal_buffer,
        &vertical_buffer,
        &output_buffer,
        &bla_buffer,
        tile_count as usize,
        shared_recreated,
    );

    reference_payload.write(queue, &reference_buffer);
    horizontal_payload.write(queue, &horizontal_buffer);
    vertical_payload.write(queue, &vertical_buffer);
    bla_payload.write(queue, &bla_buffer);

    let timestamp_bytes = u64::from(tile_count)
        .checked_mul(QUERY_STRIDE)
        .context("GPU timestamp buffer too large")?;
    let timestamps = if renderer.timestamp_supported {
        let query = resources
            .timestamp_query
            .get_or_insert_with(|| {
                device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("GPU perturbation timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                })
            })
            .clone();
        let (resolved, _) = ensure_storage(
            &mut resources.timestamp_resolved,
            device,
            "GPU perturbation timestamp resolve",
            wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            timestamp_bytes,
        )?;
        let (readback, _) = ensure_storage(
            &mut resources.timestamp_readback,
            device,
            "GPU perturbation timestamp readback",
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            timestamp_bytes,
        )?;
        Some((query, resolved, readback))
    } else {
        None
    };

    let setup = setup_started.elapsed();
    let started = Instant::now();
    for batch_start in (0..tile_count).step_by(TILE_BATCH_LIMIT as usize) {
        let batch_end = (batch_start + TILE_BATCH_LIMIT).min(tile_count);
        let mut submit_batch = || -> Result<()> {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("GPU perturbation tile batch encoder"),
            });
            for tile in batch_start..batch_end {
                let x = (tile % tiles_x) * tile_size[0];
                let y = (tile / tiles_x) * tile_size[1];
                let slot = &resources.uniform_slots[tile as usize];
                uniforms.tile_origin = [x, y];
                queue.write_buffer(&slot.buffer, 0, bytemuck::bytes_of(&uniforms));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("GPU perturbation pass"),
                    timestamp_writes: timestamps.as_ref().map(|(query, _, _)| {
                        wgpu::ComputePassTimestampWrites {
                            query_set: query,
                            beginning_of_pass_write_index: Some(0),
                            end_of_pass_write_index: Some(1),
                        }
                    }),
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &slot.bind_group, &[]);
                pass.dispatch_workgroups(
                    (width - x).min(tile_size[0]).div_ceil(8),
                    (height - y).min(tile_size[1]).div_ceil(8),
                    1,
                );
                drop(pass);
                // Resolves execute in command order, so each pass is resolved
                // before the next pass overwrites the query pair.
                if let Some((query, resolved, _)) = &timestamps {
                    encoder.resolve_query_set(query, 0..2, resolved, u64::from(tile) * QUERY_STRIDE);
                }
            }
            queue.submit([encoder.finish()]);
            // Pixel mode waits once per batch before the readback. Texture mode
            // needs no wait: queue ordering places the conversion pass after
            // every tile dispatch.
            if !texture_output {
                device.poll(wgpu::PollType::wait_indefinitely())?;
            }
            Ok(())
        };
        match work_priority {
            Some(priority) if priority.render => priority.coordinator.with_render(submit_batch)?,
            Some(priority) => priority.coordinator.with_cache(submit_batch)?,
            None => submit_batch()?,
        }
    }
    if texture_output {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("GPU perturbation frame"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            texture_binding_view_dimension: None,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GPU perturbation texture conversion bindings"),
            layout: &renderer.texture_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: output_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("GPU perturbation texture conversion encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("GPU perturbation texture conversion pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&renderer.texture_pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        queue.submit([encoder.finish()]);
        return Ok(RenderOutput::Texture(texture));
    }
    let (output_readback, _) = ensure_storage(
        &mut resources.output_readback,
        device,
        "GPU perturbation readback",
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        output_bytes,
    )?;
    let readback_started = Instant::now();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("GPU perturbation readback"),
    });
    encoder.copy_buffer_to_buffer(&output_buffer, 0, &output_readback, 0, output_bytes);
    if let Some((_, resolved, readback)) = &timestamps {
        encoder.copy_buffer_to_buffer(resolved, 0, readback, 0, timestamp_bytes);
    }
    queue.submit([encoder.finish()]);
    // The persistent readback buffers can exceed the current frame's needs;
    // only the copied prefix is meaningful.
    let mut output_data = map_readback(device, &output_readback)?;
    output_data.truncate(usize::try_from(output_bytes).context("readback size mismatch")?);
    let (gpu_compute, max_gpu_dispatch) = if let Some((_, _, readback)) = &timestamps {
        let mut data = map_readback(device, readback)?;
        data.truncate(usize::try_from(timestamp_bytes).context("timestamp readback size mismatch")?);
        let times: &[u64] = bytemuck::cast_slice(&data);
        let durations = times
            .as_chunks::<{ (QUERY_STRIDE / 8) as usize }>()
            .0
            .iter()
            .map(|values| {
                std::time::Duration::from_secs_f64(
                    values[1].wrapping_sub(values[0]) as f64
                        * f64::from(queue.get_timestamp_period())
                        * 1.0e-9,
                )
            });
        let mut total = std::time::Duration::ZERO;
        let mut longest = std::time::Duration::ZERO;
        for duration in durations {
            total += duration;
            longest = longest.max(duration);
        }
        (Some(total), Some(longest))
    } else {
        (None, None)
    };
    let readback_elapsed = options.profile.then(|| readback_started.elapsed());
    let processing_started = Instant::now();
    let output_words: &[u32] = bytemuck::cast_slice(&output_data);
    let mut pixels = Vec::with_capacity(pixel_count * 4);
    let mut stats = GpuPerturbationStats {
        pixels: pixel_count,
        reference_orbit_iterations: reference_iterations,
        gpu_compute,
        max_gpu_dispatch,
        gpu_dispatches: tile_count,
        bla_enabled,
        bla_pilot_advanced: pilot.advanced,
        bla_pilot_skipped: pilot.skipped,
        bla_pilot_truncated: pilot.truncated,
        bla_selection_time,
        reference_setup: input.reference_time,
        offsets_setup: input.offsets_time,
        reference_cache_hit,
        diagnostics_collected: !options.compact_output,
        readback: readback_elapsed,
        setup,
        elapsed: started.elapsed(),
        ..GpuPerturbationStats::default()
    };
    let mut repairs = Vec::new();
    for (index, pixel) in output_words.chunks_exact(output_stride).enumerate() {
        let packed = pixel[0];
        pixels.extend_from_slice(&[packed as u8, (packed >> 8) as u8, (packed >> 16) as u8, 255]);
        let path = packed >> 24;
        if stats.diagnostics_collected {
            stats.loop_visits += u64::from(pixel[1]);
            stats.rebase_events += u64::from(pixel[2]);
            stats.skipped_iterations += u64::from(pixel[3]);
        }
        match path {
            0 => stats.perturbed_pixels += 1,
            1 => stats.glitch_rebases += 1,
            2 => stats.reference_limit_rebases += 1,
            3 => stats.delta_range_rebases += 1,
            4 => stats.precision_rebases += 1,
            5 => stats.reference_limit_repairs += 1,
            _ => bail!("GPU returned an invalid perturbation path"),
        }
        if path >= 3 {
            repairs.push(index);
        }
    }
    repair_gpu_pixels(&mut pixels, width, height, params, &repairs)?;
    stats.cpu_processing = processing_started.elapsed();
    stats.elapsed = started.elapsed();
    Ok(RenderOutput::Pixels(pixels, Box::new(stats)))
}

fn compile_shader(source: &str) -> Result<Vec<u32>> {
    let mut frontend = naga::front::glsl::Frontend::default();
    let module = frontend
        .parse(
            &naga::front::glsl::Options::from(naga::ShaderStage::Compute),
            source,
        )
        .map_err(|error| anyhow!("parsing GPU perturbation shader: {error:?}"))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .context("validating GPU perturbation shader")?;
    naga::back::spv::write_vec(
        &module,
        &info,
        &naga::back::spv::Options::default(),
        Some(&naga::back::spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: "main".to_owned(),
        }),
    )
    .context("generating SPIR-V perturbation shader")
}

fn map_readback(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Result<Vec<u8>> {
    let slice = buffer.slice(..);
    let (sender, receiver) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    receiver.recv()??;
    let mapped = slice.get_mapped_range()?;
    let data = mapped.to_vec();
    drop(mapped);
    buffer.unmap();
    Ok(data)
}

const GLSL: &str = r#"#version 450 core
#extension GL_ARB_gpu_shader_fp64 : require

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 0, std140) uniform Params {
    uvec2 size;
    uint max_iterations;
    uint reference_length;
    double center_real;
    double center_imaginary;
    float hue_offset;
    float brightness;
    float palette_phase;
    uint palette_mode;
    uint enable_bla;
    uint compact_output;
    uvec2 tile_origin;
} params;
struct ReferenceEntry { double real; double imaginary; double real_low; double imaginary_low; };
layout(set = 0, binding = 1, std430) readonly buffer ReferenceOrbit {
    ReferenceEntry values[];
} reference_orbit;
layout(set = 0, binding = 2, std430) readonly buffer HorizontalOffsets { double values[]; } horizontal_offsets;
layout(set = 0, binding = 3, std430) readonly buffer VerticalOffsets { double values[]; } vertical_offsets;
layout(set = 0, binding = 4, std430) buffer Output { uint values[]; } output_image;
struct BlaEntry { double ar; double ai; double br; double bi; double radius_squared; };
struct BlaRecord { uint best; uint pad; BlaEntry top; BlaEntry base; };
layout(set = 0, binding = 5, std430) readonly buffer BlaTable { BlaRecord values[]; } bla_table;
struct Complex { double real; double imaginary; };
Complex complex_add(Complex a, Complex b) { return Complex(a.real + b.real, a.imaginary + b.imaginary); }
Complex complex_mul(Complex a, Complex b) {
    return Complex(a.real * b.real - a.imaginary * b.imaginary,
                   a.real * b.imaginary + a.imaginary * b.real);
}
Complex complex_square(Complex a) {
    return Complex(a.real * a.real - a.imaginary * a.imaginary,
                   double(2.0) * a.real * a.imaginary);
}
double magnitude_squared(Complex a) { return a.real * a.real + a.imaginary * a.imaginary; }
vec3 color_for(float smooth_iteration) {
    if (smooth_iteration < 0.0) return vec3(0.0);
    if (params.palette_mode != 0u) {
        float escape = 1.0 - exp(-smooth_iteration / 24.0);
        float pulse = 1.0 + 0.2 * sin(params.palette_phase);
        float shade = clamp(pulse * escape, 0.0, 1.0);
        if (params.palette_mode == 1u) return vec3(shade);
        if (params.palette_mode == 2u) return vec3(shade, shade * 0.62, shade * 0.10);
        if (params.palette_mode == 3u) return vec3(shade * 0.12, shade, shade * 0.20);
        return vec3(shade);
    }
    float phase = smooth_iteration * 0.055 + params.hue_offset + params.palette_phase;
    return vec3(params.brightness * 0.5 * (1.0 + cos(phase)),
                params.brightness * 0.5 * (1.0 + cos(phase + 2.094395)),
                params.brightness * 0.5 * (1.0 + cos(phase + 4.18879)));
}
vec3 escaped_color(uint iteration, double magnitude2) {
    float magnitude = sqrt(float(magnitude2));
    float smooth_value = float(iteration) + 1.0 - log(log(magnitude)) / log(2.0);
    return color_for(max(smooth_value, 0.0));
}
uint loop_visits;
uint rebase_events;
uint skipped_iterations;
void store_color(uint index, vec3 rgb, uint path) {
    uint b = uint(round(clamp(rgb.b, 0.0, 1.0) * 255.0));
    uint g = uint(round(clamp(rgb.g, 0.0, 1.0) * 255.0));
    uint r = uint(round(clamp(rgb.r, 0.0, 1.0) * 255.0));
    output_image.values[index] = b | (g << 8u) | (r << 16u) | (path << 24u);
    if (params.compact_output == 0u) {
        output_image.values[index + 1u] = loop_visits;
        output_image.values[index + 2u] = rebase_events;
        output_image.values[index + 3u] = skipped_iterations;
    }
}
void main() {
    uvec2 id = gl_GlobalInvocationID.xy + params.tile_origin;
    if (id.x >= params.size.x || id.y >= params.size.y) return;
    uint index = (id.y * params.size.x + id.x) * (params.compact_output != 0u ? 1u : 4u);
    loop_visits = 0u;
    rebase_events = 0u;
    skipped_iterations = 0u;
    Complex dc = Complex(horizontal_offsets.values[id.x], vertical_offsets.values[id.y]);
    Complex delta = Complex(double(0.0), double(0.0));
    uint reference_index = 0u;
    // Classification reflects the most important GPU rebase encountered.
    uint path = 0u;
    for (uint iteration = 0u; ; ++iteration) {
        loop_visits += 1u;
        if (reference_index >= params.reference_length) {
            store_color(index, vec3(0.0), 5u);
            return;
        }
        Complex ref = Complex(reference_orbit.values[reference_index].real,
                              reference_orbit.values[reference_index].imaginary);
        Complex z = complex_add(ref, delta);
        double mag2 = magnitude_squared(z);
        // A rounded f64 magnitude cannot reliably decide escape at the circle.
        // The small safety margin is heuristic, not a bound on accumulated error.
        bool escaped = mag2 > double(4.0);
        if (abs(mag2 - double(4.0)) < double(1.0e-14)) {
            // Around +/-2, subtract 4 symbolically, before rounding.  The
            // reference's residual preserves the sub-ULP displacement.
            if (abs(ref.real) == double(2.0)) {
                double r = reference_orbit.values[reference_index].real_low + delta.real;
                double i = (ref.imaginary + delta.imaginary) + reference_orbit.values[reference_index].imaginary_low;
                double linear = double(2.0) * ref.real * r;
                double rest = r * r + i * i;
                double excess = linear + rest;
                if (abs(excess) <= (abs(linear) + abs(rest)) * double(1.0e-14)) {
                    store_color(index, vec3(0.0), 4u);
                    return;
                }
                escaped = excess > double(0.0);
            } else {
                store_color(index, vec3(0.0), 4u);
                return;
            }
        }
        if (escaped) {
            store_color(index, escaped_color(iteration, mag2), path);
            return;
        }
        if (iteration >= params.max_iterations) {
            store_color(index, vec3(0.0), path);
            return;
        }
        double ref_mag2 = magnitude_squared(ref);
        bool glitch = ref_mag2 > double(1.0e-20) && mag2 < ref_mag2 * double(0.0625);
        bool reference_limit = reference_index + 1u >= params.reference_length;
        if (glitch || reference_limit) {
            // Restart the shared reference at Z_0 = 0 while preserving the
            // global iteration and physical z. The next delta is z^2 + dc;
            // adding Z_1 = C yields the usual z^2 + C + dc recurrence.
            if (params.reference_length < 2u) {
                store_color(index, vec3(0.0), 5u);
                return;
            }
            z.real += reference_orbit.values[reference_index].real_low;
            z.imaginary += reference_orbit.values[reference_index].imaginary_low;
            delta = complex_add(complex_square(z), dc);
            reference_index = 1u;
            rebase_events += 1u;
            if (glitch) path = 1u;
            else if (path == 0u) path = 2u;
        } else {
            // The host checks a conservative input radius for all intermediate
            // reference points, including a margin inside the escape circle.
            // Each record pairs the highest valid linearization level's entry
            // (`top`, skipping 8 << (best - 1) steps) with the level-0 entry
            // (`base`, skipping 8 steps), so one address-known load decides the
            // skip from registers. `top` is used only when its longer step fits
            // the remaining budget and its radius contains delta; otherwise the
            // `base` fallback reproduces the old fixed-step behavior exactly.
            if (params.enable_bla != 0u) {
                BlaRecord rec = bla_table.values[reference_index];
                if (rec.best != 0u) {
                    uint remaining = params.max_iterations - iteration;
                    if (remaining >= 8u) {
                        uint top_step = 8u << (rec.best - 1u);
                        bool use_top = top_step <= remaining &&
                            reference_index + top_step < params.reference_length &&
                            rec.top.radius_squared > double(0.0) &&
                            magnitude_squared(delta) < rec.top.radius_squared;
                        bool use_base = !use_top &&
                            reference_index + 8u < params.reference_length &&
                            rec.base.radius_squared > double(0.0) &&
                            magnitude_squared(delta) < rec.base.radius_squared;
                        if (use_top || use_base) {
                            BlaEntry bla = rec.top;
                            uint step = top_step;
                            if (use_base) {
                                bla = rec.base;
                                step = 8u;
                            }
                            delta = complex_add(complex_mul(Complex(bla.ar, bla.ai), delta),
                                                complex_mul(Complex(bla.br, bla.bi), dc));
                            if (isnan(delta.real) || isinf(delta.real) ||
                                isnan(delta.imaginary) || isinf(delta.imaginary)) {
                                store_color(index, vec3(0.0), 3u);
                                return;
                            }
                            reference_index += step;
                            iteration += step - 1u;
                            skipped_iterations += step;
                            continue;
                        }
                    }
                }
            }
            Complex linear = complex_mul(ref, delta);
            Complex quadratic = complex_square(delta);
            delta = complex_add(complex_add(Complex(double(2.0) * linear.real, double(2.0) * linear.imaginary), quadratic), dc);
            reference_index += 1u;
        }
        if (isnan(delta.real) || isinf(delta.real) || isnan(delta.imaginary) || isinf(delta.imaginary)) {
            store_color(index, vec3(0.0), 3u);
            return;
        }
    }
}
"#;

/// Experimental scaled-f32 inner loop selected by
/// [`GpuPerturbationOptions::scaled_f32`]. Structurally identical to [`GLSL`]
/// (same bindings, layouts, path classification, and BLA selection), but every
/// inner-loop operation runs in f32 for full FP32 throughput.
///
/// Precision tradeoff versus the f64 path: delta carries an f32 mantissa
/// (~24 bits) instead of f64 (~53 bits), and the reference is rounded to f32.
/// The CPU-side conversion folds each f32 rounding error of the reference hi
/// components into the low residuals, so the sub-ULP escape path still sees
/// the full displacement from +-2. Margins are widened for f32 rounding: the
/// absolute escape margin grows from 1e-14 to 1e-5 (f32 rounding of the
/// reference and delta puts the escape decision within ~5e-7 of the circle),
/// and the relative sub-ULP margin from 1e-14 to 1e-6. Ambiguous pixels
/// (paths 3/4/5) follow the existing output scoping: readback frames (headless
/// and the shared-memory fallback) repair them with exact 256-bit CPU
/// arithmetic, while interactive deep frames (compact output, no readback)
/// leave them black — the widened margins add black boundary pixels on that
/// path. The tradeoff is a higher black/repair pixel count and ~24-bit delta
/// noise versus f64's ~53 bits, bought for full FP32 throughput.
///
/// No f64 type appears anywhere: the two f64 center uniforms are replaced by
/// layout-compatible vec2 stand-ins (identical std140 offsets), and the
/// reference, offset, and BLA buffers arrive in CPU-converted f32 layouts, so
/// the path can run on adapters without SHADER_F64. Pixel offsets are
/// CPU-converted with range guards mirroring the f64 path (bail on f32
/// overflow or underflow to zero). Production deep traversal is capped at
/// `MAX_DEEP_DEPTH` (1e20, view width 3.5e-20), where the smallest offset
/// (~7e-24 at 2560 px width) sits over 13 orders of magnitude inside the f32
/// normal range (1.18e-38); delta squares may denormalize harmlessly because
/// they are negligible against dc at those scales.
const GLSL_F32: &str = r#"#version 450 core

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 0, std140) uniform Params {
    uvec2 size;
    uint max_iterations;
    uint reference_length;
    vec2 center_real;        // f64 slot stand-in: 8 bytes, std140-identical
    vec2 center_imaginary;   // f64 slot stand-in: 8 bytes, std140-identical
    float hue_offset;
    float brightness;
    float palette_phase;
    uint palette_mode;
    uint enable_bla;
    uint compact_output;
    uvec2 tile_origin;
} params;
struct ReferenceEntry { float real; float imaginary; float real_low; float imaginary_low; };
layout(set = 0, binding = 1, std430) readonly buffer ReferenceOrbit {
    ReferenceEntry values[];
} reference_orbit;
layout(set = 0, binding = 2, std430) readonly buffer HorizontalOffsets { float values[]; } horizontal_offsets;
layout(set = 0, binding = 3, std430) readonly buffer VerticalOffsets { float values[]; } vertical_offsets;
layout(set = 0, binding = 4, std430) buffer Output { uint values[]; } output_image;
struct BlaEntry { float ar; float ai; float br; float bi; float radius_squared; };
struct BlaRecord { uint best; uint pad; BlaEntry top; BlaEntry base; };
layout(set = 0, binding = 5, std430) readonly buffer BlaTable { BlaRecord values[]; } bla_table;
vec3 color_for(float smooth_iteration) {
    if (smooth_iteration < 0.0) return vec3(0.0);
    if (params.palette_mode != 0u) {
        float escape = 1.0 - exp(-smooth_iteration / 24.0);
        float pulse = 1.0 + 0.2 * sin(params.palette_phase);
        float shade = clamp(pulse * escape, 0.0, 1.0);
        if (params.palette_mode == 1u) return vec3(shade);
        if (params.palette_mode == 2u) return vec3(shade, shade * 0.62, shade * 0.10);
        if (params.palette_mode == 3u) return vec3(shade * 0.12, shade, shade * 0.20);
        return vec3(shade);
    }
    float phase = smooth_iteration * 0.055 + params.hue_offset + params.palette_phase;
    return vec3(params.brightness * 0.5 * (1.0 + cos(phase)),
                params.brightness * 0.5 * (1.0 + cos(phase + 2.094395)),
                params.brightness * 0.5 * (1.0 + cos(phase + 4.18879)));
}
vec3 escaped_color(uint iteration, float magnitude2) {
    float magnitude = sqrt(magnitude2);
    float smooth_value = float(iteration) + 1.0 - log(log(magnitude)) / log(2.0);
    return color_for(max(smooth_value, 0.0));
}
uint loop_visits;
uint rebase_events;
uint skipped_iterations;
void store_color(uint index, vec3 rgb, uint path) {
    uint b = uint(round(clamp(rgb.b, 0.0, 1.0) * 255.0));
    uint g = uint(round(clamp(rgb.g, 0.0, 1.0) * 255.0));
    uint r = uint(round(clamp(rgb.r, 0.0, 1.0) * 255.0));
    output_image.values[index] = b | (g << 8u) | (r << 16u) | (path << 24u);
    if (params.compact_output == 0u) {
        output_image.values[index + 1u] = loop_visits;
        output_image.values[index + 2u] = rebase_events;
        output_image.values[index + 3u] = skipped_iterations;
    }
}
void main() {
    uvec2 id = gl_GlobalInvocationID.xy + params.tile_origin;
    if (id.x >= params.size.x || id.y >= params.size.y) return;
    uint index = (id.y * params.size.x + id.x) * (params.compact_output != 0u ? 1u : 4u);
    loop_visits = 0u;
    rebase_events = 0u;
    skipped_iterations = 0u;
    float dc_re = horizontal_offsets.values[id.x];
    float dc_im = vertical_offsets.values[id.y];
    float delta_re = 0.0;
    float delta_im = 0.0;
    uint reference_index = 0u;
    // Classification reflects the most important GPU rebase encountered.
    uint path = 0u;
    for (uint iteration = 0u; ; ++iteration) {
        loop_visits += 1u;
        if (reference_index >= params.reference_length) {
            store_color(index, vec3(0.0), 5u);
            return;
        }
        ReferenceEntry entry = reference_orbit.values[reference_index];
        float z_re = entry.real + delta_re;
        float z_im = entry.imaginary + delta_im;
        float mag2 = z_re * z_re + z_im * z_im;
        // A rounded f32 magnitude cannot reliably decide escape at the circle.
        // The widened safety margin is heuristic, not a bound on accumulated
        // error; anything inside it is repaired on the CPU with exact
        // 256-bit arithmetic.
        bool escaped = mag2 > 4.0;
        if (abs(mag2 - 4.0) < 1.0e-5) {
            // Around +/-2, subtract 4 symbolically, before rounding. The
            // folded low residual preserves the displacement the f32 hi
            // rounding discarded, so the decision keeps the full offset.
            if (abs(entry.real) == 2.0) {
                float r = entry.real_low + delta_re;
                float i = (entry.imaginary + delta_im) + entry.imaginary_low;
                float linear = 2.0 * entry.real * r;
                float rest = r * r + i * i;
                float excess = linear + rest;
                if (abs(excess) <= (abs(linear) + abs(rest)) * 1.0e-6) {
                    store_color(index, vec3(0.0), 4u);
                    return;
                }
                escaped = excess > 0.0;
            } else {
                store_color(index, vec3(0.0), 4u);
                return;
            }
        }
        if (escaped) {
            store_color(index, escaped_color(iteration, mag2), path);
            return;
        }
        if (iteration >= params.max_iterations) {
            store_color(index, vec3(0.0), path);
            return;
        }
        float ref_mag2 = entry.real * entry.real + entry.imaginary * entry.imaginary;
        bool glitch = ref_mag2 > 1.0e-20 && mag2 < ref_mag2 * 0.0625;
        bool reference_limit = reference_index + 1u >= params.reference_length;
        if (glitch || reference_limit) {
            // Restart the shared reference at Z_0 = 0 while preserving the
            // global iteration and physical z. The next delta is z^2 + dc;
            // adding Z_1 = C yields the usual z^2 + C + dc recurrence.
            if (params.reference_length < 2u) {
                store_color(index, vec3(0.0), 5u);
                return;
            }
            z_re += entry.real_low;
            z_im += entry.imaginary_low;
            delta_re = z_re * z_re - z_im * z_im + dc_re;
            delta_im = 2.0 * z_re * z_im + dc_im;
            reference_index = 1u;
            rebase_events += 1u;
            if (glitch) path = 1u;
            else if (path == 0u) path = 2u;
        } else {
            // The host checks a conservative input radius for all intermediate
            // reference points, including a margin inside the escape circle.
            // Each record pairs the highest valid linearization level's entry
            // (`top`, skipping 8 << (best - 1) steps) with the level-0 entry
            // (`base`, skipping 8 steps), so one address-known load decides the
            // skip from registers. BLA coefficients are f32 conversions of the
            // f64 table; the radius check keeps the f64 table's conservative
            // radii up to f32 rounding (heuristic on top of heuristic).
            if (params.enable_bla != 0u) {
                BlaRecord rec = bla_table.values[reference_index];
                if (rec.best != 0u) {
                    uint remaining = params.max_iterations - iteration;
                    if (remaining >= 8u) {
                        uint top_step = 8u << (rec.best - 1u);
                        bool use_top = top_step <= remaining &&
                            reference_index + top_step < params.reference_length &&
                            rec.top.radius_squared > 0.0 &&
                            delta_re * delta_re + delta_im * delta_im < rec.top.radius_squared;
                        bool use_base = !use_top &&
                            reference_index + 8u < params.reference_length &&
                            rec.base.radius_squared > 0.0 &&
                            delta_re * delta_re + delta_im * delta_im < rec.base.radius_squared;
                        if (use_top || use_base) {
                            float a_re = use_top ? rec.top.ar : rec.base.ar;
                            float a_im = use_top ? rec.top.ai : rec.base.ai;
                            float b_re = use_top ? rec.top.br : rec.base.br;
                            float b_im = use_top ? rec.top.bi : rec.base.bi;
                            uint step = use_top ? top_step : 8u;
                            float next_re = a_re * delta_re - a_im * delta_im +
                                            b_re * dc_re - b_im * dc_im;
                            float next_im = a_re * delta_im + a_im * delta_re +
                                            b_re * dc_im + b_im * dc_re;
                            delta_re = next_re;
                            delta_im = next_im;
                            if (isnan(delta_re) || isinf(delta_re) ||
                                isnan(delta_im) || isinf(delta_im)) {
                                store_color(index, vec3(0.0), 3u);
                                return;
                            }
                            reference_index += step;
                            iteration += step - 1u;
                            skipped_iterations += step;
                            continue;
                        }
                    }
                }
            }
            float linear_re = entry.real * delta_re - entry.imaginary * delta_im;
            float linear_im = entry.real * delta_im + entry.imaginary * delta_re;
            float square_re = delta_re * delta_re - delta_im * delta_im;
            float square_im = 2.0 * delta_re * delta_im;
            delta_re = 2.0 * linear_re + square_re + dc_re;
            delta_im = 2.0 * linear_im + square_im + dc_im;
            reference_index += 1u;
        }
        if (isnan(delta_re) || isinf(delta_re) || isnan(delta_im) || isinf(delta_im)) {
            store_color(index, vec3(0.0), 3u);
            return;
        }
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::{
        BlaEntry, BlaEntryF32, BlaPilot, BlaRecord, BlaRecordF32, BlaTable, GLSL, GLSL_F32,
        GpuPerturbationOptions, GpuPerturbationRenderer, MAX_PROTOTYPE_ITERATIONS,
        REFERENCE_REUSE_RADIUS_FRACTION, TILE_BATCH_LIMIT, TILE_HEIGHT, TILE_WIDTH, bla_pilot,
        bla_table, compile_shader, complex_product, f32_bla_records, f32_offsets,
        f32_reference_entries, generate_image, generate_image_with_options,
        generate_image_with_reference_limit, reference_reuse_shift, tile_size_for,
    };
    use crate::{
        mandelbrot::MandelbrotParams,
        perturbation::{gpu_input_f64, gpu_reference_f64, repair_gpu_pixels},
    };

    #[test]
    fn f64_glsl_compiles_to_spirv() {
        let spirv = compile_shader(GLSL).unwrap();
        assert_eq!(spirv.first(), Some(&0x0723_0203));
    }

    #[test]
    fn f32_shader_has_no_f64_types_and_compiles_to_spirv() {
        // The scaled-f32 path must run on adapters without SHADER_F64, so no
        // f64 type may appear in the compiled shader. Walk the naga IR (a
        // source-text check would miss dvec2/dmat spellings): every type
        // carrying a scalar must be a 4-byte float; an 8-byte float is an
        // f64. Constants reference the same type arena, so this covers them
        // too.
        let mut frontend = naga::front::glsl::Frontend::default();
        let module = frontend
            .parse(
                &naga::front::glsl::Options::from(naga::ShaderStage::Compute),
                GLSL_F32,
            )
            .unwrap();
        let is_f64 = |scalar: &naga::Scalar| {
            matches!(scalar.kind, naga::ScalarKind::Float) && scalar.width == 8
        };
        assert!(
            module.types.iter().all(|(_, ty)| match &ty.inner {
                naga::TypeInner::Scalar(scalar) => !is_f64(scalar),
                naga::TypeInner::Vector { scalar, .. } => !is_f64(scalar),
                naga::TypeInner::Matrix { scalar, .. } => !is_f64(scalar),
                naga::TypeInner::CooperativeMatrix { scalar, .. } => !is_f64(scalar),
                naga::TypeInner::Atomic(scalar) => !is_f64(scalar),
                _ => true,
            }),
            "the scaled-f32 shader must not contain f64 scalars"
        );
        let spirv = compile_shader(GLSL_F32).unwrap();
        assert_eq!(spirv.first(), Some(&0x0723_0203));
    }

    #[test]
    fn f32_offset_conversion_mirrors_the_cpu_range_guards() {
        // Overflow past the f32 range bails instead of saturating to inf.
        let error = f32_offsets(&[1.0e40, 0.0], "horizontal").unwrap_err();
        assert!(error.to_string().contains("outside the f32 range"));
        // Nonzero offsets that round to f32 zero bail instead of flushing.
        let error = f32_offsets(&[1.0e-48], "vertical").unwrap_err();
        assert!(error.to_string().contains("underflowed f32"));
        // Exact zeros pass; f32 denormals pass (they still carry the value).
        assert_eq!(f32_offsets(&[0.0, -0.0], "horizontal").unwrap(), vec![0.0, -0.0]);
        assert_eq!(f32_offsets(&[1.0e-40], "horizontal").unwrap(), vec![1.0e-40_f32]);
        // Production-scale offsets (depth 1e20 at 2560 px width) convert
        // cleanly, far inside the f32 normal range.
        let production = 3.5_f64 / 1.0e20 / (2.0 * 2560.0);
        assert_eq!(
            f32_offsets(&[production], "horizontal").unwrap(),
            vec![production as f32]
        );
    }

    #[test]
    fn f32_reference_conversion_folds_rounding_errors_into_the_low_residual() {
        // A reference value that is not exactly +-2 in f64 but rounds to +-2
        // in f32 must keep its full displacement in the folded low residual,
        // so the f32 shader's sub-ULP escape path still sees it.
        let value = 2.0 + 1.0e-8_f64; // f32 rounds this to exactly 2.0
        let reference = [[value, 0.0, -3.0e-17, 0.0]; 1];
        let entries = f32_reference_entries(&reference);
        assert_eq!(entries[0].real, 2.0);
        // Folded low = original low + (hi_f64 - f32(hi_f64)) = -3e-17 + 1e-8.
        let folded = f64::from(entries[0].real_low);
        assert!((folded - (1.0e-8 - 3.0e-17)).abs() < 1.0e-15);
        // An exact +-2 reference keeps its residual unchanged.
        let exact = [[-2.0, 0.0, 8.881784197001252e-16, 0.0]; 1]; // 2^-50
        assert_eq!(f32_reference_entries(&exact)[0].real, -2.0);
        assert_eq!(f32_reference_entries(&exact)[0].real_low, 2.0_f32.powi(-50));
    }

    #[test]
    fn f32_bla_conversion_preserves_selection_fields_and_shrinks_records() {
        let record = BlaRecord {
            best: 3,
            pad: 0,
            top: BlaEntry {
                a: [1.5, -2.5],
                b: [3.5, -4.5],
                radius_squared: 5.5,
            },
            base: BlaEntry::default(),
        };
        let converted = f32_bla_records(&[record])[0];
        assert_eq!(converted.best, 3);
        assert_eq!(converted.top.ar, 1.5);
        assert_eq!(converted.top.ai, -2.5);
        assert_eq!(converted.top.br, 3.5);
        assert_eq!(converted.top.bi, -4.5);
        assert_eq!(converted.top.radius_squared, 5.5);
        assert_eq!(converted.base, BlaEntryF32::default());
        // The f32 record halves the 88-byte f64 record and stays Pod-sized.
        assert_eq!(std::mem::size_of::<BlaRecord>(), 88);
        assert_eq!(std::mem::size_of::<BlaRecordF32>(), 48);
    }

    // Exercises the scaled-f32 prototype against the f64 default across a
    // depth sweep at moderate depth: pixels must agree within the repository
    // tolerance (at most 10% of pixels with any channel differing by more than
    // 10), and the glitch/rebase/repair counts document the precision
    // tradeoff. Run explicitly on a Vulkan adapter.
    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn scaled_f32_matches_f64_within_tolerance_across_a_depth_sweep() {
        let (width, height) = (240, 160);
        let count = (width * height) as usize;
        let views: [(&str, f64, f64, f64); 8] = [
            ("stress1e8", -0.743643887037151, 0.13182590420533, 1.0e8),
            ("stress1e10", -0.743643887037151, 0.13182590420533, 1.0e10),
            ("stress1e12", -0.743643887037151, 0.13182590420533, 1.0e12),
            ("stress1e14", -0.743643887037151, 0.13182590420533, 1.0e14),
            ("stress1e16", -0.743643887037151, 0.13182590420533, 1.0e16),
            ("stress1e20", -0.743643887037151, 0.13182590420533, 1.0e20),
            ("endpoint1e16", -2.0, 0.0, 1.0e16),
            ("imag1e16", 0.0, 1.0, 1.0e16),
        ];
        let base_options = GpuPerturbationOptions {
            high_performance: true,
            auto_bla: true,
            ..Default::default()
        };
        let f32_options = GpuPerturbationOptions {
            scaled_f32: true,
            ..base_options
        };
        for &(name, center_real, center_imaginary, zoom) in &views {
            let params = MandelbrotParams {
                center_real,
                center_imaginary,
                view_width: 3.5 / zoom,
                max_iterations: 128 + (32.0 * zoom.log2()).round() as u32,
                ..MandelbrotParams::default()
            };
            let (f64_image, f64_stats) =
                generate_image_with_options(width, height, params, base_options).unwrap();
            let (f32_image, f32_stats) =
                generate_image_with_options(width, height, params, f32_options).unwrap();
            let mut differing = 0usize;
            let mut over_threshold = 0usize;
            for (actual, expected) in f32_image
                .as_chunks::<4>()
                .0
                .iter()
                .zip(f64_image.as_chunks::<4>().0.iter())
            {
                let channel_diff = actual[..3]
                    .iter()
                    .zip(&expected[..3])
                    .map(|(a, b)| a.abs_diff(*b))
                    .max()
                    .unwrap_or(0);
                if actual != expected {
                    differing += 1;
                }
                if channel_diff > 10 {
                    over_threshold += 1;
                }
            }
            let cpu_repairs = |stats: &super::GpuPerturbationStats| {
                stats.delta_range_rebases + stats.precision_rebases + stats.reference_limit_repairs
            };
            eprintln!(
                "f32-vs-f64 {name}: differing={differing}/{count} over_threshold={over_threshold} \
                 f64[glitch={} ref_limit={} delta_range={} precision={} ref_repairs={} loop_visits={} skipped={} cpu_repairs={}] \
                 f32[glitch={} ref_limit={} delta_range={} precision={} ref_repairs={} loop_visits={} skipped={} cpu_repairs={}]",
                f64_stats.glitch_rebases,
                f64_stats.reference_limit_rebases,
                f64_stats.delta_range_rebases,
                f64_stats.precision_rebases,
                f64_stats.reference_limit_repairs,
                f64_stats.loop_visits,
                f64_stats.skipped_iterations,
                cpu_repairs(&f64_stats),
                f32_stats.glitch_rebases,
                f32_stats.reference_limit_rebases,
                f32_stats.delta_range_rebases,
                f32_stats.precision_rebases,
                f32_stats.reference_limit_repairs,
                f32_stats.loop_visits,
                f32_stats.skipped_iterations,
                cpu_repairs(&f32_stats),
            );
            assert!(
                over_threshold * 100 <= count,
                "{name}: {over_threshold} of {count} pixels exceed the threshold"
            );
        }
    }

    // End-to-end wiring check for the f32 offset guards: a view whose pixel
    // offsets overflow the f32 range must bail instead of rendering silently
    // degraded pixels. Run explicitly on a Vulkan adapter.
    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn scaled_f32_rejects_views_outside_the_f32_range() {
        let options = GpuPerturbationOptions {
            scaled_f32: true,
            ..Default::default()
        };
        let params = MandelbrotParams {
            view_width: 1.0e40,
            max_iterations: 64,
            ..MandelbrotParams::default()
        };
        let error = generate_image_with_options(2, 2, params, options).unwrap_err();
        assert!(error.to_string().contains("outside the f32 range"));
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn texture_output_matches_repaired_pixels_when_no_repairs_are_needed() {
        let renderer = GpuPerturbationRenderer::new(GpuPerturbationOptions {
            high_performance: true,
            compact_output: false,
            ..Default::default()
        })
        .unwrap();
        let params = MandelbrotParams {
            center_real: -0.743643887037151,
            center_imaginary: 0.13182590420533,
            view_width: 3.5 / 1.0e8,
            max_iterations: 128,
            ..Default::default()
        };
        // The odd width exercises partial workgroups and padded readback rows.
        let (width, height) = (65_u32, 37_u32);
        let row_pitch = (width * 4).div_ceil(256) * 256;
        let (expected, stats) = renderer.generate_image(width, height, params).unwrap();
        assert_eq!(
            stats.delta_range_rebases + stats.precision_rebases + stats.reference_limit_repairs,
            0
        );
        let texture = renderer.generate_texture(width, height, params).unwrap();
        let buffer = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("texture test readback"),
            size: u64::from(row_pitch) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = renderer
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_pitch),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        renderer.queue.submit([encoder.finish()]);
        let rgba = super::map_readback(&renderer.device, &buffer).unwrap();
        for y in 0..height as usize {
            let actual_row = &rgba[y * row_pitch as usize..][..width as usize * 4];
            let expected_row = &expected[y * width as usize * 4..][..width as usize * 4];
            for (actual, expected) in actual_row
                .as_chunks::<4>()
                .0
                .iter()
                .zip(expected_row.as_chunks::<4>().0)
            {
                assert_eq!(actual, &[expected[2], expected[1], expected[0], 255]);
            }
        }
    }

    #[test]
    fn pilot_selects_known_high_and_low_skip_views() {
        for (name, re, im, zoom, expected) in [
            (
                "stress32",
                -0.743643887037151,
                0.13182590420533,
                32.0_f64,
                false,
            ),
            (
                "stress1e4",
                -0.743643887037151,
                0.13182590420533,
                1.0e4,
                false,
            ),
            (
                "stress1e8",
                -0.743643887037151,
                0.13182590420533,
                1.0e8,
                false,
            ),
            (
                "stress1e16",
                -0.743643887037151,
                0.13182590420533,
                1.0e16,
                true,
            ),
            ("imag1e16", 0.0, 1.0, 1.0e16, true),
            ("endpoint", -2.0, 0.0, 1.0e16, false),
        ] {
            let params = MandelbrotParams {
                center_real: re,
                center_imaginary: im,
                view_width: 3.5 / zoom,
                max_iterations: 128 + (32.0 * zoom.log2()).round() as u32,
                ..MandelbrotParams::default()
            };
            let input = gpu_input_f64(640, 360, params).unwrap();
            let r = input
                .horizontal_offsets
                .iter()
                .copied()
                .map(f64::abs)
                .fold(0.0, f64::max)
                .hypot(
                    input
                        .vertical_offsets
                        .iter()
                        .copied()
                        .map(f64::abs)
                        .fold(0.0, f64::max),
                );
            let table = bla_table(&input.reference, r);
            let pilot = bla_pilot(
                &input.reference,
                &table,
                &input.horizontal_offsets,
                &input.vertical_offsets,
                params.max_iterations,
            );
            assert_eq!(pilot.worthwhile(), expected, "{name}: {pilot:?}");
        }
    }

    #[test]
    fn pilot_cutoff_is_conservative_and_modes_cannot_conflict() {
        assert!(!BlaPilot::default().worthwhile());
        assert!(
            !BlaPilot {
                advanced: 100,
                skipped: 19,
                truncated: 0
            }
            .worthwhile()
        );
        assert!(
            BlaPilot {
                advanced: 100,
                skipped: 20,
                truncated: 0
            }
            .worthwhile()
        );
        assert!(
            !BlaPilot {
                advanced: 100,
                skipped: 100,
                truncated: 1
            }
            .worthwhile()
        );
        let options = GpuPerturbationOptions {
            enable_bla: true,
            auto_bla: true,
            ..Default::default()
        };
        assert!(
            generate_image_with_options(1, 1, MandelbrotParams::default(), options)
                .unwrap_err()
                .to_string()
                .contains("mutually exclusive")
        );
        let mut reference = vec![[0.25, 0.0, 0.0, 0.0]; 4097];
        reference[0] = [0.0; 4];
        // No valid level anywhere: the pilot must behave like the old fixed
        // single-level table and simply run out of its visit budget.
        let table = BlaTable {
            entries: vec![BlaEntry::default(); reference.len()],
            best: vec![0; reference.len()],
        };
        let bounded = bla_pilot(&reference, &table, &[0.0], &[0.0], 4096);
        assert_eq!(bounded.truncated, 1);
        assert_eq!(bounded.advanced, 2048);
        assert!(!bounded.worthwhile());
    }

    #[test]
    fn tile_size_limits_work_more_tightly_on_integrated_adapters() {
        assert_eq!(tile_size_for(1829, true), [256, 256]);
        assert_eq!(tile_size_for(978, true), [512, 512]);
        assert_eq!(tile_size_for(1829, false), [128, 128]);
        assert_eq!(tile_size_for(u32::MAX, false), [8, 8]);
        let params = MandelbrotParams {
            max_iterations: MAX_PROTOTYPE_ITERATIONS + 1,
            ..MandelbrotParams::default()
        };
        assert!(
            generate_image(1, 1, params)
                .unwrap_err()
                .to_string()
                .contains("iteration limit")
        );
    }

    #[test]
    fn reference_transfers_a_sub_ulp_residual() {
        let params = MandelbrotParams {
            center_real: -2.0,
            center_imaginary: 1.0e-18,
            max_iterations: 2,
            ..MandelbrotParams::default()
        };
        let input = gpu_input_f64(1, 1, params).unwrap();
        assert_eq!(input.reference[2][0], 2.0);
        assert!(input.reference[2][2] < 0.0);
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn precise_center_residual_changes_a_sub_ulp_gpu_view() {
        let renderer = GpuPerturbationRenderer::new(GpuPerturbationOptions {
            high_performance: true,
            compact_output: true,
            ..GpuPerturbationOptions::default()
        })
        .unwrap();
        let base = MandelbrotParams {
            center_real: -2.0,
            view_width: 3.5e-20,
            max_iterations: 2_300,
            ..MandelbrotParams::default()
        };
        let shifted = MandelbrotParams {
            center_real_low: 1.0e-20,
            ..base
        };
        let (unshifted_image, _) = renderer.generate_image(96, 54, base).unwrap();
        let (shifted_image, _) = renderer.generate_image(96, 54, shifted).unwrap();

        assert_ne!(unshifted_image, shifted_image);
    }

    #[test]
    fn prefetched_reference_prefix_matches_exact_orbits() {
        for (center_real, center_imaginary) in [
            (-0.743643887037151, 0.13182590420533),
            (-0.75, 0.1),
            (-2.0, 0.0),
        ] {
            let params = MandelbrotParams {
                center_real,
                center_imaginary,
                ..Default::default()
            };
            let prefetched = gpu_reference_f64(params, 1024).unwrap();
            for limit in [1, 128, 512, 978] {
                let exact = gpu_reference_f64(params, limit).unwrap();
                let len = prefetched.len().min(limit as usize + 1);
                assert_eq!(&prefetched[..len], exact.as_slice());
            }
        }
    }

    #[test]
    fn reference_reuse_shift_tracks_the_cached_center_within_the_safe_radius() {
        let params = MandelbrotParams {
            center_real: -0.743643887037151,
            center_imaginary: 0.13182590420533,
            view_width: 3.5 / 1.0e4,
            ..Default::default()
        };
        let cached = [
            params.center_real,
            params.center_real_low,
            params.center_imaginary,
            params.center_imaginary_low,
        ];
        // An exact center match reuses with a zero shift.
        assert_eq!(reference_reuse_shift(cached, &params), Some([0.0, 0.0]));

        // A displacement inside the radius reuses with that displacement.
        let moved = MandelbrotParams {
            center_real: params.center_real + 1.0e-5,
            center_imaginary: params.center_imaginary - 0.5e-5,
            ..params
        };
        let shift = reference_reuse_shift(cached, &moved).expect("within the safe radius");
        assert!((shift[0] - 1.0e-5).abs() < 1.0e-15);
        assert!((shift[1] + 0.5e-5).abs() < 1.0e-15);

        // Beyond the radius the cached center is not reused.
        let radius = REFERENCE_REUSE_RADIUS_FRACTION * params.view_width;
        let far = MandelbrotParams {
            center_real: params.center_real + 1.5 * radius,
            ..params
        };
        assert!(reference_reuse_shift(cached, &far).is_none());

        // Component-wise differences preserve sub-ULP low residuals.
        let deep = MandelbrotParams {
            center_real: -2.0,
            center_real_low: 1.0e-20,
            view_width: 1.0e-19,
            ..Default::default()
        };
        assert_eq!(
            reference_reuse_shift([-2.0, 0.0, 0.0, 0.0], &deep),
            Some([1.0e-20, 0.0])
        );
    }

    #[test]
    fn bla_coefficients_match_linear_recurrence_and_reject_escape() {
        let mut reference = vec![[0.25, 0.0, 0.0, 0.0]; 12];
        reference[0] = [0.0; 4];
        let table = bla_table(&reference, 1.0e-14);
        assert_eq!(table.entries[0].radius_squared, 0.0);
        let BlaEntry {
            a,
            b,
            radius_squared,
        } = table.entries[1];
        assert!(radius_squared > 0.0);
        let delta = [radius_squared.sqrt() * 0.5, 0.0];
        let dc = [1.0e-14, 0.0];
        let mut expected = delta;
        for _ in 0..8 {
            expected = complex_product([0.5, 0.0], expected);
            expected[0] += dc[0];
        }
        let left = complex_product(a, delta);
        let right = complex_product(b, dc);
        assert!((expected[0] - left[0] - right[0]).abs() < 1.0e-20);
        reference[4][0] = 2.0;
        assert_eq!(bla_table(&reference, 1.0e-14).entries[1].radius_squared, 0.0);
    }

    // This exercises real shader arithmetic, including sub-ULP escape decisions
    // and GPU glitch rebases. Run explicitly on a Vulkan SHADER_F64 adapter.
    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn endpoint_matches_high_precision_with_selective_repairs() {
        let (width, height) = (160, 90);
        for zoom in [1.0e16_f64, 1.0e20_f64] {
            let view_width = 3.5 / zoom;
            let view_height = view_width * 1440.0 / 2560.0;
            let params = MandelbrotParams {
                center_real: -2.0 + view_width / (2.0 * 2560.0),
                center_imaginary: -view_height / (2.0 * 1440.0),
                view_width,
                max_iterations: 128 + (32.0 * zoom.log2()).round() as u32,
                ..MandelbrotParams::default()
            };
            let (image, stats) = generate_image(width, height, params).unwrap();
            let count = (width * height) as usize;
            let mut reference = vec![0; count * 4];
            repair_gpu_pixels(
                &mut reference,
                width,
                height,
                params,
                &(0..count).collect::<Vec<_>>(),
            )
            .unwrap();
            let over_threshold = image
                .as_chunks::<4>()
                .0
                .iter()
                .zip(reference.as_chunks::<4>().0.iter())
                .filter(|(actual, expected)| {
                    actual[..3]
                        .iter()
                        .zip(&expected[..3])
                        .any(|(&a, &b)| a.abs_diff(b) > 10)
                })
                .count();
            assert!(
                over_threshold * 100 <= count,
                "zoom {zoom}: {over_threshold} pixels exceed threshold"
            );
            assert!(stats.perturbed_pixels > 0);
            assert!(stats.glitch_rebases > 0);
            assert_eq!(
                stats.perturbed_pixels
                    + stats.glitch_rebases
                    + stats.reference_limit_rebases
                    + stats.delta_range_rebases
                    + stats.precision_rebases
                    + stats.reference_limit_repairs,
                count as u32
            );
        }
        let params = MandelbrotParams {
            center_real: -2.0,
            center_imaginary: 0.0,
            max_iterations: 40,
            ..MandelbrotParams::default()
        };
        let (image, stats) = generate_image(1, 1, params).unwrap();
        assert_eq!(stats.precision_rebases, 1);
        assert_eq!(image, vec![0, 0, 0, 255]);
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn short_reference_rebases_on_gpu_without_resetting_the_iteration() {
        let params = MandelbrotParams {
            center_real: 0.0,
            center_imaginary: 0.0,
            view_width: 0.1,
            max_iterations: 40,
            ..MandelbrotParams::default()
        };
        let (width, height) = (16, 12);
        let (image, stats) = generate_image_with_reference_limit(
            width,
            height,
            params,
            Some(2),
            GpuPerturbationOptions::default(),
            Some([TILE_WIDTH, TILE_HEIGHT]),
        )
        .unwrap();
        assert_eq!(stats.reference_orbit_iterations, 1);
        assert_eq!(stats.reference_limit_rebases, width * height);
        assert!(stats.rebase_events > u64::from(width * height));
        assert_eq!(stats.precision_rebases, 0);
        assert_eq!(stats.delta_range_rebases, 0);
        assert!(
            image
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| *pixel == [0, 0, 0, 255])
        );

        let (image, stats) = generate_image_with_reference_limit(
            width,
            height,
            params,
            Some(1),
            GpuPerturbationOptions::default(),
            Some([TILE_WIDTH, TILE_HEIGHT]),
        )
        .unwrap();
        assert_eq!(stats.reference_limit_repairs, width * height);
        assert!(
            image
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| *pixel == [0, 0, 0, 255])
        );
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn glitch_rebased_stress_view_stays_close_to_high_precision() {
        let params = MandelbrotParams {
            center_real: -0.743643887037151,
            center_imaginary: 0.13182590420533,
            view_width: 3.5 / 10_000.0,
            max_iterations: 553,
            ..MandelbrotParams::default()
        };
        let (width, height) = (40, 24);
        let count = (width * height) as usize;
        let (image, stats) = generate_image(width, height, params).unwrap();
        let mut reference = vec![0; count * 4];
        repair_gpu_pixels(
            &mut reference,
            width,
            height,
            params,
            &(0..count).collect::<Vec<_>>(),
        )
        .unwrap();
        let over_threshold = image
            .as_chunks::<4>()
            .0
            .iter()
            .zip(reference.as_chunks::<4>().0.iter())
            .filter(|(actual, expected)| {
                actual[..3]
                    .iter()
                    .zip(&expected[..3])
                    .any(|(&a, &b)| a.abs_diff(b) > 10)
            })
            .count();
        assert!(over_threshold * 100 <= count);
        assert!(stats.glitch_rebases > 0);
        assert_eq!(stats.delta_range_rebases, 0);

        // Reuse the cached orbit across a small center move on the same glitch
        // view: the shifted reference must stay within the same tolerance of
        // high-precision truth and must still exercise GPU glitch rebases.
        let renderer = GpuPerturbationRenderer::new(GpuPerturbationOptions {
            high_performance: true,
            ..Default::default()
        })
        .unwrap();
        let (first, first_stats) = renderer.generate_image(width, height, params).unwrap();
        assert!(!first_stats.reference_cache_hit);
        // The first render at the exact center is unchanged by the reuse logic.
        assert_eq!(first, image);
        let moved = MandelbrotParams {
            center_real: params.center_real + 1.0e-5,
            ..params
        };
        let (reused, reused_stats) = renderer.generate_image(width, height, moved).unwrap();
        assert!(reused_stats.reference_cache_hit);
        let mut moved_reference = vec![0; count * 4];
        repair_gpu_pixels(
            &mut moved_reference,
            width,
            height,
            moved,
            &(0..count).collect::<Vec<_>>(),
        )
        .unwrap();
        let over_threshold = reused
            .as_chunks::<4>()
            .0
            .iter()
            .zip(moved_reference.as_chunks::<4>().0.iter())
            .filter(|(actual, expected)| {
                actual[..3]
                    .iter()
                    .zip(&expected[..3])
                    .any(|(&a, &b)| a.abs_diff(b) > 10)
            })
            .count();
        assert!(over_threshold * 100 <= count);
        assert!(reused_stats.glitch_rebases > 0);
        assert_eq!(reused_stats.delta_range_rebases, 0);
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn bla_skips_steps_and_matches_high_precision_on_a_deep_view() {
        let params = MandelbrotParams {
            center_real: -0.743643887037151,
            center_imaginary: 0.13182590420533,
            view_width: 3.5 / 1.0e8,
            max_iterations: 978,
            ..MandelbrotParams::default()
        };
        let (width, height) = (24, 16);
        let count = (width * height) as usize;
        let (image, stats) = generate_image_with_options(
            width,
            height,
            params,
            GpuPerturbationOptions {
                high_performance: true,
                profile: true,
                enable_bla: true,
                auto_bla: false,
                compact_output: false,
                scaled_f32: false,
            },
        )
        .unwrap();
        let mut reference = vec![0; count * 4];
        repair_gpu_pixels(
            &mut reference,
            width,
            height,
            params,
            &(0..count).collect::<Vec<_>>(),
        )
        .unwrap();
        let failures = image
            .as_chunks::<4>()
            .0
            .iter()
            .zip(reference.as_chunks::<4>().0.iter())
            .filter(|(a, b)| {
                a[..3]
                    .iter()
                    .zip(&b[..3])
                    .any(|(&x, &y)| x.abs_diff(y) > 10)
            })
            .count();
        assert!(failures * 100 <= count);
        assert!(stats.skipped_iterations > 0);
        assert!(stats.loop_visits > 0);
        assert!(stats.readback.is_some());
        assert!(stats.max_gpu_dispatch.is_some());
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn bla_matches_high_precision_on_nonuniform_deep_boundary() {
        let params = MandelbrotParams {
            center_real: 0.0,
            center_imaginary: 1.0,
            view_width: 3.5 / 1.0e16,
            max_iterations: 1829,
            ..MandelbrotParams::default()
        };
        let (width, height) = (64, 36);
        let count = (width * height) as usize;
        let options = GpuPerturbationOptions {
            high_performance: true,
            profile: false,
            enable_bla: true,
            auto_bla: false,
            compact_output: false,
            scaled_f32: false,
        };
        let (image, stats) = generate_image_with_options(width, height, params, options).unwrap();
        let mut reference = vec![0; count * 4];
        repair_gpu_pixels(
            &mut reference,
            width,
            height,
            params,
            &(0..count).collect::<Vec<_>>(),
        )
        .unwrap();
        let expected = reference.as_chunks::<4>().0;
        assert!(
            expected.iter().any(|pixel| *pixel != expected[0]),
            "boundary sample must be nonuniform"
        );
        let failures = image
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.iter())
            .filter(|(actual, expected)| {
                actual[..3]
                    .iter()
                    .zip(&expected[..3])
                    .any(|(&a, &b)| a.abs_diff(b) > 10)
            })
            .count();
        assert!(failures * 100 <= count);
        assert!(stats.skipped_iterations > 0);
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn automatic_bla_matches_the_selected_explicit_mode() {
        for (center_real, center_imaginary, zoom, expected) in [
            (-0.743643887037151, 0.13182590420533, 1.0e8_f64, false),
            (-0.743643887037151, 0.13182590420533, 1.0e16_f64, true),
            (0.0, 1.0, 1.0e16_f64, true),
        ] {
            let params = MandelbrotParams {
                center_real,
                center_imaginary,
                view_width: 3.5 / zoom,
                max_iterations: 128 + (32.0 * zoom.log2()).round() as u32,
                ..MandelbrotParams::default()
            };
            let automatic = GpuPerturbationOptions {
                high_performance: true,
                auto_bla: true,
                ..Default::default()
            };
            let forced = GpuPerturbationOptions {
                high_performance: true,
                enable_bla: expected,
                ..Default::default()
            };
            let (image, stats) = generate_image_with_options(320, 240, params, automatic).unwrap();
            let (expected_image, _) =
                generate_image_with_options(320, 240, params, forced).unwrap();
            assert_eq!(
                stats.bla_enabled, expected,
                "zoom={zoom} center={center_real},{center_imaginary}"
            );
            assert_eq!(image, expected_image);
        }
        let options = GpuPerturbationOptions {
            high_performance: true,
            auto_bla: true,
            ..Default::default()
        };
        let (_, stats) =
            generate_image_with_options(160, 90, MandelbrotParams::default(), options).unwrap();
        assert!(!stats.bla_enabled);
        assert_eq!(stats.bla_pilot_advanced, 0);
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn automatic_bla_preserves_sampled_boundary_accuracy() {
        let zoom = 1.0e10_f64;
        let params = MandelbrotParams {
            center_real: -0.743643887037151,
            center_imaginary: 0.13182590420533,
            view_width: 3.5 / zoom,
            max_iterations: 128 + (32.0 * zoom.log2()).round() as u32,
            ..MandelbrotParams::default()
        };
        let (width, height) = (320, 240);
        let options = GpuPerturbationOptions {
            high_performance: true,
            auto_bla: true,
            ..Default::default()
        };
        let (image, stats) = generate_image_with_options(width, height, params, options).unwrap();
        assert!(stats.bla_enabled);
        let indices: Vec<_> = (8..height)
            .step_by(16)
            .flat_map(|y| {
                (8..width)
                    .step_by(16)
                    .map(move |x| (y * width + x) as usize)
            })
            .collect();
        let mut reference = vec![0; (width * height * 4) as usize];
        repair_gpu_pixels(&mut reference, width, height, params, &indices).unwrap();
        let failures = indices
            .iter()
            .filter(|&&i| {
                (0..3)
                    .any(|channel| image[i * 4 + channel].abs_diff(reference[i * 4 + channel]) > 10)
            })
            .count();
        assert!(
            failures * 100 <= indices.len(),
            "{failures} of {} samples exceed the threshold",
            indices.len()
        );
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn reusable_renderer_matches_fresh_renderers_across_view_changes() {
        let options = GpuPerturbationOptions {
            high_performance: true,
            auto_bla: true,
            ..Default::default()
        };
        let renderer = GpuPerturbationRenderer::new(options).unwrap();
        let views = [
            (
                128,
                72,
                MandelbrotParams {
                    center_real: 0.0,
                    center_imaginary: 1.0,
                    view_width: 3.5 / 1.0e12,
                    max_iterations: 1404,
                    ..Default::default()
                },
            ),
            (
                320,
                240,
                MandelbrotParams {
                    center_real: -0.743643887037151,
                    center_imaginary: 0.13182590420533,
                    view_width: 3.5 / 1.0e10,
                    max_iterations: 1191,
                    ..Default::default()
                },
            ),
            (
                64,
                36,
                MandelbrotParams {
                    center_real: -2.0,
                    center_imaginary: 0.0,
                    view_width: 3.5 / 1.0e16,
                    max_iterations: 1829,
                    ..Default::default()
                },
            ),
            // Return to a larger frame with a new center: persistent buffers
            // must be reused after shrinking and overwritten in place, and the
            // tile slots grow again with rebuilt bind groups.
            (
                320,
                240,
                MandelbrotParams {
                    center_real: -0.75,
                    center_imaginary: 0.1,
                    view_width: 3.5 / 1.0e13,
                    max_iterations: 1300,
                    ..Default::default()
                },
            ),
        ];
        for (width, height, params) in views {
            // Render each view twice: the second render exercises steady-state
            // reuse with no capacity change and a reference cache hit.
            for attempt in 0..2 {
                let (reused, a) = renderer.generate_image(width, height, params).unwrap();
                let (fresh, b) = generate_image_with_options(width, height, params, options)
                    .unwrap();
                assert_eq!(reused, fresh);
                assert_eq!(
                    (a.bla_enabled, a.skipped_iterations, a.glitch_rebases),
                    (b.bla_enabled, b.skipped_iterations, b.glitch_rebases)
                );
                eprintln!(
                    "reusable renderer {}x{} attempt={} setup_ms={:.3} elapsed_ms={:.3}",
                    width,
                    height,
                    attempt,
                    a.setup.as_secs_f64() * 1000.0,
                    a.elapsed.as_secs_f64() * 1000.0
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn reference_cache_hits_only_for_matching_centers_and_available_iterations() {
        let renderer = GpuPerturbationRenderer::new(GpuPerturbationOptions {
            high_performance: true,
            ..Default::default()
        })
        .unwrap();
        let base = MandelbrotParams {
            center_real: -0.743643887037151,
            center_imaginary: 0.13182590420533,
            max_iterations: 978,
            ..Default::default()
        };
        let (first, reused) = renderer.reference_for(base).unwrap();
        assert!(reused.is_none());
        assert_eq!(first, gpu_reference_f64(base, base.max_iterations).unwrap());
        let extended = MandelbrotParams {
            max_iterations: 1024,
            view_width: 1.0e-12,
            ..base
        };
        let (second, reused) = renderer.reference_for(extended).unwrap();
        assert!(reused.is_some());
        assert_eq!(
            second,
            gpu_reference_f64(extended, extended.max_iterations).unwrap()
        );
        let longer = MandelbrotParams {
            max_iterations: 1025,
            ..extended
        };
        let (third, reused) = renderer.reference_for(longer).unwrap();
        assert!(reused.is_none());
        assert_eq!(
            third,
            gpu_reference_f64(longer, longer.max_iterations).unwrap()
        );
        let moved = MandelbrotParams {
            center_real: -0.75,
            ..longer
        };
        let (fourth, reused) = renderer.reference_for(moved).unwrap();
        assert!(reused.is_none());
        assert_eq!(
            fourth,
            gpu_reference_f64(moved, moved.max_iterations).unwrap()
        );
        // A small move within the safe radius reuses the cached orbit shifted
        // to the new center instead of recomputing it.
        let nudged = MandelbrotParams {
            center_real: -0.75 + 1.0e-13,
            ..longer
        };
        let (fifth, reused) = renderer.reference_for(nudged).unwrap();
        assert!(reused.is_some());
        assert_eq!(fifth, gpu_reference_f64(moved, moved.max_iterations).unwrap());
        // Beyond the radius the orbit is recomputed at the new center.
        let beyond = MandelbrotParams {
            center_real: -0.75 + 1.0e-11,
            ..longer
        };
        let (sixth, reused) = renderer.reference_for(beyond).unwrap();
        assert!(reused.is_none());
        assert_eq!(
            sixth,
            gpu_reference_f64(beyond, beyond.max_iterations).unwrap()
        );
    }

    // Exercises real shader arithmetic across a simulated waypoint traversal:
    // frames whose center stays within the safe radius reuse the cached orbit
    // (shifted CPU-side), frames beyond it recompute, and every frame must stay
    // within the repository tolerance of an exact fresh recomputation. Run
    // explicitly on a Vulkan SHADER_F64 adapter.
    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn reference_reuse_across_a_traversal_matches_exact_recomputation() {
        let options = GpuPerturbationOptions {
            high_performance: true,
            ..Default::default()
        };
        let renderer = GpuPerturbationRenderer::new(options).unwrap();
        let base = MandelbrotParams {
            center_real: -0.743643887037151,
            center_imaginary: 0.13182590420533,
            view_width: 3.5 / 1.0e4,
            max_iterations: 553,
            ..Default::default()
        };
        let (width, height) = (64, 36);
        let count = (width * height) as usize;
        // A smooth pan drifts about a fifth of the safe radius
        // (0.25 * 3.5e-4 = 8.75e-5) per frame. The cached center is replaced
        // only on a recompute, so frames 2-4 reuse frame 1's orbit, frame 5
        // exceeds the radius and recomputes, and the remaining frames exercise
        // reuse after the recompute, a widened view, and a grown budget.
        let step = [2.0e-5, 1.0e-5];
        let frames = [
            (0usize, 1.0, 553, false), // initial view: recompute
            (1, 1.0, 553, true),       // drift within the radius: reuse
            (2, 1.0, 553, true),
            (3, 1.0, 553, true),
            (4, 1.0, 553, false), // drift beyond the radius: recompute
            (4, 2.0, 553, true),  // widened view at the cached center: reuse
            (4, 1.0, 700, false), // budget beyond the cached orbit: recompute
            (4, 1.0, 640, true),  // budget within the cached orbit: reuse
        ];
        for &(drift_steps, view_scale, max_iterations, expected_hit) in &frames {
            let params = MandelbrotParams {
                center_real: base.center_real + step[0] * drift_steps as f64,
                center_imaginary: base.center_imaginary + step[1] * drift_steps as f64,
                view_width: base.view_width * view_scale,
                max_iterations,
                ..Default::default()
            };
            let (reused, stats) = renderer.generate_image(width, height, params).unwrap();
            let (fresh, fresh_stats) =
                generate_image_with_options(width, height, params, options).unwrap();
            assert_eq!(
                stats.reference_cache_hit,
                expected_hit,
                "drift {drift_steps}, view_scale {view_scale}, iterations {max_iterations}"
            );
            let over_threshold = reused
                .as_chunks::<4>()
                .0
                .iter()
                .zip(fresh.as_chunks::<4>().0.iter())
                .filter(|(a, b)| {
                    a[..3]
                        .iter()
                        .zip(&b[..3])
                        .any(|(&x, &y)| x.abs_diff(y) > 10)
                })
                .count();
            let differing = reused
                .as_chunks::<4>()
                .0
                .iter()
                .zip(fresh.as_chunks::<4>().0.iter())
                .filter(|(a, b)| a != b)
                .count();
            eprintln!(
                "traversal drift={drift_steps} view_scale={view_scale} iterations={max_iterations} hit={} over_threshold={over_threshold} differing={differing} reference_ms={:.3} fresh_reference_ms={:.3} elapsed_ms={:.3}",
                stats.reference_cache_hit,
                stats.reference_setup.as_secs_f64() * 1000.0,
                fresh_stats.reference_setup.as_secs_f64() * 1000.0,
                stats.elapsed.as_secs_f64() * 1000.0,
            );
            assert!(
                over_threshold * 100 <= count,
                "drift {drift_steps}: {over_threshold} pixels exceed the threshold"
            );
        }
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn compact_readback_matches_full_output_including_repairs() {
        let views = [
            (
                320,
                240,
                MandelbrotParams {
                    center_real: 0.0,
                    center_imaginary: 1.0,
                    view_width: 3.5 / 1.0e16,
                    max_iterations: 1829,
                    ..Default::default()
                },
            ),
            (
                1,
                1,
                MandelbrotParams {
                    center_real: -2.0,
                    center_imaginary: 0.0,
                    max_iterations: 40,
                    ..Default::default()
                },
            ),
        ];
        for (width, height, params) in views {
            let full_options = GpuPerturbationOptions {
                high_performance: true,
                auto_bla: true,
                ..Default::default()
            };
            let compact_options = GpuPerturbationOptions {
                compact_output: true,
                ..full_options
            };
            let (full, a) =
                generate_image_with_options(width, height, params, full_options).unwrap();
            let (compact, b) =
                generate_image_with_options(width, height, params, compact_options).unwrap();
            assert_eq!(compact, full);
            assert_eq!(
                (
                    a.bla_enabled,
                    a.perturbed_pixels,
                    a.glitch_rebases,
                    a.reference_limit_rebases,
                    a.delta_range_rebases,
                    a.precision_rebases,
                    a.reference_limit_repairs
                ),
                (
                    b.bla_enabled,
                    b.perturbed_pixels,
                    b.glitch_rebases,
                    b.reference_limit_rebases,
                    b.delta_range_rebases,
                    b.precision_rebases,
                    b.reference_limit_repairs
                )
            );
            assert!(a.diagnostics_collected);
            assert!(!b.diagnostics_collected);
            assert_eq!(
                (b.loop_visits, b.rebase_events, b.skipped_iterations),
                (0, 0, 0)
            );
        }
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn tiled_dispatch_matches_single_dispatch_at_partial_edges() {
        let params = MandelbrotParams {
            center_real: -0.743643887037151,
            center_imaginary: 0.13182590420533,
            view_width: 3.5 / 10_000.0,
            max_iterations: 553,
            ..MandelbrotParams::default()
        };
        let options = GpuPerturbationOptions {
            high_performance: true,
            profile: true,
            enable_bla: true,
            auto_bla: false,
            compact_output: false,
            scaled_f32: false,
        };
        let (width, height) = (1027, 515);
        let (tiled, tiled_stats) =
            generate_image_with_options(width, height, params, options).unwrap();
        let (single, single_stats) = generate_image_with_reference_limit(
            width,
            height,
            params,
            None,
            options,
            Some([width, height]),
        )
        .unwrap();
        assert_eq!(tiled, single);
        assert_eq!(tiled_stats.gpu_dispatches, 6);
        assert_eq!(single_stats.gpu_dispatches, 1);
        assert_eq!(tiled_stats.loop_visits, single_stats.loop_visits);
        assert_eq!(tiled_stats.rebase_events, single_stats.rebase_events);
        assert_eq!(
            tiled_stats.skipped_iterations,
            single_stats.skipped_iterations
        );
        assert!(tiled_stats.max_gpu_dispatch.is_some());
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with SHADER_F64"]
    fn batched_tiles_match_single_dispatch_across_many_batches() {
        let params = MandelbrotParams {
            center_real: -0.743643887037151,
            center_imaginary: 0.13182590420533,
            view_width: 3.5 / 10_000.0,
            max_iterations: 553,
            ..MandelbrotParams::default()
        };
        let options = GpuPerturbationOptions {
            high_performance: true,
            profile: true,
            enable_bla: true,
            auto_bla: false,
            compact_output: false,
            scaled_f32: false,
        };
        // 1027x515 with 64x64 tiles is 17x9 = 153 tiles, well past the batch
        // limit, so the render spans several batched encoders and submits.
        let (width, height) = (1027, 515);
        let (batched, batched_stats) = generate_image_with_reference_limit(
            width,
            height,
            params,
            None,
            options,
            Some([64, 64]),
        )
        .unwrap();
        let (single, single_stats) = generate_image_with_reference_limit(
            width,
            height,
            params,
            None,
            options,
            Some([width, height]),
        )
        .unwrap();
        assert_eq!(batched, single);
        assert_eq!(batched_stats.gpu_dispatches, 17 * 9);
        assert!(batched_stats.gpu_dispatches > TILE_BATCH_LIMIT);
        assert_eq!(batched_stats.loop_visits, single_stats.loop_visits);
        assert_eq!(batched_stats.rebase_events, single_stats.rebase_events);
        assert_eq!(
            batched_stats.skipped_iterations,
            single_stats.skipped_iterations
        );
        assert!(batched_stats.max_gpu_dispatch.is_some());
        assert!(batched_stats.gpu_compute.is_some());
    }
}

