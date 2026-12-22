use crate::{CompositorGpuHint, DeviceErrorState, WgpuAtlas, WgpuContext};
use anyhow::{Context as _, Result};
use bytemuck::{Pod, Zeroable};
use gpui::{
    AtlasTextureId, Bounds, DevicePixels, GpuSpecs, PaintedFrame, PaintedPath, PathCurve,
    PathPaint, PathTile, PrimitiveBatch, ScaledPixels, Scene, Size, get_gamma_correction_ratios,
    quad_depth, quad_depth_scale,
};
use gpui_util::collections::FxHashMap;
use log::warn;
#[cfg(not(target_family = "wasm"))]
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use smallvec::SmallVec;
use std::cell::RefCell;
use std::num::NonZeroU64;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

const INITIAL_INSTANCE_DATA_CAPACITY: u64 = 64 * 1024;
const MAX_INSTANCE_BUFFER_SIZE: u64 = 256 * 1024 * 1024;
const INSTANCE_DATA_SHRINK_DIVISOR: u64 = 4;
const INSTANCE_DATA_SHRINK_FRAMES: u32 = 64;
const MAX_IDLE_PATH_SCRATCH_BYTES: usize = 64 * 1024;

const INSTANCE_TEXTURE_TEXEL_SIZE: u64 = 16;

/// Shader variant for backends with storage buffer support.
const STORAGE_BUFFER_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
);

/// Shader variant for adapters without storage buffers (WebGL2 and some OpenGL ES drivers).
const WEBGL_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("shaders_webgl.wgsl"),
);

/// Subpixel text rendering requires dual-source blending, so it gets its own variants.
const SUBPIXEL_STORAGE_BUFFER_SHADERS: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
    include_str!("shaders_subpixel.wgsl"),
);

const SUBPIXEL_WEBGL_SHADERS: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("shaders.wgsl"),
    include_str!("shaders_webgl.wgsl"),
    include_str!("shaders_subpixel.wgsl"),
);

fn least_common_multiple(left: u64, right: u64) -> u64 {
    let mut first = left;
    let mut second = right;
    while second != 0 {
        let remainder = first % second;
        first = second;
        second = remainder;
    }
    left / first * right
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobalParams {
    viewport_size: [f32; 2],
    path_paint_base: u32,
    path_curve_base: u32,
    depth_scale: f32,
    quad_count: u32,
    premultiplied_alpha: u32,
    pad: u32,
}

const DEPTH32_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const DEPTH16_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth16Unorm;
const MIN_DEPTH16_QUAD_DEPTH_STEP: f32 = 1.0 / 32_768.0;

fn scene_depth_format(scene: &Scene, depth_scale: f32) -> wgpu::TextureFormat {
    // A unorm16 depth step is 1/65,535, so single-step power-of-two depths can
    // quantize together. Keep adjacent ordering depths at least two steps apart.
    // Custom passes are compiled before their scene is complete and use depth32.
    if scene.customs.is_empty() && depth_scale >= MIN_DEPTH16_QUAD_DEPTH_STEP {
        DEPTH16_FORMAT
    } else {
        DEPTH32_FORMAT
    }
}

struct DepthTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PodBounds {
    origin: [f32; 2],
    size: [f32; 2],
}

impl From<Bounds<ScaledPixels>> for PodBounds {
    fn from(bounds: Bounds<ScaledPixels>) -> Self {
        Self {
            origin: [bounds.origin.x.0, bounds.origin.y.0],
            size: [bounds.size.width.0, bounds.size.height.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SurfaceParams {
    bounds: PodBounds,
    content_mask: PodBounds,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GammaParams {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    _pad: u32,
}

pub struct WgpuSurfaceConfig {
    pub size: Size<DevicePixels>,
    pub transparent: bool,
    /// Preferred presentation mode. When `Some`, the renderer will use this
    /// mode if supported by the surface, falling back to `Fifo`.
    /// When `None`, defaults to `Fifo` (VSync).
    ///
    /// Mobile platforms may prefer `Mailbox` (triple-buffering) to avoid
    /// blocking in `get_current_texture()` during lifecycle transitions.
    pub preferred_present_mode: Option<wgpu::PresentMode>,
}

struct WgpuPipelines {
    quads: wgpu::RenderPipeline,
    opaque_quads: wgpu::RenderPipeline,
    clear_opaque: wgpu::RenderPipeline,
    clear_transparent: wgpu::RenderPipeline,
    shadows: wgpu::RenderPipeline,
    path_tiles: wgpu::RenderPipeline,
    underlines: wgpu::RenderPipeline,
    mono_sprites: wgpu::RenderPipeline,
    subpixel_sprites: Option<wgpu::RenderPipeline>,
    poly_sprites: wgpu::RenderPipeline,
    #[allow(dead_code)]
    surfaces: wgpu::RenderPipeline,
    premultiplied_alpha: bool,
    alpha_mode: wgpu::CompositeAlphaMode,
    depth_format: wgpu::TextureFormat,
}

/// One frame allocation of instance data, ready to bind.
#[derive(Default)]
struct InstanceBinding {
    bind_group: Option<wgpu::BindGroup>,
    /// Index of the allocation's first instance within the bound data. Always
    /// zero on the storage-buffer path, where the binding offset already
    /// positions the array; on the texture path the shader indexes the
    /// shared instance texture absolutely, so draws must offset their
    /// instance (or vertex) ranges by this value.
    first_instance: u32,
}

#[derive(Default)]
struct PathTileBinding {
    tiles: InstanceBinding,
    paint_base: u32,
    curve_base: u32,
}

/// Where one array of instance data was written this frame.
struct InstanceAllocation {
    offset: u64,
    size: u64,
    first_instance: u32,
}

struct InstanceBindings {
    quads: InstanceBinding,
    shadows: InstanceBinding,
    path_tiles: PathTileBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    subpixel_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
}

struct WgpuBindGroupLayouts {
    globals: wgpu::BindGroupLayout,
    instances: wgpu::BindGroupLayout,
    path_tiles: wgpu::BindGroupLayout,
    texture: wgpu::BindGroupLayout,
    surfaces: wgpu::BindGroupLayout,
}

/// Shared GPU context reference, used to coordinate device recovery across multiple windows.
pub type GpuContext = Rc<RefCell<Option<WgpuContext>>>;

enum InstanceData {
    Storage(wgpu::Buffer),
    // Used when storage buffers are unavailable. A uint texture keeps the records available to
    // both shader stages while preserving integer and floating-point bit patterns exactly.
    Texture {
        texture: wgpu::Texture,
        view: wgpu::TextureView,
        width: u32,
        height: u32,
    },
}

/// GPU resources that must be dropped together during device recovery.
struct WgpuResources {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipelines: WgpuPipelines,
    bind_group_layouts: WgpuBindGroupLayouts,
    atlas_sampler: wgpu::Sampler,
    atlas_texture_bind_groups: FxHashMap<AtlasTextureId, CachedTextureBindGroup>,
    globals_buffer: wgpu::Buffer,
    globals_bind_group: wgpu::BindGroup,
    instance_data: InstanceData,
}

struct CachedTextureBindGroup {
    texture_generation: u64,
    bind_group: wgpu::BindGroup,
}

#[derive(Default)]
struct PathScratch {
    paints: Vec<PathPaint>,
    curves: Vec<PathCurve>,
    tiles: Vec<PathTile>,
    low_usage_frames: u32,
    peak_low_paints: usize,
    peak_low_curves: usize,
    peak_low_tiles: usize,
}

impl PathScratch {
    fn prepare(&mut self, paths: &[PaintedPath]) {
        self.paints.clear();
        self.curves.clear();
        self.tiles.clear();
        if !paths.is_empty() {
            self.paints.reserve(paths.len());
            for path in paths {
                path.append_to(&mut self.paints, &mut self.curves, &mut self.tiles);
            }
        }
    }

    fn allocated_bytes(&self) -> usize {
        self.paints
            .capacity()
            .saturating_mul(std::mem::size_of::<PathPaint>())
            .saturating_add(
                self.curves
                    .capacity()
                    .saturating_mul(std::mem::size_of::<PathCurve>()),
            )
            .saturating_add(
                self.tiles
                    .capacity()
                    .saturating_mul(std::mem::size_of::<PathTile>()),
            )
    }

    fn used_bytes(&self) -> usize {
        self.paints
            .len()
            .saturating_mul(std::mem::size_of::<PathPaint>())
            .saturating_add(
                self.curves
                    .len()
                    .saturating_mul(std::mem::size_of::<PathCurve>()),
            )
            .saturating_add(
                self.tiles
                    .len()
                    .saturating_mul(std::mem::size_of::<PathTile>()),
            )
    }

    fn finish_frame(&mut self) {
        let allocated = self.allocated_bytes();
        let used = self.used_bytes();
        self.paints.clear();
        self.curves.clear();
        self.tiles.clear();
        if allocated > MAX_IDLE_PATH_SCRATCH_BYTES
            && used <= allocated / (INSTANCE_DATA_SHRINK_DIVISOR as usize)
        {
            self.low_usage_frames += 1;
            if self.low_usage_frames >= INSTANCE_DATA_SHRINK_FRAMES {
                self.paints
                    .shrink_to(self.peak_low_paints.saturating_mul(2));
                self.curves
                    .shrink_to(self.peak_low_curves.saturating_mul(2));
                self.tiles.shrink_to(self.peak_low_tiles.saturating_mul(2));
                self.low_usage_frames = 0;
                self.peak_low_paints = 0;
                self.peak_low_curves = 0;
                self.peak_low_tiles = 0;
            }
        } else {
            self.low_usage_frames = 0;
            self.peak_low_paints = 0;
            self.peak_low_curves = 0;
            self.peak_low_tiles = 0;
        }
    }

    fn record_frame_usage(&mut self) {
        let allocated = self.allocated_bytes();
        let used = self.used_bytes();
        if allocated > MAX_IDLE_PATH_SCRATCH_BYTES
            && used <= allocated / (INSTANCE_DATA_SHRINK_DIVISOR as usize)
        {
            self.peak_low_paints = self.peak_low_paints.max(self.paints.len());
            self.peak_low_curves = self.peak_low_curves.max(self.curves.len());
            self.peak_low_tiles = self.peak_low_tiles.max(self.tiles.len());
        }
    }

    fn release(&mut self) {
        *self = Self::default();
    }
}

mod custom;
mod group_targets;
use group_targets::GroupTargetPool;
struct WgpuRendererCore {
    custom: custom::Cache,
    resources: WgpuResources,
    atlas: Rc<WgpuAtlas>,
    gamma_offset: u64,
    instance_data_capacity: u64,
    min_instance_data_capacity: u64,
    max_instance_data_size: u64,
    instance_data_alignment: u64,
    low_instance_usage_frames: u32,
    peak_low_instance_bytes: u64,
    #[cfg(test)]
    instance_data_reallocations: u64,
    uses_texture_instance_data: bool,
    rendering_params: RenderingParameters,
    is_bgr: bool,
    dual_source_blending: bool,
    transient_attachments: bool,
    adapter_info: wgpu::AdapterInfo,
    depth_texture: Option<DepthTexture>,
    target_format: wgpu::TextureFormat,
    max_texture_size: u32,
    group_targets: GroupTargetPool,
    path_scratch: PathScratch,
}

/// GPU resources of a windowed renderer. A surface is only ever configured against the
/// device that owns `core`, so it cannot outlive it: there is no surface-only state.
enum RendererState {
    /// Frames can be drawn.
    Ready {
        surface: wgpu::Surface<'static>,
        core: WgpuRendererCore,
    },
    /// The native surface is gone (Android `TerminateWindow`, browser context loss) but
    /// the device, pipelines, and atlas remain so `replace_surface` can resume without
    /// re-uploading cached textures.
    Unconfigured { core: WgpuRendererCore },
    /// Released by `destroy`, or dropped for a device recovery that has not succeeded yet.
    Released,
}

pub struct WgpuRenderer {
    /// Shared GPU context for device recovery coordination (unused on WASM).
    #[allow(dead_code)]
    context: Option<GpuContext>,
    /// Compositor GPU hint for adapter selection (unused on WASM).
    #[allow(dead_code)]
    compositor_gpu: Option<CompositorGpuHint>,
    state: RendererState,
    surface_config: wgpu::SurfaceConfiguration,
    atlas: Rc<WgpuAtlas>,
    transparent_alpha_mode: wgpu::CompositeAlphaMode,
    opaque_alpha_mode: wgpu::CompositeAlphaMode,
    max_texture_size: u32,
    is_bgr: bool,
    failed_frame_count: u32,
    device_errors: Arc<DeviceErrorState>,
    observed_error_generation: u64,
    last_surface_error: Option<String>,
    needs_redraw: bool,
    /// What the surface shows, unless it has to be drawn again.
    shown: Option<PaintedFrame>,
}

/// The format of a surface's textures, and the format GPUI draws into them with.
///
/// The shaders write sRGB-encoded colors, so they draw through a non-sRGB view, which stores
/// them unchanged. An sRGB view would encode them a second time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SurfaceFormats {
    texture: wgpu::TextureFormat,
    view: wgpu::TextureFormat,
}

impl SurfaceFormats {
    /// Picks the formats for a surface that supports `available` texture formats, preferring
    /// 8-bit non-sRGB formats. When the surface supports only sRGB formats, the view is their
    /// non-sRGB counterpart, if `view_formats_supported`.
    fn choose(available: &[wgpu::TextureFormat], view_formats_supported: bool) -> Option<Self> {
        let preferred = [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        let non_srgb = preferred
            .into_iter()
            .find(|format| available.contains(format))
            .or_else(|| {
                available
                    .iter()
                    .copied()
                    .find(|format| !format.has_srgb_suffix())
            });
        if let Some(format) = non_srgb {
            return Some(Self {
                texture: format,
                view: format,
            });
        }
        let texture = *available.first()?;
        let view = if view_formats_supported {
            texture.remove_srgb_suffix()
        } else {
            texture
        };
        Some(Self { texture, view })
    }

    fn of(config: &wgpu::SurfaceConfiguration) -> Self {
        Self {
            texture: config.format,
            view: config
                .view_formats
                .first()
                .copied()
                .unwrap_or(config.format),
        }
    }

    fn view_formats(self) -> Vec<wgpu::TextureFormat> {
        if self.view == self.texture {
            Vec::new()
        } else {
            vec![self.view]
        }
    }
}

impl WgpuRenderer {
    fn core(&self) -> Option<&WgpuRendererCore> {
        match &self.state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        }
    }

    fn core_mut(&mut self) -> Option<&mut WgpuRendererCore> {
        match &mut self.state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        }
    }

    /// Creates a new WgpuRenderer from raw window handles.
    ///
    /// The `gpu_context` is a shared reference that coordinates GPU context across
    /// multiple windows. The first window to create a renderer will initialize the
    /// context; subsequent windows will share it.
    ///
    /// # Safety
    /// The caller must ensure that the window handle remains valid for the lifetime
    /// of the returned renderer.
    #[cfg(not(target_family = "wasm"))]
    pub fn new<W>(
        gpu_context: GpuContext,
        window: &W,
        config: WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> anyhow::Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let raw_window_handle = window_handle.as_raw();

        // An existing context's instance must create the surface, since the surface has to come
        // from the instance that selects the adapter, or wgpu panics. Without a context, the
        // first window's surface and the context come out of one call: which instance they
        // come from is decided there.
        let existing_instance = gpu_context
            .borrow()
            .as_ref()
            .map(|ctx| ctx.instance.clone());
        let (surface, new_context) = match existing_instance {
            Some(instance) => (create_surface(&instance, raw_window_handle)?, None),
            None => {
                let (surface, context) = WgpuContext::new_with_surface(
                    window,
                    |instance| create_surface(instance, raw_window_handle),
                    &config,
                    compositor_gpu,
                    false,
                )?;
                (surface, Some(context))
            }
        };

        let mut ctx_ref = gpu_context.borrow_mut();
        let surface_configured = new_context.is_some();
        let context = match new_context {
            Some(new_context) => ctx_ref.insert(new_context),
            None => {
                let context = ctx_ref.as_mut().expect("the context existed above");
                context.check_compatible_with_surface(&surface)?;
                context
            }
        };

        let atlas = Rc::new(WgpuAtlas::from_context(context));

        Self::new_internal(
            Some(Rc::clone(&gpu_context)),
            context,
            surface,
            config,
            surface_configured,
            compositor_gpu,
            atlas,
        )
    }

    #[cfg(target_family = "wasm")]
    pub fn new_from_canvas(
        context: &WgpuContext,
        canvas: &web_sys::HtmlCanvasElement,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let surface = context
            .instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))?;
        Self::new_from_surface(context, surface, config)
    }

    #[cfg(target_family = "wasm")]
    pub fn new_from_surface(
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let atlas = Rc::new(WgpuAtlas::from_context(context));
        Self::new_internal(None, context, surface, config, false, None, atlas)
    }

    /// Returns the surface configuration for `config`, along with the transparent and
    /// opaque alpha modes that the surface supports.
    pub(crate) fn surface_configuration(
        surface: &wgpu::Surface<'_>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        config: &WgpuSurfaceConfig,
    ) -> anyhow::Result<(
        wgpu::SurfaceConfiguration,
        wgpu::CompositeAlphaMode,
        wgpu::CompositeAlphaMode,
    )> {
        let surface_caps = surface.get_capabilities(adapter);
        let view_formats_supported = adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::SURFACE_VIEW_FORMATS);
        let formats = SurfaceFormats::choose(&surface_caps.formats, view_formats_supported)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Surface reports no supported texture formats for adapter {:?}",
                    adapter.get_info().name
                )
            })?;
        if formats.view.has_srgb_suffix() {
            warn!(
                "Surface only supports sRGB formats and can't be drawn through a non-sRGB view; \
                 colors will be too light"
            );
        }

        let pick_alpha_mode =
            |preferences: &[wgpu::CompositeAlphaMode]| -> anyhow::Result<wgpu::CompositeAlphaMode> {
                preferences
                    .iter()
                    .find(|p| surface_caps.alpha_modes.contains(p))
                    .copied()
                    .or_else(|| surface_caps.alpha_modes.first().copied())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Surface reports no supported alpha modes for adapter {:?}",
                            adapter.get_info().name
                        )
                    })
            };

        let transparent_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::PreMultiplied,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let opaque_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::Opaque,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let alpha_mode = if config.transparent {
            transparent_alpha_mode
        } else {
            opaque_alpha_mode
        };

        let max_texture_size = device.limits().max_texture_dimension_2d;

        let requested_width = config.size.width.0 as u32;
        let requested_height = config.size.height.0 as u32;
        let clamped_width = requested_width.min(max_texture_size);
        let clamped_height = requested_height.min(max_texture_size);

        if clamped_width != requested_width || clamped_height != requested_height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                requested_width, requested_height, max_texture_size, clamped_width, clamped_height
            );
        }

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: formats.texture,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: clamped_width.max(1),
            height: clamped_height.max(1),
            present_mode: config
                .preferred_present_mode
                .filter(|mode| surface_caps.present_modes.contains(mode))
                .unwrap_or(wgpu::PresentMode::Fifo),
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: formats.view_formats(),
        };

        Ok((surface_config, transparent_alpha_mode, opaque_alpha_mode))
    }

    fn new_internal(
        gpu_context: Option<GpuContext>,
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
        surface_configured: bool,
        compositor_gpu: Option<CompositorGpuHint>,
        atlas: Rc<WgpuAtlas>,
    ) -> anyhow::Result<Self> {
        let (surface_config, transparent_alpha_mode, opaque_alpha_mode) =
            Self::surface_configuration(&surface, &context.adapter, &context.device, &config)?;
        // Adapter selection configures the surface with this same configuration when it
        // creates the context, so only configure it here when that did not happen.
        if !surface_configured {
            surface.configure(&context.device, &surface_config);
        }

        let surface_format = SurfaceFormats::of(&surface_config).view;
        let alpha_mode = surface_config.alpha_mode;
        let max_texture_size = context.device.limits().max_texture_dimension_2d;
        let core = WgpuRendererCore::new(context, atlas.clone(), surface_format, alpha_mode);

        Ok(Self {
            context: gpu_context,
            compositor_gpu,
            state: RendererState::Ready { surface, core },
            surface_config,
            atlas,
            transparent_alpha_mode,
            opaque_alpha_mode,
            max_texture_size,
            is_bgr: false,
            failed_frame_count: 0,
            device_errors: Arc::clone(context.errors()),
            observed_error_generation: 0,
            last_surface_error: None,
            needs_redraw: false,
            shown: None,
        })
    }
}

impl WgpuRendererCore {
    fn create_bind_group_layouts(
        device: &wgpu::Device,
        uses_texture_instance_data: bool,
    ) -> WgpuBindGroupLayouts {
        let globals =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("globals_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GlobalParams>() as u64
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GammaParams>() as u64
                            ),
                        },
                        count: None,
                    },
                ],
            });

        let instance_data_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: if uses_texture_instance_data {
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                }
            } else {
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }
            },
            count: None,
        };

        let instances = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instances_layout"),
            entries: &[instance_data_entry],
        });

        // Path tiles read their curves and paints too. The texture transport
        // reads all three from the one instance texture.
        let path_tiles = if uses_texture_instance_data {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("path_tiles_layout"),
                entries: &[instance_data_entry],
            })
        } else {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("path_tiles_layout"),
                entries: &[
                    instance_data_entry,
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        ..instance_data_entry
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        ..instance_data_entry
                    },
                ],
            })
        };

        let texture = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("texture_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let surfaces = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("surfaces_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<SurfaceParams>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        WgpuBindGroupLayouts {
            globals,
            instances,
            path_tiles,
            texture,
            surfaces,
        }
    }

    fn instance_texture_dimensions(
        requested_capacity: u64,
        max_texture_dimension: u32,
    ) -> (u32, u32, u64) {
        let texel_count = requested_capacity.div_ceil(INSTANCE_TEXTURE_TEXEL_SIZE);
        let width = texel_count.min(u64::from(max_texture_dimension)).max(1) as u32;
        let height = texel_count
            .div_ceil(u64::from(width))
            .min(u64::from(max_texture_dimension))
            .max(1) as u32;
        let capacity = u64::from(width) * u64::from(height) * INSTANCE_TEXTURE_TEXEL_SIZE;
        (width, height, capacity)
    }

    fn create_instance_texture(
        device: &wgpu::Device,
        requested_capacity: u64,
        max_texture_dimension: u32,
    ) -> (InstanceData, u64) {
        let (width, height, capacity) =
            Self::instance_texture_dimensions(requested_capacity, max_texture_dimension);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("instance_texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (
            InstanceData::Texture {
                texture,
                view,
                width,
                height,
            },
            capacity,
        )
    }

    fn create_pipelines(
        device: &wgpu::Device,
        layouts: &WgpuBindGroupLayouts,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
        depth_format: wgpu::TextureFormat,
        dual_source_blending: bool,
        uses_texture_instance_data: bool,
    ) -> WgpuPipelines {
        // Diagnostic guard: verify the device actually has
        // DUAL_SOURCE_BLENDING. We have a crash report (ZED-5G1) where a
        // feature mismatch caused a wgpu-hal abort, but we haven't
        // identified the code path that produces the mismatch. This
        // guard prevents the crash and logs more evidence.
        // Remove this check once:
        // a) We find and fix the root cause, or
        // b) There are no reports of this warning appearing for some time.
        let device_has_feature = device
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        if dual_source_blending && !device_has_feature {
            log::error!(
                "BUG: dual_source_blending flag is true but device does not \
                 have DUAL_SOURCE_BLENDING enabled (device features: {:?}). \
                 Falling back to mono text rendering. Please report this at \
                 https://github.com/zed-industries/gpui/issues",
                device.features(),
            );
        }
        let dual_source_blending = dual_source_blending && device_has_feature;

        let (shader_source, subpixel_shader_source) = if uses_texture_instance_data {
            (WEBGL_SHADERS, SUBPIXEL_WEBGL_SHADERS)
        } else {
            (STORAGE_BUFFER_SHADERS, SUBPIXEL_STORAGE_BUFFER_SHADERS)
        };
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpui_shaders"),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        });

        let subpixel_shader_module = if dual_source_blending {
            Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gpui_subpixel_shaders"),
                source: wgpu::ShaderSource::Wgsl(subpixel_shader_source.into()),
            }))
        } else {
            None
        };

        let premultiplied_alpha = alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied;
        let blend_mode = if premultiplied_alpha {
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
        } else {
            wgpu::BlendState::ALPHA_BLENDING
        };

        let color_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(blend_mode),
            write_mask: wgpu::ColorWrites::ALL,
        };

        let create_pipeline = |name: &str,
                               vs_entry: &str,
                               fs_entry: &str,
                               globals_layout: &wgpu::BindGroupLayout,
                               data_layout: &wgpu::BindGroupLayout,
                               texture_layout: Option<&wgpu::BindGroupLayout>,
                               topology: wgpu::PrimitiveTopology,
                               color_targets: &[Option<wgpu::ColorTargetState>],
                               depth_write_enabled: bool,
                               module: &wgpu::ShaderModule| {
            let mut bind_group_layouts = vec![Some(globals_layout), Some(data_layout)];
            bind_group_layouts.extend(texture_layout.map(Some));
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{name}_layout")),
                bind_group_layouts: &bind_group_layouts,
                immediate_size: 0,
            });

            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vs_entry),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fs_entry),
                    targets: color_targets,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: Some(depth_write_enabled),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let quads = create_pipeline(
            "quads",
            "vs_quad",
            "fs_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let opaque_quads = create_pipeline(
            "opaque_quads",
            "vs_opaque_quad",
            "fs_opaque_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            true,
            &shader_module,
        );

        let shadows = create_pipeline(
            "shadows",
            "vs_shadow",
            "fs_shadow",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let path_tiles = create_pipeline(
            "path_tiles",
            "vs_path_tile",
            "fs_path_tile",
            &layouts.globals,
            &layouts.path_tiles,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let underlines = create_pipeline(
            "underlines",
            "vs_underline",
            "fs_underline",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let mono_sprites = create_pipeline(
            "mono_sprites",
            "vs_mono_sprite",
            "fs_mono_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let subpixel_sprites = if let Some(subpixel_module) = &subpixel_shader_module {
            let subpixel_blend = wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Src1,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc1,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            };

            Some(create_pipeline(
                "subpixel_sprites",
                "vs_mono_sprite",
                "fs_subpixel_sprite",
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleStrip,
                &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(subpixel_blend),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
                false,
                subpixel_module,
            ))
        } else {
            None
        };

        let poly_sprites = create_pipeline(
            "poly_sprites",
            "vs_poly_sprite",
            "fs_poly_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let surfaces = create_pipeline(
            "surfaces",
            "vs_surface",
            "fs_surface",
            &layouts.globals,
            &layouts.surfaces,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target)],
            false,
            &shader_module,
        );

        let clear_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpui_clear_rect_shader"),
            source: wgpu::ShaderSource::Wgsl(
                "
                @vertex
                fn vs_clear(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
                    let x = select(-1.0, 1.0, (vertex_index & 1u) != 0u);
                    let y = select(-1.0, 1.0, (vertex_index & 2u) != 0u);
                    return vec4<f32>(x, y, 0.0, 1.0);
                }

                @fragment
                fn fs_clear_opaque() -> @location(0) vec4<f32> {
                    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
                }

                @fragment
                fn fs_clear_transparent() -> @location(0) vec4<f32> {
                    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
                }
                "
                .into(),
            ),
        });
        let clear_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("clear_rect_layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let clear_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        };
        let make_clear = |label: &str, entry_point: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&clear_layout),
                vertex: wgpu::VertexState {
                    module: &clear_shader,
                    entry_point: Some("vs_clear"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &clear_shader,
                    entry_point: Some(entry_point),
                    targets: &[Some(clear_target.clone())],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let clear_opaque = make_clear("clear_rect_opaque", "fs_clear_opaque");
        let clear_transparent = make_clear("clear_rect_transparent", "fs_clear_transparent");

        WgpuPipelines {
            quads,
            opaque_quads,
            clear_opaque,
            clear_transparent,
            shadows,
            path_tiles,
            underlines,
            mono_sprites,
            subpixel_sprites,
            poly_sprites,
            surfaces,
            premultiplied_alpha,
            alpha_mode,
            depth_format,
        }
    }
}

impl WgpuRenderer {
    /// Records the new drawable size and reconfigures the surface when one is present.
    /// The size is kept even without GPU resources so that recovery restores it.
    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;

        if width == self.surface_config.width && height == self.surface_config.height {
            return;
        }

        let clamped_width = width.min(self.max_texture_size);
        let clamped_height = height.min(self.max_texture_size);
        if clamped_width != width || clamped_height != height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                width, height, self.max_texture_size, clamped_width, clamped_height
            );
        }
        self.shown = None;
        self.surface_config.width = clamped_width.max(1);
        self.surface_config.height = clamped_height.max(1);

        if let RendererState::Ready { surface, core } = &self.state {
            surface.configure(&core.resources.device, &self.surface_config);
        }
    }

    pub fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.shown = None;
        self.is_bgr = is_bgr;
        if let Some(core) = self.core_mut() {
            core.is_bgr = is_bgr;
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        let new_alpha_mode = if transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };
        if new_alpha_mode == self.surface_config.alpha_mode {
            return;
        }
        self.shown = None;
        self.surface_config.alpha_mode = new_alpha_mode;
        let format = SurfaceFormats::of(&self.surface_config).view;

        let Some(core) = self.core_mut() else {
            return;
        };
        core.rebuild_pipelines(format, new_alpha_mode);

        if let RendererState::Ready { surface, core } = &self.state {
            surface.configure(&core.resources.device, &self.surface_config);
        }
    }

    #[allow(dead_code)]
    pub fn viewport_size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.surface_config.width as i32),
            height: DevicePixels(self.surface_config.height as i32),
        }
    }

    pub fn sprite_atlas(&self) -> &Rc<WgpuAtlas> {
        &self.atlas
    }

    pub fn supports_dual_source_blending(&self) -> bool {
        self.core().is_some_and(|core| core.dual_source_blending)
    }

    /// Returns `None` once GPU resources have been released by `destroy` or a pending
    /// device recovery.
    pub fn gpu_specs(&self) -> Option<GpuSpecs> {
        let adapter_info = &self.core()?.adapter_info;
        Some(GpuSpecs {
            is_software_emulated: adapter_info.device_type == wgpu::DeviceType::Cpu,
            device_name: adapter_info.name.clone(),
            driver_name: adapter_info.driver.clone(),
            driver_info: adapter_info.driver_info.clone(),
        })
    }

    pub fn max_texture_size(&self) -> u32 {
        self.max_texture_size
    }

    /// Whether the surface already shows `scene`, so that drawing it would change nothing.
    pub fn shows(&self, scene: &Scene) -> bool {
        matches!(self.state, RendererState::Ready { .. })
            && !self.needs_redraw
            && self.last_surface_error.is_none()
            && self.device_errors.current_generation() == self.observed_error_generation
            && !self.device_lost()
            && !self.atlas.changed_since_frame()
            && self
                .shown
                .as_ref()
                .is_some_and(|shown| shown.matches(scene))
    }

    pub fn draw(&mut self, scene: &Scene) -> bool {
        let mut shown = self.shown.take().unwrap_or_default();
        #[cfg(target_family = "wasm")]
        if self.device_lost() {
            if matches!(self.state, RendererState::Ready { .. }) {
                log::error!(
                    "Browser graphics context was lost; rendering has stopped. Reload the page to recover."
                );
                self.unconfigure_surface();
            }
            return false;
        }

        // Bail out early if the surface has been unconfigured (e.g. during
        // Android background/rotation transitions).  Attempting to acquire
        // a texture from an unconfigured surface can block indefinitely on
        // some drivers (Adreno).
        let RendererState::Ready { surface, core } = &mut self.state else {
            return false;
        };

        if let Some(error) = self.last_surface_error.take().or_else(|| {
            self.device_errors
                .observe_error(&mut self.observed_error_generation)
        }) {
            self.failed_frame_count += 1;
            log::error!(
                "GPU error during frame (failure {} of 10): {error}",
                self.failed_frame_count
            );

            // TBD. Does retrying more actually help?
            if self.failed_frame_count > 10 {
                panic!("Too many consecutive GPU errors. Last error: {error}");
            } else if self.failed_frame_count > 5 {
                self.atlas.clear();
                self.needs_redraw = true;
                self.failed_frame_count = 0;
                return false;
            }
        } else {
            self.failed_frame_count = 0;
        }

        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                // Textures must be destroyed before the surface can be reconfigured.
                drop(frame);
                surface.configure(&core.resources.device, &self.surface_config);
                return false;
            }
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                surface.configure(&core.resources.device, &self.surface_config);
                return false;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return false;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                self.last_surface_error = Some("Surface texture validation error".to_string());
                return false;
            }
        };

        // The acquired texture is the authority on frame dimensions; the surface
        // configuration is only a request.
        let size = Size {
            width: DevicePixels(frame.texture.width() as i32),
            height: DevicePixels(frame.texture.height() as i32),
        };
        let frame_view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(SurfaceFormats::of(&self.surface_config).view),
            ..Default::default()
        });
        if let Err(error) =
            core.render_frame(scene, &frame_view, size, wgpu::Color::TRANSPARENT, None)
        {
            log::error!("{error:#}");
            return false;
        }

        core.resources.queue.present(frame);
        #[cfg(not(target_family = "wasm"))]
        if core.atlas.take_dropped_textures() {
            core.atlas.schedule_reclaim_poll();
        }
        if shown.record(scene) {
            self.shown = Some(shown);
        }
        true
    }
}

impl WgpuRendererCore {
    fn new(
        context: &WgpuContext,
        atlas: Rc<WgpuAtlas>,
        target_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) -> Self {
        let device = Arc::clone(&context.device);
        let queue = Arc::clone(&context.queue);
        let rendering_params = RenderingParameters::new();
        let uses_texture_instance_data = context.uses_texture_instance_data();
        let dual_source_blending = context.supports_dual_source_blending();
        let bind_group_layouts =
            Self::create_bind_group_layouts(&device, uses_texture_instance_data);
        let pipelines = Self::create_pipelines(
            &device,
            &bind_group_layouts,
            target_format,
            alpha_mode,
            DEPTH16_FORMAT,
            dual_source_blending,
            uses_texture_instance_data,
        );
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atlas_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform_alignment = device.limits().min_uniform_buffer_offset_alignment as u64;
        let globals_size = std::mem::size_of::<GlobalParams>() as u64;
        let gamma_size = std::mem::size_of::<GammaParams>() as u64;
        let gamma_offset = globals_size.next_multiple_of(uniform_alignment);
        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals_buffer"),
            size: gamma_offset + gamma_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (
            instance_data,
            instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
        ) = if uses_texture_instance_data {
            let max_texture_dimension = device.limits().max_texture_dimension_2d;
            let max_instance_data_size = (u64::from(max_texture_dimension).pow(2)
                * INSTANCE_TEXTURE_TEXEL_SIZE)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            let initial_capacity = INITIAL_INSTANCE_DATA_CAPACITY.min(max_instance_data_size);
            let (instance_data, capacity) =
                Self::create_instance_texture(&device, initial_capacity, max_texture_dimension);
            (
                instance_data,
                capacity,
                max_instance_data_size,
                INSTANCE_TEXTURE_TEXEL_SIZE,
            )
        } else {
            let max_buffer_size = device
                .limits()
                .max_buffer_size
                .min(device.limits().max_storage_buffer_binding_size)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            let initial_capacity = INITIAL_INSTANCE_DATA_CAPACITY.min(max_buffer_size);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instance_buffer"),
                size: initial_capacity,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (
                InstanceData::Storage(buffer),
                initial_capacity,
                max_buffer_size,
                device.limits().min_storage_buffer_offset_alignment as u64,
            )
        };
        let globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals_bind_group"),
            layout: &bind_group_layouts.globals,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: 0,
                        size: NonZeroU64::new(globals_size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: gamma_offset,
                        size: NonZeroU64::new(gamma_size),
                    }),
                },
            ],
        });
        let max_texture_size = device.limits().max_texture_dimension_2d;

        Self {
            custom: Default::default(),
            resources: WgpuResources {
                device,
                queue,
                pipelines,
                bind_group_layouts,
                atlas_sampler,
                atlas_texture_bind_groups: FxHashMap::default(),
                globals_buffer,
                globals_bind_group,
                instance_data,
            },
            atlas,
            gamma_offset,
            instance_data_capacity,
            min_instance_data_capacity: instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
            low_instance_usage_frames: 0,
            peak_low_instance_bytes: 0,
            #[cfg(test)]
            instance_data_reallocations: 0,
            uses_texture_instance_data,
            rendering_params,
            is_bgr: false,
            dual_source_blending,
            transient_attachments: context.supports_transient_attachments(),
            adapter_info: context.adapter.get_info(),
            depth_texture: None,
            target_format,
            max_texture_size,
            group_targets: GroupTargetPool::new(),
            path_scratch: PathScratch::default(),
        }
    }

    fn resources(&self) -> &WgpuResources {
        &self.resources
    }

    fn rebuild_pipelines(
        &mut self,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) {
        self.rebuild_pipelines_with_depth(
            surface_format,
            alpha_mode,
            self.resources.pipelines.depth_format,
        );
    }

    fn rebuild_pipelines_with_depth(
        &mut self,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
        depth_format: wgpu::TextureFormat,
    ) {
        self.target_format = surface_format;
        self.resources.pipelines = Self::create_pipelines(
            &self.resources.device,
            &self.resources.bind_group_layouts,
            surface_format,
            alpha_mode,
            depth_format,
            self.dual_source_blending,
            self.uses_texture_instance_data,
        );
    }

    fn use_depth_format(&mut self, depth_format: wgpu::TextureFormat) {
        if self.resources.pipelines.depth_format == depth_format {
            return;
        }
        let surface_format = self.target_format;
        let alpha_mode = self.resources.pipelines.alpha_mode;
        self.rebuild_pipelines_with_depth(surface_format, alpha_mode, depth_format);
    }

    fn resources_mut(&mut self) -> &mut WgpuResources {
        &mut self.resources
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        target_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
        queries: Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<()> {
        self.render_frame_damaged(scene, target_view, size, clear_color, None, queries)
    }

    fn render_frame_damaged(
        &mut self,
        scene: &Scene,
        target_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
        damage: Option<gpui::Bounds<DevicePixels>>,
        queries: Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<()> {
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.max_texture_size
                && size.height.0 as u32 <= self.max_texture_size,
            "render target size {size:?} exceeds maximum texture dimension {}",
            self.max_texture_size
        );

        self.atlas.before_frame();

        let gamma_params = GammaParams {
            gamma_ratios: self.rendering_params.gamma_ratios,
            grayscale_enhanced_contrast: self.rendering_params.grayscale_enhanced_contrast,
            subpixel_enhanced_contrast: self.rendering_params.subpixel_enhanced_contrast,
            is_bgr: self.is_bgr as u32,
            _pad: 0,
        };
        self.resources.queue.write_buffer(
            &self.resources.globals_buffer,
            self.gamma_offset,
            bytemuck::bytes_of(&gamma_params),
        );

        self.record_frame_damaged(scene, target_view, size, clear_color, damage, queries)
            .inspect_err(|_| {
                // Queue writes are staged before encoding; flush them even if the frame fails.
                self.resources.queue.submit(std::iter::empty());
            })
    }

    fn record_frame_damaged(
        &mut self,
        scene: &Scene,
        frame_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
        damage: Option<gpui::Bounds<DevicePixels>>,
        queries: Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<()> {
        self.group_targets.prepare(
            &self.resources.device,
            self.target_format,
            self.max_texture_size,
            scene.composite_groups(),
        )?;
        let recorded = self.record_prepared_frame_damaged(
            scene,
            frame_view,
            size,
            clear_color,
            damage,
            queries,
        );
        match recorded {
            Ok(submission) => {
                self.group_targets.note_submission(submission);
                self.group_targets.retire_submitted(&self.resources.queue);
                Ok(())
            }
            Err(error) => {
                self.group_targets.release_unsubmitted();
                Err(error)
            }
        }
    }

    fn record_prepared_frame_damaged(
        &mut self,
        scene: &Scene,
        frame_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
        damage: Option<gpui::Bounds<DevicePixels>>,
        mut queries: Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<Option<wgpu::SubmissionIndex>> {
        let depth_scale = quad_depth_scale(scene.quads.len());
        let depth_format = scene_depth_format(scene, depth_scale);
        self.use_depth_format(depth_format);
        let mut instance_offset = 0;
        let instance_bindings = self
            .write_instances(scene, &mut instance_offset)
            .with_context(|| {
                format!(
                    "scene too large: {} paths, {} shadows, {} quads, {} underlines, {} monochrome sprites, {} subpixel sprites, {} polychrome sprites",
                    scene.paths.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.subpixel_sprites.len(),
                    scene.polychrome_sprites.len(),
                )
            })?;
        let globals = GlobalParams {
            viewport_size: [size.width.0 as f32, size.height.0 as f32],
            path_paint_base: instance_bindings.path_tiles.paint_base,
            path_curve_base: instance_bindings.path_tiles.curve_base,
            depth_scale,
            quad_count: scene.quads.len() as u32,
            premultiplied_alpha: self.resources().pipelines.premultiplied_alpha as u32,
            pad: 0,
        };
        self.resources().queue.write_buffer(
            &self.resources().globals_buffer,
            0,
            bytemuck::bytes_of(&globals),
        );
        self.prepare_texture_bind_groups(scene);
        self.ensure_depth_texture(size, depth_format);
        let depth_view = &self
            .depth_texture
            .as_ref()
            .context("depth texture missing")?
            .view;
        // Quads are written first, so their instance indices are their
        // indices in `scene.quads` on both transports, which the quad depths
        // rely on.
        debug_assert_eq!(instance_bindings.quads.first_instance, 0);

        let mut encoder =
            self.resources()
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("main_encoder"),
                });

        let scissor = damage
            .and_then(|rect| clamp_wgpu_scissor(rect, size))
            .filter(|&(x, y, w, h)| {
                x > 0 || y > 0 || w < size.width.0 as u32 || h < size.height.0 as u32
            });
        let damage_rect = scissor.map(DamageRect::from_scissor);

        {
            let color_load = if scissor.is_some() {
                wgpu::LoadOp::Load
            } else {
                wgpu::LoadOp::Clear(clear_color)
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_pass"),
                timestamp_writes: queries
                    .as_deref_mut()
                    .and_then(|queries| queries.timestamp_writes()),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: color_load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            if let Some(queries) = queries.as_deref_mut() {
                queries.pass_began(&mut pass);
            }
            if let Some((x, y, w, h)) = scissor {
                pass.set_scissor_rect(x, y, w, h);
                let pipeline = if clear_color.a >= 1.0 {
                    &self.resources().pipelines.clear_opaque
                } else {
                    &self.resources().pipelines.clear_transparent
                };
                pass.set_pipeline(pipeline);
                pass.draw(0..4, 0..1);
            }
            pass.set_bind_group(0, &self.resources().globals_bind_group, &[]);

            let quad_count = scene.quads.len();
            if quad_count > 0 {
                let mut bound_opaque = false;
                let mut emit_opaque_run = |run: Range<usize>| {
                    if !bound_opaque {
                        pass.set_pipeline(&self.resources().pipelines.opaque_quads);
                        pass.set_bind_group(1, instance_bindings.quads.bind_group.as_ref(), &[]);
                        bound_opaque = true;
                    }
                    let range = instance_range(run);
                    pass.draw(
                        0..4,
                        instance_bindings.quads.first_instance + range.start
                            ..instance_bindings.quads.first_instance + range.end,
                    );
                };
                if let Some(rect) = damage_rect {
                    let mut run_start: Option<usize> = None;
                    for instance_id in 0..quad_count {
                        // `vs_opaque_quad` indexes quads in reverse order for front-to-back early-Z.
                        let quad = &scene.quads[quad_count - 1 - instance_id];
                        if rect.intersects_clipped(quad.bounds, &quad.content_mask) {
                            run_start.get_or_insert(instance_id);
                        } else if let Some(start) = run_start.take() {
                            emit_opaque_run(start..instance_id);
                        }
                    }
                    if let Some(start) = run_start {
                        emit_opaque_run(start..quad_count);
                    }
                } else {
                    emit_opaque_run(0..quad_count);
                }
            }

            let viewport_width = size.width.0 as f32;
            let viewport_height = size.height.0 as f32;
            let mut quad_cursor: u32 = 0;
            let mut path_tile_cursor = 0;
            let mut last_depth: Option<(f32, f32)> = None;
            for batch in scene.batches() {
                // Quad shaders assign each quad its own depth.
                // In every other batch type, the depth is fixed to the position of the quad cursor.
                let (minimum_depth, maximum_depth) = if matches!(&batch, PrimitiveBatch::Quads(_)) {
                    (0.0, 1.0)
                } else {
                    let depth = quad_depth(quad_cursor, depth_scale);
                    (depth, depth)
                };
                if last_depth != Some((minimum_depth, maximum_depth)) {
                    pass.set_viewport(
                        0.0,
                        0.0,
                        viewport_width,
                        viewport_height,
                        minimum_depth,
                        maximum_depth,
                    );
                    last_depth = Some((minimum_depth, maximum_depth));
                }

                match batch {
                    PrimitiveBatch::Quads(range) => {
                        quad_cursor += range.len() as u32;
                        self.draw_instances_visible(
                            &instance_bindings.quads,
                            &self.resources().pipelines.quads,
                            &scene.quads,
                            range,
                            damage_rect,
                            |quad| {
                                damage_intersects_clipped(
                                    damage_rect,
                                    quad.bounds,
                                    &quad.content_mask,
                                )
                            },
                            &mut pass,
                        );
                    }
                    PrimitiveBatch::Shadows(range) => self.draw_instances_visible(
                        &instance_bindings.shadows,
                        &self.resources().pipelines.shadows,
                        &scene.shadows,
                        range,
                        damage_rect,
                        |shadow| {
                            damage_intersects_clipped(
                                damage_rect,
                                shadow.bounds,
                                &shadow.content_mask,
                            )
                        },
                        &mut pass,
                    ),
                    PrimitiveBatch::Paths(range) => {
                        let tiles_start = path_tile_cursor;
                        path_tile_cursor += scene.paths[range.clone()]
                            .iter()
                            .map(PaintedPath::tile_count)
                            .sum::<usize>();
                        let mut bound = false;
                        for_each_visible_path_tile_run(
                            &scene.paths[range],
                            tiles_start,
                            damage_rect,
                            |run| {
                                if !bound {
                                    pass.set_pipeline(&self.resources().pipelines.path_tiles);
                                    pass.set_bind_group(
                                        1,
                                        instance_bindings.path_tiles.tiles.bind_group.as_ref(),
                                        &[],
                                    );
                                    bound = true;
                                }
                                let range = instance_range(run);
                                pass.draw(
                                    0..4,
                                    instance_bindings.path_tiles.tiles.first_instance + range.start
                                        ..instance_bindings.path_tiles.tiles.first_instance
                                            + range.end,
                                );
                            },
                        );
                    }
                    PrimitiveBatch::Underlines(range) => self.draw_instances_visible(
                        &instance_bindings.underlines,
                        &self.resources().pipelines.underlines,
                        &scene.underlines,
                        range,
                        damage_rect,
                        |underline| {
                            damage_intersects_clipped(
                                damage_rect,
                                underline.bounds,
                                &underline.content_mask,
                            )
                        },
                        &mut pass,
                    ),
                    PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                        self.draw_sprites_visible(
                            &instance_bindings.monochrome_sprites,
                            texture_id,
                            &self.resources().pipelines.mono_sprites,
                            &scene.monochrome_sprites,
                            range,
                            damage_rect,
                            |sprite| {
                                damage_intersects_clipped(
                                    damage_rect,
                                    sprite.transformation.transform_bounds(sprite.bounds),
                                    &sprite.content_mask,
                                )
                            },
                            &mut pass,
                        )?;
                    }
                    PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                        let resources = self.resources();
                        self.draw_sprites_visible(
                            &instance_bindings.subpixel_sprites,
                            texture_id,
                            resources
                                .pipelines
                                .subpixel_sprites
                                .as_ref()
                                .unwrap_or(&resources.pipelines.mono_sprites),
                            &scene.subpixel_sprites,
                            range,
                            damage_rect,
                            |sprite| {
                                damage_intersects_clipped(
                                    damage_rect,
                                    sprite.transformation.transform_bounds(sprite.bounds),
                                    &sprite.content_mask,
                                )
                            },
                            &mut pass,
                        )?;
                    }
                    PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                        self.draw_sprites_visible(
                            &instance_bindings.polychrome_sprites,
                            texture_id,
                            &self.resources().pipelines.poly_sprites,
                            &scene.polychrome_sprites,
                            range,
                            damage_rect,
                            |sprite| {
                                damage_intersects_clipped(
                                    damage_rect,
                                    sprite.bounds,
                                    &sprite.content_mask,
                                )
                            },
                            &mut pass,
                        )?;
                    }
                    PrimitiveBatch::Customs(range) => {
                        custom::draw(
                            &scene.customs[range],
                            &mut pass,
                            size,
                            minimum_depth,
                            scissor,
                        );
                        pass.set_bind_group(0, &self.resources().globals_bind_group, &[]);
                        if let Some((x, y, w, h)) = scissor {
                            pass.set_scissor_rect(x, y, w, h);
                        }
                        last_depth = None;
                    }
                    // Surfaces are macOS-only for video playback and are not
                    // implemented by the WGPU renderer.
                    PrimitiveBatch::Surfaces(_surfaces) => {}
                    // Native views are only composited by the Metal renderer.
                    PrimitiveBatch::NativeViews(_) => {}
                }
            }
            if let Some(queries) = queries {
                queries.pass_ending(&mut pass);
            }
        }

        Ok(self
            .resources()
            .queue
            .submit(std::iter::once(encoder.finish())))
    }

    fn ensure_depth_texture(&mut self, size: Size<DevicePixels>, format: wgpu::TextureFormat) {
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;
        if let Some(depth_texture) = &self.depth_texture
            && depth_texture.texture.width() == width
            && depth_texture.texture.height() == height
            && depth_texture.texture.format() == format
        {
            return;
        }
        self.depth_texture = None;
        let usage = if self.transient_attachments {
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TRANSIENT_ATTACHMENT
        } else {
            wgpu::TextureUsages::RENDER_ATTACHMENT
        };
        let texture = self
            .resources()
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("depth_texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.depth_texture = Some(DepthTexture { texture, view });
    }

    fn write_instances(
        &mut self,
        scene: &Scene,
        instance_offset: &mut u64,
    ) -> Result<InstanceBindings> {
        let mut path_scratch = std::mem::take(&mut self.path_scratch);
        path_scratch.prepare(&scene.paths);
        path_scratch.record_frame_usage();
        let result = self.write_instances_with_paths(scene, &path_scratch, instance_offset);
        path_scratch.finish_frame();
        self.path_scratch = path_scratch;
        result
    }

    fn write_instances_with_paths(
        &mut self,
        scene: &Scene,
        path_scratch: &PathScratch,
        instance_offset: &mut u64,
    ) -> Result<InstanceBindings> {
        self.prepare_instance_data_for_frame(scene, path_scratch)?;
        Ok(InstanceBindings {
            quads: self.write_instance_binding(
                "quads_bind_group",
                instance_offset,
                &scene.quads,
            )?,
            shadows: self.write_instance_binding(
                "shadows_bind_group",
                instance_offset,
                &scene.shadows,
            )?,
            path_tiles: self.write_path_tiles(path_scratch, instance_offset)?,
            underlines: self.write_instance_binding(
                "underlines_bind_group",
                instance_offset,
                &scene.underlines,
            )?,
            monochrome_sprites: self.write_instance_binding(
                "monochrome_sprites_bind_group",
                instance_offset,
                &scene.monochrome_sprites,
            )?,
            subpixel_sprites: self.write_instance_binding(
                "subpixel_sprites_bind_group",
                instance_offset,
                &scene.subpixel_sprites,
            )?,
            polychrome_sprites: self.write_instance_binding(
                "polychrome_sprites_bind_group",
                instance_offset,
                &scene.polychrome_sprites,
            )?,
        })
    }

    fn create_texture_bind_group(
        &self,
        label: &str,
        texture_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let resources = self.resources();
        resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.bind_group_layouts.texture,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&resources.atlas_sampler),
                    },
                ],
            })
    }

    fn prepare_texture_bind_groups(&mut self, scene: &Scene) {
        let mut texture_ids = SmallVec::<[AtlasTextureId; 8]>::new();
        for batch in scene.batches() {
            let texture_id = match batch {
                PrimitiveBatch::MonochromeSprites { texture_id, .. }
                | PrimitiveBatch::SubpixelSprites { texture_id, .. }
                | PrimitiveBatch::PolychromeSprites { texture_id, .. } => texture_id,
                _ => continue,
            };
            if !texture_ids.contains(&texture_id) {
                texture_ids.push(texture_id);
            }
        }

        self.resources_mut()
            .atlas_texture_bind_groups
            .retain(|texture_id, _| texture_ids.contains(texture_id));

        for texture_id in texture_ids {
            let Some(texture_info) = self.atlas.get_texture_info(texture_id) else {
                self.resources_mut()
                    .atlas_texture_bind_groups
                    .remove(&texture_id);
                continue;
            };
            let is_current = self
                .resources()
                .atlas_texture_bind_groups
                .get(&texture_id)
                .is_some_and(|cached| cached.texture_generation == texture_info.generation);
            if is_current {
                continue;
            }

            let bind_group =
                self.create_texture_bind_group("atlas_texture_bind_group", &texture_info.view);
            self.resources_mut().atlas_texture_bind_groups.insert(
                texture_id,
                CachedTextureBindGroup {
                    texture_generation: texture_info.generation,
                    bind_group,
                },
            );
        }
    }

    fn draw_instances_visible<T>(
        &self,
        instances: &InstanceBinding,
        pipeline: &wgpu::RenderPipeline,
        items: &[T],
        range: Range<usize>,
        damage: Option<DamageRect>,
        is_visible: impl FnMut(&T) -> bool,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        let mut bound = false;
        for_each_visible_run(items, range, damage, is_visible, |run| {
            if !bound {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(1, instances.bind_group.as_ref(), &[]);
                bound = true;
            }
            let range = instance_range(run);
            pass.draw(
                0..4,
                instances.first_instance + range.start..instances.first_instance + range.end,
            );
        });
    }

    fn draw_sprites_visible<T>(
        &self,
        sprite_instances: &InstanceBinding,
        texture_id: AtlasTextureId,
        pipeline: &wgpu::RenderPipeline,
        items: &[T],
        range: Range<usize>,
        damage: Option<DamageRect>,
        is_visible: impl FnMut(&T) -> bool,
        pass: &mut wgpu::RenderPass<'_>,
    ) -> Result<()> {
        let resources = self.resources();
        // The atlas has released this texture; the batch belongs to a stale
        // paint that will be replaced once its view re-renders.
        let Some(texture) = resources.atlas_texture_bind_groups.get(&texture_id) else {
            return Ok(());
        };
        let mut bound = false;
        for_each_visible_run(items, range, damage, is_visible, |run| {
            if !bound {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(1, sprite_instances.bind_group.as_ref(), &[]);
                pass.set_bind_group(2, &texture.bind_group, &[]);
                bound = true;
            }
            let range = instance_range(run);
            pass.draw(
                0..4,
                sprite_instances.first_instance + range.start
                    ..sprite_instances.first_instance + range.end,
            );
        });
        Ok(())
    }

    unsafe fn instance_bytes<T>(instances: &[T]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                instances.as_ptr() as *const u8,
                std::mem::size_of_val(instances),
            )
        }
    }

    /// The alignment of an allocation of `byte_len` bytes of `stride`-sized
    /// records, and the bytes it takes up from that aligned offset.
    fn instance_allocation_layout(&self, stride: u64, byte_len: u64) -> (u64, u64) {
        // wgpu rejects zero-sized bindings, including empty arrays in a bound path group.
        let size = byte_len.max(16);
        if self.uses_texture_instance_data {
            // The texture transport has no binding offset: the shader indexes
            // the instance texture absolutely, so each allocation must start on
            // a whole instance (a stride multiple) and a whole texel, and must
            // end on a texel boundary so the zero padding of its final partial
            // texel cannot overlap the next allocation.
            (
                least_common_multiple(self.instance_data_alignment, stride),
                size.next_multiple_of(INSTANCE_TEXTURE_TEXEL_SIZE),
            )
        } else {
            (self.instance_data_alignment.max(1), size)
        }
    }

    fn advance_instance_offset<T>(&self, offset: u64, instances: &[T]) -> Option<u64> {
        let stride = (std::mem::size_of::<T>() as u64).max(1);
        let byte_len = std::mem::size_of_val(instances) as u64;
        let (alignment, allocation_size) = self.instance_allocation_layout(stride, byte_len);
        offset
            .checked_next_multiple_of(alignment)?
            .checked_add(allocation_size)
    }

    fn advance_primitive_offset<T>(&self, offset: u64, instances: &[T]) -> Option<u64> {
        if instances.is_empty() {
            return Some(offset);
        }
        self.advance_instance_offset(offset, instances)
    }

    fn advance_path_offset(&self, offset: u64, paths: &PathScratch) -> Option<u64> {
        if paths.tiles.is_empty() {
            return Some(offset);
        }
        let offset = self.advance_instance_offset(offset, &paths.paints)?;
        let offset = self.advance_instance_offset(offset, &paths.curves)?;
        self.advance_instance_offset(offset, &paths.tiles)
    }

    fn frame_instance_data_bytes(&self, scene: &Scene, path_scratch: &PathScratch) -> Option<u64> {
        let offset = self.advance_primitive_offset(0, &scene.quads)?;
        let offset = self.advance_primitive_offset(offset, &scene.shadows)?;
        let offset = self.advance_path_offset(offset, path_scratch)?;
        let offset = self.advance_primitive_offset(offset, &scene.underlines)?;
        let offset = self.advance_primitive_offset(offset, &scene.monochrome_sprites)?;
        let offset = self.advance_primitive_offset(offset, &scene.subpixel_sprites)?;
        self.advance_primitive_offset(offset, &scene.polychrome_sprites)
    }

    fn prepare_instance_data_for_frame(
        &mut self,
        scene: &Scene,
        path_scratch: &PathScratch,
    ) -> Result<()> {
        let Some(required_bytes) = self.frame_instance_data_bytes(scene, path_scratch) else {
            self.low_instance_usage_frames = 0;
            self.peak_low_instance_bytes = 0;
            return Ok(());
        };

        if required_bytes > self.instance_data_capacity {
            self.low_instance_usage_frames = 0;
            self.peak_low_instance_bytes = 0;
            if self.instance_data_capacity < self.max_instance_data_size {
                let target = required_bytes.min(self.max_instance_data_size);
                self.grow_instance_data(target)?;
            }
            return Ok(());
        }

        if self.instance_data_capacity > self.min_instance_data_capacity
            && required_bytes <= self.instance_data_capacity / INSTANCE_DATA_SHRINK_DIVISOR
        {
            self.peak_low_instance_bytes = self.peak_low_instance_bytes.max(required_bytes);
            self.low_instance_usage_frames += 1;
            if self.low_instance_usage_frames >= INSTANCE_DATA_SHRINK_FRAMES {
                let target = self
                    .peak_low_instance_bytes
                    .saturating_mul(2)
                    .checked_next_power_of_two()
                    .unwrap_or(self.max_instance_data_size)
                    .clamp(self.min_instance_data_capacity, self.max_instance_data_size);
                self.low_instance_usage_frames = 0;
                self.peak_low_instance_bytes = 0;
                let resulting_capacity = if self.uses_texture_instance_data {
                    let max_dim = self.resources.device.limits().max_texture_dimension_2d;
                    Self::instance_texture_dimensions(target, max_dim).2
                } else {
                    target
                };
                if resulting_capacity < self.instance_data_capacity {
                    log::debug!(
                        "instance data shrunk from {} to {resulting_capacity}",
                        self.instance_data_capacity
                    );
                    self.reallocate_instance_data(target);
                }
            }
        } else {
            self.low_instance_usage_frames = 0;
            self.peak_low_instance_bytes = 0;
        }
        Ok(())
    }

    fn write_instance_data<T>(
        &mut self,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceAllocation> {
        let data = unsafe { Self::instance_bytes(instances) };
        let stride = (std::mem::size_of::<T>() as u64).max(1);
        let (alignment, allocation_size) =
            self.instance_allocation_layout(stride, data.len() as u64);
        let mut offset = (*instance_offset).next_multiple_of(alignment);
        if offset + allocation_size > self.instance_data_capacity {
            self.grow_instance_data(allocation_size)?;
            offset = 0;
        }
        *instance_offset = offset + allocation_size;

        let first_instance = if self.uses_texture_instance_data {
            u32::try_from(offset / stride).context("instance index exceeds u32 range")?
        } else {
            0
        };

        let resources = self.resources();
        if !data.is_empty() {
            match &resources.instance_data {
                InstanceData::Storage(buffer) => resources.queue.write_buffer(buffer, offset, data),
                InstanceData::Texture { .. } => {
                    Self::write_instance_texture(resources, offset, data)
                }
            }
        }
        Ok(InstanceAllocation {
            offset,
            size: (data.len() as u64).max(16),
            first_instance,
        })
    }

    fn instance_binding_resource(
        &self,
        allocation: &InstanceAllocation,
    ) -> wgpu::BindingResource<'_> {
        match &self.resources().instance_data {
            InstanceData::Storage(buffer) => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: allocation.offset,
                size: NonZeroU64::new(allocation.size),
            }),
            InstanceData::Texture { view, .. } => wgpu::BindingResource::TextureView(view),
        }
    }

    fn write_instance_binding<T>(
        &mut self,
        label: &str,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceBinding> {
        if instances.is_empty() {
            return Ok(InstanceBinding::default());
        }
        let allocation = self.write_instance_data(instance_offset, instances)?;
        let resources = self.resources();
        let bind_group = resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.bind_group_layouts.instances,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.instance_binding_resource(&allocation),
                }],
            });
        Ok(InstanceBinding {
            bind_group: Some(bind_group),
            first_instance: allocation.first_instance,
        })
    }

    fn write_path_tiles(
        &mut self,
        path_scratch: &PathScratch,
        instance_offset: &mut u64,
    ) -> Result<PathTileBinding> {
        if path_scratch.tiles.is_empty() {
            return Ok(PathTileBinding::default());
        }
        // All three arrays are bound together, so they must not be split by a
        // grow partway through.
        let end_offset = self
            .advance_path_offset(*instance_offset, path_scratch)
            .context("path tile instance data size overflowed")?;
        if end_offset > self.instance_data_capacity {
            let from_zero = self
                .advance_path_offset(0, path_scratch)
                .context("path tile instance data size overflowed")?;
            self.grow_instance_data(from_zero)?;
            *instance_offset = 0;
        }

        let paints = self.write_instance_data(instance_offset, &path_scratch.paints)?;
        let curves = self.write_instance_data(instance_offset, &path_scratch.curves)?;
        let tiles = self.write_instance_data(instance_offset, &path_scratch.tiles)?;

        let resources = self.resources();
        let bind_group = if self.uses_texture_instance_data {
            resources
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("path_tiles_bind_group"),
                    layout: &resources.bind_group_layouts.path_tiles,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.instance_binding_resource(&tiles),
                    }],
                })
        } else {
            resources
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("path_tiles_bind_group"),
                    layout: &resources.bind_group_layouts.path_tiles,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.instance_binding_resource(&tiles),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.instance_binding_resource(&curves),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.instance_binding_resource(&paints),
                        },
                    ],
                })
        };
        Ok(PathTileBinding {
            tiles: InstanceBinding {
                bind_group: Some(bind_group),
                first_instance: tiles.first_instance,
            },
            paint_base: paints.first_instance,
            curve_base: curves.first_instance,
        })
    }

    fn write_instance_texture(resources: &WgpuResources, offset: u64, data: &[u8]) {
        let InstanceData::Texture {
            texture,
            width,
            height,
            ..
        } = &resources.instance_data
        else {
            return;
        };
        let mut byte_offset = 0usize;
        let mut texel_offset = offset / INSTANCE_TEXTURE_TEXEL_SIZE;
        while byte_offset < data.len() {
            let x = (texel_offset % u64::from(*width)) as u32;
            let y = (texel_offset / u64::from(*width)) as u32;
            if y >= *height {
                // The capacity check in write_instance_binding should make this
                // unreachable. Truncating silently would leave stale bytes in the
                // texture and draw garbage for the remaining instances.
                debug_assert!(
                    false,
                    "instance texture write out of bounds: row {y} >= height {}",
                    *height
                );
                log::error!(
                    "instance texture write out of bounds; dropping {} bytes of instance data",
                    data.len() - byte_offset
                );
                return;
            }
            let available_texels = u64::from(*width - x);
            let remaining_bytes = data.len() - byte_offset;
            let complete_texels = remaining_bytes as u64 / INSTANCE_TEXTURE_TEXEL_SIZE;
            let texels = complete_texels.min(available_texels);
            if texels > 0 {
                let byte_count = (texels * INSTANCE_TEXTURE_TEXEL_SIZE) as usize;
                resources.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &data[byte_offset..byte_offset + byte_count],
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(byte_count as u32),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width: texels as u32,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
                byte_offset += byte_count;
                texel_offset += texels;
                continue;
            }

            let mut final_texel = [0; INSTANCE_TEXTURE_TEXEL_SIZE as usize];
            final_texel[..remaining_bytes].copy_from_slice(&data[byte_offset..]);
            resources.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &final_texel,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(INSTANCE_TEXTURE_TEXEL_SIZE as u32),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            break;
        }
    }

    fn reallocate_instance_data(&mut self, capacity: u64) {
        #[cfg(test)]
        {
            self.instance_data_reallocations = self.instance_data_reallocations.saturating_add(1);
        }
        let uses_texture_instance_data = self.uses_texture_instance_data;
        let resources = self.resources_mut();
        if uses_texture_instance_data {
            let max_texture_dimension = resources.device.limits().max_texture_dimension_2d;
            let (instance_data, actual_capacity) =
                Self::create_instance_texture(&resources.device, capacity, max_texture_dimension);
            resources.instance_data = instance_data;
            self.instance_data_capacity = actual_capacity;
        } else {
            resources.instance_data =
                InstanceData::Storage(resources.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instance_buffer"),
                    size: capacity,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            self.instance_data_capacity = capacity;
        }
    }

    fn grow_instance_data(&mut self, required: u64) -> Result<()> {
        let next_pow2 = required
            .checked_next_power_of_two()
            .unwrap_or(self.max_instance_data_size);
        let capacity = self
            .instance_data_capacity
            .saturating_mul(2)
            .max(next_pow2)
            .min(self.max_instance_data_size);
        anyhow::ensure!(
            capacity >= required,
            "instance data needs {required} bytes, above the maximum of {}",
            self.max_instance_data_size
        );
        anyhow::ensure!(
            capacity > self.instance_data_capacity,
            "frame instance data exceeds the {}-byte maximum",
            self.max_instance_data_size
        );
        log::debug!(
            "instance data grown from {} to {capacity}",
            self.instance_data_capacity
        );
        // Bind groups created earlier in the frame keep the previous buffer or
        // texture alive, so allocations written before the grow remain valid;
        // only subsequent writes land in the new allocation.
        self.reallocate_instance_data(capacity);
        Ok(())
    }

    fn release_surface_attachments(&mut self) {
        self.depth_texture = None;
        self.group_targets.release_unused(&self.resources.device);
        self.path_scratch.release();
    }
}

impl WgpuRenderer {
    /// Mark the surface as unconfigured so rendering is skipped until a new
    /// surface is provided via [`replace_surface`](Self::replace_surface).
    ///
    /// This does **not** drop the renderer — the device, queue, atlas, and
    /// pipelines stay alive.  Use this when the native window is destroyed
    /// (e.g. Android `TerminateWindow`) but you intend to re-create the
    /// surface later without losing cached atlas textures.
    pub fn unconfigure_surface(&mut self) {
        self.shown = None;
        self.state = match std::mem::replace(&mut self.state, RendererState::Released) {
            RendererState::Ready { mut core, surface } => {
                drop(surface);
                core.release_surface_attachments();
                RendererState::Unconfigured { core }
            }
            state @ (RendererState::Unconfigured { .. } | RendererState::Released) => state,
        };
    }

    /// Replace the wgpu surface with a new one (e.g. after Android destroys
    /// and recreates the native window).  Keeps the device, queue, atlas, and
    /// all pipelines intact so cached `AtlasTextureId`s remain valid.
    ///
    /// The `instance` **must** be the same [`wgpu::Instance`] that was used to
    /// create the adapter and device (i.e. from the [`WgpuContext`]).  Using a
    /// different instance will cause a "Device does not exist" panic because
    /// the wgpu device is bound to its originating instance.
    #[cfg(not(target_family = "wasm"))]
    pub fn replace_surface<W: HasWindowHandle>(
        &mut self,
        window: &W,
        config: WgpuSurfaceConfig,
        instance: &wgpu::Instance,
    ) -> anyhow::Result<()> {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let surface = create_surface(instance, window_handle.as_raw())?;

        let width = (config.size.width.0 as u32).max(1);
        let height = (config.size.height.0 as u32).max(1);

        let alpha_mode = if config.transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };
        let alpha_mode_changed = alpha_mode != self.surface_config.alpha_mode;

        self.shown = None;
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface_config.alpha_mode = alpha_mode;
        if let Some(mode) = config.preferred_present_mode {
            self.surface_config.present_mode = mode;
        }

        let mut core = match std::mem::replace(&mut self.state, RendererState::Released) {
            RendererState::Ready {
                core,
                surface: old_surface,
            } => {
                drop(old_surface);
                core
            }
            RendererState::Unconfigured { core } => core,
            RendererState::Released => {
                anyhow::bail!("Cannot replace the surface: GPU resources have been released")
            }
        };
        if alpha_mode_changed {
            core.rebuild_pipelines(SurfaceFormats::of(&self.surface_config).view, alpha_mode);
        }
        surface.configure(&core.resources.device, &self.surface_config);
        self.state = RendererState::Ready { surface, core };

        Ok(())
    }

    pub fn destroy(&mut self) {
        // Release surface-bound GPU resources eagerly so the underlying native
        // window can be destroyed before the renderer itself is dropped.
        self.state = RendererState::Released;
    }

    /// Returns true if the GPU device was lost and recovery is needed.
    pub fn device_lost(&self) -> bool {
        self.device_errors.device_lost()
    }

    /// Returns true if a redraw is needed because GPU state was cleared.
    /// Calling this method clears the flag.
    pub fn needs_redraw(&mut self) -> bool {
        std::mem::take(&mut self.needs_redraw)
    }

    /// Recovers from a lost GPU device by recreating the renderer with a new context.
    ///
    /// Call this after detecting `device_lost()` returns true.
    ///
    /// This method coordinates recovery across multiple windows:
    /// - The first window to call this will recreate the shared context
    /// - Subsequent windows will adopt the already-recovered context
    #[cfg(not(target_family = "wasm"))]
    pub fn recover<W>(&mut self, window: &W) -> anyhow::Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let gpu_context = self.context.as_ref().expect("recover requires gpu_context");

        // Check if another window already recovered the context
        let needs_new_context = gpu_context
            .borrow()
            .as_ref()
            .is_none_or(|ctx| ctx.device_lost());

        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let config = WgpuSurfaceConfig {
            size: gpui::Size {
                width: gpui::DevicePixels(self.surface_config.width as i32),
                height: gpui::DevicePixels(self.surface_config.height as i32),
            },
            transparent: self.surface_config.alpha_mode != wgpu::CompositeAlphaMode::Opaque,
            preferred_present_mode: Some(self.surface_config.present_mode),
        };

        let surface = if needs_new_context {
            log::warn!("GPU device lost, recreating context...");

            // Drop old resources to release Arc<Device>/Arc<Queue> and GPU resources
            self.state = RendererState::Released;
            *gpu_context.borrow_mut() = None;

            // Wait briefly for the GPU driver to stabilize, then try to
            // recreate the context without software renderers. If this fails
            // the caller should request another frame and retry — the real GPU
            // may need more time to come back (e.g. after suspend/resume).
            std::thread::sleep(std::time::Duration::from_millis(350));

            let (surface, new_context) = WgpuContext::new_with_surface(
                window,
                |instance| create_surface(instance, window_handle.as_raw()),
                &config,
                self.compositor_gpu,
                true,
            )?;
            *gpu_context.borrow_mut() = Some(new_context);
            surface
        } else {
            let ctx_ref = gpu_context.borrow();
            let instance = &ctx_ref.as_ref().unwrap().instance;
            create_surface(instance, window_handle.as_raw())?
        };

        let gpu_context = Rc::clone(gpu_context);
        let ctx_ref = gpu_context.borrow();
        let context = ctx_ref.as_ref().expect("context should exist");

        self.state = RendererState::Released;
        self.atlas.handle_device_lost(context);

        let is_bgr = self.is_bgr;
        *self = Self::new_internal(
            Some(gpu_context.clone()),
            context,
            surface,
            config,
            needs_new_context,
            self.compositor_gpu,
            self.atlas.clone(),
        )?;
        self.set_subpixel_layout(is_bgr);

        log::info!("GPU recovery complete");
        Ok(())
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
struct HeadlessRenderTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl HeadlessRenderTarget {
    fn size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.texture.width() as i32),
            height: DevicePixels(self.texture.height() as i32),
        }
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
pub struct WgpuHeadlessRenderer {
    context: WgpuContext,
    core: WgpuRendererCore,
    render_target: Option<HeadlessRenderTarget>,
    observed_error_generation: u64,
    /// `None` when the device supports neither timestamp nor pipeline statistics queries.
    #[cfg(feature = "bench-support")]
    gpu_frame_profiler: Option<GpuFrameProfiler>,
}

/// Measures frames submitted by `render_scene` with GPU queries: a start and end
/// timestamp and the vertex and fragment shader invocations of each render pass,
/// summed per frame.
///
/// Query sets are added as frames are submitted, so rendering never waits on the
/// GPU; all pending queries are resolved and read back when stats are taken.
#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
struct GpuFrameProfiler {
    device: wgpu::Device,
    nanoseconds_per_tick: f64,
    /// `None` when the device doesn't support timestamp queries.
    timestamps: Option<QueryPool>,
    /// `None` when the device doesn't support pipeline statistics queries.
    pass_statistics: Option<QueryPool>,
    /// How many render passes each pending frame recorded.
    passes_per_frame: Vec<u32>,
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl GpuFrameProfiler {
    /// Results are written in flag declaration order: vertex, then fragment.
    const PASS_STATISTICS: wgpu::PipelineStatisticsTypes =
        wgpu::PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS
            .union(wgpu::PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS);

    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        let features = device.features();
        let nanoseconds_per_tick = f64::from(queue.get_timestamp_period());
        let timestamps = (features.contains(wgpu::Features::TIMESTAMP_QUERY)
            && nanoseconds_per_tick > 0.0
            && nanoseconds_per_tick.is_finite())
        .then(|| QueryPool::new(wgpu::QueryType::Timestamp));
        let pass_statistics = features
            .contains(wgpu::Features::PIPELINE_STATISTICS_QUERY)
            .then(|| QueryPool::new(wgpu::QueryType::PipelineStatistics(Self::PASS_STATISTICS)));
        if timestamps.is_none() && pass_statistics.is_none() {
            return None;
        }
        Some(Self {
            device: device.clone(),
            nanoseconds_per_tick,
            timestamps,
            pass_statistics,
            passes_per_frame: Vec::new(),
        })
    }

    fn take_stats(&mut self, queue: &wgpu::Queue) -> anyhow::Result<gpui::GpuStats> {
        let mut stats = gpui::GpuStats::default();
        let passes_per_frame = std::mem::take(&mut self.passes_per_frame);
        if let Some(timestamps) = &mut self.timestamps {
            let values = timestamps.read(&self.device, queue)?;
            let mut passes = values.chunks_exact(2);
            for pass_count in &passes_per_frame {
                let ticks: u64 = passes
                    .by_ref()
                    .take(*pass_count as usize)
                    .map(|pass| pass[1].saturating_sub(pass[0]))
                    .sum();
                stats.frame_times.push(std::time::Duration::from_nanos(
                    (ticks as f64 * self.nanoseconds_per_tick) as u64,
                ));
            }
        }
        if let Some(pass_statistics) = &mut self.pass_statistics {
            let values = pass_statistics.read(&self.device, queue)?;
            let mut passes = values.chunks_exact(2);
            for pass_count in &passes_per_frame {
                let (vertex, fragment) = passes
                    .by_ref()
                    .take(*pass_count as usize)
                    .fold((0, 0), |(vertex, fragment), pass| {
                        (vertex + pass[0], fragment + pass[1])
                    });
                stats.vertex_shader_invocations.push(vertex);
                stats.fragment_shader_invocations.push(fragment);
            }
        }
        Ok(stats)
    }
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl FrameQueries for GpuFrameProfiler {
    fn timestamp_writes(&mut self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        if let Some(passes) = self.passes_per_frame.last_mut() {
            *passes += 1;
        }
        let timestamps = self.timestamps.as_mut()?;
        let (query_set, start_index) = timestamps.reserve(&self.device, 2);
        Some(wgpu::RenderPassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(start_index),
            end_of_pass_write_index: Some(start_index + 1),
        })
    }

    fn pass_began(&mut self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(pass_statistics) = &mut self.pass_statistics {
            let (query_set, query_index) = pass_statistics.reserve(&self.device, 1);
            pass.begin_pipeline_statistics_query(query_set, query_index);
        }
    }

    fn pass_ending(&mut self, pass: &mut wgpu::RenderPass<'_>) {
        if self.pass_statistics.is_some() {
            pass.end_pipeline_statistics_query();
        }
    }
}

/// Query sets of one type, filled in order and read back all at once.
#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
struct QueryPool {
    ty: wgpu::QueryType,
    sets: Vec<wgpu::QuerySet>,
    reserved: u32,
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl QueryPool {
    const QUERIES_PER_SET: u32 = wgpu::QUERY_SET_MAX_QUERIES;

    fn new(ty: wgpu::QueryType) -> Self {
        Self {
            ty,
            sets: Vec::new(),
            reserved: 0,
        }
    }

    /// Reserves `count` consecutive queries in one query set, returning the set and
    /// the first query's index. `count` must divide `QUERIES_PER_SET`.
    fn reserve(&mut self, device: &wgpu::Device, count: u32) -> (&wgpu::QuerySet, u32) {
        debug_assert_eq!(Self::QUERIES_PER_SET % count, 0);
        let set_index = (self.reserved / Self::QUERIES_PER_SET) as usize;
        if set_index == self.sets.len() {
            self.sets
                .push(device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("gpu_frame_profiler_queries"),
                    ty: self.ty,
                    count: Self::QUERIES_PER_SET,
                }));
        }
        let query_index = self.reserved % Self::QUERIES_PER_SET;
        self.reserved += count;
        (&self.sets[set_index], query_index)
    }

    /// Waits for every query reserved since the last call and returns their
    /// values in reservation order.
    fn read(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> anyhow::Result<Vec<u64>> {
        let reserved = std::mem::take(&mut self.reserved);
        if reserved == 0 {
            return Ok(Vec::new());
        }
        let values_per_query = match self.ty {
            wgpu::QueryType::PipelineStatistics(types) => types.bits().count_ones(),
            _ => 1,
        };
        let bytes_per_query = u64::from(values_per_query) * std::mem::size_of::<u64>() as u64;
        let size = u64::from(reserved) * bytes_per_query;
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_frame_profiler_resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_frame_profiler_readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_frame_profiler_encoder"),
        });
        let mut remaining = reserved;
        for (index, query_set) in self.sets.iter().enumerate() {
            if remaining == 0 {
                break;
            }
            let queries = remaining.min(Self::QUERIES_PER_SET);
            let offset = index as u64 * u64::from(Self::QUERIES_PER_SET) * bytes_per_query;
            encoder.resolve_query_set(query_set, 0..queries, &resolve_buffer, offset);
            remaining -= queries;
        }
        encoder.copy_buffer_to_buffer(&resolve_buffer, 0, &readback_buffer, 0, size);
        let submission = queue
            .submit(std::iter::once(encoder.finish()))
            .context("GPU frame query submission did not start")?;
        let (sender, receiver) = std::sync::mpsc::channel();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).ok();
            });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .context("waiting for GPU frame queries")?;
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .context("receiving GPU frame queries")?
            .context("mapping GPU frame queries")?;
        let mapped = readback_buffer.slice(..).get_mapped_range()?;
        Ok(bytemuck::cast_slice(&mapped).to_vec())
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl WgpuHeadlessRenderer {
    pub fn new() -> anyhow::Result<Self> {
        let (context, target_format) = WgpuContext::new_headless()?;
        // The device may be shared with earlier renderers; observe only errors raised from
        // here on, including any while this renderer builds its pipelines.
        let observed_error_generation = context.errors().current_generation();
        #[cfg(feature = "bench-support")]
        let gpu_frame_profiler = GpuFrameProfiler::new(&context.device, &context.queue);
        let atlas = Rc::new(WgpuAtlas::from_context(&context));
        let core = WgpuRendererCore::new(
            &context,
            atlas,
            target_format,
            wgpu::CompositeAlphaMode::Opaque,
        );

        Ok(Self {
            context,
            core,
            render_target: None,
            observed_error_generation,
            #[cfg(feature = "bench-support")]
            gpu_frame_profiler,
        })
    }

    fn ensure_render_target(&mut self, size: Size<DevicePixels>) -> anyhow::Result<()> {
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid headless render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.core.max_texture_size
                && size.height.0 as u32 <= self.core.max_texture_size,
            "headless render target size {size:?} exceeds maximum texture dimension {}",
            self.core.max_texture_size
        );
        if self
            .render_target
            .as_ref()
            .is_some_and(|target| target.size() == size)
        {
            return Ok(());
        }
        self.render_target = None;

        let texture = self
            .core
            .resources
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("headless_render_target"),
                size: wgpu::Extent3d {
                    width: size.width.0 as u32,
                    height: size.height.0 as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.core.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.render_target = Some(HeadlessRenderTarget { texture, view });
        Ok(())
    }

    fn check_gpu_errors(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.context.device_lost(),
            "GPU device was lost during headless rendering"
        );
        if let Some(error) = self
            .context
            .errors()
            .observe_error(&mut self.observed_error_generation)
        {
            anyhow::bail!("GPU error during headless rendering: {error}");
        }
        Ok(())
    }

    fn render(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        time_on_gpu: bool,
    ) -> anyhow::Result<()> {
        self.render_damaged(scene, size, None, time_on_gpu)
    }

    pub fn render_scene_damaged(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        damage: Option<gpui::Bounds<DevicePixels>>,
    ) -> anyhow::Result<()> {
        self.render_damaged(scene, size, damage, false)
    }

    fn render_damaged(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        damage: Option<gpui::Bounds<DevicePixels>>,
        time_on_gpu: bool,
    ) -> anyhow::Result<()> {
        self.check_gpu_errors()?;
        let had_target = self.render_target.as_ref().is_some_and(|target| {
            target.texture.width() == size.width.0 as u32
                && target.texture.height() == size.height.0 as u32
        });
        if had_target && damage.is_some_and(|rect| clamp_wgpu_scissor(rect, size).is_none()) {
            return Ok(());
        }
        self.ensure_render_target(size)?;
        let effective_damage = if had_target { damage } else { None };
        let view = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?
            .view
            .clone();
        #[cfg(feature = "bench-support")]
        let recorded_frame = self.gpu_frame_profiler.is_some() && time_on_gpu;
        #[cfg(feature = "bench-support")]
        let queries = self
            .gpu_frame_profiler
            .as_mut()
            .filter(|_| time_on_gpu)
            .map(|profiler| {
                profiler.passes_per_frame.push(0);
                profiler as &mut (dyn FrameQueries + 'static)
            });
        #[cfg(not(feature = "bench-support"))]
        let queries = {
            _ = time_on_gpu;
            None
        };
        let result = self.core.render_frame_damaged(
            scene,
            &view,
            size,
            wgpu::Color::BLACK,
            effective_damage,
            queries,
        );
        #[cfg(feature = "bench-support")]
        if result.is_err() && recorded_frame {
            if let Some(profiler) = &mut self.gpu_frame_profiler {
                profiler.passes_per_frame.pop();
            }
        }
        if result.is_err() && !had_target {
            self.render_target = None;
        }
        result
    }

    /// Copies the current render target back to the CPU. Dimensions come from the
    /// target texture itself, so the copy can never disagree with what was rendered.
    fn read_image(&mut self) -> anyhow::Result<gpui::BgraImage> {
        let target = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?;
        let width = target.texture.width();
        let height = target.texture.height();
        let bytes_per_row = width
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("Headless render target row size overflowed"))?;
        let padded_bytes_per_row = bytes_per_row
            .checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            .ok_or_else(|| anyhow::anyhow!("Headless padded row size overflowed"))?;
        let buffer_size = u64::from(padded_bytes_per_row)
            .checked_mul(u64::from(height))
            .ok_or_else(|| anyhow::anyhow!("Headless readback buffer size overflowed"))?;
        anyhow::ensure!(
            buffer_size <= self.core.resources.device.limits().max_buffer_size,
            "Headless readback buffer size {buffer_size} exceeds maximum buffer size {}",
            self.core.resources.device.limits().max_buffer_size
        );
        let readback_buffer = self
            .core
            .resources
            .device
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("headless_readback_buffer"),
                size: buffer_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let mut encoder =
            self.core
                .resources
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("headless_readback_encoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let submission = self
            .core
            .resources
            .queue
            .submit(std::iter::once(encoder.finish()))
            .context("headless readback submission did not start")?;
        let (sender, receiver) = std::sync::mpsc::channel();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                if sender.send(result).is_err() {
                    log::error!("Headless readback receiver was dropped before mapping completed");
                }
            });
        self.core
            .resources
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .map_err(|error| anyhow::anyhow!("Failed to wait for headless rendering: {error}"))?;
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .map_err(|error| anyhow::anyhow!("Failed to receive headless mapping result: {error}"))?
            .map_err(|error| anyhow::anyhow!("Failed to map headless readback buffer: {error}"))?;
        self.check_gpu_errors()?;

        let mapped_data = readback_buffer.slice(..).get_mapped_range()?;
        let pixel_capacity = usize::try_from(u64::from(bytes_per_row) * u64::from(height))
            .map_err(|_| anyhow::anyhow!("Headless image size exceeds addressable memory"))?;
        let mut pixels = Vec::with_capacity(pixel_capacity);
        for row in mapped_data
            .chunks_exact(padded_bytes_per_row as usize)
            .take(height as usize)
        {
            pixels.extend_from_slice(&row[..bytes_per_row as usize]);
        }
        drop(mapped_data);
        readback_buffer.unmap();

        if self.core.target_format == wgpu::TextureFormat::Rgba8Unorm {
            for pixel in pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }

        gpui::BgraImage::from_bgra(width, height, pixels)
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl gpui::PlatformHeadlessRenderer for WgpuHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<gpui::BgraImage> {
        self.render(scene, size, false)?;
        self.read_image()
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.render(scene, size, true)
    }

    fn sprite_atlas(&self) -> Rc<dyn gpui::PlatformAtlas> {
        self.core.atlas.clone()
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> anyhow::Result<gpui::GpuStats> {
        let Some(profiler) = &mut self.gpu_frame_profiler else {
            return Err(gpui::GpuStatsUnsupported.into());
        };
        let stats = profiler.take_stats(&self.context.queue)?;
        self.check_gpu_errors()?;
        Ok(stats)
    }
}

/// GPU queries a benchmark records around each render pass of a frame.
trait FrameQueries {
    /// Called before each render pass begins, for the pass's timestamp writes.
    fn timestamp_writes(&mut self) -> Option<wgpu::RenderPassTimestampWrites<'_>>;

    /// Called right after each of the frame's render passes begins.
    fn pass_began(&mut self, pass: &mut wgpu::RenderPass<'_>);

    /// Called right before each of the frame's render passes ends.
    fn pass_ending(&mut self, pass: &mut wgpu::RenderPass<'_>);
}

fn instance_range(range: Range<usize>) -> Range<u32> {
    range.start as u32..range.end as u32
}

#[cfg(not(target_family = "wasm"))]
fn create_surface(
    instance: &wgpu::Instance,
    raw_window_handle: raw_window_handle::RawWindowHandle,
) -> anyhow::Result<wgpu::Surface<'static>> {
    unsafe {
        instance
            .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                // Fall back to the display handle already provided via InstanceDescriptor::display.
                raw_display_handle: None,
                raw_window_handle,
            })
            .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))
    }
}

struct RenderingParameters {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
}

impl RenderingParameters {
    fn new() -> Self {
        use std::env;

        let gamma = env::var("GPUI_FONTS_GAMMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.8_f32)
            .clamp(1.0, 2.2);
        let gamma_ratios = get_gamma_correction_ratios(gamma);

        let grayscale_enhanced_contrast = env::var("GPUI_FONTS_GRAYSCALE_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0_f32)
            .max(0.0);

        let subpixel_enhanced_contrast = env::var("GPUI_FONTS_SUBPIXEL_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5_f32)
            .max(0.0);

        Self {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        BorderStyle, ColorSpace, ContentMask, Corners, CustomPass, Edges, Hsla, MonochromeSprite,
        PathCurve, PathPaint, PathTile, Point, PolychromeSprite, Quad, Shadow, Size,
        SubpixelSprite, Underline, linear_color_stop, linear_gradient,
    };
    #[cfg(not(target_family = "wasm"))]
    use gpui::{DevicePixels, PlatformHeadlessRenderer, Scene};

    #[cfg(not(target_family = "wasm"))]
    fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    #[cfg(all(target_os = "linux", feature = "bench-support"))]
    fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: x.into(),
                y: y.into(),
            },
            size: Size {
                width: width.into(),
                height: height.into(),
            },
        };
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            corner_curve: Default::default(),
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: color,
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    #[cfg(all(target_os = "linux", feature = "bench-support"))]
    #[test]
    fn headless_renderer_measures_each_rendered_frame_on_the_gpu() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let Some(profiler) = &renderer.gpu_frame_profiler else {
            assert!(renderer.take_gpu_stats().is_err());
            return Ok(());
        };
        let has_timestamps = profiler.timestamps.is_some();
        let has_pass_statistics = profiler.pass_statistics.is_some();

        let mut quad_scene = Scene::default();
        quad_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        quad_scene.finish();

        let mut builder = gpui::PathBuilder::fill();
        builder.move_to(gpui::point(gpui::px(0.), gpui::px(0.)));
        builder.line_to(gpui::point(gpui::px(16.), gpui::px(0.)));
        builder.line_to(gpui::point(gpui::px(16.), gpui::px(16.)));
        builder.close();
        let path = builder.build()?;
        let content_mask = ContentMask {
            bounds: gpui::Bounds {
                origin: gpui::point(gpui::px(0.), gpui::px(0.)),
                size: gpui::size(gpui::px(32.), gpui::px(32.)),
            },
        };
        let mut path_scene = Scene::default();
        path_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        path_scene.insert_primitive(PaintedPath::new(
            path,
            1.,
            content_mask,
            gpui::blue().into(),
        ));
        path_scene.finish();

        // More frames than one query set holds, to cover adding query sets.
        let frame_count = QueryPool::QUERIES_PER_SET as usize + 3;
        for frame in 0..frame_count {
            let scene = if frame % 2 == 0 {
                &quad_scene
            } else {
                &path_scene
            };
            renderer.render_scene(scene, device_size(32, 32))?;
        }
        renderer.render_scene_to_image(&quad_scene, device_size(32, 32))?;

        let stats = renderer.take_gpu_stats()?;
        let expected_frames = |supported: bool| if supported { frame_count } else { 0 };
        assert_eq!(stats.frame_times.len(), expected_frames(has_timestamps));
        assert_eq!(
            stats.fragment_shader_invocations.len(),
            expected_frames(has_pass_statistics)
        );
        // Invocations are deterministic, and adding a path draws more fragments.
        for (frame, invocations) in stats.fragment_shader_invocations.iter().enumerate() {
            assert_eq!(invocations, &stats.fragment_shader_invocations[frame % 2]);
        }
        if let [quad_frame, path_frame, ..] = stats.fragment_shader_invocations.as_slice() {
            assert!(path_frame > quad_frame && *quad_frame > 0);
        }

        assert!(renderer.take_gpu_stats()?.frame_times.is_empty());
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn atlas_tiles_render_unchanged_through_eviction_and_reset() -> anyhow::Result<()> {
        use gpui::{AtlasKey, AtlasTile, ImageId, PlatformAtlas as _, RenderImageParams};

        fn key(image: usize) -> AtlasKey {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image),
                frame_index: 0,
            })
        }

        // Every pixel depends on the image and its position, and edges are not flat.
        fn pixels(image: usize, size: Size<DevicePixels>) -> Vec<u8> {
            if size == device_size(1, 1) {
                return vec![255, 255, 255, image as u8];
            }
            let mut bytes = Vec::new();
            for y in 0..size.height.0 as usize {
                for x in 0..size.width.0 as usize {
                    let value = (image * 73 + y * 31 + x * 17) as u8;
                    bytes.extend([value, value.wrapping_add(53), image as u8, 255]);
                }
            }
            bytes
        }

        fn insert(
            renderer: &WgpuHeadlessRenderer,
            image: usize,
            size: Size<DevicePixels>,
        ) -> anyhow::Result<AtlasTile> {
            renderer
                .core
                .atlas
                .get_or_insert_with(key(image), &mut || {
                    Ok(Some((size, pixels(image, size).into())))
                })?
                .ok_or_else(|| anyhow::anyhow!("no tile"))
        }

        fn check(
            renderer: &mut WgpuHeadlessRenderer,
            tiles: &[(usize, AtlasTile)],
        ) -> anyhow::Result<()> {
            for &(image, tile) in tiles {
                let (size, expected) = if tile.bounds.size == device_size(1, 1) {
                    let alpha = image as u8;
                    (
                        device_size(32, 32),
                        [alpha, alpha, alpha, 255].repeat(32 * 32),
                    )
                } else {
                    (tile.bounds.size, pixels(image, tile.bounds.size))
                };
                let bounds = Bounds {
                    origin: Point::default(),
                    size: Size {
                        width: (size.width.0 as f32).into(),
                        height: (size.height.0 as f32).into(),
                    },
                };
                let mut scene = Scene::default();
                scene.insert_primitive(PolychromeSprite {
                    order: 0,
                    corner_curve: Default::default(),
                    pad: 0,
                    tile,
                    grayscale: false.into(),
                    opacity: 1.0,
                    bounds,
                    content_mask: ContentMask { bounds },
                    corner_radii: Corners::default(),
                });
                scene.finish();
                let rendered = renderer.render_scene_to_image(&scene, size)?;
                anyhow::ensure!(
                    rendered.as_bytes() == expected,
                    "image {image} rendered different pixels"
                );
            }
            Ok(())
        }

        let mut renderer = WgpuHeadlessRenderer::new()?;
        let large = device_size(64, 64);
        let sizes = [large, device_size(48, 32), device_size(17, 5)];

        let mut tiles = Vec::new();
        for image in 0..40 {
            let size = if image == 1 {
                device_size(513, 7)
            } else {
                large
            };
            tiles.push((image, insert(&renderer, image, size)?));
        }
        assert_ne!(tiles[0].1.texture_id, tiles[1].1.texture_id);
        assert_eq!(tiles[0].1.texture_id, tiles[2].1.texture_id);
        check(&mut renderer, &tiles)?;

        // Evict every third tile, then upload mixed sizes into the holes while their
        // neighbours stay resident.
        for &(image, _) in tiles.iter().step_by(3) {
            renderer.core.atlas.remove(&key(image));
        }
        tiles.retain(|(image, _)| image % 3 != 0);
        for image in 40..100 {
            tiles.push((image, insert(&renderer, image, sizes[image % sizes.len()])?));
        }
        for image in [128, 224] {
            tiles.push((image, insert(&renderer, image, device_size(1, 1))?));
        }
        check(&mut renderer, &tiles)?;

        // Reuse a region before the first upload to it was ever submitted.
        insert(&renderer, 100, large)?;
        renderer.core.atlas.remove(&key(100));
        tiles.push((101, insert(&renderer, 101, large)?));
        check(&mut renderer, &tiles)?;

        // A device reset drops every page; the same keys are uploaded again.
        renderer.core.atlas.handle_device_lost(&renderer.context);
        for (image, tile) in &mut tiles {
            *tile = insert(&renderer, *image, tile.bounds.size)?;
        }
        check(&mut renderer, &tiles)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_reuses_target_for_same_size() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let target_texture = |renderer: &WgpuHeadlessRenderer| {
            renderer
                .render_target
                .as_ref()
                .map(|target| target.texture.clone())
        };

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        let first = target_texture(&renderer);
        assert!(first.is_some());

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        assert_eq!(target_texture(&renderer), first);

        renderer.render_scene(&Scene::default(), device_size(16, 17))?;
        assert_ne!(target_texture(&renderer), first);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    fn composite_quad(x: f32, y: f32, width: f32, height: f32) -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: x.into(),
                y: y.into(),
            },
            size: Size {
                width: width.into(),
                height: height.into(),
            },
        };
        Quad {
            corner_curve: Default::default(),
            order: 0,
            border_style: BorderStyle::Solid,
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::red().into(),
            border_color: gpui::red(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn translucent_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
        let mut quad = composite_quad(x, y, width, height);
        quad.background = color.into();
        quad.border_color = color;
        quad
    }

    #[cfg(not(target_family = "wasm"))]
    fn overlapping_group_scene(recording: bool) -> Scene {
        let mut scene = Scene::default();
        scene.set_composite_recording(recording);
        scene.set_composite_path(gpui::CompositePath::Optimized);
        scene.set_viewport(Bounds {
            origin: Point {
                x: 0.0.into(),
                y: 0.0.into(),
            },
            size: Size {
                width: 64.0.into(),
                height: 48.0.into(),
            },
        });
        scene.push_layer();
        let clip = ContentMask {
            bounds: Bounds {
                origin: Point {
                    x: 8.0.into(),
                    y: 8.0.into(),
                },
                size: Size {
                    width: 40.0.into(),
                    height: 32.0.into(),
                },
            },
        };
        scene.set_open_layer_clip(clip);
        scene.set_open_layer_opacity(0.8);
        let mut first = translucent_quad(
            8.0,
            8.0,
            28.0,
            20.0,
            Hsla {
                h: 0.0,
                s: 1.0,
                l: 0.5,
                a: 0.5,
            },
        );
        first.content_mask = clip;
        let mut second = translucent_quad(
            20.0,
            14.0,
            28.0,
            20.0,
            Hsla {
                h: 0.6,
                s: 1.0,
                l: 0.5,
                a: 0.5,
            },
        );
        second.content_mask = clip;
        scene.insert_primitive(first);
        scene.insert_primitive(second);
        scene.pop_layer();
        scene.finish();
        scene
    }

    #[cfg(not(target_family = "wasm"))]
    fn recorded_group_scene(clip_x: f32, clip_y: f32, clip_w: f32, clip_h: f32) -> Scene {
        let mut scene = Scene::default();
        scene.set_composite_recording(true);
        scene.set_composite_path(gpui::CompositePath::Optimized);
        scene.set_viewport(Bounds {
            origin: Point {
                x: 0.0.into(),
                y: 0.0.into(),
            },
            size: Size {
                width: 64.0.into(),
                height: 48.0.into(),
            },
        });
        scene.push_layer();
        scene.set_open_layer_clip(ContentMask {
            bounds: Bounds {
                origin: Point {
                    x: clip_x.into(),
                    y: clip_y.into(),
                },
                size: Size {
                    width: clip_w.into(),
                    height: clip_h.into(),
                },
            },
        });
        scene.insert_primitive(composite_quad(
            clip_x,
            clip_y,
            clip_w.max(1.0),
            clip_h.max(1.0),
        ));
        scene.pop_layer();
        scene.finish();
        scene
    }

    #[cfg(not(target_family = "wasm"))]
    fn nested_recorded_group_scene() -> Scene {
        let mut scene = Scene::default();
        scene.set_composite_recording(true);
        scene.set_composite_path(gpui::CompositePath::Optimized);
        scene.set_viewport(Bounds {
            origin: Point {
                x: 0.0.into(),
                y: 0.0.into(),
            },
            size: Size {
                width: 64.0.into(),
                height: 48.0.into(),
            },
        });
        scene.push_layer();
        scene.set_open_layer_clip(ContentMask {
            bounds: Bounds {
                origin: Point {
                    x: 4.0.into(),
                    y: 4.0.into(),
                },
                size: Size {
                    width: 40.0.into(),
                    height: 30.0.into(),
                },
            },
        });
        scene.insert_primitive(composite_quad(4.0, 4.0, 40.0, 30.0));
        scene.push_layer();
        scene.set_open_layer_clip(ContentMask {
            bounds: Bounds {
                origin: Point {
                    x: 10.0.into(),
                    y: 8.0.into(),
                },
                size: Size {
                    width: 20.2.into(),
                    height: 10.1.into(),
                },
            },
        });
        scene.insert_primitive(composite_quad(10.0, 8.0, 20.2, 10.1));
        scene.pop_layer();
        scene.pop_layer();
        scene.finish();
        scene
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_group_targets_stay_unused_when_recording_is_off() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(composite_quad(0.0, 0.0, 32.0, 24.0));
        scene.finish();
        renderer.render_scene(&scene, device_size(64, 48))?;
        assert!(renderer.group_target_frame().is_empty());
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_group_targets_follow_visible_bounds() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let scene = recorded_group_scene(8.0, 8.0, 20.2, 10.1);
        renderer.render_scene(&scene, device_size(64, 48))?;
        let groups = scene.composite_groups();
        assert_eq!(groups.len(), 1);
        assert!(!groups[0].hidden);
        let frame = renderer.group_target_frame();
        assert_eq!(frame.len(), 1);
        assert_eq!(
            frame[0].1,
            groups[0].visible_bounds.size.width.0.ceil() as u32
        );
        assert_eq!(
            frame[0].2,
            groups[0].visible_bounds.size.height.0.ceil() as u32
        );
        assert!(frame[0].1 < 64);
        assert!(frame[0].2 < 48);
        assert_eq!(
            renderer.group_target_scratch_bytes(),
            u64::from(frame[0].1) * u64::from(frame[0].2) * 4
        );
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_group_targets_reuse_only_after_retirement() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let scene = recorded_group_scene(0.0, 0.0, 32.0, 24.0);
        renderer.render_scene(&scene, device_size(64, 48))?;
        let first = renderer.group_target_frame();
        assert_eq!(first.len(), 1);

        renderer.hold_group_target_retirement();
        renderer.render_scene(&scene, device_size(64, 48))?;
        let held = renderer.group_target_frame();
        assert_eq!(held.len(), 1);
        assert_ne!(held[0].0, first[0].0);

        renderer.retire_group_targets()?;
        renderer.render_scene(&scene, device_size(64, 48))?;
        let reused = renderer.group_target_frame();
        assert_eq!(reused.len(), 1);
        assert!(reused[0].0 == first[0].0 || reused[0].0 == held[0].0);
        assert_eq!((reused[0].1, reused[0].2), (first[0].1, first[0].2));
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn hidden_or_smaller_group_drops_the_full_size_target() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let large = recorded_group_scene(0.0, 0.0, 48.0, 32.0);
        renderer.render_scene(&large, device_size(64, 48))?;
        let large_frame = renderer.group_target_frame();
        assert_eq!(large_frame.len(), 1);
        let large_bytes = renderer.group_target_scratch_bytes();
        renderer.retire_group_targets()?;

        let hidden = recorded_group_scene(80.0, 80.0, 8.0, 8.0);
        assert!(hidden.composite_groups()[0].hidden);
        renderer.render_scene(&hidden, device_size(64, 48))?;
        assert!(renderer.group_target_frame().is_empty());
        assert_eq!(renderer.group_target_scratch_bytes(), 0);
        renderer.retire_group_targets()?;

        let smaller = recorded_group_scene(0.0, 0.0, 12.0, 8.0);
        renderer.render_scene(&smaller, device_size(64, 48))?;
        let small_frame = renderer.group_target_frame();
        assert_eq!(small_frame.len(), 1);
        assert!(small_frame[0].1 < large_frame[0].1);
        assert!(small_frame[0].2 < large_frame[0].2);
        assert!(renderer.group_target_scratch_bytes() < large_bytes);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_nested_group_targets_follow_visible_bounds() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let scene = nested_recorded_group_scene();
        renderer.render_scene(&scene, device_size(64, 48))?;
        let groups = scene.composite_groups();
        assert_eq!(groups.len(), 2);
        let frame = renderer.group_target_frame();
        assert_eq!(frame.len(), 2);
        for (group, target) in groups.iter().zip(frame.iter()) {
            assert!(!group.hidden);
            assert_eq!(target.1, group.visible_bounds.size.width.0.ceil() as u32);
            assert_eq!(target.2, group.visible_bounds.size.height.0.ceil() as u32);
            assert!(target.1 < 64);
            assert!(target.2 < 48);
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_group_targets_reuse_after_the_previous_frame_retires() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let scene = recorded_group_scene(0.0, 0.0, 32.0, 24.0);
        renderer.render_scene(&scene, device_size(64, 48))?;
        let first = renderer.group_target_frame();
        assert_eq!(first.len(), 1);
        renderer.retire_group_targets()?;
        renderer.render_scene(&scene, device_size(64, 48))?;
        let reused = renderer.group_target_frame();
        assert_eq!(reused.len(), 1);
        assert_eq!(reused[0].0, first[0].0);
        assert_eq!((reused[0].1, reused[0].2), (first[0].1, first[0].2));
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_group_recording_keeps_overlapping_premultiplied_pixels() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let plain = overlapping_group_scene(false);
        let recorded = overlapping_group_scene(true);
        assert!(plain.composite_groups().is_empty());
        assert_eq!(plain.quads.len(), recorded.quads.len());
        let plain_image = renderer.render_scene_to_image(&plain, device_size(64, 48))?;
        assert!(renderer.group_target_frame().is_empty());
        let recorded_image = renderer.render_scene_to_image(&recorded, device_size(64, 48))?;
        assert_eq!(plain_image.as_bytes(), recorded_image.as_bytes());
        assert_eq!(renderer.group_target_frame().len(), 1);
        Ok(())
    }

    #[test]
    fn webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(WEBGL_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(STORAGE_BUFFER_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn subpixel_storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(
            SUBPIXEL_STORAGE_BUFFER_SHADERS,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    #[test]
    fn subpixel_webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!SUBPIXEL_WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(
            SUBPIXEL_WEBGL_SHADERS,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    fn validate_wgsl(source: &str, capabilities: naga::valid::Capabilities) {
        let module = naga::front::wgsl::parse_str(source).expect("shader should parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
            .validate(&module)
            .expect("shader should validate");
    }

    #[test]
    fn webgl_record_sizes_match_shader_word_strides() {
        assert_eq!(std::mem::size_of::<Quad>(), 40 * 4);
        assert_eq!(std::mem::size_of::<Shadow>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PathTile>(), 14 * 4);
        assert_eq!(std::mem::size_of::<PathCurve>(), 10 * 4);
        assert_eq!(std::mem::size_of::<PathPaint>(), 28 * 4);
        assert_eq!(std::mem::size_of::<Underline>(), 16 * 4);
        assert_eq!(std::mem::size_of::<MonochromeSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<SubpixelSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PolychromeSprite>(), 24 * 4);
    }

    #[test]
    fn webgl_quad_layout_matches_fixed_decoder() {
        let quad = Quad {
            order: 41,
            border_style: BorderStyle::Dashed,
            corner_curve: gpui::CornerCurve::Continuous,
            bounds: Bounds {
                origin: Point {
                    x: 1.0.into(),
                    y: 2.0.into(),
                },
                size: Size {
                    width: 3.0.into(),
                    height: 4.0.into(),
                },
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: Point {
                        x: 5.0.into(),
                        y: 6.0.into(),
                    },
                    size: Size {
                        width: 7.0.into(),
                        height: 8.0.into(),
                    },
                },
            },
            background: linear_gradient(
                11.0,
                linear_color_stop(
                    Hsla {
                        h: 12.0,
                        s: 13.0,
                        l: 14.0,
                        a: 15.0,
                    },
                    16.0,
                ),
                linear_color_stop(
                    Hsla {
                        h: 17.0,
                        s: 18.0,
                        l: 19.0,
                        a: 20.0,
                    },
                    21.0,
                ),
            )
            .color_space(ColorSpace::Oklab),
            border_color: Hsla {
                h: 22.0,
                s: 23.0,
                l: 24.0,
                a: 25.0,
            },
            corner_radii: Corners {
                top_left: 26.0.into(),
                top_right: 27.0.into(),
                bottom_right: 28.0.into(),
                bottom_left: 29.0.into(),
            },
            border_widths: Edges {
                top: 30.0.into(),
                right: 31.0.into(),
                bottom: 32.0.into(),
                left: 33.0.into(),
            },
        };

        let bytes = unsafe { WgpuRendererCore::instance_bytes(std::slice::from_ref(&quad)) };
        let words: &[u32] = bytemuck::cast_slice(bytes);
        assert_eq!(
            words,
            &[
                41,
                BorderStyle::Dashed as u32 | (gpui::CornerCurve::Continuous as u32) << 16,
                1.0_f32.to_bits(),
                2.0_f32.to_bits(),
                3.0_f32.to_bits(),
                4.0_f32.to_bits(),
                5.0_f32.to_bits(),
                6.0_f32.to_bits(),
                7.0_f32.to_bits(),
                8.0_f32.to_bits(),
                1,
                1,
                0,
                0,
                0,
                0,
                11.0_f32.to_bits(),
                12.0_f32.to_bits(),
                13.0_f32.to_bits(),
                14.0_f32.to_bits(),
                15.0_f32.to_bits(),
                16.0_f32.to_bits(),
                17.0_f32.to_bits(),
                18.0_f32.to_bits(),
                19.0_f32.to_bits(),
                20.0_f32.to_bits(),
                21.0_f32.to_bits(),
                0,
                22.0_f32.to_bits(),
                23.0_f32.to_bits(),
                24.0_f32.to_bits(),
                25.0_f32.to_bits(),
                26.0_f32.to_bits(),
                27.0_f32.to_bits(),
                28.0_f32.to_bits(),
                29.0_f32.to_bits(),
                30.0_f32.to_bits(),
                31.0_f32.to_bits(),
                32.0_f32.to_bits(),
                33.0_f32.to_bits(),
            ]
        );
    }

    #[test]
    fn surface_formats_prefer_8_bit_non_srgb_formats() {
        use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Rgb10a2Unorm, Rgba8Unorm};

        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgb10a2Unorm, Rgba8Unorm], true);
        assert_eq!(
            chosen,
            Some(SurfaceFormats {
                texture: Rgba8Unorm,
                view: Rgba8Unorm,
            })
        );
        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgb10a2Unorm], true);
        assert_eq!(
            chosen,
            Some(SurfaceFormats {
                texture: Rgb10a2Unorm,
                view: Rgb10a2Unorm,
            })
        );
        let chosen = SurfaceFormats::choose(&[Bgra8Unorm], false);
        assert_eq!(chosen.map(SurfaceFormats::view_formats), Some(Vec::new()));
        assert_eq!(SurfaceFormats::choose(&[], true), None);
    }

    #[test]
    fn surface_formats_draw_to_srgb_only_surfaces_through_a_non_srgb_view() {
        use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Rgba8UnormSrgb};

        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgba8UnormSrgb], true);
        let expected = SurfaceFormats {
            texture: Bgra8UnormSrgb,
            view: Bgra8Unorm,
        };
        assert_eq!(chosen, Some(expected));

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: expected.texture,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: 1,
            height: 1,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: expected.view_formats(),
        };
        assert_eq!(SurfaceFormats::of(&config), expected);

        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb], false);
        assert_eq!(
            chosen,
            Some(SurfaceFormats {
                texture: Bgra8UnormSrgb,
                view: Bgra8UnormSrgb,
            })
        );
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_offscreen_damage_preserves_the_previous_frame() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = device_size(8, 8);
        let mut scene = Scene::default();
        scene.insert_primitive(composite_quad(0., 0., 8., 8.));
        scene.finish();
        let original = renderer.render_scene_to_image(&scene, viewport)?;
        for damage in [
            Bounds::new(gpui::point(DevicePixels(8), DevicePixels(0)), viewport),
            Bounds::new(Point::default(), device_size(0, 8)),
        ] {
            renderer.render_scene_damaged(&Scene::default(), viewport, Some(damage))?;
            assert_eq!(renderer.read_image()?, original);
        }
        Ok(())
    }

    #[test]
    fn clamp_wgpu_scissor_handles_edges_and_empty() {
        let viewport = gpui::size(DevicePixels(100), DevicePixels(80));
        let off = gpui::Bounds {
            origin: gpui::point(DevicePixels(120), DevicePixels(90)),
            size: gpui::size(DevicePixels(10), DevicePixels(10)),
        };
        assert_eq!(clamp_wgpu_scissor(off, viewport), None);
        let partial = gpui::Bounds {
            origin: gpui::point(DevicePixels(-5), DevicePixels(70)),
            size: gpui::size(DevicePixels(20), DevicePixels(30)),
        };
        assert_eq!(clamp_wgpu_scissor(partial, viewport), Some((0, 70, 15, 10)));
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_partial_redraw_after_failed_first_frame() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = device_size(8, 8);
        let mut scene = Scene::default();
        scene.insert_primitive(composite_quad(0., 0., 8., 8.));
        scene.finish();

        let capacity = renderer.core.instance_data_capacity;
        let limit = renderer.core.max_instance_data_size;
        renderer.core.instance_data_capacity = 16;
        renderer.core.max_instance_data_size = 16;
        assert!(renderer.render_scene(&scene, viewport).is_err());
        renderer.core.instance_data_capacity = capacity;
        renderer.core.max_instance_data_size = limit;

        let damage = Bounds::new(Point::default(), device_size(1, 1));
        renderer.render_scene_damaged(&scene, viewport, Some(damage))?;
        assert_eq!(renderer.read_image()?.pixels()[63], [0, 0, 255, 255]);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_partial_redraw_matches_full_redraw_for_moving_quad() {
        use gpui::PlatformHeadlessRenderer as _;

        let viewport = gpui::size(DevicePixels(128), DevicePixels(128));
        let mut renderer = WgpuHeadlessRenderer::new().unwrap();
        let make = |x: f32, y: f32| {
            let mut scene = Scene::default();
            for (qx, qy, qw, qh, color) in [
                (0., 0., 128., 128., gpui::rgb(0x203040).into()),
                (x, y, 22., 22., gpui::rgb(0xff4080).into()),
            ] {
                scene.insert_primitive(gpui::Quad {
                    bounds: gpui::Bounds {
                        origin: gpui::point(gpui::ScaledPixels(qx), gpui::ScaledPixels(qy)),
                        size: gpui::size(gpui::ScaledPixels(qw), gpui::ScaledPixels(qh)),
                    },
                    content_mask: gpui::ContentMask {
                        bounds: gpui::Bounds {
                            origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                            size: gpui::size(gpui::ScaledPixels(256.), gpui::ScaledPixels(256.)),
                        },
                    },
                    background: color,
                    ..Default::default()
                });
            }
            scene.finish();
            scene
        };
        let scene_a = make(10., 10.);
        let scene_b = make(20., 14.);

        renderer.render_scene(&scene_a, viewport).unwrap();
        let damage = gpui::Bounds {
            origin: gpui::point(DevicePixels(8), DevicePixels(8)),
            size: gpui::size(DevicePixels(36), DevicePixels(30)),
        };
        renderer
            .render_scene_damaged(&scene_b, viewport, Some(damage))
            .unwrap();
        let partial = renderer.read_image().unwrap();
        let full = renderer.render_scene_to_image(&scene_b, viewport).unwrap();
        assert_eq!(partial, full);
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_custom_pass_larger_than_the_viewport_limit_is_an_error() -> anyhow::Result<()> {
        const SHADER: &str = "
            @group(0) @binding(0) var<uniform> color: vec4<f32>;

            @vertex
            fn vertex() -> @builtin(position) vec4<f32> {
                return vec4<f32>(0.0, 0.0, 0.0, 1.0);
            }

            @fragment
            fn fragment() -> @location(0) vec4<f32> {
                return color;
            }
        ";

        let mut renderer = WgpuHeadlessRenderer::new()?;
        let bounds = gpui::Bounds {
            origin: Default::default(),
            size: gpui::size(gpui::ScaledPixels(8.), gpui::ScaledPixels(100_000.)),
        };
        let mut scene = Scene::default();
        let result = renderer.paint_custom(
            &mut scene,
            gpui::CustomPass {
                bounds,
                content_mask: gpui::ContentMask { bounds },
                source: SHADER,
                vertex: "vertex",
                fragment: "fragment",
                uniforms: &[0.; 4],
                vertices: &[],
                vertex_count: 3,
            },
            None,
        );
        assert!(result.is_err());
        scene.finish();
        renderer.render_scene_to_image(&scene, device_size(8, 8))?;
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_partial_redraw_clips_custom_passes_to_the_damage() -> anyhow::Result<()> {
        // One triangle that covers the whole viewport.
        const SHADER: &str = "
            @group(0) @binding(0) var<uniform> color: vec4<f32>;

            @vertex
            fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
                let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
                return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
            }

            @fragment
            fn fragment() -> @location(0) vec4<f32> {
                return color;
            }
        ";

        let viewport = device_size(64, 64);
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let bounds = gpui::Bounds {
            origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
            size: gpui::size(gpui::ScaledPixels(64.), gpui::ScaledPixels(64.)),
        };
        let content_mask = gpui::ContentMask { bounds };
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::Quad {
            bounds,
            content_mask,
            background: gpui::white().into(),
            ..Default::default()
        });
        // Half transparent black darkens a pixel again each time it is blended over it.
        renderer.paint_custom(
            &mut scene,
            gpui::CustomPass {
                bounds,
                content_mask,
                source: SHADER,
                vertex: "vertex",
                fragment: "fragment",
                uniforms: &[0., 0., 0., 0.5],
                vertices: &[],
                vertex_count: 3,
            },
            None,
        )?;
        scene.finish();

        let full = renderer.render_scene_to_image(&scene, viewport)?;
        let damage = gpui::Bounds {
            origin: gpui::point(DevicePixels(8), DevicePixels(8)),
            size: gpui::size(DevicePixels(16), DevicePixels(16)),
        };
        renderer.render_scene_damaged(&scene, viewport, Some(damage))?;
        assert_eq!(renderer.read_image()?, full);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_custom_pass_with_a_bad_shader_is_an_error() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        let result = renderer.paint_custom(
            &mut scene,
            gpui::CustomPass {
                bounds: Default::default(),
                content_mask: Default::default(),
                source: "not a shader",
                vertex: "vertex",
                fragment: "fragment",
                uniforms: &[0.],
                vertices: &[],
                vertex_count: 3,
            },
            None,
        );
        assert!(result.is_err());
        scene.finish();
        renderer.render_scene_to_image(&scene, device_size(8, 8))?;
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn continuous_corners_match_core_animation() {
        use gpui::PlatformHeadlessRenderer as _;

        // The top row of a white box of 120 by 120 pixels whose corners have a radius of 20, as
        // Core Animation draws it.
        const TOP_ROW: [u8; 30] = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 17, 62, 96, 127, 153, 172, 189, 201, 212,
            219, 226, 231, 237, 242, 247, 251,
        ];
        let bounds = gpui::Bounds {
            origin: Default::default(),
            size: gpui::size(gpui::ScaledPixels(120.), gpui::ScaledPixels(120.)),
        };
        let content_mask = gpui::ContentMask { bounds };
        let quad = gpui::Quad {
            bounds,
            content_mask,
            corner_radii: gpui::Corners::all(gpui::ScaledPixels(20.)),
            corner_curve: gpui::CornerCurve::Continuous,
            ..Default::default()
        };
        let fill = gpui::Quad {
            background: gpui::white().into(),
            ..quad
        };
        let border = gpui::Quad {
            border_color: gpui::white(),
            border_widths: gpui::Edges::all(gpui::ScaledPixels(2.)),
            ..quad
        };
        let shadow = gpui::Shadow {
            order: 0,
            blur_radius: Default::default(),
            bounds,
            corner_radii: Default::default(),
            content_mask,
            color: gpui::white(),
            shape_bounds: bounds,
            shape_corner_radii: quad.corner_radii,
            inset: Default::default(),
            corner_curve: quad.corner_curve,
            pad: 0,
        };

        let viewport = gpui::size(DevicePixels(120), DevicePixels(120));
        let mut renderer = WgpuHeadlessRenderer::new().unwrap();
        for primitive in [
            gpui::Primitive::from(fill),
            gpui::Primitive::from(border),
            gpui::Primitive::from(shadow),
        ] {
            let mut scene = Scene::default();
            scene.insert_primitive(gpui::Quad {
                bounds,
                content_mask,
                background: gpui::black().into(),
                ..Default::default()
            });
            scene.insert_primitive(primitive);
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, viewport).unwrap();
            for (column, &expected) in TOP_ROW.iter().enumerate() {
                let [actual, ..] = image.pixels()[column];
                assert!(
                    actual.abs_diff(expected) <= 8,
                    "column {column} was {actual}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn wgpu_visible_runs_split_and_respect_content_mask() {
        let mk_quad = |x: f32, y: f32, w: f32, h: f32, mask_x: f32| gpui::Quad {
            bounds: gpui::Bounds {
                origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                size: gpui::size(gpui::ScaledPixels(w), gpui::ScaledPixels(h)),
            },
            content_mask: gpui::ContentMask {
                bounds: gpui::Bounds {
                    origin: gpui::point(gpui::ScaledPixels(mask_x), gpui::ScaledPixels(0.)),
                    size: gpui::size(gpui::ScaledPixels(40.), gpui::ScaledPixels(40.)),
                },
            },
            ..Default::default()
        };
        let quads = [
            mk_quad(10., 10., 10., 10., 0.),
            mk_quad(100., 10., 10., 10., 0.),
            mk_quad(12., 12., 10., 10., 100.),
            mk_quad(14., 14., 10., 10., 0.),
            mk_quad(16., 16., 10., 10., 0.),
        ];
        let damage = DamageRect::from_scissor((8, 8, 16, 16));
        let mut runs = Vec::new();
        for_each_visible_run(
            &quads,
            0..quads.len(),
            Some(damage),
            |q| damage_intersects_clipped(Some(damage), q.bounds, &q.content_mask),
            |run| runs.push(run),
        );
        assert_eq!(runs, vec![0..1, 3..5]);
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_partial_redraw_matches_full_redraw_with_mixed_culled_batches() {
        use gpui::PlatformHeadlessRenderer as _;

        let viewport = gpui::size(DevicePixels(256), DevicePixels(256));
        let mut renderer = WgpuHeadlessRenderer::new().unwrap();
        let full_mask = gpui::ContentMask {
            bounds: gpui::Bounds {
                origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                size: gpui::size(gpui::ScaledPixels(256.), gpui::ScaledPixels(256.)),
            },
        };
        let make = |spinner_x: f32, spinner_y: f32| {
            let mut scene = Scene::default();
            scene.insert_primitive(gpui::Quad {
                bounds: gpui::Bounds {
                    origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                    size: gpui::size(gpui::ScaledPixels(256.), gpui::ScaledPixels(256.)),
                },
                content_mask: full_mask,
                background: gpui::rgb(0x18222c).into(),
                ..Default::default()
            });
            for i in 0..80 {
                let x = ((i * 29) % 210) as f32;
                let y = ((i * 37) % 210) as f32;
                scene.insert_primitive(gpui::Quad {
                    bounds: gpui::Bounds {
                        origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                        size: gpui::size(gpui::ScaledPixels(24.), gpui::ScaledPixels(16.)),
                    },
                    content_mask: full_mask,
                    background: gpui::hsla(0.55, 0.4, 0.4, if i % 2 == 0 { 1.0 } else { 0.5 })
                        .into(),
                    ..Default::default()
                });
                if i % 4 == 0 {
                    scene.insert_primitive(gpui::Shadow {
                        blur_radius: gpui::ScaledPixels(6.),
                        bounds: gpui::Bounds {
                            origin: gpui::point(
                                gpui::ScaledPixels(x - 6.),
                                gpui::ScaledPixels(y - 6.),
                            ),
                            size: gpui::size(gpui::ScaledPixels(36.), gpui::ScaledPixels(28.)),
                        },
                        shape_bounds: gpui::Bounds {
                            origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                            size: gpui::size(gpui::ScaledPixels(24.), gpui::ScaledPixels(16.)),
                        },
                        content_mask: full_mask,
                        color: gpui::hsla(0.0, 0.0, 0.0, 0.35),
                        corner_radii: Default::default(),
                        shape_corner_radii: Default::default(),
                        inset: Default::default(),
                        order: Default::default(),
                        corner_curve: Default::default(),
                        pad: 0,
                    });
                }
                if i % 3 == 0 {
                    scene.insert_primitive(gpui::Underline {
                        order: Default::default(),
                        wave_thickness: gpui::ScaledPixels(2.),
                        bounds: gpui::Bounds {
                            origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y + 12.)),
                            size: gpui::size(gpui::ScaledPixels(20.), gpui::ScaledPixels(2.)),
                        },
                        content_mask: full_mask,
                        color: gpui::hsla(0.1, 0.8, 0.6, 0.9),
                        thickness: gpui::ScaledPixels(2.),
                        wavy: Default::default(),
                    });
                }
            }
            scene.insert_primitive(gpui::Quad {
                bounds: gpui::Bounds {
                    origin: gpui::point(
                        gpui::ScaledPixels(spinner_x),
                        gpui::ScaledPixels(spinner_y),
                    ),
                    size: gpui::size(gpui::ScaledPixels(22.), gpui::ScaledPixels(22.)),
                },
                content_mask: full_mask,
                background: gpui::rgb(0x568fd6).into(),
                ..Default::default()
            });
            scene.finish();
            scene
        };
        let scene_a = make(110., 110.);
        let scene_b = make(114., 112.);
        renderer.render_scene(&scene_a, viewport).unwrap();
        let damage = gpui::Bounds {
            origin: gpui::point(DevicePixels(108), DevicePixels(108)),
            size: gpui::size(DevicePixels(30), DevicePixels(28)),
        };
        renderer
            .render_scene_damaged(&scene_b, viewport, Some(damage))
            .unwrap();
        let partial = renderer.read_image().unwrap();
        let full = renderer.render_scene_to_image(&scene_b, viewport).unwrap();
        assert_eq!(partial, full);
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_empty_batches_leave_no_gaps_in_instance_data() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        let mut offset = 0;
        let bindings = renderer.core.write_instances(&scene, &mut offset)?;
        assert_eq!(offset, 0);
        assert!(bindings.quads.bind_group.is_none());
        assert!(bindings.path_tiles.tiles.bind_group.is_none());
        assert!(bindings.polychrome_sprites.bind_group.is_none());
        let scratch = PathScratch::default();
        assert_eq!(
            renderer.core.frame_instance_data_bytes(&scene, &scratch),
            Some(0)
        );

        scene.insert_primitive(composite_quad(0., 0., 8., 8.));
        scene.finish();
        let expected = renderer.core.advance_instance_offset(0, &scene.quads);
        renderer.core.write_instances(&scene, &mut offset)?;
        assert_eq!(Some(offset), expected);
        assert_eq!(
            renderer.core.frame_instance_data_bytes(&scene, &scratch),
            expected
        );

        let viewport = device_size(16, 8);
        let red = renderer.render_scene_to_image(&scene, viewport)?;
        let empty = renderer.render_scene_to_image(&Scene::default(), viewport)?;
        let restored = renderer.render_scene_to_image(&scene, viewport)?;
        assert_eq!(red.pixels()[0], [0, 0, 255, 255]);
        assert_eq!(empty.pixels()[0], [0, 0, 0, 255]);
        assert_eq!(red, restored);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_a_frame_that_fits_does_not_grow_for_empty_batches() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let capacity = renderer.instance_data_capacity();
        let count = capacity as usize / std::mem::size_of::<Quad>();
        let mut scene = Scene::default();
        for x in 0..count {
            scene.insert_primitive(composite_quad(x as f32, 0., 1., 1.));
        }
        scene.finish();
        let viewport = device_size(count as i32, 1);
        let image = renderer.render_scene_to_image(&scene, viewport)?;
        assert_eq!(image.pixels()[count - 1], [0, 0, 255, 255]);
        assert_eq!(renderer.instance_data_capacity(), capacity);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_instance_data_starts_at_64_kib_and_grows_in_one_step() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        assert_eq!(renderer.instance_data_capacity(), 64 * 1024);
        assert_eq!(renderer.instance_data_reallocation_count(), 0);

        let mask = ContentMask {
            bounds: Bounds {
                origin: Point::default(),
                size: Size {
                    width: 64.0.into(),
                    height: 64.0.into(),
                },
            },
        };
        let mut small_scene = Scene::default();
        for i in 0..32u32 {
            let mut quad = composite_quad(0.0, 0.0, 16.0, 16.0);
            quad.order = i;
            small_scene.insert_primitive(quad);
        }
        small_scene.finish();
        renderer.render_scene(&small_scene, device_size(64, 64))?;
        assert_eq!(renderer.instance_data_capacity(), 64 * 1024);
        assert_eq!(renderer.instance_data_reallocation_count(), 0);

        let mut large_scene = Scene::default();
        for i in 0..1_100u32 {
            let mut quad = composite_quad((i % 48) as f32, ((i / 48) % 48) as f32, 8.0, 8.0);
            quad.order = i;
            large_scene.insert_primitive(quad);
        }
        for i in 0..700u32 {
            large_scene.insert_primitive(Shadow {
                order: 2_000 + i,
                blur_radius: 4.0.into(),
                bounds: Bounds {
                    origin: Point::new(2.0.into(), 2.0.into()),
                    size: Size::new(16.0.into(), 16.0.into()),
                },
                shape_bounds: Bounds {
                    origin: Point::new(4.0.into(), 4.0.into()),
                    size: Size::new(12.0.into(), 12.0.into()),
                },
                content_mask: mask,
                color: gpui::hsla(0.0, 0.0, 0.0, 0.25),
                corner_radii: Corners::default(),
                shape_corner_radii: Corners::default(),
                inset: Default::default(),
                corner_curve: Default::default(),
                pad: 0,
            });
        }
        for i in 0..400u32 {
            large_scene.insert_primitive(Underline {
                order: 3_000 + i,
                wave_thickness: 2.0.into(),
                bounds: Bounds {
                    origin: Point::new(0.0.into(), ScaledPixels((i % 40) as f32)),
                    size: Size::new(24.0.into(), 2.0.into()),
                },
                content_mask: mask,
                color: gpui::blue(),
                thickness: 2.0.into(),
                wavy: Default::default(),
            });
        }
        let mut front = composite_quad(0.0, 0.0, 4.0, 4.0);
        front.order = 10_000;
        front.background = gpui::rgb(0x00ff00).into();
        front.border_color = gpui::rgb(0x00ff00).into();
        large_scene.insert_primitive(front);
        large_scene.finish();

        let rendered = renderer.render_scene_to_image(&large_scene, device_size(64, 64))?;
        assert_eq!(renderer.instance_data_capacity(), 512 * 1024);
        assert_eq!(renderer.instance_data_reallocation_count(), 1);
        assert_eq!(rendered.pixels()[0], [0, 255, 0, 255]);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn wgpu_instance_data_and_path_scratch_shrink_after_sustained_low_usage() -> anyhow::Result<()>
    {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = device_size(64, 64);
        let path_mask = ContentMask {
            bounds: gpui::Bounds {
                origin: gpui::point(gpui::px(0.), gpui::px(0.)),
                size: gpui::size(gpui::px(64.), gpui::px(64.)),
            },
        };

        let mut spike_scene = Scene::default();
        for i in 0..4_000u32 {
            let mut quad = composite_quad((i % 32) as f32, ((i / 32) % 32) as f32, 16.0, 16.0);
            quad.order = i;
            spike_scene.insert_primitive(quad);
        }
        for i in 0..450u32 {
            let ox = (i % 32) as f32;
            let mut builder = gpui::PathBuilder::fill();
            builder.move_to(gpui::point(gpui::px(ox), gpui::px(0.)));
            builder.line_to(gpui::point(gpui::px(ox + 24.), gpui::px(0.)));
            builder.line_to(gpui::point(gpui::px(ox + 12.), gpui::px(24.)));
            builder.close();
            let path = builder.build()?;
            spike_scene.insert_primitive(PaintedPath::new(
                path,
                1.0,
                path_mask,
                gpui::blue().into(),
            ));
        }
        spike_scene.finish();

        renderer.render_scene(&spike_scene, viewport)?;
        assert_eq!(renderer.instance_data_capacity(), 1024 * 1024);
        assert!(renderer.path_scratch_capacity_bytes() > MAX_IDLE_PATH_SCRATCH_BYTES);

        let mut small_scene = Scene::default();
        small_scene.insert_primitive(composite_quad(0.0, 0.0, 64.0, 64.0));
        small_scene.finish();

        for _ in 0..30 {
            renderer.render_scene(&small_scene, viewport)?;
        }

        let mut medium_scene = Scene::default();
        for i in 0..1_800u32 {
            let mut quad = composite_quad(0.0, 0.0, 16.0, 16.0);
            quad.order = i;
            medium_scene.insert_primitive(quad);
        }
        medium_scene.finish();
        renderer.render_scene(&medium_scene, viewport)?;
        assert_eq!(renderer.instance_data_capacity(), 1024 * 1024);

        for _ in 0..(INSTANCE_DATA_SHRINK_FRAMES - 1) {
            renderer.render_scene(&small_scene, viewport)?;
        }
        assert_eq!(renderer.instance_data_capacity(), 1024 * 1024);

        let image = renderer.render_scene_to_image(&small_scene, viewport)?;
        assert_eq!(renderer.instance_data_capacity(), 64 * 1024);
        assert_eq!(renderer.path_scratch_capacity_bytes(), 0);
        assert_eq!(image.pixels()[0], [0, 0, 255, 255]);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn depth_texture_uses_unorm16_only_when_quad_depths_stay_separate() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let viewport = device_size(64, 48);

        let mut small_scene = Scene::default();
        small_scene.insert_primitive(composite_quad(0.0, 0.0, 16.0, 16.0));
        small_scene.finish();
        renderer.render_scene(&small_scene, viewport)?;
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 2);

        let mut boundary_scene = Scene::default();
        for index in 0..32_766u32 {
            let mut quad = composite_quad(0.0, 0.0, 16.0, 16.0);
            quad.order = index;
            boundary_scene.insert_primitive(quad);
        }
        let mut front = composite_quad(0.0, 0.0, 16.0, 16.0);
        front.order = 32_766;
        front.background = gpui::rgb(0x00ff00).into();
        front.border_color = gpui::rgb(0x00ff00).into();
        boundary_scene.insert_primitive(front);
        boundary_scene.finish();
        let boundary_image = renderer.render_scene_to_image(&boundary_scene, viewport)?;
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 2);
        assert_eq!(boundary_image.pixels()[0], [0, 255, 0, 255]);

        let mut large_scene = Scene::default();
        for index in 0..32_768u32 {
            let mut quad = composite_quad(0.0, 0.0, 16.0, 16.0);
            quad.order = index;
            large_scene.insert_primitive(quad);
        }
        large_scene.finish();
        renderer.render_scene(&large_scene, viewport)?;
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 4);

        let quad = composite_quad(0.0, 0.0, 16.0, 16.0);
        let mut custom_scene = Scene::default();
        let uniforms = [0.0; 4];
        renderer.paint_custom(
            &mut custom_scene,
            CustomPass {
                bounds: quad.bounds,
                content_mask: quad.content_mask,
                source: r#"
struct Uniforms {
    values: vec4<f32>,
};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[index], 0.0, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(uniforms.values.x, 0.0, 0.0, 1.0);
}
"#,
                vertex: "vs_main",
                fragment: "fs_main",
                uniforms: &uniforms,
                vertices: &[],
                vertex_count: 3,
            },
            None,
        )?;
        custom_scene.finish();
        renderer.render_scene(&custom_scene, viewport)?;
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 4);
        Ok(())
    }

    #[test]
    fn wgpu_instance_texture_dimensions_cover_startup_growth_and_non_power_of_two_limits() {
        assert_eq!(
            WgpuRendererCore::instance_texture_dimensions(64 * 1024, 16_384),
            (4_096, 1, 64 * 1024)
        );
        assert_eq!(
            WgpuRendererCore::instance_texture_dimensions(512 * 1024, 16_384),
            (16_384, 2, 512 * 1024)
        );
        assert_eq!(
            WgpuRendererCore::instance_texture_dimensions(64 * 1024, 2_048),
            (2_048, 2, 64 * 1024)
        );
        let (width, height, capacity) =
            WgpuRendererCore::instance_texture_dimensions(64 * 1024, 2_000);
        assert_eq!((width, height, capacity), (2_000, 3, 96_000));
        assert_eq!(
            WgpuRendererCore::instance_texture_dimensions(capacity, 2_000).2,
            capacity
        );
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn release_surface_attachments_drops_depth_path_scratch_and_retired_group_targets()
    -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = recorded_group_scene(4.0, 4.0, 32.0, 24.0);
        let mut builder = gpui::PathBuilder::fill();
        builder.move_to(gpui::point(gpui::px(4.), gpui::px(4.)));
        builder.line_to(gpui::point(gpui::px(28.), gpui::px(4.)));
        builder.line_to(gpui::point(gpui::px(16.), gpui::px(20.)));
        builder.close();
        let path = builder.build()?;
        scene.insert_primitive(PaintedPath::new(
            path,
            1.0,
            ContentMask {
                bounds: gpui::Bounds {
                    origin: gpui::point(gpui::px(0.), gpui::px(0.)),
                    size: gpui::size(gpui::px(64.), gpui::px(48.)),
                },
            },
            gpui::blue().into(),
        ));
        scene.finish();

        renderer.render_scene(&scene, device_size(64, 48))?;
        renderer.retire_group_targets()?;
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 2);
        assert_eq!(renderer.cached_group_target_count(), 1);
        assert!(renderer.path_scratch_capacity_bytes() > 0);

        renderer.release_surface_attachments();
        assert_eq!(renderer.depth_texture_bytes(), 0);
        assert_eq!(renderer.cached_group_target_count(), 0);
        assert_eq!(renderer.path_scratch_capacity_bytes(), 0);

        let recovered = renderer.render_scene_to_image(&scene, device_size(64, 48))?;
        assert_eq!(recovered.size(), device_size(64, 48));
        assert_eq!(renderer.depth_texture_bytes(), 64 * 48 * 2);
        Ok(())
    }
}

#[derive(Copy, Clone, Debug)]
struct DamageRect {
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
}

impl DamageRect {
    fn from_scissor((x, y, w, h): (u32, u32, u32, u32)) -> Self {
        Self {
            left: x as f32 - 1.0,
            top: y as f32 - 1.0,
            right: (x.saturating_add(w)) as f32 + 1.0,
            bottom: (y.saturating_add(h)) as f32 + 1.0,
        }
    }

    #[inline]
    fn intersects_clipped(
        self,
        bounds: gpui::Bounds<gpui::ScaledPixels>,
        content_mask: &gpui::ContentMask<gpui::ScaledPixels>,
    ) -> bool {
        let left = bounds.origin.x.0.max(content_mask.bounds.origin.x.0);
        let top = bounds.origin.y.0.max(content_mask.bounds.origin.y.0);
        let right = (bounds.origin.x.0 + bounds.size.width.0)
            .min(content_mask.bounds.origin.x.0 + content_mask.bounds.size.width.0);
        let bottom = (bounds.origin.y.0 + bounds.size.height.0)
            .min(content_mask.bounds.origin.y.0 + content_mask.bounds.size.height.0);
        right > left
            && bottom > top
            && right > self.left
            && left < self.right
            && bottom > self.top
            && top < self.bottom
    }
}

#[inline]
fn damage_intersects_clipped(
    damage: Option<DamageRect>,
    bounds: gpui::Bounds<gpui::ScaledPixels>,
    content_mask: &gpui::ContentMask<gpui::ScaledPixels>,
) -> bool {
    match damage {
        Some(rect) => rect.intersects_clipped(bounds, content_mask),
        None => true,
    }
}

fn for_each_visible_run<T>(
    items: &[T],
    range: Range<usize>,
    damage: Option<DamageRect>,
    mut is_visible: impl FnMut(&T) -> bool,
    mut draw: impl FnMut(Range<usize>),
) {
    if range.is_empty() {
        return;
    }
    if damage.is_none() {
        draw(range);
        return;
    }
    let mut run_start: Option<usize> = None;
    for index in range.clone() {
        if is_visible(&items[index]) {
            run_start.get_or_insert(index);
        } else if let Some(start) = run_start.take() {
            draw(start..index);
        }
    }
    if let Some(start) = run_start {
        draw(start..range.end);
    }
}

fn for_each_visible_path_tile_run(
    paths: &[PaintedPath],
    tiles_start: usize,
    damage: Option<DamageRect>,
    mut draw: impl FnMut(Range<usize>),
) {
    if paths.is_empty() {
        return;
    }
    let Some(rect) = damage else {
        let total: usize = paths.iter().map(PaintedPath::tile_count).sum();
        if total > 0 {
            draw(tiles_start..tiles_start + total);
        }
        return;
    };
    let mut cursor = tiles_start;
    let mut run_start: Option<usize> = None;
    for path in paths {
        let count = path.tile_count();
        if count == 0 {
            continue;
        }
        if rect.intersects_clipped(path.bounds(), path.content_mask()) {
            run_start.get_or_insert(cursor);
        } else if let Some(start) = run_start.take() {
            draw(start..cursor);
        }
        cursor += count;
    }
    if let Some(start) = run_start {
        draw(start..cursor);
    }
}

fn clamp_wgpu_scissor(
    bounds: gpui::Bounds<DevicePixels>,
    viewport_size: Size<DevicePixels>,
) -> Option<(u32, u32, u32, u32)> {
    let left = bounds.origin.x.0.max(0).min(viewport_size.width.0);
    let top = bounds.origin.y.0.max(0).min(viewport_size.height.0);
    let right = bounds
        .origin
        .x
        .0
        .saturating_add(bounds.size.width.0)
        .max(0)
        .min(viewport_size.width.0);
    let bottom = bounds
        .origin
        .y
        .0
        .saturating_add(bounds.size.height.0)
        .max(0)
        .min(viewport_size.height.0);
    let width = right - left;
    let height = bottom - top;
    if width <= 0 || height <= 0 {
        None
    } else {
        Some((left as u32, top as u32, width as u32, height as u32))
    }
}
