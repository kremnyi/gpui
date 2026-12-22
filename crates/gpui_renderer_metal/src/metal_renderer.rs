use crate::metal_atlas::MetalAtlas;
use anyhow::{Context as _, Result};
use block2::RcBlock;
#[cfg(any(test, feature = "headless-renderer"))]
use gpui::BgraImage;
use gpui::{
    AtlasTextureId, Bounds, ContentMask, DevicePixels, PaintSurface, PaintedPath, PrimitiveBatch,
    ScaledPixels, Scene, Size, quad_depth, quad_depth_scale, size,
};
use objc2::{Message, rc::Retained, runtime::ProtocolObject};
use objc2_core_foundation::{CFRetained, CFType, CGSize};
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceDisplayP3};
use objc2_core_video::{
    CVImageBuffer, CVMetalTexture, CVMetalTextureCache, CVMetalTextureGetTexture,
    CVPixelBufferGetHeight, CVPixelBufferGetHeightOfPlane, CVPixelBufferGetPixelFormatType,
    CVPixelBufferGetWidth, CVPixelBufferGetWidthOfPlane, kCVImageBufferYCbCrMatrix_ITU_R_709_2,
    kCVImageBufferYCbCrMatrixKey, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVReturnSuccess,
};
use objc2_foundation::{NSProcessInfo, NSRange, NSString};
#[cfg(any(test, feature = "bench-support"))]
use objc2_metal::MTLCommandBufferStatus;
#[cfg(target_os = "macos")]
use objc2_metal::MTLCopyAllDevices;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLBuffer, MTLClearColor, MTLCommandBuffer,
    MTLCommandEncoder, MTLCommandQueue, MTLCompareFunction, MTLCreateSystemDefaultDevice,
    MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice, MTLDrawable, MTLGPUFamily,
    MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLRenderPipelineDescriptor, MTLRenderPipelineState,
    MTLResourceOptions, MTLScissorRect, MTLStorageMode, MTLStoreAction, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage, MTLViewport,
};
#[cfg(any(test, feature = "headless-renderer"))]
use objc2_metal::{MTLBlitCommandEncoder, MTLOrigin, MTLRegion, MTLSize};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use parking_lot::Mutex;

#[cfg(feature = "bench-support")]
use std::collections::VecDeque;
use std::{cell::Cell, mem, mem::MaybeUninit, ops::Range, ptr, rc::Rc, slice, sync::Arc};

#[cfg(not(feature = "runtime_shaders"))]
const SHADERS_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders.metallib"));
#[cfg(feature = "runtime_shaders")]
const SHADERS_SOURCE_FILE: &str = include_str!(concat!(env!("OUT_DIR"), "/stitched_shaders.metal"));
/// Metal requires the offset a buffer is bound at to be 256-byte aligned.
const INSTANCE_BUFFER_ALIGNMENT: usize = 256;
const INITIAL_INSTANCE_BUFFER_SIZE: usize = 64 * 1024;
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;
const INSTANCE_BUFFER_SHRINK_DIVISOR: usize = 4;
const INSTANCE_BUFFER_SHRINK_FRAMES: u32 = 64;

pub type Context = Arc<Mutex<InstanceBufferPool>>;
pub type Renderer = MetalRenderer;

pub fn new_renderer(
    context: self::Context,
    transparent: bool,
    use_display_p3: bool,
) -> Result<Renderer> {
    MetalRenderer::new(context, transparent, use_display_p3)
}

pub struct InstanceBufferPool {
    buffer_size: usize,
    buffers: Vec<InstanceBuffer>,
    low_usage_frames: u32,
    peak_low_usage: usize,
}

impl Default for InstanceBufferPool {
    fn default() -> Self {
        Self {
            buffer_size: INITIAL_INSTANCE_BUFFER_SIZE,
            buffers: Vec::new(),
            low_usage_frames: 0,
            peak_low_usage: 0,
        }
    }
}

struct InstanceBuffer {
    metal_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    size: usize,
    /// How many bytes its last frame wrote, including those in smaller buffers.
    used: usize,
}

// SAFETY: Each buffer has one CPU writer and returns to the mutex-protected pool only after GPU completion.
unsafe impl Send for InstanceBuffer {}

impl InstanceBufferPool {
    pub(crate) fn reset(&mut self, buffer_size: usize) {
        self.buffer_size = buffer_size;
        self.buffers.clear();
        self.low_usage_frames = 0;
        self.peak_low_usage = 0;
    }

    fn acquire(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        unified_memory: bool,
    ) -> Result<InstanceBuffer> {
        if let Some(buffer) = self.buffers.pop() {
            return Ok(buffer);
        }
        let options = if unified_memory {
            MTLResourceOptions::StorageModeShared
                // Buffers are write only which can benefit from the combined cache
                // https://developer.apple.com/documentation/metal/mtlresourceoptions/cpucachemodewritecombined
                | MTLResourceOptions::CPUCacheModeWriteCombined
        } else {
            MTLResourceOptions::StorageModeManaged
        };
        let buffer = device
            .newBufferWithLength_options(self.buffer_size, options)
            .with_context(|| format!("allocating {}-byte instance buffer", self.buffer_size))?;
        Ok(InstanceBuffer {
            metal_buffer: buffer,
            size: self.buffer_size,
            used: 0,
        })
    }

    fn release(&mut self, buffer: InstanceBuffer) {
        if buffer.size != self.buffer_size {
            return;
        }
        if self.buffer_size > INITIAL_INSTANCE_BUFFER_SIZE
            && buffer.used <= self.buffer_size / INSTANCE_BUFFER_SHRINK_DIVISOR
        {
            self.peak_low_usage = self.peak_low_usage.max(buffer.used);
            self.low_usage_frames += 1;
            if self.low_usage_frames >= INSTANCE_BUFFER_SHRINK_FRAMES {
                let buffer_size = (self.peak_low_usage * 2)
                    .next_power_of_two()
                    .max(INITIAL_INSTANCE_BUFFER_SIZE);
                self.reset(buffer_size);
                return;
            }
        } else {
            self.low_usage_frames = 0;
            self.peak_low_usage = 0;
        }
        self.buffers.push(buffer)
    }
}

mod custom;
mod effect;
mod group_targets;
pub use custom::BackdropBlur;
pub use effect::EffectRenderer;
use group_targets::GroupTargetPool;
pub enum FrameEvent {
    Encoded { waited: f64, encoded: f64 },
    Completed { started: f64, ended: f64 },
    Presented(f64),
}

pub type FrameObserver = Arc<dyn Fn(FrameEvent) + Send + Sync>;

pub struct MetalRenderer {
    pub observer: Option<FrameObserver>,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    custom: custom::Cache,
    effects: effect::Effects,
    layer: Option<Retained<CAMetalLayer>>,
    is_apple_gpu: bool,
    is_unified_memory: bool,
    presents_with_transaction: bool,
    /// For headless rendering, tracks whether output should be opaque
    opaque: bool,
    /// Whether the last scene drawn to the layer let native views show through it.
    shows_native_views: bool,
    command_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Holds the offscreen passes encoded since the last frame, for the next one to continue.
    offscreen: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    path_tiles_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    shadows_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    quads_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    opaque_quads_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    underlines_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    monochrome_sprites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    polychrome_sprites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    surfaces_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    native_views_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    clear_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    depth_write_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    depth_test_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    /// The last used comes first.
    depth_textures: Vec<Retained<ProtocolObject<dyn MTLTexture>>>,
    instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    sprite_atlas: Rc<MetalAtlas>,
    core_video_texture_cache: CFRetained<CVMetalTextureCache>,
    drawable_damage: Vec<(usize, Option<Bounds<DevicePixels>>)>,
    last_drawable_size: Option<Size<DevicePixels>>,
    /// Offscreen render target reused across `render_scene` calls when
    /// rendering headlessly without reading pixels back.
    #[cfg(any(test, feature = "headless-renderer"))]
    headless_render_target: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    group_targets: GroupTargetPool,
}

impl MetalRenderer {
    /// Creates a new MetalRenderer with a CAMetalLayer for window-based rendering.
    pub fn new(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        transparent: bool,
        use_display_p3: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = CAMetalLayer::new();
        Self::configure_layer(&layer, &device, transparent, use_display_p3);
        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    /// Creates a renderer for a CAMetalLayer owned by a platform view, such as
    /// the backing layer UIKit creates for a view whose `layerClass` is
    /// `CAMetalLayer`. The renderer retains the layer.
    pub fn from_layer(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        layer: &CAMetalLayer,
        transparent: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = layer.retain();
        Self::configure_layer(&layer, &device, transparent, false);
        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    fn configure_layer(
        layer: &CAMetalLayer,
        device: &ProtocolObject<dyn MTLDevice>,
        transparent: bool,
        use_display_p3: bool,
    ) {
        layer.setDevice(Some(device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        if use_display_p3 {
            // SAFETY: The constant is extern, from Core Graphics
            let display_p3_name = unsafe { kCGColorSpaceDisplayP3 };
            if let Some(display_p3_color_space) = CGColorSpace::with_name(Some(display_p3_name)) {
                layer.setColorspace(Some(&display_p3_color_space));
            } else {
                log::error!("unable to create the Display P3 color space");
            }
        }
        // Support direct-to-display rendering if the window is not transparent
        // https://developer.apple.com/documentation/metal/managing-your-game-window-for-metal-in-macos
        layer.setOpaque(!transparent);
        layer.setMaximumDrawableCount(3);
        layer.setNeedsDisplayOnBoundsChange(true);
        // UIKit sizes a view's backing layer itself; only AppKit-hosted
        // layers need to track their superlayer's bounds.
        #[cfg(target_os = "macos")]
        layer.setAutoresizingMask(
            objc2_quartz_core::CAAutoresizingMask::LayerWidthSizable
                | objc2_quartz_core::CAAutoresizingMask::LayerHeightSizable,
        );
    }

    /// Creates a new headless MetalRenderer for offscreen rendering without a window.
    ///
    /// This renderer can render scenes to images without requiring a CAMetalLayer,
    /// window, or AppKit. Use `render_scene_to_image()` to render scenes.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn new_headless(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>) -> Result<Self> {
        let device = Self::create_device()?;
        Self::new_internal(device, None, true, instance_buffer_pool)
    }

    #[cfg(target_os = "macos")]
    fn create_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        // Prefer low‐power integrated GPUs on Intel Mac. On Apple
        // Silicon, there is only ever one GPU, so this is equivalent to
        // `metal::Device::system_default()`.
        if let Some(device) = MTLCopyAllDevices()
            .iter()
            .min_by_key(|device| (device.isRemovable(), !device.isLowPower()))
        {
            Ok(device)
        } else {
            // For some reason `all()` can return an empty list, see https://github.com/zed-industries/zed/issues/37689
            // In that case, we fall back to the system default device.
            log::error!(
                "Unable to enumerate Metal devices; attempting to use system default device"
            );
            Self::system_default_device()
        }
    }

    #[cfg(target_os = "ios")]
    fn create_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        Self::system_default_device()
    }

    fn system_default_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        MTLCreateSystemDefaultDevice().context("accessing a compatible Metal device")
    }

    fn new_internal(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        layer: Option<Retained<CAMetalLayer>>,
        opaque: bool,
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    ) -> Result<Self> {
        #[cfg(feature = "runtime_shaders")]
        let library = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(SHADERS_SOURCE_FILE),
                Some(&objc2_metal::MTLCompileOptions::new()),
            )
            .context("building Metal library")?;
        #[cfg(not(feature = "runtime_shaders"))]
        let library = device
            .newLibraryWithData_error(&dispatch2::DispatchData::from_static_bytes(
                SHADERS_METALLIB,
            ))
            .context("loading Metal library")?;

        // Shared memory can be used only if CPU and GPU share the same memory space.
        // https://developer.apple.com/documentation/metal/setting-resource-storage-modes
        // iOS does not support managed resources. Its simulator may report a
        // non-unified host GPU even though resources must still use shared storage.
        let is_unified_memory = cfg!(target_os = "ios") || device.hasUnifiedMemory();
        // Only Apple GPUs can create shared-storage textures on macOS.
        // https://developer.apple.com/documentation/metal/mtlgpufamily
        let is_apple_gpu = device.supportsFamily(MTLGPUFamily::Apple1);

        let path_tiles_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "path_tiles",
            "path_tile_vertex",
            "path_tile_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let shadows_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "shadows",
            "shadow_vertex",
            "shadow_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let quads_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "quads",
            "quad_vertex",
            "quad_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let opaque_quads_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "opaque_quads",
            "opaque_quad_vertex",
            "opaque_quad_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        )?;
        let clear_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "clear_rect",
            "clear_rect_vertex",
            "clear_rect_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        )?;
        let underlines_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "underlines",
            "underline_vertex",
            "underline_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let monochrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "monochrome_sprites",
            "monochrome_sprite_vertex",
            "monochrome_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let polychrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "polychrome_sprites",
            "polychrome_sprite_vertex",
            "polychrome_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let surfaces_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "surfaces",
            "surface_vertex",
            "surface_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        // Blending is off so that the transparent output replaces what was drawn beneath it.
        let native_views_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "native_views",
            "native_view_vertex",
            "native_view_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        )?;

        let depth_write_state = build_depth_stencil_state(&device, true)?;
        let depth_test_state = build_depth_stencil_state(&device, false)?;

        let command_queue = device.newCommandQueue().context("creating command queue")?;
        let supports_shared_storage = cfg!(target_os = "ios") || is_apple_gpu;
        let sprite_atlas = Rc::new(MetalAtlas::new(device.clone(), supports_shared_storage));
        let mut cache = ptr::null_mut();
        // SAFETY: The output pointer is writable and both optional attribute dictionaries are absent.
        let status = unsafe {
            CVMetalTextureCache::create(None, None, &device, None, ptr::NonNull::from(&mut cache))
        };
        anyhow::ensure!(
            status == kCVReturnSuccess,
            "creating CoreVideo Metal texture cache: status {status}"
        );
        let cache = ptr::NonNull::new(cache).context("retrieving CoreVideo Metal texture cache")?;
        // SAFETY: The successful create call transfers ownership of this non-null cache.
        let core_video_texture_cache = unsafe { CFRetained::from_raw(cache) };

        Ok(Self {
            observer: None,
            device,
            layer,
            custom: Default::default(),
            effects: Default::default(),
            presents_with_transaction: false,
            is_apple_gpu,
            is_unified_memory,
            opaque,
            shows_native_views: false,
            command_queue,
            offscreen: None,
            path_tiles_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            opaque_quads_pipeline_state,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            native_views_pipeline_state,
            clear_pipeline_state,
            library,
            depth_write_state,
            depth_test_state,
            depth_textures: Vec::new(),
            instance_buffer_pool,
            sprite_atlas,
            core_video_texture_cache,
            drawable_damage: Vec::new(),
            last_drawable_size: None,
            #[cfg(any(test, feature = "headless-renderer"))]
            headless_render_target: None,
            group_targets: GroupTargetPool::new(),
        })
    }

    pub fn layer(&self) -> Option<&CAMetalLayer> {
        self.layer.as_deref()
    }

    pub fn layer_ptr(&self) -> *mut CAMetalLayer {
        self.layer
            .as_ref()
            .map(|layer| Retained::as_ptr(layer).cast_mut())
            .unwrap_or(ptr::null_mut())
    }

    pub fn sprite_atlas(&self) -> &Rc<MetalAtlas> {
        &self.sprite_atlas
    }

    /// Whether backdrop effects are drawn. Always true: a layer's drawables stop being
    /// framebuffer-only before the first frame that has to read them.
    pub fn supports_backdrop_effects(&self) -> bool {
        true
    }

    /// Reports the device selected for this renderer. Metal drivers ship with
    /// the OS, so the system version and build identify the driver release.
    pub fn gpu_specs(&self) -> gpui::GpuSpecs {
        gpui::GpuSpecs {
            is_software_emulated: false,
            device_name: self.device.name().to_string(),
            driver_name: "Metal".into(),
            driver_info: NSProcessInfo::processInfo()
                .operatingSystemVersionString()
                .to_string(),
        }
    }

    pub fn presents_with_transaction(&self) -> bool {
        self.presents_with_transaction
    }

    pub fn set_presents_with_transaction(&mut self, presents_with_transaction: bool) {
        self.presents_with_transaction = presents_with_transaction;
        if let Some(layer) = &self.layer {
            layer.setPresentsWithTransaction(presents_with_transaction);
        }
    }

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        if self.last_drawable_size != Some(size) {
            self.last_drawable_size = Some(size);
            self.drawable_damage.clear();
        }
        if let Some(layer) = &self.layer {
            layer.setDrawableSize(CGSize::new(size.width.0 as f64, size.height.0 as f64));
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        if self.opaque == !transparent {
            return;
        }
        self.opaque = !transparent;
        self.drawable_damage.clear();
        if let Some(layer) = &self.layer {
            layer.setOpaque(self.opaque && !self.shows_native_views);
        }
    }

    pub fn destroy(&self) {
        // nothing to do
    }

    pub fn draw(&mut self, scene: &Scene) {
        self.draw_with_drawable_and_damage(scene, None, None);
    }

    pub fn draw_damaged(&mut self, scene: &Scene, damage: Option<Bounds<DevicePixels>>) {
        self.draw_with_drawable_and_damage(scene, None, damage);
    }

    /// Draw into a drawable acquired in advance from this renderer's layer,
    /// or acquire one synchronously when `None` is passed.
    pub fn draw_with_drawable(
        &mut self,
        scene: &Scene,
        acquired: Option<Retained<ProtocolObject<dyn CAMetalDrawable>>>,
    ) {
        self.draw_with_drawable_and_damage(scene, acquired, None);
    }

    fn invalidate_drawable_damage(&mut self) {
        self.drawable_damage.clear();
    }

    fn take_drawable_damage(
        &mut self,
        texture_key: usize,
        viewport_size: Size<DevicePixels>,
        current_damage: Option<Bounds<DevicePixels>>,
    ) -> Option<Bounds<DevicePixels>> {
        if self.last_drawable_size != Some(viewport_size) {
            self.last_drawable_size = Some(viewport_size);
            self.drawable_damage.clear();
        }
        let Some(current) = current_damage else {
            self.drawable_damage.clear();
            self.drawable_damage.push((texture_key, Some(Bounds::default())));
            return None;
        };
        let clamped = clamp_scissor_bounds(current, viewport_size)?;
        let mut effective: Option<Bounds<DevicePixels>> = None;
        let mut found = false;
        for (key, pending) in &mut self.drawable_damage {
            if *key == texture_key {
                found = true;
                effective = pending
                    .as_ref()
                    .map(|p| union_device_bounds(*p, clamped));
                *pending = Some(Bounds::default());
            } else if let Some(existing) = pending {
                *existing = union_device_bounds(*existing, clamped);
            }
        }
        if !found {
            if self.drawable_damage.len() >= 8 {
                self.drawable_damage.clear();
            }
            self.drawable_damage.push((texture_key, Some(Bounds::default())));
            return None;
        }
        effective.and_then(|rect| clamp_scissor_bounds(rect, viewport_size))
    }

    fn draw_with_drawable_and_damage(
        &mut self,
        scene: &Scene,
        acquired: Option<Retained<ProtocolObject<dyn CAMetalDrawable>>>,
        damage: Option<Bounds<DevicePixels>>,
    ) {
        let layer = match &self.layer {
            Some(l) => l.clone(),
            None => {
                log::error!(
                    "draw() called on headless renderer - use render_scene_to_image() instead"
                );
                return;
            }
        };
        // Native views sit beneath the layer, so it can only be opaque, and
        // eligible for direct-to-display presentation, while none are showing.
        let shows_native_views = !scene.native_views.is_empty();
        if shows_native_views != self.shows_native_views {
            self.shows_native_views = shows_native_views;
            layer.setOpaque(self.opaque && !shows_native_views);
        }
        // A frame presented with the window's resize transaction first waits for
        // the frames already committed, so none drawn at an older size is
        // presented after it.
        if self.presents_with_transaction
            && let Some(flush) = self.command_queue.commandBuffer()
        {
            flush.commit();
            flush.waitUntilCompleted();
        }
        debug_assert!(
            acquired
                .as_ref()
                .is_none_or(|drawable| std::ptr::eq(&*drawable.layer(), &*layer)),
            "drawable must come from this renderer's layer"
        );
        let reads_target = scene.customs.iter().any(|custom| custom.reads_target);
        if reads_target && layer.framebufferOnly() {
            layer.setFramebufferOnly(false);
        }
        // A drawable acquired before the layer changed can't be sampled.
        let acquired =
            acquired.filter(|drawable| !reads_target || !drawable.texture().isFramebufferOnly());
        let observer = self.observer.take();
        let waiting = std::time::Instant::now();
        let Some(drawable) = acquired.or_else(|| layer.nextDrawable()) else {
            self.invalidate_drawable_damage();
            log::error!(
                "failed to retrieve next drawable, drawable size: {:?}",
                layer.drawableSize()
            );
            return;
        };
        let waited = waiting.elapsed().as_secs_f64();
        let encoding = std::time::Instant::now();
        // The drawable was sized when the layer handed it out, which can be
        // before a resize the layer has since taken.
        let texture = drawable.texture();
        let viewport_size: Size<DevicePixels> = size(
            (texture.width() as i32).into(),
            (texture.height() as i32).into(),
        );

        let effective_damage =
            self.take_drawable_damage(Retained::as_ptr(&texture) as usize, viewport_size, damage);
        let command_buffer =
            match self.render_frame_damaged(scene, &texture, viewport_size, effective_damage) {
            Ok(command_buffer) => command_buffer,
            Err(error) => {
                self.invalidate_drawable_damage();
                log::error!("failed to render: {error:#}");
                return;
            }
        };

        if let Some(observer) = &observer {
            let completed = observer.clone();
            let block = RcBlock::new(
                move |buffer: ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                    // SAFETY: Metal passes the live command buffer to its completion handler.
                    let buffer = unsafe { buffer.as_ref() };
                    completed(FrameEvent::Completed {
                        started: buffer.GPUStartTime(),
                        ended: buffer.GPUEndTime(),
                    });
                },
            );
            // SAFETY: Metal copies the block, which owns everything it captures.
            unsafe { command_buffer.addCompletedHandler(RcBlock::as_ptr(&block)) };
            let presented = observer.clone();
            let block = RcBlock::new(
                move |drawable: ptr::NonNull<ProtocolObject<dyn MTLDrawable>>| {
                    // SAFETY: Metal passes the live drawable to its presented handler.
                    presented(FrameEvent::Presented(
                        unsafe { drawable.as_ref() }.presentedTime(),
                    ));
                },
            );
            // SAFETY: The drawable copies the block, which owns everything it captures.
            unsafe { drawable.addPresentedHandler(RcBlock::as_ptr(&block)) };
        }
        if self.presents_with_transaction {
            command_buffer.commit();
            command_buffer.waitUntilScheduled();
            drawable.present();
        } else {
            command_buffer.presentDrawable(ProtocolObject::from_ref(&*drawable));
            command_buffer.commit();
        }
        if let Some(observer) = observer {
            observer(FrameEvent::Encoded {
                waited,
                encoded: encoding.elapsed().as_secs_f64(),
            });
        }
    }

    #[cfg(any(test, feature = "headless-renderer"))]
    fn render_frame(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        self.render_frame_damaged(scene, texture, viewport_size, None)
    }

    fn render_frame_damaged(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        damage: Option<Bounds<DevicePixels>>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        self.begin_blur_frame();
        self.effects.begin_frame();
        let offscreen = self.offscreen.take();
        let has_offscreen = offscreen.is_some();
        let command_buffer = offscreen
            .or_else(|| self.command_queue.commandBuffer())
            .context("creating command buffer")?;
        let encoded =
            self.encode_scene_damaged(scene, texture, viewport_size, &command_buffer, damage);
        if encoded.is_err() && has_offscreen {
            // Later frames may sample the offscreen textures without drawing them again.
            command_buffer.commit();
        }
        encoded.map(|()| command_buffer)
    }

    pub fn encode_scene(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<()> {
        self.encode_scene_damaged(scene, texture, viewport_size, command_buffer, None)
    }

    pub fn encode_scene_damaged(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        damage: Option<Bounds<DevicePixels>>,
    ) -> Result<()> {
        if let Err(error) = self
            .group_targets
            .prepare(&self.device, scene.composite_groups())
        {
            self.group_targets.release_unsubmitted();
            return Err(error);
        }
        let encoded = self.encode_prepared_scene_damaged(
            scene,
            texture,
            viewport_size,
            command_buffer,
            damage,
        );
        match encoded {
            Ok(()) => {
                self.group_targets.retire_encoded(command_buffer);
                Ok(())
            }
            Err(error) => {
                self.group_targets.release_unsubmitted();
                Err(error)
            }
        }
    }

    fn encode_prepared_scene_damaged(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        damage: Option<Bounds<DevicePixels>>,
    ) -> Result<()> {
        let mut writer = InstanceBufferWriter::new(
            &self.device,
            &self.instance_buffer_pool,
            self.is_unified_memory,
        )?;
        let instance_bindings = write_instances(scene, &mut writer).with_context(|| {
            format!(
                "writing instance data: {} paths, {} shadows, {} quads, {} underlines, {} mono, {} poly, {} surfaces",
                scene.paths.len(),
                scene.shadows.len(),
                scene.quads.len(),
                scene.underlines.len(),
                scene.monochrome_sprites.len(),
                scene.polychrome_sprites.len(),
                scene.surfaces.len(),
            )
        })?;
        let mut surface_textures = Vec::new();
        self.draw_primitives_to_texture(
            command_buffer,
            scene,
            &instance_bindings,
            texture,
            viewport_size,
            &mut surface_textures,
            damage,
        )?;

        let instance_buffer_pool = self.instance_buffer_pool.clone();
        let atlas_frame = self.sprite_atlas.begin_frame();
        let frame_resources = Cell::new(Some((writer.finish(), surface_textures, atlas_frame)));
        let block = RcBlock::new(
            move |_: ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                if let Some((instance_buffer, _surface_textures, atlas_frame)) =
                    frame_resources.take()
                {
                    drop(atlas_frame);
                    instance_buffer_pool.lock().release(instance_buffer);
                }
            },
        );
        // SAFETY: Metal copies the live block and invokes it once after this frame completes.
        // Its captures own the frame resources and use the pool mutex when returning the buffer.
        unsafe {
            command_buffer.addCompletedHandler(RcBlock::as_ptr(&block));
        }

        Ok(())
    }

    /// Renders the scene to a texture and returns the pixel data as a BGRA image.
    /// This does not present the frame to screen - useful for visual testing
    /// where we want to capture what would be rendered without displaying it.
    ///
    /// Note: This requires a layer-backed renderer. For headless rendering,
    /// use `render_scene_to_image()` instead.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&mut self, scene: &Scene) -> Result<BgraImage> {
        let layer = self
            .layer
            .clone()
            .ok_or_else(|| anyhow::anyhow!("render_to_image requires a layer-backed renderer"))?;
        let viewport_size = layer.drawableSize();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        // Taking a drawable would cost the window one of its few drawables,
        // so render into a texture we own.
        self.render_offscreen(scene, viewport_size)
    }

    /// Renders a scene to an image without requiring a window or CAMetalLayer.
    ///
    /// This is the primary method for headless rendering. It creates an offscreen
    /// texture, renders the scene to it, and returns the pixel data as a BGRA image.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<BgraImage> {
        // Headless callers do not have a Cocoa event-loop pool to release
        // autoreleased command buffers and render-pass descriptors.
        objc2::rc::autoreleasepool(|_| self.render_offscreen(scene, size))
    }

    /// Renders a scene into a new offscreen texture of `size` and reads it
    /// back, without presenting anything.
    #[cfg(any(test, feature = "headless-renderer"))]
    fn render_offscreen(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<BgraImage> {
        check_render_target_size(size)?;

        let texture_descriptor = MTLTextureDescriptor::new();
        // SAFETY: The dimensions are positive and this descriptor creates a 2D texture.
        unsafe {
            texture_descriptor.setWidth(size.width.0 as usize);
            texture_descriptor.setHeight(size.height.0 as usize);
        }
        texture_descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        texture_descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        // Like the atlas, only Apple GPUs can create shared textures on macOS;
        // Intel Macs cannot, even with unified memory. iOS has no managed storage.
        let uses_shared_storage = cfg!(target_os = "ios") || self.is_apple_gpu;
        texture_descriptor.setStorageMode(if uses_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let target_texture = self
            .device
            .newTextureWithDescriptor(&texture_descriptor)
            .context("allocating offscreen render target")?;

        let command_buffer = self.render_frame(scene, &target_texture, size)?;

        // Managed textures require an explicit blit synchronize before the CPU
        // can read back the rendered data. Without this, get_bytes returns
        // stale zeros.
        if !uses_shared_storage {
            let blit = command_buffer
                .blitCommandEncoder()
                .context("creating blit command encoder")?;
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }

        command_buffer.commit();
        command_buffer.waitUntilCompleted();

        read_texture_to_image(&target_texture, self.opaque)
    }

    /// Renders a scene to a reused offscreen texture without reading pixels
    /// back or blocking on GPU completion.
    ///
    /// This mirrors the CPU cost of presenting a frame to a window (scene
    /// encoding, instance buffer writes, command submission) and is used by
    /// headless benchmark rendering, where the produced pixels are never
    /// inspected.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn render_scene(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        self.render_scene_damaged(scene, size, None)
    }

    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn render_scene_damaged(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        damage: Option<Bounds<DevicePixels>>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        check_render_target_size(size)?;

        objc2::rc::autoreleasepool(|_| {
            let needs_new_target = self.headless_render_target.as_ref().is_none_or(|texture| {
                texture.width() != size.width.0 as usize
                    || texture.height() != size.height.0 as usize
            });
            if needs_new_target {
                let texture_descriptor = MTLTextureDescriptor::new();
                unsafe {
                    texture_descriptor.setWidth(size.width.0 as usize);
                    texture_descriptor.setHeight(size.height.0 as usize);
                }
                texture_descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
                texture_descriptor
                    .setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
                let uses_shared_storage = cfg!(target_os = "ios") || self.is_apple_gpu;
                texture_descriptor.setStorageMode(if uses_shared_storage {
                    MTLStorageMode::Shared
                } else {
                    MTLStorageMode::Managed
                });
                self.headless_render_target = Some(
                    self.device
                        .newTextureWithDescriptor(&texture_descriptor)
                        .context("allocating headless render target")?,
                );
            }
            let effective_damage = if needs_new_target { None } else { damage };
            let target_texture = self
                .headless_render_target
                .clone()
                .context("retrieving headless render target")?;

            let command_buffer =
                self.render_frame_damaged(scene, &target_texture, size, effective_damage)?;

            // Commit without waiting, mirroring presentation to a real window where
            // the CPU doesn't block on the GPU.
            command_buffer.commit();
            Ok(command_buffer)
        })
    }

    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn read_headless_image(&self) -> Result<BgraImage> {
        let texture = self
            .headless_render_target
            .as_ref()
            .context("headless render target was not created")?;
        let uses_shared_storage = cfg!(target_os = "ios") || self.is_apple_gpu;
        objc2::rc::autoreleasepool(|_| {
            if !uses_shared_storage {
                let command_buffer = self
                    .command_queue
                    .commandBuffer()
                    .context("creating command buffer")?;
                let blit = command_buffer
                    .blitCommandEncoder()
                    .context("creating blit command encoder")?;
                blit.synchronizeResource(ProtocolObject::from_ref(&**texture));
                blit.endEncoding();
                command_buffer.commit();
                command_buffer.waitUntilCompleted();
            }
            read_texture_to_image(texture, self.opaque)
        })
    }

    fn draw_primitives_to_texture(
        &mut self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        scene: &Scene,
        instance_bindings: &InstanceBindings,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
        damage: Option<Bounds<DevicePixels>>,
    ) -> Result<()> {
        let alpha = if self.opaque { 1. } else { 0. };
        let clear_color = MTLClearColor {
            red: 0.,
            green: 0.,
            blue: 0.,
            alpha,
        };
        let reads_target = scene.customs.iter().any(|custom| custom.reads_target);
        let damage = damage.filter(|_| !reads_target);
        if reads_target {
            self.end_backdrops();
        }
        let scissor_bounds = damage
            .and_then(|rect| clamp_scissor_bounds(rect, viewport_size))
            .filter(|rect| {
                rect.origin.x.0 > 0
                    || rect.origin.y.0 > 0
                    || rect.size.width.0 < viewport_size.width.0
                    || rect.size.height.0 < viewport_size.height.0
            });
        let scissor = scissor_bounds.map(|rect| MTLScissorRect {
            x: rect.origin.x.0 as usize,
            y: rect.origin.y.0 as usize,
            width: rect.size.width.0 as usize,
            height: rect.size.height.0 as usize,
        });
        let damage_rect = scissor_bounds.map(DamageRect::from_device_bounds);
        let depth_texture = self.depth_texture_matching(texture)?;

        let mut command_encoder = new_command_encoder_for_texture(
            command_buffer,
            texture,
            &depth_texture,
            viewport_size,
            clear_color,
            scissor.is_none(),
        )?;
        if let Some(scissor) = scissor {
            command_encoder.setScissorRect(scissor);
            let clear = [0.0f32, 0.0f32, 0.0f32, alpha as f32];
            command_encoder.setRenderPipelineState(&self.clear_pipeline_state);
            // SAFETY: Metal copies the 16-byte float4 matching clear_rect_fragment buffer(0).
            unsafe {
                command_encoder.setFragmentBytes_length_atIndex(
                    ptr::NonNull::from(&clear).cast(),
                    mem::size_of_val(&clear),
                    0,
                );
                command_encoder.drawPrimitives_vertexStart_vertexCount(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                );
            }
        }
        let depth_scale = quad_depth_scale(scene.quads.len());
        set_global_inputs(&command_encoder, &viewport_size, &depth_scale);

        let mut backdrops = scene
            .customs
            .iter()
            .filter(|custom| custom.reads_target)
            .map(|custom| {
                scene
                    .quads
                    .partition_point(|quad| quad.order <= custom.order)
            });
        let mut painted = backdrops.next().unwrap_or(scene.quads.len());
        self.draw_opaque_quads(
            &scene.quads,
            0..painted,
            damage_rect,
            instance_bindings,
            &command_encoder,
        );
        command_encoder.setDepthStencilState(Some(&self.depth_test_state));

        let mut quad_cursor: u32 = 0;
        let mut path_tile_cursor = 0;
        let mut last_depth: Option<(f64, f64)> = None;
        for batch in scene.batches() {
            // Quad shaders assign each quad its own depth.
            // In every other batch type, the depth is fixed to the position of the quad cursor.
            let (znear, zfar) = if matches!(&batch, PrimitiveBatch::Quads(_)) {
                (0.0, 1.0)
            } else {
                let depth = quad_depth(quad_cursor, depth_scale) as f64;
                (depth, depth)
            };
            if last_depth != Some((znear, zfar)) {
                command_encoder.setViewport(MTLViewport {
                    originX: 0.0,
                    originY: 0.0,
                    width: i32::from(viewport_size.width) as f64,
                    height: i32::from(viewport_size.height) as f64,
                    znear,
                    zfar,
                });
                last_depth = Some((znear, zfar));
            }

            match batch {
                PrimitiveBatch::Shadows(range) => self.draw_shadows(
                    &scene.shadows,
                    range,
                    damage_rect,
                    instance_bindings,
                    &command_encoder,
                ),
                PrimitiveBatch::Quads(range) => {
                    quad_cursor += range.len() as u32;
                    self.draw_quads(
                        &scene.quads,
                        range,
                        damage_rect,
                        instance_bindings,
                        &command_encoder,
                    )
                }
                PrimitiveBatch::Paths(range) => {
                    let tiles_start = path_tile_cursor;
                    path_tile_cursor += scene.paths[range.clone()]
                        .iter()
                        .map(PaintedPath::tile_count)
                        .sum::<usize>();
                    self.draw_path_tiles(
                        &scene.paths[range],
                        tiles_start,
                        damage_rect,
                        instance_bindings,
                        &command_encoder,
                    )
                }
                PrimitiveBatch::Underlines(range) => self.draw_underlines(
                    &scene.underlines,
                    range,
                    damage_rect,
                    instance_bindings,
                    &command_encoder,
                ),
                PrimitiveBatch::MonochromeSprites { texture_id, range } => self
                    .draw_monochrome_sprites(
                        texture_id,
                        &scene.monochrome_sprites,
                        range,
                        damage_rect,
                        instance_bindings,
                        &command_encoder,
                    ),
                PrimitiveBatch::PolychromeSprites { texture_id, range } => self
                    .draw_polychrome_sprites(
                        texture_id,
                        &scene.polychrome_sprites,
                        range,
                        damage_rect,
                        instance_bindings,
                        &command_encoder,
                    ),
                PrimitiveBatch::Customs(range) => {
                    for run in scene.customs[range].chunk_by(|a, b| {
                        a.reads_target == b.reads_target
                            && a.order == b.order
                            && a.effect().is_some() == b.effect().is_some()
                    }) {
                        let mut blurred = Vec::new();
                        if run[0].reads_target {
                            command_encoder.endEncoding();
                            let start = painted;
                            let mut effects = Vec::new();
                            for custom in run {
                                match custom.effect() {
                                    Some(placed) => effects.push(effect::Job::placed(placed)),
                                    None => blurred.push(self.encode_backdrop(
                                        custom,
                                        command_buffer,
                                        texture,
                                    )?),
                                }
                                painted = backdrops.next().unwrap_or(scene.quads.len());
                            }
                            if !effects.is_empty() {
                                self.effects.run(
                                    &self.device,
                                    command_buffer,
                                    texture,
                                    &effects,
                                )?;
                            }
                            command_encoder = new_command_encoder_for_texture(
                                command_buffer,
                                texture,
                                &depth_texture,
                                viewport_size,
                                clear_color,
                                false,
                            )?;
                            set_global_inputs(&command_encoder, &viewport_size, &depth_scale);
                            self.draw_opaque_quads(
                                &scene.quads,
                                start..painted,
                                None,
                                instance_bindings,
                                &command_encoder,
                            );
                            command_encoder.setDepthStencilState(Some(&self.depth_test_state));
                        }
                        custom::draw(run, &blurred, &command_encoder, viewport_size, znear, scissor);
                        if !blurred.is_empty() {
                            self.end_backdrops();
                        }
                    }
                    if let Some(scissor) = scissor {
                        command_encoder.setScissorRect(scissor);
                    }
                    last_depth = None;
                }
                PrimitiveBatch::Surfaces(range) => {
                    if let Err(error) = self.draw_surfaces(
                        &scene.surfaces[range.clone()],
                        range.start,
                        damage_rect,
                        instance_bindings,
                        &command_encoder,
                        surface_textures,
                    ) {
                        command_encoder.endEncoding();
                        return Err(error);
                    }
                }
                PrimitiveBatch::NativeViews(range) => self.draw_native_views(
                    &scene.native_views,
                    range,
                    damage_rect,
                    instance_bindings,
                    &command_encoder,
                ),
                PrimitiveBatch::SubpixelSprites { .. } => unreachable!(),
            }
        }

        command_encoder.endEncoding();

        Ok(())
    }

    fn depth_texture_matching(
        &mut self,
        target: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
        if let Some(index) = self.depth_textures.iter().position(|depth_texture| {
            depth_texture.width() == target.width() && depth_texture.height() == target.height()
        }) {
            self.depth_textures[..=index].rotate_right(1);
            return Ok(self.depth_textures[0].clone());
        }
        let descriptor = MTLTextureDescriptor::new();
        // SAFETY: The size is the size of an existing render target, which the device supports.
        unsafe {
            descriptor.setWidth(target.width());
            descriptor.setHeight(target.height());
        }
        descriptor.setPixelFormat(MTLPixelFormat::Depth32Float);
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        // The depth buffer never leaves its render pass, so Apple GPUs can keep
        // it in tile memory without allocating any backing store.
        descriptor.setStorageMode(if self.is_apple_gpu {
            MTLStorageMode::Memoryless
        } else {
            MTLStorageMode::Private
        });
        let depth_texture = self
            .device
            .newTextureWithDescriptor(&descriptor)
            .context("allocating depth texture")?;
        // Memoryless textures cost nothing to keep for a frame's offscreen passes.
        let kept = if self.is_apple_gpu { 4 } else { 1 };
        self.depth_textures.truncate(kept - 1);
        self.depth_textures.insert(0, depth_texture.clone());
        Ok(depth_texture)
    }

    fn draw_opaque_quads(
        &self,
        quads: &[gpui::Quad],
        range: Range<usize>,
        damage: Option<DamageRect>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        let quad_count = quads.len();
        if range.is_empty() {
            return;
        }
        let instances = quad_count - range.end..quad_count - range.start;
        let quad_count_value = quad_count as u32;
        let mut bound = false;
        let mut emit_run = |run: Range<usize>| {
            if !bound {
                command_encoder.setRenderPipelineState(&self.opaque_quads_pipeline_state);
                command_encoder.setDepthStencilState(Some(&self.depth_write_state));
                // SAFETY: The scene's quads and the copied count match the shader layouts and slots.
                // Metal retains the buffer, and writer.finish publishes its writes.
                unsafe {
                    command_encoder.setVertexBuffer_offset_atIndex(
                        Some(&instance_bindings.quads.buffer),
                        instance_bindings.quads.offset,
                        QuadInputIndex::Quads as usize,
                    );
                    command_encoder.setVertexBytes_length_atIndex(
                        ptr::NonNull::from(&quad_count_value).cast(),
                        mem::size_of_val(&quad_count_value),
                        QuadInputIndex::QuadCount as usize,
                    );
                }
                bound = true;
            }
            // SAFETY: `run` lies within the uploaded quads buffer.
            unsafe {
                command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                    run.len(),
                    run.start,
                );
            }
        };
        if let Some(rect) = damage {
            let mut run_start: Option<usize> = None;
            for instance_id in instances.clone() {
                let quad = &quads[quad_count - 1 - instance_id];
                if rect.intersects_clipped(quad.bounds, &quad.content_mask) {
                    run_start.get_or_insert(instance_id);
                } else if let Some(start) = run_start.take() {
                    emit_run(start..instance_id);
                }
            }
            if let Some(start) = run_start {
                emit_run(start..instances.end);
            }
        } else {
            emit_run(instances);
        }
    }

    fn draw_native_views(
        &self,
        native_views: &[gpui::PaintNativeView],
        range: Range<usize>,
        damage: Option<DamageRect>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        let mut bound = false;
        for_each_visible_run(
            native_views,
            range,
            damage,
            |view| damage_intersects_clipped(damage, view.bounds, &view.content_mask),
            |run| {
                if !bound {
                    command_encoder.setRenderPipelineState(&self.native_views_pipeline_state);
                    // SAFETY: The SurfaceBounds instances match the shader layout and slot.
                    // Metal retains the buffer, and writer.finish publishes its writes.
                    unsafe {
                        command_encoder.setVertexBuffer_offset_atIndex(
                            Some(&instance_bindings.native_views.buffer),
                            instance_bindings.native_views.offset,
                            SurfaceInputIndex::Surfaces as usize,
                        );
                    }
                    bound = true;
                }
                // SAFETY: `run` lies within the uploaded native views buffer.
                unsafe {
                    command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                        MTLPrimitiveType::TriangleStrip,
                        0,
                        4,
                        run.len(),
                        run.start,
                    );
                }
            },
        );
    }

    fn draw_path_tiles(
        &self,
        paths: &[PaintedPath],
        tiles_start: usize,
        damage: Option<DamageRect>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        let mut bound = false;
        for_each_visible_path_tile_run(paths, tiles_start, damage, |run| {
            if !bound {
                command_encoder.setRenderPipelineState(&self.path_tiles_pipeline_state);
                // SAFETY: The scene's tile range and its curves and paints match the uploaded shader layouts and slots.
                // Metal retains the buffers, and writer.finish publishes their writes.
                unsafe {
                    command_encoder.setVertexBuffer_offset_atIndex(
                        Some(&instance_bindings.path_tiles.buffer),
                        instance_bindings.path_tiles.offset,
                        PathTileInputIndex::Tiles as usize,
                    );
                    command_encoder.setVertexBuffer_offset_atIndex(
                        Some(&instance_bindings.path_paints.buffer),
                        instance_bindings.path_paints.offset,
                        PathTileInputIndex::Paints as usize,
                    );
                    command_encoder.setFragmentBuffer_offset_atIndex(
                        Some(&instance_bindings.path_tiles.buffer),
                        instance_bindings.path_tiles.offset,
                        PathTileInputIndex::Tiles as usize,
                    );
                    command_encoder.setFragmentBuffer_offset_atIndex(
                        Some(&instance_bindings.path_curves.buffer),
                        instance_bindings.path_curves.offset,
                        PathTileInputIndex::Curves as usize,
                    );
                    command_encoder.setFragmentBuffer_offset_atIndex(
                        Some(&instance_bindings.path_paints.buffer),
                        instance_bindings.path_paints.offset,
                        PathTileInputIndex::Paints as usize,
                    );
                }
                bound = true;
            }
            // SAFETY: `run` lies within the uploaded path tiles buffer.
            unsafe {
                command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                    run.len(),
                    run.start,
                );
            }
        });
    }

    fn draw_shadows(
        &self,
        shadows: &[gpui::Shadow],
        range: Range<usize>,
        damage: Option<DamageRect>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        let mut bound = false;
        for_each_visible_run(
            shadows,
            range,
            damage,
            |shadow| damage_intersects_clipped(damage, shadow.bounds, &shadow.content_mask),
            |run| {
                if !bound {
                    command_encoder.setRenderPipelineState(&self.shadows_pipeline_state);
                    // SAFETY: The scene's shadow range matches the uploaded shader layouts and slots.
                    // Metal retains the buffers, and writer.finish publishes their writes.
                    unsafe {
                        command_encoder.setVertexBuffer_offset_atIndex(
                            Some(&instance_bindings.shadows.buffer),
                            instance_bindings.shadows.offset,
                            ShadowInputIndex::Shadows as usize,
                        );
                        command_encoder.setFragmentBuffer_offset_atIndex(
                            Some(&instance_bindings.shadows.buffer),
                            instance_bindings.shadows.offset,
                            ShadowInputIndex::Shadows as usize,
                        );
                    }
                    bound = true;
                }
                // SAFETY: `run` lies within the uploaded shadows buffer.
                unsafe {
                    command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                        MTLPrimitiveType::TriangleStrip,
                        0,
                        4,
                        run.len(),
                        run.start,
                    );
                }
            },
        );
    }

    fn draw_quads(
        &self,
        quads: &[gpui::Quad],
        range: Range<usize>,
        damage: Option<DamageRect>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        let mut bound = false;
        for_each_visible_run(
            quads,
            range,
            damage,
            |quad| damage_intersects_clipped(damage, quad.bounds, &quad.content_mask),
            |run| {
                if !bound {
                    command_encoder.setRenderPipelineState(&self.quads_pipeline_state);
                    // SAFETY: The scene's quad range matches the uploaded shader layouts and slots.
                    // Metal retains the buffers, and writer.finish publishes their writes.
                    unsafe {
                        command_encoder.setVertexBuffer_offset_atIndex(
                            Some(&instance_bindings.quads.buffer),
                            instance_bindings.quads.offset,
                            QuadInputIndex::Quads as usize,
                        );
                        command_encoder.setFragmentBuffer_offset_atIndex(
                            Some(&instance_bindings.quads.buffer),
                            instance_bindings.quads.offset,
                            QuadInputIndex::Quads as usize,
                        );
                    }
                    bound = true;
                }
                // SAFETY: `run` lies within the uploaded quads buffer.
                unsafe {
                    command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                        MTLPrimitiveType::TriangleStrip,
                        0,
                        4,
                        run.len(),
                        run.start,
                    );
                }
            },
        );
    }

    fn draw_underlines(
        &self,
        underlines: &[gpui::Underline],
        range: Range<usize>,
        damage: Option<DamageRect>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        let mut bound = false;
        for_each_visible_run(
            underlines,
            range,
            damage,
            |underline| damage_intersects_clipped(damage, underline.bounds, &underline.content_mask),
            |run| {
                if !bound {
                    command_encoder.setRenderPipelineState(&self.underlines_pipeline_state);
                    // SAFETY: The scene's underline range matches the uploaded shader layouts and slots.
                    // Metal retains the buffers, and writer.finish publishes their writes.
                    unsafe {
                        command_encoder.setVertexBuffer_offset_atIndex(
                            Some(&instance_bindings.underlines.buffer),
                            instance_bindings.underlines.offset,
                            UnderlineInputIndex::Underlines as usize,
                        );
                        command_encoder.setFragmentBuffer_offset_atIndex(
                            Some(&instance_bindings.underlines.buffer),
                            instance_bindings.underlines.offset,
                            UnderlineInputIndex::Underlines as usize,
                        );
                    }
                    bound = true;
                }
                // SAFETY: `run` lies within the uploaded underlines buffer.
                unsafe {
                    command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                        MTLPrimitiveType::TriangleStrip,
                        0,
                        4,
                        run.len(),
                        run.start,
                    );
                }
            },
        );
    }

    fn draw_monochrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: &[gpui::MonochromeSprite],
        range: Range<usize>,
        damage: Option<DamageRect>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        let Some(texture) = self.sprite_atlas.metal_texture(texture_id) else {
            return;
        };
        let mut bound = false;
        for_each_visible_run(
            sprites,
            range,
            damage,
            |sprite| {
                damage_intersects_clipped(
                    damage,
                    sprite.transformation.transform_bounds(sprite.bounds),
                    &sprite.content_mask,
                )
            },
            |run| {
                if !bound {
                    let texture_size = size(
                        DevicePixels(texture.width() as i32),
                        DevicePixels(texture.height() as i32),
                    );
                    command_encoder.setRenderPipelineState(&self.monochrome_sprites_pipeline_state);
                    // SAFETY: The scene's sprite range and copied sizes match the shader layouts and slots.
                    // Metal retains the buffers and texture, and writer.finish publishes the instance writes.
                    unsafe {
                        command_encoder.setVertexBuffer_offset_atIndex(
                            Some(&instance_bindings.monochrome_sprites.buffer),
                            instance_bindings.monochrome_sprites.offset,
                            SpriteInputIndex::Sprites as usize,
                        );
                        command_encoder.setVertexBytes_length_atIndex(
                            ptr::NonNull::from(&texture_size).cast(),
                            mem::size_of_val(&texture_size),
                            SpriteInputIndex::AtlasTextureSize as usize,
                        );
                        command_encoder.setFragmentBuffer_offset_atIndex(
                            Some(&instance_bindings.monochrome_sprites.buffer),
                            instance_bindings.monochrome_sprites.offset,
                            SpriteInputIndex::Sprites as usize,
                        );
                        command_encoder.setFragmentTexture_atIndex(
                            Some(&texture),
                            SpriteInputIndex::AtlasTexture as usize,
                        );
                    }
                    bound = true;
                }
                // SAFETY: `run` lies within the uploaded monochrome sprites buffer.
                unsafe {
                    command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                        MTLPrimitiveType::TriangleStrip,
                        0,
                        4,
                        run.len(),
                        run.start,
                    );
                }
            },
        );
    }

    fn draw_polychrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: &[gpui::PolychromeSprite],
        range: Range<usize>,
        damage: Option<DamageRect>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        let Some(texture) = self.sprite_atlas.metal_texture(texture_id) else {
            return;
        };
        let mut bound = false;
        for_each_visible_run(
            sprites,
            range,
            damage,
            |sprite| damage_intersects_clipped(damage, sprite.bounds, &sprite.content_mask),
            |run| {
                if !bound {
                    let texture_size = size(
                        DevicePixels(texture.width() as i32),
                        DevicePixels(texture.height() as i32),
                    );
                    command_encoder.setRenderPipelineState(&self.polychrome_sprites_pipeline_state);
                    // SAFETY: The scene's sprite range and copied sizes match the shader layouts and slots.
                    // Metal retains the buffers and texture, and writer.finish publishes the instance writes.
                    unsafe {
                        command_encoder.setVertexBuffer_offset_atIndex(
                            Some(&instance_bindings.polychrome_sprites.buffer),
                            instance_bindings.polychrome_sprites.offset,
                            SpriteInputIndex::Sprites as usize,
                        );
                        command_encoder.setVertexBytes_length_atIndex(
                            ptr::NonNull::from(&texture_size).cast(),
                            mem::size_of_val(&texture_size),
                            SpriteInputIndex::AtlasTextureSize as usize,
                        );
                        command_encoder.setFragmentBuffer_offset_atIndex(
                            Some(&instance_bindings.polychrome_sprites.buffer),
                            instance_bindings.polychrome_sprites.offset,
                            SpriteInputIndex::Sprites as usize,
                        );
                        command_encoder.setFragmentTexture_atIndex(
                            Some(&texture),
                            SpriteInputIndex::AtlasTexture as usize,
                        );
                    }
                    bound = true;
                }
                // SAFETY: `run` lies within the uploaded polychrome sprites buffer.
                unsafe {
                    command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                        MTLPrimitiveType::TriangleStrip,
                        0,
                        4,
                        run.len(),
                        run.start,
                    );
                }
            },
        );
    }

    fn draw_surfaces(
        &mut self,
        surfaces: &[PaintSurface],
        first_surface: usize,
        damage: Option<DamageRect>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<()> {
        if surfaces.is_empty() {
            return Ok(());
        }

        let mut bound = false;
        for (index, surface) in surfaces.iter().enumerate() {
            if !damage_intersects_clipped(damage, surface.bounds, &surface.content_mask) {
                continue;
            }
            if !bound {
                command_encoder.setRenderPipelineState(&self.surfaces_pipeline_state);
                // SAFETY: The SurfaceBounds instances match the shader layout and slot.
                // Metal retains the buffers, and writer.finish publishes CPU writes before submission.
                unsafe {
                    command_encoder.setVertexBuffer_offset_atIndex(
                        Some(&instance_bindings.surfaces.buffer),
                        instance_bindings.surfaces.offset,
                        SurfaceInputIndex::Surfaces as usize,
                    );
                }
                bound = true;
            }
            let image_buffer = &surface.image_buffer;
            let texture_size = size(
                DevicePixels::from(CVPixelBufferGetWidth(image_buffer) as i32),
                DevicePixels::from(CVPixelBufferGetHeight(image_buffer) as i32),
            );

            let pixel_format = CVPixelBufferGetPixelFormatType(image_buffer);
            if pixel_format != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange {
                log::error!("unsupported surface pixel format: {pixel_format:#x}");
                continue;
            }

            let plane_texture = |plane, format| -> Result<CFRetained<CVMetalTexture>> {
                let width = CVPixelBufferGetWidthOfPlane(image_buffer, plane);
                let height = CVPixelBufferGetHeightOfPlane(image_buffer, plane);
                let mut texture = ptr::null_mut();
                // SAFETY: The buffer has two planes matching these formats and dimensions, and the output pointer is writable.
                let status = unsafe {
                    CVMetalTextureCache::create_texture_from_image(
                        None,
                        &self.core_video_texture_cache,
                        image_buffer,
                        None,
                        format,
                        width,
                        height,
                        plane,
                        ptr::NonNull::from(&mut texture),
                    )
                };
                anyhow::ensure!(
                    status == kCVReturnSuccess,
                    "creating CoreVideo Metal texture for plane {plane}: status {status}"
                );
                let texture =
                    ptr::NonNull::new(texture).context("retrieving CoreVideo Metal texture")?;
                // SAFETY: The successful create call transfers ownership of this non-null texture.
                Ok(unsafe { CFRetained::from_raw(texture) })
            };
            let ycbcr_to_rgb = ycbcr_to_rgb(image_buffer);
            let y_texture = plane_texture(0, MTLPixelFormat::R8Unorm)?;
            let cb_cr_texture = plane_texture(1, MTLPixelFormat::RG8Unorm)?;
            let y_metal_texture =
                CVMetalTextureGetTexture(&y_texture).context("retrieving luma Metal texture")?;
            let cb_cr_metal_texture = CVMetalTextureGetTexture(&cb_cr_texture)
                .context("retrieving chroma Metal texture")?;

            // SAFETY: The size and matrix are copied from live values, and both planes match their shader texture slots.
            // The frame completion handler retains the CoreVideo wrappers until GPU reads finish.
            unsafe {
                command_encoder.setVertexBytes_length_atIndex(
                    ptr::NonNull::from(&texture_size).cast(),
                    mem::size_of_val(&texture_size),
                    SurfaceInputIndex::TextureSize as usize,
                );
                command_encoder.setFragmentBytes_length_atIndex(
                    ptr::NonNull::from(&ycbcr_to_rgb).cast(),
                    mem::size_of_val(&ycbcr_to_rgb),
                    SurfaceInputIndex::YcbcrToRgb as usize,
                );
                command_encoder.setFragmentTexture_atIndex(
                    Some(&y_metal_texture),
                    SurfaceInputIndex::YTexture as usize,
                );
                command_encoder.setFragmentTexture_atIndex(
                    Some(&cb_cr_metal_texture),
                    SurfaceInputIndex::CbCrTexture as usize,
                );
            }
            surface_textures.extend([y_texture, cb_cr_texture]);

            // SAFETY: This draws one instance within the uploaded scene's surface range.
            unsafe {
                command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                    1,
                    first_surface + index,
                );
            }
        }
        Ok(())
    }
}

/// The columns of the matrix that converts a surface's full-range YCbCr values to RGB.
/// HD video is encoded with BT.709. Buffers that don't name a matrix are read as BT.601.
fn ycbcr_to_rgb(image_buffer: &CVImageBuffer) -> [[f32; 4]; 4] {
    // SAFETY: Both keys are immutable Core Video constants, and the attachment mode may be null.
    let is_bt_709 = unsafe {
        image_buffer
            .attachment(kCVImageBufferYCbCrMatrixKey, ptr::null_mut())
            .is_some_and(|matrix| {
                let bt_709: &CFType = kCVImageBufferYCbCrMatrix_ITU_R_709_2;
                *matrix == *bt_709
            })
    };
    if is_bt_709 {
        [
            [1.0, 1.0, 1.0, 0.0],
            [0.0, -0.1873, 1.8556, 0.0],
            [1.5748, -0.4681, 0.0, 0.0],
            [-0.7874, 0.3277, -0.9278, 1.0],
        ]
    } else {
        [
            [1.0, 1.0, 1.0, 0.0],
            [0.0, -0.3441, 1.7720, 0.0],
            [1.4020, -0.7141, 0.0, 0.0],
            [-0.7010, 0.5291, -0.8860, 1.0],
        ]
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
    fn from_device_bounds(bounds: Bounds<DevicePixels>) -> Self {
        Self {
            left: bounds.origin.x.0 as f32 - 1.0,
            top: bounds.origin.y.0 as f32 - 1.0,
            right: (bounds.origin.x.0 + bounds.size.width.0) as f32 + 1.0,
            bottom: (bounds.origin.y.0 + bounds.size.height.0) as f32 + 1.0,
        }
    }

    #[inline]
    fn intersects_clipped(
        self,
        bounds: Bounds<ScaledPixels>,
        content_mask: &gpui::ContentMask<ScaledPixels>,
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
    bounds: Bounds<ScaledPixels>,
    content_mask: &gpui::ContentMask<ScaledPixels>,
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

fn clamp_scissor_bounds(
    bounds: Bounds<DevicePixels>,
    viewport_size: Size<DevicePixels>,
) -> Option<Bounds<DevicePixels>> {
    let left = bounds.origin.x.0.max(0).min(viewport_size.width.0);
    let top = bounds.origin.y.0.max(0).min(viewport_size.height.0);
    let right = (bounds.origin.x.0.saturating_add(bounds.size.width.0))
        .max(0)
        .min(viewport_size.width.0);
    let bottom = (bounds.origin.y.0.saturating_add(bounds.size.height.0))
        .max(0)
        .min(viewport_size.height.0);
    let width = right - left;
    let height = bottom - top;
    if width <= 0 || height <= 0 {
        return None;
    }
    Some(Bounds {
        origin: gpui::point(DevicePixels(left), DevicePixels(top)),
        size: size(DevicePixels(width), DevicePixels(height)),
    })
}

fn union_device_bounds(
    a: Bounds<DevicePixels>,
    b: Bounds<DevicePixels>,
) -> Bounds<DevicePixels> {
    if a.size.width.0 <= 0 || a.size.height.0 <= 0 {
        return b;
    }
    if b.size.width.0 <= 0 || b.size.height.0 <= 0 {
        return a;
    }
    let left = a.origin.x.0.min(b.origin.x.0);
    let top = a.origin.y.0.min(b.origin.y.0);
    let right = a
        .origin
        .x
        .0
        .saturating_add(a.size.width.0)
        .max(b.origin.x.0.saturating_add(b.size.width.0));
    let bottom = a
        .origin
        .y
        .0
        .saturating_add(a.size.height.0)
        .max(b.origin.y.0.saturating_add(b.size.height.0));
    Bounds {
        origin: gpui::point(DevicePixels(left), DevicePixels(top)),
        size: size(DevicePixels(right - left), DevicePixels(bottom - top)),
    }
}

fn set_global_inputs(
    command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    viewport_size: &Size<DevicePixels>,
    depth_scale: &f32,
) {
    // SAFETY: Metal copies both values, which match every vertex shader's
    // `GlobalInputIndex_ViewportSize` and `GlobalInputIndex_DepthScale` arguments.
    unsafe {
        command_encoder.setVertexBytes_length_atIndex(
            ptr::NonNull::from(viewport_size).cast(),
            mem::size_of_val(viewport_size),
            GlobalInputIndex::ViewportSize as usize,
        );
        command_encoder.setVertexBytes_length_atIndex(
            ptr::NonNull::from(depth_scale).cast(),
            mem::size_of_val(depth_scale),
            GlobalInputIndex::DepthScale as usize,
        );
    }
}

fn new_command_encoder_for_texture(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    texture: &ProtocolObject<dyn MTLTexture>,
    depth_texture: &ProtocolObject<dyn MTLTexture>,
    viewport_size: Size<DevicePixels>,
    clear_color: MTLClearColor,
    clear_target: bool,
) -> Result<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>> {
    let render_pass_descriptor = MTLRenderPassDescriptor::new();
    // SAFETY: Index zero is within the render pass's color attachment array.
    let color_attachment = unsafe {
        render_pass_descriptor
            .colorAttachments()
            .objectAtIndexedSubscript(0)
    };
    color_attachment.setTexture(Some(texture));
    color_attachment.setStoreAction(MTLStoreAction::Store);
    if clear_target {
        color_attachment.setLoadAction(MTLLoadAction::Clear);
        color_attachment.setClearColor(clear_color);
    } else {
        color_attachment.setLoadAction(MTLLoadAction::Load);
    }

    let depth_attachment = render_pass_descriptor.depthAttachment();
    depth_attachment.setTexture(Some(depth_texture));
    depth_attachment.setLoadAction(MTLLoadAction::Clear);
    depth_attachment.setClearDepth(0.0);
    // The depth buffer is only needed within this pass.
    depth_attachment.setStoreAction(MTLStoreAction::DontCare);

    let command_encoder = command_buffer
        .renderCommandEncoderWithDescriptor(&render_pass_descriptor)
        .context("creating render command encoder")?;
    command_encoder.setViewport(MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: i32::from(viewport_size.width) as f64,
        height: i32::from(viewport_size.height) as f64,
        znear: 0.0,
        zfar: 1.0,
    });
    Ok(command_encoder)
}

#[cfg(any(test, feature = "headless-renderer"))]
fn read_texture_to_image(
    texture: &ProtocolObject<dyn MTLTexture>,
    opaque: bool,
) -> Result<BgraImage> {
    let width = texture.width() as u32;
    let height = texture.height() as u32;
    let bytes_per_row = width as usize * 4;
    let mut pixels = vec![0u8; height as usize * bytes_per_row];

    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: width as usize,
            height: height as usize,
            depth: 1,
        },
    };
    unsafe {
        texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            ptr::NonNull::from(pixels.as_mut_slice()).cast(),
            bytes_per_row,
            region,
            0,
        );
    }

    if opaque {
        BgraImage::from_bgra(width, height, pixels)
    } else {
        BgraImage::from_premultiplied_bgra(width, height, pixels)
    }
}

fn build_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
    blending: bool,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    pipeline_with_blend(
        device,
        library,
        label,
        vertex_fn_name,
        fragment_fn_name,
        pixel_format,
        blending.then_some(MTLBlendFactor::SourceAlpha),
    )
}

fn pipeline_with_blend(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
    source: Option<MTLBlendFactor>,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vertex_fn = library
        .newFunctionWithName(&NSString::from_str(vertex_fn_name))
        .with_context(|| format!("locating vertex function {vertex_fn_name}"))?;
    let fragment_fn = library
        .newFunctionWithName(&NSString::from_str(fragment_fn_name))
        .with_context(|| format!("locating fragment function {fragment_fn_name}"))?;

    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setLabel(Some(&NSString::from_str(label)));
    descriptor.setVertexFunction(Some(vertex_fn.as_ref()));
    descriptor.setFragmentFunction(Some(fragment_fn.as_ref()));
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(pixel_format);
    color_attachment.setBlendingEnabled(source.is_some());
    color_attachment.setRgbBlendOperation(MTLBlendOperation::Add);
    color_attachment.setAlphaBlendOperation(MTLBlendOperation::Add);
    color_attachment.setSourceRGBBlendFactor(source.unwrap_or(MTLBlendFactor::One));
    color_attachment.setSourceAlphaBlendFactor(MTLBlendFactor::One);
    color_attachment.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);

    device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .with_context(|| format!("creating {label} render pipeline"))
}

fn build_depth_stencil_state(
    device: &ProtocolObject<dyn MTLDevice>,
    write_depth: bool,
) -> Result<Retained<ProtocolObject<dyn MTLDepthStencilState>>> {
    let descriptor = MTLDepthStencilDescriptor::new();
    descriptor.setDepthCompareFunction(MTLCompareFunction::Greater);
    descriptor.setDepthWriteEnabled(write_depth);
    device
        .newDepthStencilStateWithDescriptor(&descriptor)
        .context("creating depth stencil state")
}

#[derive(Clone)]
struct InstanceBinding {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    offset: usize,
}

struct InstanceBindings {
    quads: InstanceBinding,
    path_tiles: InstanceBinding,
    path_curves: InstanceBinding,
    path_paints: InstanceBinding,
    shadows: InstanceBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    surfaces: InstanceBinding,
    native_views: InstanceBinding,
}

fn write_instances(scene: &Scene, writer: &mut InstanceBufferWriter) -> Result<InstanceBindings> {
    let mut path_paints = Vec::with_capacity(scene.paths.len());
    let mut path_curves = Vec::new();
    let mut path_tiles = Vec::new();
    for path in &scene.paths {
        path.append_to(&mut path_paints, &mut path_curves, &mut path_tiles);
    }
    Ok(InstanceBindings {
        quads: writer.write(&scene.quads)?,
        path_tiles: writer.write(&path_tiles)?,
        path_curves: writer.write(&path_curves)?,
        path_paints: writer.write(&path_paints)?,
        shadows: writer.write(&scene.shadows)?,
        underlines: writer.write(&scene.underlines)?,
        monochrome_sprites: writer.write(&scene.monochrome_sprites)?,
        polychrome_sprites: writer.write(&scene.polychrome_sprites)?,
        surfaces: writer.write_iter(scene.surfaces.iter().map(|surface| SurfaceBounds {
            bounds: surface.bounds,
            content_mask: surface.content_mask,
        }))?,
        native_views: writer.write_iter(scene.native_views.iter().map(|native_view| {
            SurfaceBounds {
                bounds: native_view.bounds,
                content_mask: native_view.content_mask,
            }
        }))?,
    })
}

struct InstanceBufferWriter {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    pool: Arc<Mutex<InstanceBufferPool>>,
    unified_memory: bool,
    filled: Vec<(InstanceBuffer, usize)>,
    current: InstanceBuffer,
    offset: usize,
}

impl InstanceBufferWriter {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        pool: &Arc<Mutex<InstanceBufferPool>>,
        unified_memory: bool,
    ) -> Result<Self> {
        let current = pool.lock().acquire(device, unified_memory)?;
        Ok(Self {
            device: device.retain(),
            pool: pool.clone(),
            unified_memory,
            filled: Vec::new(),
            current,
            offset: 0,
        })
    }

    fn allocate<T>(&mut self, count: usize) -> Result<(InstanceBinding, &mut [MaybeUninit<T>])> {
        let size = mem::size_of::<T>() * count;
        let mut offset = self.offset.next_multiple_of(INSTANCE_BUFFER_ALIGNMENT);
        if offset + size > self.current.size {
            self.grow(size)?;
            offset = 0;
        }
        self.offset = offset + size;

        let binding = InstanceBinding {
            buffer: self.current.metal_buffer.clone(),
            offset,
        };
        // SAFETY: The aligned reservation lies within this frame's exclusively owned buffer and does not overlap prior writes.
        let values = unsafe {
            let start = self
                .current
                .metal_buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(offset);
            slice::from_raw_parts_mut(start.cast::<MaybeUninit<T>>(), count)
        };
        Ok((binding, values))
    }

    fn write<T>(&mut self, values: &[T]) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        // SAFETY: The disjoint source and destination hold the same number of T values, and the destination stays MaybeUninit.
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr(),
                destination.as_mut_ptr().cast::<T>(),
                values.len(),
            );
        }
        Ok(binding)
    }

    fn write_iter<T>(
        &mut self,
        values: impl ExactSizeIterator<Item = T>,
    ) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        for (slot, value) in destination.iter_mut().zip(values) {
            slot.write(value);
        }
        Ok(binding)
    }

    fn grow(&mut self, required: usize) -> Result<()> {
        let mut pool = self.pool.lock();
        let buffer_size = (pool.buffer_size * 2)
            .max(required.next_power_of_two())
            .min(MAX_INSTANCE_BUFFER_SIZE);
        anyhow::ensure!(
            buffer_size >= required,
            "instance buffer needs {required} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}"
        );
        anyhow::ensure!(
            buffer_size > self.current.size,
            "frame instance data exceeds the {MAX_INSTANCE_BUFFER_SIZE}-byte maximum"
        );
        if buffer_size != pool.buffer_size {
            log::info!("increased instance buffer size to {buffer_size}");
            pool.reset(buffer_size);
        }
        let buffer = pool.acquire(&self.device, self.unified_memory)?;
        drop(pool);

        let filled = mem::replace(&mut self.current, buffer);
        self.filled.push((filled, self.offset));
        self.offset = 0;
        Ok(())
    }

    fn finish(self) -> InstanceBuffer {
        let Self {
            unified_memory,
            filled,
            mut current,
            offset,
            ..
        } = self;
        current.used = offset + filled.iter().map(|(_, written)| written).sum::<usize>();

        if !unified_memory {
            for (buffer, written) in &filled {
                if *written == 0 {
                    continue;
                }
                buffer.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: *written,
                });
            }
            if offset > 0 {
                current.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: offset,
                });
            }
        }

        // Metal retains encoded resources until the command buffer completes.
        // Only the final, largest buffer is worth keeping in the pool.
        drop(filled);
        current
    }
}

/// Vertex buffer slots bound once per render pass and shared by every
/// pipeline. Each primitive's own slots start after these.
#[repr(C)]
enum GlobalInputIndex {
    ViewportSize = 0,
    DepthScale = 1,
}

#[repr(C)]
enum ShadowInputIndex {
    Shadows = 2,
}

#[repr(C)]
enum QuadInputIndex {
    Quads = 2,
    QuadCount = 3,
}

#[repr(C)]
enum UnderlineInputIndex {
    Underlines = 2,
}

#[repr(C)]
enum SpriteInputIndex {
    Sprites = 2,
    AtlasTextureSize = 3,
    AtlasTexture = 4,
}

#[repr(C)]
enum SurfaceInputIndex {
    Surfaces = 2,
    TextureSize = 3,
    YTexture = 4,
    CbCrTexture = 5,
    YcbcrToRgb = 6,
}

#[repr(C)]
enum PathTileInputIndex {
    Tiles = 2,
    Curves = 3,
    Paints = 4,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct SurfaceBounds {
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
}

#[cfg(any(test, feature = "headless-renderer"))]
pub struct MetalHeadlessRenderer {
    renderer: MetalRenderer,
    /// Frames submitted by `render_scene` whose GPU time hasn't been read yet,
    /// in submission order.
    #[cfg(feature = "bench-support")]
    pending_frames: VecDeque<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    #[cfg(feature = "bench-support")]
    gpu_frame_times: Vec<std::time::Duration>,
}

#[cfg(feature = "bench-support")]
impl MetalHeadlessRenderer {
    /// Reads the GPU time of each pending frame that has finished, so the
    /// pending queue doesn't keep growing across a long measurement.
    fn collect_completed_frames(&mut self) -> Result<()> {
        while let Some(command_buffer) = self.pending_frames.front() {
            match command_buffer.status() {
                MTLCommandBufferStatus::Completed => {
                    let start = command_buffer.GPUStartTime();
                    let end = command_buffer.GPUEndTime();
                    // Metal leaves GPUStartTime at 0.0 when GPU timing data is unavailable.
                    if start > 0.0 && end >= start {
                        self.gpu_frame_times
                            .push(std::time::Duration::from_secs_f64(end - start));
                    }
                }
                MTLCommandBufferStatus::Error => {
                    let error = command_buffer
                        .error()
                        .map(|error| error.to_string())
                        .unwrap_or_default();
                    self.pending_frames.pop_front();
                    anyhow::bail!("Metal command buffer failed: {error}");
                }
                _ => break,
            }
            self.pending_frames.pop_front();
        }
        Ok(())
    }
}

/// Fails unless Metal can create a render target of `size`.
fn check_render_target_size(size: Size<DevicePixels>) -> Result<()> {
    use crate::metal_atlas::MAX_TEXTURE_SIZE;

    let Size { width, height } = size;
    anyhow::ensure!(
        width.0 > 0
            && height.0 > 0
            && width <= MAX_TEXTURE_SIZE.width
            && height <= MAX_TEXTURE_SIZE.height,
        "can't render into a {width:?} by {height:?} target, the most is {MAX_TEXTURE_SIZE:?}"
    );
    Ok(())
}

#[cfg(test)]
impl MetalHeadlessRenderer {
    pub fn group_target_frame(&self) -> Vec<(u64, u32, u32)> {
        self.renderer
            .group_targets
            .last_frame()
            .iter()
            .map(|target| (target.id, target.width, target.height))
            .collect()
    }

    pub fn group_target_scratch_bytes(&self) -> u64 {
        self.renderer.group_targets.last_frame_bytes()
    }

    pub fn hold_group_target_retirement(&mut self) {
        self.renderer.group_targets.hold_retirement();
    }

    pub fn retire_group_targets(&mut self) {
        self.renderer.group_targets.reclaim(true);
    }
}

#[cfg(any(test, feature = "headless-renderer"))]
impl MetalHeadlessRenderer {
    pub fn new() -> Result<Self> {
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let renderer = MetalRenderer::new_headless(instance_buffer_pool)?;
        Ok(Self {
            renderer,
            #[cfg(feature = "bench-support")]
            pending_frames: VecDeque::new(),
            #[cfg(feature = "bench-support")]
            gpu_frame_times: Vec::new(),
        })
    }
}

#[cfg(any(test, feature = "headless-renderer"))]
impl gpui::PlatformHeadlessRenderer for MetalHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<BgraImage> {
        self.renderer.render_scene_to_image(scene, size)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        let command_buffer = self.renderer.render_scene(scene, size)?;
        #[cfg(feature = "bench-support")]
        {
            self.pending_frames.push_back(command_buffer);
            self.collect_completed_frames()?;
        }
        #[cfg(not(feature = "bench-support"))]
        drop(command_buffer);
        Ok(())
    }

    fn supports_backdrop_effects(&self) -> bool {
        self.renderer.supports_backdrop_effects()
    }

    fn sprite_atlas(&self) -> Rc<dyn gpui::PlatformAtlas> {
        self.renderer.sprite_atlas().clone()
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> Result<gpui::GpuStats> {
        for command_buffer in &self.pending_frames {
            command_buffer.waitUntilCompleted();
        }
        self.collect_completed_frames()?;
        Ok(gpui::GpuStats {
            frame_times: mem::take(&mut self.gpu_frame_times),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::Point;
    use objc2_core_foundation::{CFBoolean, CFDictionary, CFType};
    use objc2_core_video::{
        CVPixelBufferCreate, CVPixelBufferGetBaseAddressOfPlane,
        CVPixelBufferGetBytesPerRowOfPlane, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
        CVPixelBufferUnlockBaseAddress, kCVPixelBufferIOSurfacePropertiesKey,
        kCVPixelBufferMetalCompatibilityKey,
    };

    #[test]
    fn small_instance_buffers_grow_and_reuse_the_larger_allocation() -> Result<()> {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            return Ok(());
        };
        let pool = Context::default();
        let mut writer = InstanceBufferWriter::new(&device, &pool, device.hasUnifiedMemory())?;
        assert_eq!(writer.current.size, 64 * 1024);
        writer.write(&[1_u32])?;
        writer.write(&vec![2_u8; 64 * 1024])?;
        let grown = writer.finish();
        assert_eq!(grown.size, 128 * 1024);
        let buffer = grown.metal_buffer.clone();
        pool.lock().release(grown);
        let next = InstanceBufferWriter::new(&device, &pool, device.hasUnifiedMemory())?;
        assert!(std::ptr::eq(&*next.current.metal_buffer, &*buffer));
        Ok(())
    }

    #[test]
    fn instance_buffers_shrink_after_sustained_low_usage() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let viewport = size(DevicePixels(8), DevicePixels(8));
        let quads = |count: usize| {
            let mut scene = Scene::default();
            for _ in 0..count {
                scene.insert_primitive(solid(0., 0., 8., 8., gpui::red().opacity(0.5)));
            }
            scene.finish();
            scene
        };
        let capacity = |renderer: &MetalRenderer| renderer.instance_buffer_pool.lock().buffer_size;

        let count = 1024 * 1024 / mem::size_of::<gpui::Quad>();
        renderer.render_scene_to_image(&quads(count), viewport)?;
        assert_eq!(capacity(&renderer), 1024 * 1024);

        // One larger frame starts the count again.
        for low_frames in [40, 63] {
            renderer.render_scene_to_image(&quads(count / 2), viewport)?;
            for _ in 0..low_frames {
                renderer.render_scene_to_image(&quads(1), viewport)?;
            }
            assert_eq!(capacity(&renderer), 1024 * 1024);
        }
        renderer.render_scene_to_image(&quads(1), viewport)?;
        assert_eq!(capacity(&renderer), 64 * 1024);
        Ok(())
    }

    #[cfg(feature = "bench-support")]
    #[test]
    fn headless_renderer_times_each_rendered_frame_on_the_gpu() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;

        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(32.0), ScaledPixels(32.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::red().into(),
            ..Default::default()
        });
        scene.finish();

        let mut renderer = MetalHeadlessRenderer::new()?;
        for _ in 0..3 {
            renderer.render_scene(&scene, size(DevicePixels(32), DevicePixels(32)))?;
        }
        renderer.render_scene_to_image(&scene, size(DevicePixels(32), DevicePixels(32)))?;

        assert_eq!(renderer.take_gpu_stats()?.frame_times.len(), 3);
        assert!(renderer.take_gpu_stats()?.frame_times.is_empty());
        Ok(())
    }

    #[test]
    fn render_to_image_rejects_zero_sized_layer() -> Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        for (width, height) in [(0, 0), (0, 64), (64, 0)] {
            renderer.update_drawable_size(size(DevicePixels(width), DevicePixels(height)));
            assert!(renderer.render_to_image(&Scene::default()).is_err());
        }
        Ok(())
    }

    #[test]
    fn render_core_video_surface() {
        // SAFETY: Both keys are immutable CoreVideo constants available on our deployment targets.
        let keys = unsafe {
            [
                kCVPixelBufferIOSurfacePropertiesKey,
                kCVPixelBufferMetalCompatibilityKey,
            ]
        };
        let attributes = CFDictionary::<_, CFType>::from_slices(
            &keys,
            &[
                &CFDictionary::<CFType, CFType>::empty(),
                CFBoolean::new(true),
            ],
        );
        let mut image_buffer = ptr::null_mut();
        assert_eq!(
            unsafe {
                CVPixelBufferCreate(
                    None,
                    16,
                    16,
                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                    Some(attributes.as_opaque()),
                    ptr::NonNull::from(&mut image_buffer),
                )
            },
            kCVReturnSuccess
        );
        let image_buffer = ptr::NonNull::new(image_buffer).unwrap();
        let image_buffer = unsafe { CFRetained::from_raw(image_buffer) };
        unsafe {
            assert_eq!(
                CVPixelBufferLockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
            for plane in 0..2 {
                let bytes = CVPixelBufferGetBaseAddressOfPlane(&image_buffer, plane).cast::<u8>();
                let length = CVPixelBufferGetBytesPerRowOfPlane(&image_buffer, plane)
                    * CVPixelBufferGetHeightOfPlane(&image_buffer, plane);
                slice::from_raw_parts_mut(bytes, length).fill(128);
            }
            assert_eq!(
                CVPixelBufferUnlockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
        }

        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(16.0), ScaledPixels(16.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds },
            image_buffer: image_buffer.clone(),
        });
        drop(image_buffer);
        scene.finish();

        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let image = renderer
            .render_scene_to_image(&scene, size(DevicePixels(16), DevicePixels(16)))
            .unwrap();
        for [blue, green, red, alpha] in image.pixels() {
            assert!(red.abs_diff(128) <= 2);
            assert!(green.abs_diff(128) <= 2);
            assert!(blue.abs_diff(128) <= 2);
            assert_eq!(*alpha, 255);
        }

        let descriptor = MTLTextureDescriptor::new();
        unsafe {
            descriptor.setWidth(16);
            descriptor.setHeight(16);
        }
        descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        let uses_shared_storage = cfg!(target_os = "ios") || renderer.is_apple_gpu;
        descriptor.setStorageMode(if uses_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let target_texture = renderer
            .device
            .newTextureWithDescriptor(&descriptor)
            .unwrap();
        let command_buffer = renderer
            .render_frame(
                &scene,
                &target_texture,
                size(DevicePixels(16), DevicePixels(16)),
            )
            .unwrap();
        if !uses_shared_storage {
            let blit = command_buffer.blitCommandEncoder().unwrap();
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }
        drop(scene);
        let opaque = renderer.opaque;
        drop(renderer);
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        assert_eq!(
            command_buffer.status(),
            MTLCommandBufferStatus::Completed,
            "Metal failed to render after dropping the scene and renderer: {:?}",
            command_buffer.error(),
        );
        assert_eq!(
            read_texture_to_image(&target_texture, opaque).unwrap(),
            image
        );
    }

    #[test]
    fn an_unsupported_surface_leaves_the_rest_of_the_frame() -> Result<()> {
        let mut image_buffer = ptr::null_mut();
        // SAFETY: The output pointer is writable and there are no attributes.
        let status = unsafe {
            CVPixelBufferCreate(
                None,
                16,
                16,
                objc2_core_video::kCVPixelFormatType_32BGRA,
                None,
                ptr::NonNull::from(&mut image_buffer),
            )
        };
        assert_eq!(status, kCVReturnSuccess);
        let image_buffer = ptr::NonNull::new(image_buffer).context("creating pixel buffer")?;
        let quad = solid(0., 0., 16., 16., gpui::white());
        let mut scene = Scene::default();
        scene.insert_primitive(quad);
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds: quad.bounds,
            content_mask: quad.content_mask,
            // SAFETY: The successful create call transfers ownership of the buffer.
            image_buffer: unsafe { CFRetained::from_raw(image_buffer) },
        });
        scene.finish();

        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let image =
            renderer.render_scene_to_image(&scene, size(DevicePixels(16), DevicePixels(16)))?;
        assert!(image.pixels().iter().all(|pixel| *pixel == [255; 4]));
        Ok(())
    }

    #[test]
    fn surfaces_convert_colors_with_their_own_matrix() -> Result<()> {
        // SAFETY: These are immutable Core Video constants available on our deployment targets.
        let (keys, matrix_key, bt_709) = unsafe {
            (
                [
                    kCVPixelBufferIOSurfacePropertiesKey,
                    kCVPixelBufferMetalCompatibilityKey,
                ],
                objc2_core_video::kCVImageBufferYCbCrMatrixKey,
                objc2_core_video::kCVImageBufferYCbCrMatrix_ITU_R_709_2,
            )
        };
        let attributes = CFDictionary::<_, CFType>::from_slices(
            &keys,
            &[
                &CFDictionary::<CFType, CFType>::empty(),
                CFBoolean::new(true),
            ],
        );
        let viewport = size(DevicePixels(16), DevicePixels(16));
        let bounds = Bounds::new(Point::default(), viewport.map(|v| ScaledPixels(v.0 as f32)));
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        for (matrix, expected) in [(None, [202, 48, 101]), (Some(bt_709), [214, 66, 101])] {
            let mut image_buffer = ptr::null_mut();
            // SAFETY: The output pointer is writable and the attributes are valid.
            let status = unsafe {
                CVPixelBufferCreate(
                    None,
                    16,
                    16,
                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                    Some(attributes.as_opaque()),
                    ptr::NonNull::from(&mut image_buffer),
                )
            };
            assert_eq!(status, kCVReturnSuccess);
            let image_buffer = ptr::NonNull::new(image_buffer).context("creating pixel buffer")?;
            // SAFETY: The successful create call transfers ownership of the buffer. Its planes
            // are written while it is locked, within the size it reports for each.
            let image_buffer = unsafe {
                let image_buffer = CFRetained::from_raw(image_buffer);
                CVPixelBufferLockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty());
                for (plane, value) in [[100, 100], [128, 200]].iter().enumerate() {
                    let bytes = slice::from_raw_parts_mut(
                        CVPixelBufferGetBaseAddressOfPlane(&image_buffer, plane).cast::<u8>(),
                        CVPixelBufferGetBytesPerRowOfPlane(&image_buffer, plane)
                            * CVPixelBufferGetHeightOfPlane(&image_buffer, plane),
                    );
                    for pair in bytes.chunks_exact_mut(2) {
                        pair.copy_from_slice(value);
                    }
                }
                CVPixelBufferUnlockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty());
                if let Some(matrix) = matrix {
                    image_buffer.set_attachment(
                        matrix_key,
                        matrix,
                        objc2_core_video::CVAttachmentMode::ShouldPropagate,
                    );
                }
                image_buffer
            };
            let mut scene = Scene::default();
            scene.insert_primitive(PaintSurface {
                order: 0,
                bounds,
                content_mask: ContentMask { bounds },
                image_buffer,
            });
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, viewport)?;
            let [blue, green, red, _] = image.pixels()[0];
            for (actual, expected) in [red, green, blue].into_iter().zip(expected) {
                assert!(
                    actual.abs_diff(expected) <= 2,
                    "{red}, {green}, {blue} with {matrix:?}"
                );
            }
        }
        Ok(())
    }

    const BACKDROP_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Out { float4 position [[position]]; };
vertex Out backdrop_test_vertex(uint id [[vertex_id]]) {
    float2 corner = float2((id == 1 || id == 4 || id == 5) ? 1. : 0., (id == 2 || id == 3 || id == 5) ? 1. : 0.);
    return {float4(corner.x * 2. - 1., 1. - corner.y * 2., 0., 1.)};
}
fragment float4 backdrop_test_fragment(Out in [[stage_in]], constant float4 &area [[buffer(6)]],
        texture2d<float> below [[texture(0)]], sampler s [[sampler(0)]]) {
    return below.sample(s, (in.position.xy - area.xy) / area.zw);
}
"#;

    fn solid(x: f32, y: f32, w: f32, h: f32, color: gpui::Hsla) -> gpui::Quad {
        let bounds = Bounds {
            origin: gpui::point(ScaledPixels(x), ScaledPixels(y)),
            size: gpui::size(ScaledPixels(w), ScaledPixels(h)),
        };
        gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            ..Default::default()
        }
    }

    fn insert_backdrop(
        renderer: &mut MetalRenderer,
        scene: &mut Scene,
        [x, y, w, h]: [f32; 4],
        sigma: f32,
    ) -> Result<()> {
        let bounds = Bounds {
            origin: gpui::point(ScaledPixels(x), ScaledPixels(y)),
            size: gpui::size(ScaledPixels(w), ScaledPixels(h)),
        };
        renderer.paint_backdrop(
            scene,
            gpui::CustomPass {
                bounds,
                content_mask: ContentMask { bounds },
                source: BACKDROP_SHADER,
                vertex: "backdrop_test_vertex",
                fragment: "backdrop_test_fragment",
                uniforms: &[0.],
                vertices: &[],
                vertex_count: 6,
            },
            BackdropBlur {
                sigma,
                linear: false,
            },
            None,
        )
    }

    #[test]
    fn offscreen_scenes_share_the_command_buffer_of_the_next_frame() -> Result<()> {
        const SOURCE: &str = "#include <metal_stdlib>
            using namespace metal;
            struct Point { float4 position [[position]]; float2 uv; };
            vertex Point copy_vertex(uint i [[vertex_id]]) {
              float2 uv = float2((i << 1) & 2, i & 2);
              return {float4(uv * float2(2, -2) + float2(-1, 1), 0, 1), uv};
            }
            fragment float4 copy_fragment(Point in [[stage_in]],
                                          texture2d<float> source [[texture(0)]],
                                          sampler smooth [[sampler(0)]]) {
              return source.sample(smooth, in.uv);
            }";
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let extent = size(DevicePixels(32), DevicePixels(32));
        for (color, expected) in [(gpui::red(), [255, 0, 0]), (gpui::blue(), [0, 0, 255])] {
            let first = renderer.new_scene_texture(extent)?;
            let mut scene = Scene::default();
            scene.insert_primitive(solid(0., 0., 32., 32., color));
            scene.finish();
            renderer.encode_offscreen(&scene, &first)?;
            let command_buffer = renderer.offscreen.clone().context("no offscreen passes")?;
            let second = renderer.blur(&first, 2.)?;
            assert!(ptr::eq(
                &*command_buffer,
                &**renderer.offscreen.as_ref().context("no offscreen passes")?
            ));
            let mut frame = Scene::default();
            let bounds = Bounds::new(Default::default(), extent.map(|v| ScaledPixels(v.0 as f32)));
            let pass = gpui::CustomPass {
                source: SOURCE,
                vertex: "copy_vertex",
                fragment: "copy_fragment",
                bounds,
                content_mask: ContentMask { bounds },
                uniforms: &[0.; 4],
                vertices: &[],
                vertex_count: 3,
            };
            renderer.paint_custom(&mut frame, pass, Some(&*second))?;
            let other_library = gpui::CustomPass {
                source: BACKDROP_SHADER,
                ..pass
            };
            assert!(
                renderer
                    .paint_custom(&mut frame, other_library, Some(&*second))
                    .is_err()
            );
            frame.finish();
            let image = renderer.render_scene_to_image(&frame, extent)?;
            assert!(renderer.offscreen.is_none());
            assert_eq!(
                command_buffer.status(),
                objc2_metal::MTLCommandBufferStatus::Completed
            );
            let center = (16 * 32 + 16) * 4;
            let pixel = &image.as_bytes()[center..center + 3];
            assert_eq!([pixel[2], pixel[1], pixel[0]], expected);
        }
        Ok(())
    }

    #[test]
    fn blur_targets_of_changing_sizes_are_dropped_without_a_backdrop() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let frame = size(DevicePixels(8), DevicePixels(8));
        for step in 0..20 {
            let source =
                renderer.new_scene_texture(size(DevicePixels(16 + step), DevicePixels(16)))?;
            renderer.encode_offscreen(&Scene::default(), &source)?;
            let blurred = renderer.blur(&source, if step < 10 { 2. } else { 9. })?;
            assert_eq!(ptr::eq(&*blurred, &*source), step < 10);
            renderer.render_scene(&Scene::default(), frame)?;
            assert!(renderer.custom.blur_targets.len() <= 3);
        }
        Ok(())
    }

    #[test]
    fn backdrop_blurs_only_what_is_below_it() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        for sigma in [2., 6., 12., 40.] {
            let mut scene = Scene::default();
            scene.insert_primitive(solid(0., 0., 200., 200., gpui::red()));
            scene.insert_primitive(solid(200., 0., 200., 200., gpui::blue()));
            insert_backdrop(&mut renderer, &mut scene, [100., 50., 200., 100.], sigma)?;
            scene.insert_primitive(solid(180., 80., 100., 90., gpui::green()));
            scene.finish();
            let image = renderer
                .render_scene_to_image(&scene, size(DevicePixels(400), DevicePixels(200)))?;
            let bytes = image.as_bytes();
            let at = |x: usize, y: usize| {
                let i = (y * 400 + x) * 4;
                [bytes[i + 2], bytes[i + 1], bytes[i]]
            };
            assert_eq!(at(20, 100), [255, 0, 0], "outside the backdrop");
            assert_eq!(at(20, 20), [255, 0, 0]);
            assert!(at(230, 100)[1] > 120, "painted above the backdrop");
            for x in (102..298).step_by(7) {
                let [red, green, blue] = at(x, 60);
                assert_eq!(green, 0, "a quad above the backdrop leaked into it at {x}");
                let distance = (x as f32 + 0.5 - 200.) / sigma;
                let expected = 255. * 0.5 * (1. + erf(distance / std::f32::consts::SQRT_2));
                assert!(
                    (blue as f32 - expected).abs() <= 6.,
                    "sigma {sigma} at {x}: {blue}, expected {expected}"
                );
                assert!((red as i32 + blue as i32 - 255).abs() <= 3);
            }
        }
        Ok(())
    }

    #[test]
    fn first_backdrop_samples_a_drawable_acquired_before_it() -> Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        renderer.update_drawable_size(size(DevicePixels(64), DevicePixels(64)));
        let acquired = renderer
            .layer()
            .context("renderer has no layer")?
            .nextDrawable()
            .context("acquiring a drawable")?;
        assert!(acquired.texture().isFramebufferOnly());

        let mut scene = Scene::default();
        scene.insert_primitive(solid(0., 0., 64., 64., gpui::red()));
        insert_backdrop(&mut renderer, &mut scene, [16., 16., 32., 32.], 2.)?;
        scene.finish();
        renderer.draw_with_drawable(&scene, Some(acquired));
        assert!(
            !renderer.custom.blur_targets.is_empty(),
            "the backdrop did not sample the drawable"
        );
        Ok(())
    }

    fn erf(x: f32) -> f32 {
        let t = 1. / (1. + 0.3275911 * x.abs());
        let y = 1.
            - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_72) * t
                + 0.254_829_6)
                * t
                * (-x * x).exp();
        y.copysign(x)
    }

    #[test]
    fn content_sampled_by_a_backdrop_is_not_culled() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid(0., 0., 300., 300., gpui::red()));
        scene.insert_primitive(solid(110., 110., 60., 60., gpui::blue()));
        insert_backdrop(&mut renderer, &mut scene, [80., 80., 120., 20.], 10.)?;
        scene.insert_primitive(solid(100., 102., 100., 100., gpui::green()));
        scene.finish();
        assert_eq!(scene.quads.len(), 3);
        Ok(())
    }

    #[test]
    fn stacked_backdrops_sample_each_other() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid(0., 0., 200., 200., gpui::blue()));
        insert_backdrop(&mut renderer, &mut scene, [0., 0., 100., 100.], 8.)?;
        scene.insert_primitive(solid(20., 20., 60., 60., gpui::red()));
        insert_backdrop(&mut renderer, &mut scene, [30., 30., 40., 40.], 2.)?;
        insert_backdrop(&mut renderer, &mut scene, [150., 150., 40., 40.], 2.)?;
        scene.finish();
        let image =
            renderer.render_scene_to_image(&scene, size(DevicePixels(200), DevicePixels(200)))?;
        let bytes = image.as_bytes();
        let at = |x: usize, y: usize| {
            let i = (y * 200 + x) * 4;
            [bytes[i + 2], bytes[i + 1], bytes[i]]
        };
        assert_eq!(at(50, 50), [255, 0, 0]);
        assert_eq!(at(170, 170), [0, 0, 255]);
        assert_eq!(at(10, 10), [0, 0, 255]);
        Ok(())
    }

    fn make_quad_scene(quads: &[(f32, f32, f32, f32, gpui::Hsla)]) -> Scene {
        let mut scene = Scene::default();
        for &(x, y, w, h, color) in quads {
            let bounds = Bounds {
                origin: gpui::point(ScaledPixels(x), ScaledPixels(y)),
                size: size(ScaledPixels(w), ScaledPixels(h)),
            };
            scene.insert_primitive(gpui::Quad {
                bounds,
                content_mask: ContentMask {
                    bounds: Bounds {
                        origin: gpui::point(ScaledPixels(0.), ScaledPixels(0.)),
                        size: size(ScaledPixels(4096.), ScaledPixels(4096.)),
                    },
                },
                background: color.into(),
                ..Default::default()
            });
        }
        scene.finish();
        scene
    }

    fn make_shared_test_target(
        renderer: &MetalRenderer,
        viewport: Size<DevicePixels>,
    ) -> Retained<ProtocolObject<dyn MTLTexture>> {
        let descriptor = MTLTextureDescriptor::new();
        // SAFETY: Test dimensions are positive 2D extents.
        unsafe {
            descriptor.setWidth(viewport.width.0 as usize);
            descriptor.setHeight(viewport.height.0 as usize);
        }
        descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(if test_target_uses_shared_storage(renderer) {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        renderer
            .device
            .newTextureWithDescriptor(&descriptor)
            .unwrap()
    }

    fn test_target_uses_shared_storage(renderer: &MetalRenderer) -> bool {
        cfg!(target_os = "ios") || renderer.is_apple_gpu
    }

    fn read_test_target(
        renderer: &MetalRenderer,
        texture: &ProtocolObject<dyn MTLTexture>,
        opaque: bool,
    ) -> BgraImage {
        if !test_target_uses_shared_storage(renderer) {
            let command_buffer = renderer.command_queue.commandBuffer().unwrap();
            let blit = command_buffer.blitCommandEncoder().unwrap();
            blit.synchronizeResource(ProtocolObject::from_ref(texture));
            blit.endEncoding();
            command_buffer.commit();
            command_buffer.waitUntilCompleted();
        }
        read_texture_to_image(texture, opaque).unwrap()
    }

    #[test]
    fn partial_redraw_matches_full_redraw_for_moving_quad_opaque() {
        let viewport = size(DevicePixels(128), DevicePixels(128));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let target = make_shared_test_target(&renderer, viewport);
        let bg = gpui::rgb(0x203040).into();
        let fg = gpui::rgb(0xff4080).into();
        let scene_a = make_quad_scene(&[(0., 0., 128., 128., bg), (10., 10., 22., 22., fg)]);
        let scene_b = make_quad_scene(&[(0., 0., 128., 128., bg), (20., 14., 22., 22., fg)]);

        let cb = renderer
            .render_frame_damaged(&scene_a, &target, viewport, None)
            .unwrap();
        cb.commit();
        cb.waitUntilCompleted();

        let damage = Bounds {
            origin: gpui::point(DevicePixels(8), DevicePixels(8)),
            size: size(DevicePixels(36), DevicePixels(30)),
        };
        let cb = renderer
            .render_frame_damaged(&scene_b, &target, viewport, Some(damage))
            .unwrap();
        cb.commit();
        cb.waitUntilCompleted();

        let partial = read_test_target(&renderer, &target, true);
        let full = renderer.render_scene_to_image(&scene_b, viewport).unwrap();
        assert_eq!(partial, full);
    }

    #[test]
    fn partial_redraw_matches_full_redraw_transparent_disappear() {
        let viewport = size(DevicePixels(128), DevicePixels(128));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        renderer.update_transparency(true);
        let target = make_shared_test_target(&renderer, viewport);
        let fg = gpui::rgb(0x00ccff).into();
        let scene_a = make_quad_scene(&[(32., 32., 24., 24., fg), (90., 90., 16., 16., fg)]);
        let scene_b = make_quad_scene(&[(90., 90., 16., 16., fg)]);

        let cb = renderer
            .render_frame_damaged(&scene_a, &target, viewport, None)
            .unwrap();
        cb.commit();
        cb.waitUntilCompleted();

        let damage = Bounds {
            origin: gpui::point(DevicePixels(30), DevicePixels(30)),
            size: size(DevicePixels(28), DevicePixels(28)),
        };
        let cb = renderer
            .render_frame_damaged(&scene_b, &target, viewport, Some(damage))
            .unwrap();
        cb.commit();
        cb.waitUntilCompleted();

        let partial = read_test_target(&renderer, &target, false);
        let full = renderer.render_scene_to_image(&scene_b, viewport).unwrap();
        assert_eq!(partial, full);
    }

    #[test]
    fn drawable_damage_tracks_older_drawables_and_resets_on_resize() {
        let viewport = size(DevicePixels(200), DevicePixels(200));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let d1 = Bounds {
            origin: gpui::point(DevicePixels(10), DevicePixels(10)),
            size: size(DevicePixels(20), DevicePixels(20)),
        };
        let d2 = Bounds {
            origin: gpui::point(DevicePixels(100), DevicePixels(120)),
            size: size(DevicePixels(22), DevicePixels(22)),
        };
        assert_eq!(renderer.take_drawable_damage(1, viewport, Some(d1)), None);
        assert_eq!(renderer.take_drawable_damage(2, viewport, Some(d2)), None);
        assert_eq!(
            renderer.take_drawable_damage(1, viewport, Some(d2)),
            Some(d2)
        );
        let expected_d2 = union_device_bounds(d2, d2);
        assert_eq!(
            renderer.take_drawable_damage(2, viewport, Some(d1)),
            Some(union_device_bounds(d2, d1))
        );
        assert_eq!(expected_d2, d2);
        let resized = size(DevicePixels(240), DevicePixels(200));
        assert_eq!(renderer.take_drawable_damage(1, resized, Some(d1)), None);
    }

    #[test]
    fn invalidate_drawable_damage_forces_full_redraw_on_all_drawables() {
        let viewport = size(DevicePixels(200), DevicePixels(200));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let d1 = Bounds {
            origin: gpui::point(DevicePixels(10), DevicePixels(10)),
            size: size(DevicePixels(20), DevicePixels(20)),
        };
        assert_eq!(renderer.take_drawable_damage(1, viewport, Some(d1)), None);
        assert_eq!(renderer.take_drawable_damage(2, viewport, Some(d1)), None);
        assert_eq!(
            renderer.take_drawable_damage(1, viewport, Some(d1)),
            Some(d1)
        );
        renderer.invalidate_drawable_damage();
        assert_eq!(renderer.take_drawable_damage(1, viewport, Some(d1)), None);
        assert_eq!(renderer.take_drawable_damage(2, viewport, Some(d1)), None);
    }

    #[test]
    fn clamp_and_union_damage_handle_edges() {
        let viewport = size(DevicePixels(100), DevicePixels(80));
        let off = Bounds {
            origin: gpui::point(DevicePixels(120), DevicePixels(90)),
            size: size(DevicePixels(10), DevicePixels(10)),
        };
        assert_eq!(clamp_scissor_bounds(off, viewport), None);
        let partial = Bounds {
            origin: gpui::point(DevicePixels(-5), DevicePixels(70)),
            size: size(DevicePixels(20), DevicePixels(30)),
        };
        assert_eq!(
            clamp_scissor_bounds(partial, viewport),
            Some(Bounds {
                origin: gpui::point(DevicePixels(0), DevicePixels(70)),
                size: size(DevicePixels(15), DevicePixels(10)),
            })
        );
    }

    #[test]
    fn visible_runs_split_and_respect_content_mask() {
        let mk_quad = |x: f32, y: f32, w: f32, h: f32, mask_x: f32| gpui::Quad {
            bounds: Bounds {
                origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                size: size(gpui::ScaledPixels(w), gpui::ScaledPixels(h)),
            },
            content_mask: gpui::ContentMask {
                bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(mask_x), gpui::ScaledPixels(0.)),
                    size: size(gpui::ScaledPixels(40.), gpui::ScaledPixels(40.)),
                },
            },
            ..Default::default()
        };
        let quads = [
            mk_quad(10., 10., 10., 10., 0.),
            mk_quad(100., 10., 10., 10., 0.),
            mk_quad(12., 12., 10., 10., 100.), // clipped out by content_mask
            mk_quad(14., 14., 10., 10., 0.),
            mk_quad(16., 16., 10., 10., 0.),
        ];
        let damage = DamageRect::from_device_bounds(Bounds {
            origin: gpui::point(DevicePixels(8), DevicePixels(8)),
            size: size(DevicePixels(16), DevicePixels(16)),
        });
        let mut runs = Vec::new();
        for_each_visible_run(
            &quads,
            0..quads.len(),
            Some(damage),
            |q| damage_intersects_clipped(Some(damage), q.bounds, &q.content_mask),
            |run| runs.push(run),
        );
        assert_eq!(runs, vec![0..1, 3..5]);

        let mut all = Vec::new();
        for_each_visible_run(&quads, 0..quads.len(), None, |_| false, |r| all.push(r));
        assert_eq!(all, vec![0..5]);
    }

    #[test]
    fn partial_redraw_matches_full_redraw_with_mixed_culled_batches() {
        let viewport = size(DevicePixels(256), DevicePixels(256));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let target = make_shared_test_target(&renderer, viewport);
        let full_mask = gpui::ContentMask {
            bounds: Bounds {
                origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                size: size(gpui::ScaledPixels(256.), gpui::ScaledPixels(256.)),
            },
        };
        let make_scene = |spinner_x: f32, spinner_y: f32| {
            let mut scene = Scene::default();
            scene.insert_primitive(gpui::Quad {
                bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                    size: size(gpui::ScaledPixels(256.), gpui::ScaledPixels(256.)),
                },
                content_mask: full_mask,
                background: gpui::rgb(0x18222c).into(),
                ..Default::default()
            });
            for i in 0..80 {
                let x = ((i * 29) % 210) as f32;
                let y = ((i * 37) % 210) as f32;
                scene.insert_primitive(gpui::Quad {
                    bounds: Bounds {
                        origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                        size: size(gpui::ScaledPixels(24.), gpui::ScaledPixels(16.)),
                    },
                    content_mask: full_mask,
                    background: gpui::hsla(0.55, 0.4, 0.4, if i % 2 == 0 { 1.0 } else { 0.5 }).into(),
                    ..Default::default()
                });
                if i % 4 == 0 {
                    scene.insert_primitive(gpui::Shadow {
                        blur_radius: gpui::ScaledPixels(6.),
                        bounds: Bounds {
                            origin: gpui::point(gpui::ScaledPixels(x - 6.), gpui::ScaledPixels(y - 6.)),
                            size: size(gpui::ScaledPixels(36.), gpui::ScaledPixels(28.)),
                        },
                        shape_bounds: Bounds {
                            origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                            size: size(gpui::ScaledPixels(24.), gpui::ScaledPixels(16.)),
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
                        bounds: Bounds {
                            origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y + 12.)),
                            size: size(gpui::ScaledPixels(20.), gpui::ScaledPixels(2.)),
                        },
                        content_mask: full_mask,
                        color: gpui::hsla(0.1, 0.8, 0.6, 0.9),
                        thickness: gpui::ScaledPixels(2.),
                        wavy: Default::default(),
                    });
                }
            }
            scene.insert_primitive(gpui::Quad {
                bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(spinner_x), gpui::ScaledPixels(spinner_y)),
                    size: size(gpui::ScaledPixels(22.), gpui::ScaledPixels(22.)),
                },
                content_mask: full_mask,
                background: gpui::rgb(0x568fd6).into(),
                ..Default::default()
            });
            scene.finish();
            scene
        };
        let scene_a = make_scene(110., 110.);
        let scene_b = make_scene(114., 112.);
        let cb = renderer
            .render_frame_damaged(&scene_a, &target, viewport, None)
            .unwrap();
        cb.commit();
        cb.waitUntilCompleted();

        let damage = Bounds {
            origin: gpui::point(DevicePixels(108), DevicePixels(108)),
            size: size(DevicePixels(30), DevicePixels(28)),
        };
        let cb = renderer
            .render_frame_damaged(&scene_b, &target, viewport, Some(damage))
            .unwrap();
        cb.commit();
        cb.waitUntilCompleted();

        let partial = read_test_target(&renderer, &target, false);
        let full = renderer.render_scene_to_image(&scene_b, viewport).unwrap();
        assert_eq!(partial, full);
    }

    #[test]
    #[ignore]
    fn partial_redraw_spinner_gpu_bench() {
        let viewport = size(DevicePixels(2160), DevicePixels(1600));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let target = make_shared_test_target(&renderer, viewport);
        let mut base = vec![(0., 0., 2160., 1600., gpui::rgb(0x18222c).into())];
        for i in 0..200 {
            let x = ((i * 97) % 2000) as f32;
            let y = ((i * 53) % 1500) as f32;
            base.push((x, y, 120., 40., gpui::rgb(0x22303e + (i * 0x0101) as u32).into()));
        }
        let spinner_damage = Bounds {
            origin: gpui::point(DevicePixels(2098), DevicePixels(18)),
            size: size(DevicePixels(26), DevicePixels(26)),
        };
        let mut full_us = Vec::new();
        let mut partial_us = Vec::new();

        for frame in 0..140 {
            let mut quads = base.clone();
            let dx = (frame % 2) as f32;
            quads.push((2100. + dx, 20., 22., 22., gpui::rgb(0x568fd6).into()));
            let scene = make_quad_scene(&quads);
            let cb = renderer
                .render_frame_damaged(&scene, &target, viewport, None)
                .unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            if frame >= 20 {
                full_us.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1_000_000.0);
            }
        }
        for frame in 0..140 {
            let mut quads = base.clone();
            let dx = (frame % 2) as f32;
            quads.push((2100. + dx, 20., 22., 22., gpui::rgb(0x568fd6).into()));
            let scene = make_quad_scene(&quads);
            let dmg = if frame == 0 { None } else { Some(spinner_damage) };
            let cb = renderer
                .render_frame_damaged(&scene, &target, viewport, dmg)
                .unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            if frame >= 20 {
                partial_us.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1_000_000.0);
            }
        }
        full_us.sort_by(f64::total_cmp);
        partial_us.sort_by(f64::total_cmp);
        println!(
            "2160x1600 spinner GPU us: full p50={:.1} p95={:.1} | partial p50={:.1} p95={:.1}",
            full_us[60], full_us[114], partial_us[60], partial_us[114]
        );
    }

    #[test]
    #[ignore]
    fn partial_redraw_heavy_chat_gpu_bench() {
        let viewport = size(DevicePixels(2160), DevicePixels(1600));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let target = make_shared_test_target(&renderer, viewport);
        let full_mask = gpui::ContentMask {
            bounds: Bounds {
                origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                size: size(gpui::ScaledPixels(2160.), gpui::ScaledPixels(1600.)),
            },
        };
        let make_heavy_scene = |dx: f32| {
            let mut scene = Scene::default();
            scene.insert_primitive(gpui::Quad {
                bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                    size: size(gpui::ScaledPixels(2160.), gpui::ScaledPixels(1600.)),
                },
                content_mask: full_mask,
                background: gpui::rgb(0x18222c).into(),
                ..Default::default()
            });
            for i in 0..1200 {
                let x = ((i * 97) % 1920) as f32;
                let y = ((i * 53) % 1500) as f32;
                scene.insert_primitive(gpui::Quad {
                    bounds: Bounds {
                        origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                        size: size(gpui::ScaledPixels(160.), gpui::ScaledPixels(44.)),
                    },
                    content_mask: full_mask,
                    background: gpui::hsla(
                        0.58,
                        0.32,
                        0.28 + ((i % 7) as f32) * 0.03,
                        if i % 2 == 0 { 1.0 } else { 0.65 },
                    )
                    .into(),
                    ..Default::default()
                });
                if i % 8 == 0 {
                    scene.insert_primitive(gpui::Shadow {
                        blur_radius: gpui::ScaledPixels(8.),
                        bounds: Bounds {
                            origin: gpui::point(gpui::ScaledPixels(x - 8.), gpui::ScaledPixels(y - 8.)),
                            size: size(gpui::ScaledPixels(176.), gpui::ScaledPixels(60.)),
                        },
                        shape_bounds: Bounds {
                            origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                            size: size(gpui::ScaledPixels(160.), gpui::ScaledPixels(44.)),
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
                if i % 4 == 0 {
                    scene.insert_primitive(gpui::Underline {
                        order: Default::default(),
                        wave_thickness: gpui::ScaledPixels(2.),
                        bounds: Bounds {
                            origin: gpui::point(gpui::ScaledPixels(x + 8.), gpui::ScaledPixels(y + 32.)),
                            size: size(gpui::ScaledPixels(110.), gpui::ScaledPixels(2.)),
                        },
                        content_mask: full_mask,
                        color: gpui::hsla(0.55, 0.7, 0.6, 0.9),
                        thickness: gpui::ScaledPixels(2.),
                        wavy: Default::default(),
                    });
                }
            }
            scene.insert_primitive(gpui::Quad {
                bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(2100. + dx), gpui::ScaledPixels(20.)),
                    size: size(gpui::ScaledPixels(22.), gpui::ScaledPixels(22.)),
                },
                content_mask: full_mask,
                background: gpui::rgb(0x568fd6).into(),
                ..Default::default()
            });
            scene.finish();
            scene
        };
        let scene_even = make_heavy_scene(0.);
        let scene_odd = make_heavy_scene(1.);
        let spinner_damage = Bounds {
            origin: gpui::point(DevicePixels(2098), DevicePixels(18)),
            size: size(DevicePixels(26), DevicePixels(26)),
        };
        let mut full_us = Vec::new();
        let mut partial_us = Vec::new();
        for frame in 0..140 {
            let scene = if frame % 2 == 0 { &scene_even } else { &scene_odd };
            let cb = renderer
                .render_frame_damaged(scene, &target, viewport, None)
                .unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            if frame >= 20 {
                full_us.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1_000_000.0);
            }
        }
        for frame in 0..140 {
            let scene = if frame % 2 == 0 { &scene_even } else { &scene_odd };
            let dmg = if frame == 0 { None } else { Some(spinner_damage) };
            let cb = renderer
                .render_frame_damaged(scene, &target, viewport, dmg)
                .unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            if frame >= 20 {
                partial_us.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1_000_000.0);
            }
        }
        full_us.sort_by(f64::total_cmp);
        partial_us.sort_by(f64::total_cmp);
        println!(
            "2160x1600 heavy chat GPU us (1202 quads, 150 shadows, 300 underlines): full p50={:.1} p95={:.1} | partial p50={:.1} p95={:.1}",
            full_us[60], full_us[114], partial_us[60], partial_us[114]
        );
    }

    #[test]
    #[ignore]
    fn nested_translucent_100_groups_gpu_bench() {
        let viewport = size(DevicePixels(1920), DevicePixels(1080));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let target = make_shared_test_target(&renderer, viewport);
        let full_mask = gpui::ContentMask {
            bounds: Bounds {
                origin: gpui::point(gpui::ScaledPixels(0.), gpui::ScaledPixels(0.)),
                size: size(gpui::ScaledPixels(1920.), gpui::ScaledPixels(1080.)),
            },
        };
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::Quad {
            bounds: full_mask.bounds,
            content_mask: full_mask,
            background: gpui::rgb(0x18222c).into(),
            ..Default::default()
        });
        for i in 0..100 {
            let x = 120. + ((i % 10) as f32) * 140.;
            let y = 100. + ((i / 10) as f32) * 78.;
            scene.push_layer();
            scene.insert_primitive(gpui::Shadow {
                blur_radius: gpui::ScaledPixels(12.),
                bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(x - 12.), gpui::ScaledPixels(y - 12.)),
                    size: size(gpui::ScaledPixels(224.), gpui::ScaledPixels(164.)),
                },
                shape_bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                    size: size(gpui::ScaledPixels(200.), gpui::ScaledPixels(140.)),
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
            scene.insert_primitive(gpui::Quad {
                bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(x), gpui::ScaledPixels(y)),
                    size: size(gpui::ScaledPixels(200.), gpui::ScaledPixels(140.)),
                },
                content_mask: full_mask,
                background: gpui::hsla((i as f32) * 0.01, 0.45, 0.45, 0.45).into(),
                ..Default::default()
            });
            scene.insert_primitive(gpui::Underline {
                order: Default::default(),
                wave_thickness: gpui::ScaledPixels(2.),
                bounds: Bounds {
                    origin: gpui::point(gpui::ScaledPixels(x + 12.), gpui::ScaledPixels(y + 100.)),
                    size: size(gpui::ScaledPixels(140.), gpui::ScaledPixels(2.)),
                },
                content_mask: full_mask,
                color: gpui::hsla(0.55, 0.7, 0.65, 0.8),
                thickness: gpui::ScaledPixels(2.),
                wavy: Default::default(),
            });
            scene.pop_layer();
        }
        // Opaque modal/panel covering ~65% of the viewport (and the nested groups behind it).
        scene.insert_primitive(gpui::Quad {
            bounds: Bounds {
                origin: gpui::point(gpui::ScaledPixels(80.), gpui::ScaledPixels(60.)),
                size: size(gpui::ScaledPixels(1600.), gpui::ScaledPixels(960.)),
            },
            content_mask: full_mask,
            background: gpui::rgb(0x22303e).into(),
            ..Default::default()
        });
        scene.finish();

        let mut gpu_us = Vec::new();
        for frame in 0..140 {
            let cb = renderer
                .render_frame_damaged(&scene, &target, viewport, None)
                .unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            if frame >= 20 {
                gpu_us.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1_000_000.0);
            }
        }
        gpu_us.sort_by(f64::total_cmp);
        println!(
            "1920x1080 100-group GPU us: p50={:.1} p95={:.1} | culled={} kept_quads={} kept_shadows={} kept_underlines={}",
            gpu_us[60],
            gpu_us[114],
            scene.culled_primitives(),
            scene.quads.len(),
            scene.shadows.len(),
            scene.underlines.len(),
        );
    }

    fn group_device_size(width: i32, height: i32) -> Size<DevicePixels> {
        size(DevicePixels(width), DevicePixels(height))
    }

    fn group_quad(x: f32, y: f32, width: f32, height: f32, color: gpui::Hsla) -> gpui::Quad {
        let bounds = Bounds {
            origin: gpui::point(ScaledPixels(x), ScaledPixels(y)),
            size: size(ScaledPixels(width), ScaledPixels(height)),
        };
        gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: color,
            ..Default::default()
        }
    }

    fn group_viewport(scene: &mut Scene, recording: bool) {
        scene.set_composite_recording(recording);
        scene.set_composite_path(gpui::CompositePath::Optimized);
        scene.set_viewport(Bounds {
            origin: gpui::point(ScaledPixels(0.), ScaledPixels(0.)),
            size: size(ScaledPixels(64.), ScaledPixels(48.)),
        });
    }

    fn overlapping_group_scene(recording: bool) -> Scene {
        let mut scene = Scene::default();
        group_viewport(&mut scene, recording);
        scene.push_layer();
        let clip = ContentMask {
            bounds: Bounds {
                origin: gpui::point(ScaledPixels(8.), ScaledPixels(8.)),
                size: size(ScaledPixels(40.), ScaledPixels(32.)),
            },
        };
        scene.set_open_layer_clip(clip);
        scene.set_open_layer_opacity(0.8);
        let mut first = group_quad(8., 8., 28., 20., gpui::hsla(0., 1., 0.5, 0.5));
        first.content_mask = clip;
        let mut second = group_quad(20., 14., 28., 20., gpui::hsla(0.6, 1., 0.5, 0.5));
        second.content_mask = clip;
        scene.insert_primitive(first);
        scene.insert_primitive(second);
        scene.pop_layer();
        scene.finish();
        scene
    }

    fn recorded_group_scene(clip_x: f32, clip_y: f32, clip_w: f32, clip_h: f32) -> Scene {
        let mut scene = Scene::default();
        group_viewport(&mut scene, true);
        scene.push_layer();
        scene.set_open_layer_clip(ContentMask {
            bounds: Bounds {
                origin: gpui::point(ScaledPixels(clip_x), ScaledPixels(clip_y)),
                size: size(ScaledPixels(clip_w), ScaledPixels(clip_h)),
            },
        });
        scene.insert_primitive(group_quad(
            clip_x,
            clip_y,
            clip_w.max(1.),
            clip_h.max(1.),
            gpui::red(),
        ));
        scene.pop_layer();
        scene.finish();
        scene
    }

    fn nested_recorded_group_scene() -> Scene {
        let mut scene = Scene::default();
        group_viewport(&mut scene, true);
        scene.push_layer();
        scene.set_open_layer_clip(ContentMask {
            bounds: Bounds {
                origin: gpui::point(ScaledPixels(4.), ScaledPixels(4.)),
                size: size(ScaledPixels(40.), ScaledPixels(30.)),
            },
        });
        scene.insert_primitive(group_quad(4., 4., 40., 30., gpui::red()));
        scene.push_layer();
        scene.set_open_layer_clip(ContentMask {
            bounds: Bounds {
                origin: gpui::point(ScaledPixels(10.), ScaledPixels(8.)),
                size: size(ScaledPixels(20.2), ScaledPixels(10.1)),
            },
        });
        scene.insert_primitive(group_quad(10., 8., 20.2, 10.1, gpui::red()));
        scene.pop_layer();
        scene.pop_layer();
        scene.finish();
        scene
    }

    #[test]
    fn metal_group_targets_stay_unused_when_recording_is_off() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;
        let mut renderer = MetalHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(group_quad(0., 0., 32., 24., gpui::red()));
        scene.finish();
        renderer.render_scene(&scene, group_device_size(64, 48))?;
        assert!(renderer.group_target_frame().is_empty());
        Ok(())
    }

    #[test]
    fn metal_group_targets_follow_visible_bounds() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;
        let mut renderer = MetalHeadlessRenderer::new()?;
        let scene = recorded_group_scene(8., 8., 20.2, 10.1);
        renderer.render_scene(&scene, group_device_size(64, 48))?;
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

    #[test]
    fn metal_group_targets_reuse_only_after_retirement() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;
        let mut renderer = MetalHeadlessRenderer::new()?;
        let scene = recorded_group_scene(0., 0., 32., 24.);
        renderer.render_scene(&scene, group_device_size(64, 48))?;
        let first = renderer.group_target_frame();
        assert_eq!(first.len(), 1);

        renderer.hold_group_target_retirement();
        renderer.render_scene(&scene, group_device_size(64, 48))?;
        let held = renderer.group_target_frame();
        assert_eq!(held.len(), 1);
        assert_ne!(held[0].0, first[0].0);

        renderer.retire_group_targets();
        renderer.render_scene(&scene, group_device_size(64, 48))?;
        let reused = renderer.group_target_frame();
        assert_eq!(reused.len(), 1);
        assert!(reused[0].0 == first[0].0 || reused[0].0 == held[0].0);
        assert_eq!((reused[0].1, reused[0].2), (first[0].1, first[0].2));
        Ok(())
    }

    #[test]
    fn metal_hidden_or_smaller_group_drops_the_full_size_target() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;
        let mut renderer = MetalHeadlessRenderer::new()?;
        let large = recorded_group_scene(0., 0., 48., 32.);
        renderer.render_scene(&large, group_device_size(64, 48))?;
        let large_frame = renderer.group_target_frame();
        assert_eq!(large_frame.len(), 1);
        let large_bytes = renderer.group_target_scratch_bytes();
        renderer.retire_group_targets();

        let hidden = recorded_group_scene(80., 80., 8., 8.);
        assert!(hidden.composite_groups()[0].hidden);
        renderer.render_scene(&hidden, group_device_size(64, 48))?;
        assert!(renderer.group_target_frame().is_empty());
        assert_eq!(renderer.group_target_scratch_bytes(), 0);
        renderer.retire_group_targets();

        let smaller = recorded_group_scene(0., 0., 12., 8.);
        renderer.render_scene(&smaller, group_device_size(64, 48))?;
        let small_frame = renderer.group_target_frame();
        assert_eq!(small_frame.len(), 1);
        assert!(small_frame[0].1 < large_frame[0].1);
        assert!(small_frame[0].2 < large_frame[0].2);
        assert!(renderer.group_target_scratch_bytes() < large_bytes);
        Ok(())
    }

    #[test]
    fn metal_nested_group_targets_follow_visible_bounds() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;
        let mut renderer = MetalHeadlessRenderer::new()?;
        let scene = nested_recorded_group_scene();
        renderer.render_scene(&scene, group_device_size(64, 48))?;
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

    #[test]
    fn metal_group_targets_reuse_after_the_previous_frame_retires() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;
        let mut renderer = MetalHeadlessRenderer::new()?;
        let scene = recorded_group_scene(0., 0., 32., 24.);
        renderer.render_scene(&scene, group_device_size(64, 48))?;
        let first = renderer.group_target_frame();
        assert_eq!(first.len(), 1);
        renderer.retire_group_targets();
        renderer.render_scene(&scene, group_device_size(64, 48))?;
        let reused = renderer.group_target_frame();
        assert_eq!(reused.len(), 1);
        assert_eq!(reused[0].0, first[0].0);
        assert_eq!((reused[0].1, reused[0].2), (first[0].1, first[0].2));
        Ok(())
    }

    #[test]
    fn metal_group_recording_keeps_overlapping_premultiplied_pixels() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;
        let mut renderer = MetalHeadlessRenderer::new()?;
        let plain = overlapping_group_scene(false);
        let recorded = overlapping_group_scene(true);
        assert!(plain.composite_groups().is_empty());
        assert_eq!(plain.quads.len(), recorded.quads.len());
        let plain_image = renderer.render_scene_to_image(&plain, group_device_size(64, 48))?;
        assert!(renderer.group_target_frame().is_empty());
        let recorded_image =
            renderer.render_scene_to_image(&recorded, group_device_size(64, 48))?;
        assert_eq!(plain_image.as_bytes(), recorded_image.as_bytes());
        assert_eq!(renderer.group_target_frame().len(), 1);
        Ok(())
    }
}
