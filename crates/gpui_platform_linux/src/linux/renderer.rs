use std::{cell::Cell, ffi::OsStr, rc::Rc};

use gpui::{
    BackdropEffect, DevicePixels, EffectBuild, EffectState, GpuSpecs, PlatformAtlas, Scene, Size,
};
#[cfg(feature = "test-support")]
use gpui_renderer_cpu::Canvas;
use gpui_renderer_cpu::CpuRenderer;
use gpui_renderer_wgpu::{CompositorGpuHint, GpuContext, WgpuRenderer, WgpuSurfaceConfig};
use gpui_util::ResultExt as _;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

/// Selects the renderer instead of looking for a GPU.
const RENDERER_ENV: &str = "GPUI_RENDERER";

/// The largest side of a window that is drawn on the processor, the same as on most GPUs.
const MAX_CPU_WINDOW_SIZE: DevicePixels = DevicePixels(16384);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RendererKind {
    Wgpu,
    Cpu,
}

impl RendererKind {
    fn from_env() -> Option<Self> {
        let value = std::env::var_os(RENDERER_ENV)?;
        Self::parse(&value).log_err()
    }

    fn parse(value: &OsStr) -> anyhow::Result<Self> {
        match value.to_str() {
            Some("wgpu") => Ok(Self::Wgpu),
            Some("cpu") => Ok(Self::Cpu),
            _ => anyhow::bail!("{RENDERER_ENV} is {value:?} instead of `wgpu` or `cpu`"),
        }
    }
}

/// What the renderers of a display connection's windows share.
#[derive(Clone)]
pub(crate) struct RendererContext {
    gpu: GpuContext,
    /// What the environment selects.
    requested: Option<RendererKind>,
    /// What the first window that opened is drawn with, and so are all later ones.
    decided: Rc<Cell<Option<RendererKind>>>,
}

/// Whether WGPU may draw with a software implementation of Vulkan or OpenGL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SoftwareAdapters {
    Accept,
    Reject,
}

#[derive(Debug, PartialEq, Eq)]
enum Chosen<W, C> {
    Wgpu(W),
    Cpu(C),
}

impl RendererContext {
    pub(crate) fn new(gpu: GpuContext) -> Self {
        Self {
            gpu,
            requested: RendererKind::from_env(),
            decided: Rc::default(),
        }
    }

    /// Creates what draws a window. Only a window that this succeeds for decides for later ones.
    ///
    /// The processor can't draw every window, for example not with a palette of colors. WGPU draws
    /// the first window then, if need be with a software adapter.
    fn choose<W, C>(
        &self,
        create_wgpu: impl Fn(SoftwareAdapters) -> anyhow::Result<W>,
        create_cpu: impl FnOnce() -> anyhow::Result<C>,
    ) -> anyhow::Result<Chosen<W, C>> {
        let chosen = match (self.decided.get(), self.requested) {
            (Some(RendererKind::Wgpu), _) | (None, Some(RendererKind::Wgpu)) => {
                Chosen::Wgpu(create_wgpu(SoftwareAdapters::Accept)?)
            }
            (Some(RendererKind::Cpu), _) => Chosen::Cpu(create_cpu()?),
            (None, Some(RendererKind::Cpu)) => Self::cpu_or_wgpu(create_wgpu, create_cpu)?,
            (None, None) => match create_wgpu(SoftwareAdapters::Reject) {
                Ok(wgpu) => Chosen::Wgpu(wgpu),
                Err(error) => {
                    log::info!("No GPU can draw the window: {error:#}");
                    Self::cpu_or_wgpu(create_wgpu, create_cpu)?
                }
            },
        };
        self.decided.set(Some(match chosen {
            Chosen::Wgpu(_) => RendererKind::Wgpu,
            Chosen::Cpu(_) => RendererKind::Cpu,
        }));
        Ok(chosen)
    }

    fn cpu_or_wgpu<W, C>(
        create_wgpu: impl Fn(SoftwareAdapters) -> anyhow::Result<W>,
        create_cpu: impl FnOnce() -> anyhow::Result<C>,
    ) -> anyhow::Result<Chosen<W, C>> {
        create_cpu().map(Chosen::Cpu).or_else(|error| {
            log::warn!("The processor can't draw the window, so WGPU has to: {error:#}");
            create_wgpu(SoftwareAdapters::Accept).map(Chosen::Wgpu)
        })
    }
}

/// Memory that a display server shows in a window.
pub(crate) trait CpuSurface {
    fn release_memory(&mut self);

    /// Forgets what the memory shows, because the next frame has another size or transparency.
    fn configure(&mut self, size: Size<DevicePixels>, transparent: bool);

    /// Draws what changed in `scene` and shows it.
    ///
    /// Returns `false` if the server is still reading all of the memory, so that the window has
    /// to try again with the next frame.
    fn draw(&mut self, renderer: &mut CpuRenderer, scene: &Scene) -> anyhow::Result<bool>;

    /// Whether the window still shows all of the last frame.
    fn is_intact(&self) -> bool;
}

/// Draws a window on the GPU, or on the processor if there is none.
///
/// The processor can't run the shaders of custom passes and leaves them out.
pub(crate) enum Renderer<S> {
    Wgpu(WgpuRenderer),
    Cpu(CpuWindow<S>),
}

pub(crate) struct CpuWindow<S> {
    renderer: CpuRenderer,
    surface: S,
    size: Size<DevicePixels>,
    transparent: bool,
}

impl<S: CpuSurface> CpuWindow<S> {
    fn configure(&mut self, size: Size<DevicePixels>, transparent: bool) {
        let size = size.map(|side| side.clamp(DevicePixels(1), MAX_CPU_WINDOW_SIZE));
        if (size, transparent) != (self.size, self.transparent) {
            self.size = size;
            self.transparent = transparent;
            // X11 compositors blend windows that have an alpha channel, so the pixels that an
            // opaque window doesn't draw have to be opaque too.
            self.renderer.update_transparency(transparent);
            self.surface.configure(size, transparent);
        }
    }
}

// A backend without retained-frame tracking must draw every submitted scene.
// Inherent renderer methods take precedence when the backend provides them.
#[allow(dead_code)]
trait OptionalRendererFeatures {
    fn shows(&self, _scene: &Scene) -> bool {
        false
    }

    fn supports_backdrop_effects(&self) -> bool {
        false
    }
}

impl OptionalRendererFeatures for WgpuRenderer {}

impl<S: CpuSurface> Renderer<S> {
    pub(super) fn release_buffers(&mut self) {
        match self {
            Self::Wgpu(renderer) => renderer.unconfigure_surface(),
            Self::Cpu(window) => window.surface.release_memory(),
        }
    }

    pub(super) fn restore_surface<W: HasWindowHandle>(&mut self, window: &W) -> bool {
        match self {
            Self::Wgpu(renderer) => renderer.restore_surface(window),
            Self::Cpu(_) => true,
        }
    }

    /// Creates the renderer of `window`. `create_surface` is only called if it draws on the
    /// processor.
    pub(crate) fn new<W>(
        context: &RendererContext,
        window: &W,
        config: WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
        create_surface: impl FnOnce() -> anyhow::Result<S>,
    ) -> anyhow::Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let WgpuSurfaceConfig {
            size,
            transparent,
            preferred_present_mode,
        } = config;
        let create_wgpu = |software| {
            let create = match software {
                SoftwareAdapters::Accept => WgpuRenderer::new,
                SoftwareAdapters::Reject => WgpuRenderer::new_rejecting_software,
            };
            let config = WgpuSurfaceConfig {
                size,
                transparent,
                preferred_present_mode,
            };
            create(context.gpu.clone(), window, config, compositor_gpu)
        };
        let surface = match context.choose(create_wgpu, create_surface)? {
            Chosen::Wgpu(renderer) => return Ok(Self::Wgpu(renderer)),
            Chosen::Cpu(surface) => surface,
        };
        log::info!("Drawing the window on the processor");
        let mut window = CpuWindow {
            renderer: CpuRenderer::default(),
            surface,
            size: Size::default(),
            transparent,
        };
        window.configure(size, transparent);
        Ok(Self::Cpu(window))
    }

    #[cfg(all(test, feature = "wayland"))]
    pub(crate) fn new_cpu(surface: S, size: Size<DevicePixels>, transparent: bool) -> Self {
        let mut window = CpuWindow {
            renderer: CpuRenderer::default(),
            surface,
            size: Size::default(),
            transparent,
        };
        window.configure(size, transparent);
        Self::Cpu(window)
    }

    /// The memory of the window, if it is drawn on the processor.
    pub(crate) fn cpu_surface(&mut self) -> Option<&mut S> {
        match self {
            Self::Wgpu(_) => None,
            Self::Cpu(window) => Some(&mut window.surface),
        }
    }

    pub(crate) fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        match self {
            Self::Wgpu(renderer) => renderer.update_drawable_size(size),
            Self::Cpu(window) => window.configure(size, window.transparent),
        }
    }

    /// Says whether the user is dragging an edge of the window. See [`WgpuRenderer::set_resizing`].
    pub(crate) fn set_resizing(&mut self, is_resizing: bool) {
        match self {
            Self::Wgpu(renderer) => renderer.set_resizing(is_resizing),
            Self::Cpu(_) => {}
        }
    }

    /// The part of the buffer that the next frame covers, unless it covers all of it.
    pub(crate) fn frame_crop(&self) -> Option<Size<DevicePixels>> {
        match self {
            Self::Wgpu(renderer) => renderer.frame_crop(),
            Self::Cpu(_) => None,
        }
    }

    pub(crate) fn update_transparency(&mut self, transparent: bool) {
        match self {
            Self::Wgpu(renderer) => renderer.update_transparency(transparent),
            Self::Cpu(window) => window.configure(window.size, transparent),
        }
    }

    pub(crate) fn set_subpixel_layout(&mut self, is_bgr: bool) {
        match self {
            Self::Wgpu(renderer) => renderer.set_subpixel_layout(is_bgr),
            Self::Cpu(window) => window.renderer.set_subpixel_layout(is_bgr),
        }
    }

    pub(crate) fn max_texture_size(&self) -> u32 {
        match self {
            Self::Wgpu(renderer) => renderer.max_texture_size(),
            Self::Cpu(_) => MAX_CPU_WINDOW_SIZE.into(),
        }
    }

    pub(crate) fn supports_subpixel_text(&self) -> bool {
        match self {
            Self::Wgpu(renderer) => renderer.supports_dual_source_blending(),
            Self::Cpu(_) => true,
        }
    }

    pub(crate) fn supports_backdrop_effects(&self) -> bool {
        match self {
            Self::Wgpu(renderer) => renderer.supports_backdrop_effects(),
            Self::Cpu(_) => false,
        }
    }

    pub(crate) fn prepare_backdrop_effect(
        &self,
        effect: &BackdropEffect,
    ) -> (EffectState, Option<EffectBuild>) {
        match self {
            Self::Wgpu(renderer) => renderer.prepare_backdrop_effect(effect),
            Self::Cpu(_) => (EffectState::unsupported(), None),
        }
    }

    pub(crate) fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas> {
        match self {
            Self::Wgpu(renderer) => renderer.sprite_atlas().clone(),
            Self::Cpu(window) => window.renderer.sprite_atlas().clone(),
        }
    }

    pub(crate) fn gpu_specs(&self) -> Option<GpuSpecs> {
        match self {
            Self::Wgpu(renderer) => renderer.gpu_specs(),
            Self::Cpu(_) => Some(GpuSpecs {
                is_software_emulated: true,
                device_name: "CPU".into(),
                driver_name: "gpui_renderer_cpu".into(),
                driver_info: env!("CARGO_PKG_VERSION").into(),
            }),
        }
    }

    /// Whether the window already shows `scene`, so that drawing it would change nothing.
    pub(crate) fn shows(&self, scene: &Scene) -> bool {
        match self {
            Self::Wgpu(renderer) => renderer.shows(scene),
            Self::Cpu(window) => window.surface.is_intact() && window.renderer.shows(scene),
        }
    }

    /// Returns whether the frame was presented.
    pub(crate) fn draw(&mut self, scene: &Scene) -> bool {
        match self {
            Self::Wgpu(renderer) => renderer.draw(scene),
            Self::Cpu(window) => match window.surface.draw(&mut window.renderer, scene) {
                Ok(presented) => presented,
                Err(error) => {
                    log::error!("Failed to draw a frame on the processor: {error:#}");
                    window.renderer.forget();
                    false
                }
            },
        }
    }

    /// Draws `scene` offscreen and returns the image, without presenting anything.
    #[cfg(feature = "test-support")]
    pub(crate) fn render_to_image(
        &mut self,
        scene: &Scene,
        background: gpui::WindowBackgroundAppearance,
    ) -> anyhow::Result<gpui::BgraImage> {
        match self {
            Self::Wgpu(renderer) => renderer.render_to_image(scene, background),
            Self::Cpu(window) => {
                let (width, height): (usize, usize) =
                    (window.size.width.into(), window.size.height.into());
                let mut pixels = vec![0; width * height];
                window.renderer.forget();
                window
                    .renderer
                    .draw(scene, Canvas::new(&mut pixels, width, height), 1);
                // The window doesn't show this drawing, so its next frame draws everything.
                window.renderer.forget();
                let opaque = match background {
                    gpui::WindowBackgroundAppearance::Opaque => 0xff00_0000,
                    _ => 0,
                };
                let bytes = pixels
                    .iter()
                    .flat_map(|pixel| (pixel | opaque).to_le_bytes());
                gpui::BgraImage::from_bgra(width as u32, height as u32, bytes.collect())
            }
        }
    }

    pub(crate) fn needs_redraw(&mut self) -> bool {
        match self {
            Self::Wgpu(renderer) => renderer.needs_redraw(),
            Self::Cpu(_) => false,
        }
    }

    /// Makes the next frame upload everything that it draws with.
    pub(crate) fn forget_uploads(&mut self) {
        match self {
            Self::Wgpu(renderer) => renderer.forget_uploads(),
            Self::Cpu(_) => {}
        }
    }

    pub(crate) fn device_lost(&self) -> bool {
        match self {
            Self::Wgpu(renderer) => renderer.device_lost(),
            Self::Cpu(_) => false,
        }
    }

    pub(crate) fn recover<W>(&mut self, window: &W) -> anyhow::Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        match self {
            Self::Wgpu(renderer) => renderer.recover(window),
            Self::Cpu(_) => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context as _;

    #[test]
    fn the_environment_selects_a_renderer() {
        let parse = |value: &str| RendererKind::parse(OsStr::new(value)).ok();
        assert_eq!(parse("cpu"), Some(RendererKind::Cpu));
        assert_eq!(parse("wgpu"), Some(RendererKind::Wgpu));
        assert_eq!(parse("CPU"), None);
        assert_eq!(parse(""), None);
    }

    fn context(requested: Option<RendererKind>) -> RendererContext {
        RendererContext {
            gpu: GpuContext::default(),
            requested,
            decided: Rc::default(),
        }
    }

    /// Opens a window on a machine without a GPU.
    fn open(context: &RendererContext, cpu_works: bool) -> Chosen<&'static str, &'static str> {
        let wgpu = |software| match software {
            SoftwareAdapters::Accept => Ok("llvmpipe"),
            SoftwareAdapters::Reject => anyhow::bail!("no GPU"),
        };
        let cpu = || cpu_works.then_some("memory").context("an unusual visual");
        context.choose(wgpu, cpu).unwrap()
    }

    #[test]
    fn all_windows_use_wgpu_if_the_processor_cannot_draw_the_first_one() {
        for requested in [None, Some(RendererKind::Cpu)] {
            let context = context(requested);
            assert_eq!(open(&context, false), Chosen::Wgpu("llvmpipe"));
            assert_eq!(open(&context, true), Chosen::Wgpu("llvmpipe"));
        }
        let context = context(None);
        assert_eq!(open(&context, true), Chosen::Cpu("memory"));
        assert_eq!(open(&context, true), Chosen::Cpu("memory"));
    }

    #[test]
    fn a_working_gpu_never_leads_to_the_processor() {
        for requested in [None, Some(RendererKind::Wgpu)] {
            let context = context(requested);
            for _ in 0..2 {
                let chosen = context.choose(
                    |_| Ok("GPU"),
                    || -> anyhow::Result<()> { panic!("the processor was asked to draw") },
                );
                assert_eq!(chosen.unwrap(), Chosen::Wgpu("GPU"));
            }
        }
    }

    #[test]
    fn a_window_that_does_not_open_decides_nothing() {
        let fail = || anyhow::bail!("the window can't be drawn");
        for requested in [None, Some(RendererKind::Cpu), Some(RendererKind::Wgpu)] {
            let context = context(requested);
            let failed = context.choose::<(), ()>(|_| fail(), fail);
            assert!(failed.is_err());
            assert_eq!(context.decided.get(), None);
        }
    }

    /// Memory that nobody shows.
    #[derive(Default)]
    struct TestSurface {
        width: usize,
        pixels: Vec<u32>,
    }

    impl CpuSurface for TestSurface {
        fn release_memory(&mut self) {
            self.pixels.clear();
        }

        fn configure(&mut self, size: Size<DevicePixels>, _transparent: bool) {
            self.width = size.width.into();
            self.pixels = vec![0; self.width * usize::from(size.height)];
        }

        fn draw(&mut self, renderer: &mut CpuRenderer, scene: &Scene) -> anyhow::Result<bool> {
            let height = self.pixels.len() / self.width;
            let canvas = gpui_renderer_cpu::Canvas::new(&mut self.pixels, self.width, height);
            renderer.draw(scene, canvas, 1);
            Ok(true)
        }

        fn is_intact(&self) -> bool {
            true
        }
    }

    #[test]
    fn an_opaque_window_hides_what_is_behind_it_without_a_gpu() {
        let mut window = Renderer::Cpu(CpuWindow {
            renderer: CpuRenderer::default(),
            surface: TestSurface::default(),
            size: Size::default(),
            transparent: false,
        });
        let mut empty = Scene::default();
        empty.finish();
        let mut pixels = |transparent, side| {
            window.update_drawable_size(gpui::size(DevicePixels(side), DevicePixels(side)));
            window.update_transparency(transparent);
            assert!(window.draw(&empty));
            window.cpu_surface().unwrap().pixels.clone()
        };
        assert_eq!(pixels(false, 2), [0xff00_0000; 4]);
        assert_eq!(pixels(true, 2), [0; 4]);
        assert_eq!(pixels(false, 3), [0xff00_0000; 9]);
    }

    #[test]
    fn a_gpu_draws_unless_the_environment_selects_the_processor() {
        for (requested, expected) in [
            (None, Chosen::Wgpu(SoftwareAdapters::Reject)),
            (
                Some(RendererKind::Wgpu),
                Chosen::Wgpu(SoftwareAdapters::Accept),
            ),
            (Some(RendererKind::Cpu), Chosen::Cpu(())),
        ] {
            let chosen = context(requested).choose(Ok, || Ok(()));
            assert_eq!(chosen.unwrap(), expected);
        }
    }
}
