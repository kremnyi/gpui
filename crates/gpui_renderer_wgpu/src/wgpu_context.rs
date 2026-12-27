use crate::wgpu_renderer::SharedPipelines;
#[cfg(not(target_family = "wasm"))]
use crate::{WgpuSurfaceConfig, wgpu_renderer::SurfaceRenderer};
#[cfg(not(target_family = "wasm"))]
use anyhow::Context as _;
#[cfg(not(target_family = "wasm"))]
use gpui_util::ResultExt;
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(target_family = "wasm"))]
use std::{ffi::OsString, path::Path};
use wgpu::TextureFormat;

#[derive(Clone)]
pub struct WgpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    backend: WgpuBackend,
    dual_source_blending: bool,
    color_texture_format: wgpu::TextureFormat,
    errors: Arc<DeviceErrorState>,
    pipelines: SharedPipelines,
}

/// Errors reported by wgpu's device-wide callbacks.
///
/// A device has exactly one lost callback and one uncaptured-error callback, so this
/// state is installed once per device and shared by every renderer using it. Renderers
/// keep their own handle so they can keep observing a loss after the context that
/// produced it has been dropped for recovery.
#[derive(Default)]
pub struct DeviceErrorState {
    lost: AtomicBool,
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    recovery: Mutex<RecoveryDeadline>,
    last_error: Mutex<(u64, Option<String>)>,
}

#[derive(Debug)]
pub(crate) struct IncompatibleSurface(String);

impl std::fmt::Display for IncompatibleSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for IncompatibleSurface {}

#[cfg(any(target_os = "linux", target_os = "freebsd"))]
#[derive(Default)]
struct RecoveryDeadline {
    lost_at: Option<std::time::Instant>,
    next_attempt: Option<std::time::Instant>,
}

#[cfg(any(target_os = "linux", target_os = "freebsd"))]
impl RecoveryDeadline {
    fn observe_loss(&mut self, now: std::time::Instant) -> std::time::Instant {
        self.lost_at.get_or_insert(now);
        *self.next_attempt.get_or_insert_with(|| now + Self::DELAY)
    }

    fn begin_attempt(&mut self, now: std::time::Instant) -> bool {
        if now < self.observe_loss(now) {
            return false;
        }
        self.defer(now);
        true
    }

    fn defer(&mut self, now: std::time::Instant) {
        self.next_attempt = Some(now + Self::DELAY);
    }

    fn accepts_software(&self, now: std::time::Instant) -> bool {
        self.lost_at
            .is_some_and(|lost_at| now.duration_since(lost_at) >= Self::PATIENCE)
    }

    const DELAY: std::time::Duration = std::time::Duration::from_millis(350);

    /// A window stays with the renderer that it recovers with, so a reset GPU gets time to return.
    const PATIENCE: std::time::Duration = std::time::Duration::from_secs(5);
}

impl DeviceErrorState {
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub(crate) fn begin_recovery_attempt(&self, now: std::time::Instant) -> bool {
        self.recovery.lock().begin_attempt(now)
    }

    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub(crate) fn defer_recovery(&self, now: std::time::Instant) {
        self.recovery.lock().defer(now);
    }

    /// Whether the GPU had enough time to come back, so that a software renderer may replace it.
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub(crate) fn recovery_accepts_software(&self, now: std::time::Instant) -> bool {
        self.recovery.lock().accepts_software(now)
    }

    fn install(device: &wgpu::Device) -> Arc<Self> {
        let errors = Arc::new(Self::default());
        device.set_device_lost_callback({
            let errors = Arc::clone(&errors);
            move |reason, message| {
                log::error!("wgpu device lost: reason={reason:?}, message={message}");
                if reason != wgpu::DeviceLostReason::Destroyed {
                    errors.lost.store(true, Ordering::Relaxed);
                }
            }
        });
        device.on_uncaptured_error(Arc::new({
            let errors = Arc::clone(&errors);
            move |error| errors.record(error.to_string())
        }));
        errors
    }

    /// Returns true if the GPU device was lost (e.g., due to driver crash, suspend/resume).
    pub fn device_lost(&self) -> bool {
        let lost = self.lost.load(Ordering::Relaxed);
        #[cfg(any(target_os = "linux", target_os = "freebsd"))]
        if lost {
            self.recovery.lock().observe_loss(std::time::Instant::now());
        }
        lost
    }

    /// Makes the device look lost to everything that shares this state.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_device_loss(&self) {
        self.lost.store(true, Ordering::Relaxed);
    }

    fn record(&self, error: String) {
        let mut last_error = self.last_error.lock();
        last_error.0 = last_error.0.wrapping_add(1);
        last_error.1 = Some(error);
    }

    /// Returns the latest error once per observer, without consuming shared state.
    /// Start each observer at zero, including after switching devices, so errors
    /// raised during construction are observed. Multiple errors between observations
    /// coalesce into the latest error; this is not an error queue.
    pub fn observe_error(&self, generation: &mut u64) -> Option<String> {
        let last_error = self.last_error.lock();
        if *generation == last_error.0 {
            return None;
        }
        *generation = last_error.0;
        last_error.1.clone()
    }

    /// The generation an observer should start from to see only errors raised after
    /// this call, for a renderer joining a device other renderers already used.
    pub fn current_generation(&self) -> u64 {
        self.last_error.lock().0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WgpuBackend {
    BrowserWebGpu,
    Gl,
    Native(wgpu::Backend),
}

#[cfg(target_family = "wasm")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum WebBackendPreference {
    #[default]
    Auto,
    WebGpu,
    WebGl,
}

#[cfg(target_family = "wasm")]
pub struct PreparedWebGraphics {
    pub context: WgpuContext,
    pub surface: wgpu::Surface<'static>,
}

/// wgpu-core refuses to create a surface when neither the instance nor the surface
/// target carries a display handle, and `SurfaceTarget::Canvas` always passes `None`.
/// The WebGL2 backend never reads the handle (WebGPU bypasses wgpu-core entirely), so
/// a unit web display handle on the instance satisfies the check.
#[cfg(target_family = "wasm")]
#[derive(Debug)]
struct WebDisplaySource;

#[cfg(target_family = "wasm")]
impl raw_window_handle::HasDisplayHandle for WebDisplaySource {
    fn display_handle(
        &self,
    ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
        Ok(raw_window_handle::DisplayHandle::web())
    }
}

#[derive(Clone, Copy)]
pub struct CompositorGpuHint {
    pub vendor_id: u32,
    pub device_id: u32,
}

#[cfg(not(target_family = "wasm"))]
static X_SERVER_WITHOUT_GLX: AtomicBool = AtomicBool::new(false);

/// Says whether the X server that windows are opened on has the GLX extension. Without it,
/// NVIDIA's proprietary Vulkan driver can crash when it is asked about a window, so X11 windows
/// are drawn without that driver. Call this before the first window opens.
#[cfg(not(target_family = "wasm"))]
pub fn set_x_server_has_glx(has_glx: bool) {
    X_SERVER_WITHOUT_GLX.store(!has_glx, Ordering::Relaxed);
}

/// Whether `info` must not be asked about a window on `display`. NVK, which Mesa ships for the
/// same cards, has another driver name.
#[cfg(not(target_family = "wasm"))]
fn crashes_on_window(
    info: &wgpu::AdapterInfo,
    display: Option<raw_window_handle::RawDisplayHandle>,
    x_server_has_glx: bool,
) -> bool {
    use raw_window_handle::RawDisplayHandle::{Xcb, Xlib};

    !x_server_has_glx
        && matches!(display, Some(Xcb(_) | Xlib(_)))
        && info.backend == wgpu::Backend::Vulkan
        && info.driver == "NVIDIA"
}

impl WgpuContext {
    #[cfg(not(target_family = "wasm"))]
    pub fn new(
        instance: wgpu::Instance,
        surface: &wgpu::Surface<'_>,
        config: &WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> anyhow::Result<Self> {
        Self::new_with_options(instance, surface, config, compositor_gpu, false, None)
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn new_rejecting_software(
        instance: wgpu::Instance,
        surface: &wgpu::Surface<'_>,
        config: &WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> anyhow::Result<Self> {
        Self::new_with_options(instance, surface, config, compositor_gpu, true, None)
    }

    #[cfg(not(target_family = "wasm"))]
    fn new_with_options(
        instance: wgpu::Instance,
        surface: &wgpu::Surface<'_>,
        config: &WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
        reject_software: bool,
        display: Option<raw_window_handle::RawDisplayHandle>,
    ) -> anyhow::Result<Self> {
        let device_id_filter = Self::device_id_filter();

        // Select an adapter by actually testing surface configuration with the real device.
        // This is the only reliable way to determine compatibility on hybrid GPU systems.
        let (adapter, device, queue, dual_source_blending, color_texture_format) =
            gpui::block_on(Self::select_adapter_and_device(
                &instance,
                device_id_filter,
                surface,
                config,
                compositor_gpu.as_ref(),
                reject_software,
                display,
            ))?;

        Ok(Self::from_native_adapter_and_device(
            instance,
            adapter,
            device,
            queue,
            dual_source_blending,
            color_texture_format,
        ))
    }

    #[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
    pub fn new_headless() -> anyhow::Result<(Self, wgpu::TextureFormat)> {
        // Creating a device takes tens of milliseconds, and benchmarks create a headless
        // renderer for every window they open, so the process shares one device until it
        // is lost. A static rather than a thread-local: the cached device is never dropped,
        // because wgpu's queue reads its own thread-locals on drop and would panic if
        // dropped while a thread's thread-locals are being destroyed.
        static HEADLESS: Mutex<Option<(WgpuContext, wgpu::TextureFormat)>> = Mutex::new(None);
        let mut headless = HEADLESS.lock();
        if let Some((context, format)) = headless.as_ref()
            && !context.device_lost()
        {
            return Ok((context.clone(), *format));
        }
        let created = Self::create_headless()?;
        *headless = Some(created.clone());
        Ok(created)
    }

    #[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
    pub(crate) fn create_headless() -> anyhow::Result<(Self, wgpu::TextureFormat)> {
        let device_id_filter = Self::device_id_filter();
        #[cfg(target_os = "linux")]
        if device_id_filter.is_none() {
            let vulkan = Self::instance_with_backends(None, wgpu::Backends::VULKAN);
            if let Ok(context) = Self::create_headless_on(vulkan, None, headless_vulkan_precedes_gl)
            {
                return Ok(context);
            }
            // Retry with the usual adapter order if Vulkan has no preferred device
            // or if every preferred device failed to initialize.
        }

        #[cfg(target_os = "macos")]
        let instance = Self::instance_with_backends(
            None,
            wgpu::Backends::from_env().unwrap_or(wgpu::Backends::METAL),
        );
        #[cfg(not(target_os = "macos"))]
        let instance = Self::instance(None);
        Self::create_headless_on(instance, device_id_filter, |_| true)
    }

    #[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
    fn create_headless_on(
        instance: wgpu::Instance,
        device_id_filter: Option<u32>,
        accept_adapter: impl Fn(&wgpu::AdapterInfo) -> bool,
    ) -> anyhow::Result<(Self, wgpu::TextureFormat)> {
        let (adapter, device, queue, dual_source_blending, color_texture_format, target_format) =
            gpui::block_on(async {
                let mut adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
                Self::sort_adapters(&mut adapters, device_id_filter, None);

                for adapter in adapters {
                    let adapter_info = adapter.get_info();
                    if !accept_adapter(&adapter_info) {
                        continue;
                    }
                    let Some(target_format) = Self::headless_target_format(&adapter) else {
                        log::warn!(
                            "Adapter {:?} has no supported headless render target format",
                            adapter_info.name
                        );
                        continue;
                    };

                    match Self::create_device(&adapter).await {
                        Ok((device, queue, dual_source_blending, color_texture_format)) => {
                            #[cfg(feature = "bench-support")]
                            if adapter_info.device_type == wgpu::DeviceType::Cpu {
                                log::error!(
                                    "Headless renderer selected software adapter {:?}; \
                                     benchmark results measure CPU software rendering, not hardware GPU rendering",
                                    adapter_info.name
                                );
                            }
                            return Ok((
                                adapter,
                                device,
                                queue,
                                dual_source_blending,
                                color_texture_format,
                                target_format,
                            ));
                        }
                        Err(error) => {
                            log::warn!(
                                "Failed to create a headless device for adapter {:?}: {error:#}",
                                adapter_info.name
                            );
                        }
                    }
                }

                anyhow::bail!("No usable headless GPU adapter found")
            })?;

        Ok((
            Self::from_native_adapter_and_device(
                instance,
                adapter,
                device,
                queue,
                dual_source_blending,
                color_texture_format,
            ),
            target_format,
        ))
    }

    #[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
    /// Both candidates are 8-bit RGBA-ordered or BGRA-ordered formats: headless readback
    /// copies rows as 4 bytes per pixel and only swizzles, so no other formats may be added
    /// here without updating it.
    fn headless_target_format(adapter: &wgpu::Adapter) -> Option<wgpu::TextureFormat> {
        let required_usages =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ]
        .into_iter()
        .find(|format| {
            adapter
                .get_texture_format_features(*format)
                .allowed_usages
                .contains(required_usages)
        })
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn from_native_adapter_and_device(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        dual_source_blending: bool,
        color_texture_format: TextureFormat,
    ) -> Self {
        let errors = DeviceErrorState::install(&device);

        log::info!(
            "Selected GPU adapter: {:?} ({:?})",
            adapter.get_info().name,
            adapter.get_info().backend
        );
        let backend = WgpuBackend::Native(adapter.get_info().backend);

        let pipelines = SharedPipelines::for_device(&device);
        Self {
            instance,
            adapter,
            device: Arc::new(device),
            queue: Arc::new(queue),
            backend,
            dual_source_blending,
            color_texture_format,
            errors,
            pipelines,
        }
    }

    /// Whether a search for a GPU would only load drivers that draw on the processor.
    ///
    /// `false` if the environment chooses a driver or a device, because that can be a GPU
    /// that has no device files here.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn has_only_software() -> bool {
        Self::device_id_filter().is_none() && vulkan_driver_filter().is_some()
    }

    #[cfg(not(target_family = "wasm"))]
    fn device_id_filter() -> Option<u32> {
        match std::env::var("GPUI_DEVICE_ID") {
            Ok(value) => parse_pci_id(&value)
                .context("Failed to parse device ID from `GPUI_DEVICE_ID` environment variable")
                .log_err(),
            Err(std::env::VarError::NotPresent) => None,
            error => {
                error
                    .context("Failed to read value of `GPUI_DEVICE_ID` environment variable")
                    .log_err();
                None
            }
        }
    }

    pub fn supports_transient_attachments(&self) -> bool {
        #[cfg(target_family = "wasm")]
        if self.backend == WgpuBackend::BrowserWebGpu {
            // wgpu passes usage bits straight to the browser without knowing
            // whether it recognizes this one.
            return js_sys::Reflect::get(&js_sys::global(), &"GPUTextureUsage".into())
                .and_then(|usage| js_sys::Reflect::has(&usage, &"TRANSIENT_ATTACHMENT".into()))
                .unwrap_or(false);
        }
        true
    }

    #[cfg(target_family = "wasm")]
    pub async fn new_web(
        canvas: &web_sys::HtmlCanvasElement,
        preference: WebBackendPreference,
    ) -> anyhow::Result<PreparedWebGraphics> {
        Self::new_web_with_backend(canvas, preference).await
    }

    #[cfg(target_family = "wasm")]
    #[allow(clippy::arc_with_non_send_sync)]
    async fn new_web_with_backend(
        canvas: &web_sys::HtmlCanvasElement,
        preference: WebBackendPreference,
    ) -> anyhow::Result<PreparedWebGraphics> {
        let backends = match preference {
            WebBackendPreference::Auto => wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL,
            WebBackendPreference::WebGpu => wgpu::Backends::BROWSER_WEBGPU,
            WebBackendPreference::WebGl => wgpu::Backends::GL,
        };
        let descriptor = wgpu::InstanceDescriptor {
            backends,
            flags: wgpu::InstanceFlags::default(),
            backend_options: wgpu::BackendOptions::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            display: Some(Box::new(WebDisplaySource)),
        };
        let instance = if preference == WebBackendPreference::Auto {
            wgpu::util::new_instance_with_webgpu_detection(descriptor).await
        } else {
            wgpu::Instance::new(descriptor)
        };
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|error| {
                anyhow::anyhow!("Failed to create browser graphics surface: {error}")
            })?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|error| {
                anyhow::anyhow!(
                    "Failed to request a {preference:?} adapter compatible with the canvas: {error}"
                )
            })?;
        let adapter_info = adapter.get_info();
        let backend = match adapter_info.backend {
            wgpu::Backend::BrowserWebGpu => WgpuBackend::BrowserWebGpu,
            wgpu::Backend::Gl => WgpuBackend::Gl,
            backend => {
                anyhow::bail!(
                    "Browser graphics initialization selected unexpected backend {backend:?}"
                )
            }
        };

        let (device, queue, dual_source_blending, color_texture_format) =
            Self::create_device(&adapter).await?;
        let errors = DeviceErrorState::install(&device);
        log::info!(
            "Browser graphics initialized: requested={preference:?}, selected={backend:?}, \
             adapter={:?}, limits={:?}, dual_source_blending={dual_source_blending}",
            adapter_info.name,
            device.limits(),
        );

        let context = Self {
            instance,
            adapter,
            device: Arc::new(device),
            queue: Arc::new(queue),
            backend,
            dual_source_blending,
            color_texture_format,
            errors,
            pipelines: SharedPipelines::default(),
        };
        Ok(PreparedWebGraphics { context, surface })
    }

    async fn create_device(
        adapter: &wgpu::Adapter,
    ) -> anyhow::Result<(wgpu::Device, wgpu::Queue, bool, TextureFormat)> {
        let dual_source_blending = adapter
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);

        let mut required_features = wgpu::Features::empty();
        // Lets benchmarks measure frames on the GPU when the adapter supports it.
        #[cfg(feature = "bench-support")]
        {
            required_features |= adapter.features()
                & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::PIPELINE_STATISTICS_QUERY);
        }
        #[cfg(target_os = "android")]
        {
            required_features |= adapter.features() & wgpu::Features::PIPELINE_CACHE;
        }
        // Backdrop effects ship shaders in 16-bit floats for GPUs that have them.
        required_features |= adapter.features() & wgpu::Features::SHADER_F16;
        if dual_source_blending {
            required_features |= wgpu::Features::DUAL_SOURCE_BLENDING;
        } else {
            log::warn!(
                "Dual-source blending not available on this GPU. \
                Subpixel text antialiasing will be disabled."
            );
        }

        let color_atlas_texture_format = Self::select_color_texture_format(adapter)?;
        let base_limits = if Self::requires_texture_instance_data(adapter) {
            wgpu::Limits::downlevel_webgl2_defaults()
        } else {
            wgpu::Limits::downlevel_defaults()
        };
        let required_limits = required_limits(base_limits, &adapter.limits());

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("gpui_device"),
                required_features,
                required_limits,
                memory_hints: Self::device_memory_hints(),
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                default_queue: wgpu::QueueDescriptor::default(),
            })
            .await
            .map_err(|e| anyhow::anyhow!("Failed to create wgpu device: {e}"))?;

        Ok((
            device,
            queue,
            dual_source_blending,
            color_atlas_texture_format,
        ))
    }

    /// The sizes of the blocks of memory that wgpu puts textures into.
    ///
    /// A block is freed when its last texture goes, so one small texture that outlives a gallery
    /// keeps all of its block. Blocks under 16 MiB would leave less behind, but atlas pages and
    /// large pictures would then need a new block from the driver much more often.
    pub(crate) fn device_memory_hints() -> wgpu::MemoryHints {
        wgpu::MemoryHints::Manual {
            suballocated_device_memory_block_size: (4 * 1024 * 1024)..(16 * 1024 * 1024),
        }
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn instance(display: Option<Box<dyn wgpu::wgt::WgpuHasDisplayHandle>>) -> wgpu::Instance {
        Self::instance_with_backends(display, requested_backends())
    }

    #[cfg(not(target_family = "wasm"))]
    fn instance_with_backends(
        display: Option<Box<dyn wgpu::wgt::WgpuHasDisplayHandle>>,
        backends: wgpu::Backends,
    ) -> wgpu::Instance {
        let mut flags = wgpu::InstanceFlags::default();
        // For every device, wgpu compiles compute pipelines that check the arguments of indirect
        // draws and dispatches. GPUI makes none. With the GL backend the checks stay, because
        // OpenGL 3.3 can't compile them: `create_device` then fails on an adapter that can't run
        // GPUI's shaders either, and the next adapter is tried.
        if !backends.contains(wgpu::Backends::GL) {
            flags.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
        }
        wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            flags,
            backend_options: wgpu::BackendOptions::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            display,
        })
    }

    /// Creates a context for a window's surface, loading as few graphics drivers as it can.
    ///
    /// Creating a `VULKAN | GL` instance (see [`WgpuContext::instance`]) maps every installed
    /// Vulkan driver, and the GL backend loads EGL and Mesa's software stack, tens of MB that
    /// a machine with a hardware Vulkan GPU never uses. So this first tries an instance that
    /// has the Vulkan backend only, and keeps it when adapter selection on it settles on the
    /// adapter that selection on a `VULKAN | GL` instance would have picked:
    ///
    /// - `WGPU_BACKEND` doesn't rule out one of the two, because then there is nothing to save.
    /// - `GPUI_DEVICE_ID` isn't set, because it can name an adapter only the GL backend lists.
    /// - The adapter is discrete or integrated. [`Self::sort_adapters`] ranks those ahead
    ///   of or level with a GL adapter, but an integrated GL GPU outranks Vulkan's "other".
    /// - The adapter is the compositor's GPU, when the compositor's GPU is known. GL adapters
    ///   report no device ID, so they never match it.
    ///
    /// On a machine without a GPU, the GL backend can only add another software renderer, and
    /// [`Self::sort_adapters`] ranks that behind a software Vulkan adapter. There, the first
    /// instance is kept with the software adapter it has.
    ///
    /// Otherwise it drops that instance and creates the `VULKAN | GL` one. `create_surface`
    /// creates the window's surface on the instance it is given, since a surface can only be
    /// used with the instance that created it.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn new_with_surface<W>(
        window: &W,
        create_surface: impl Fn(&wgpu::Instance) -> anyhow::Result<wgpu::Surface<'static>>,
        config: &WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
        reject_software: bool,
    ) -> anyhow::Result<(wgpu::Surface<'static>, Self)>
    where
        W: raw_window_handle::HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let backends = requested_backends();
        let display = window.display_handle().ok().map(|handle| handle.as_raw());
        let with_requested_backends = || {
            let instance = Self::instance_with_backends(Some(Box::new(window.clone())), backends);
            let surface = create_surface(&instance)?;
            let context = Self::new_with_options(
                instance,
                &surface,
                config,
                compositor_gpu,
                reject_software,
                display,
            )?;
            anyhow::Ok((surface, context))
        };
        if backends != WINDOW_BACKENDS {
            return with_requested_backends();
        }

        if Self::device_id_filter().is_none() {
            let gpu_possible = may_have_gpu(Path::new("/"));
            let vulkan = Self::instance_with_backends(
                Some(Box::new(window.clone())),
                wgpu::Backends::VULKAN,
            );
            let attempt = create_surface(&vulkan).and_then(|surface| {
                let context = Self::new_with_options(
                    vulkan.clone(),
                    &surface,
                    config,
                    compositor_gpu,
                    reject_software || gpu_possible,
                    display,
                )?;
                Ok((surface, context))
            });
            match attempt {
                Ok((surface, context))
                    if !gpu_possible
                        || vulkan_choice_is_final(
                            &context.adapter.get_info(),
                            compositor_gpu.as_ref(),
                        ) =>
                {
                    return Ok((surface, context));
                }
                Ok((_, context)) => log::info!(
                    "Vulkan adapter {:?} might not be the best one, trying every backend",
                    context.adapter.get_info().name
                ),
                Err(error) if reject_software && !gpu_possible => return Err(error),
                Err(error) => {
                    log::info!("No suitable Vulkan adapter ({error:#}), trying every backend")
                }
            }
        }

        with_requested_backends()
    }

    pub fn check_compatible_with_surface(&self, surface: &wgpu::Surface<'_>) -> anyhow::Result<()> {
        let caps = surface.get_capabilities(&self.adapter);
        if caps.formats.is_empty() {
            let info = self.adapter.get_info();
            return Err(IncompatibleSurface(format!(
                "Adapter {:?} (backend={:?}, device={:#06x}) is not compatible with the \
                 display surface for this window.",
                info.name, info.backend, info.device,
            ))
            .into());
        }
        Ok(())
    }

    /// Select an adapter and create a device, testing that the surface can actually be configured.
    /// This is the only reliable way to determine compatibility on hybrid GPU systems, where
    /// adapters may report surface compatibility via get_capabilities() but fail when actually
    /// configuring (e.g., NVIDIA reporting Vulkan Wayland support but failing because the
    /// Wayland compositor runs on the Intel GPU).
    #[cfg(not(target_family = "wasm"))]
    async fn select_adapter_and_device(
        instance: &wgpu::Instance,
        device_id_filter: Option<u32>,
        surface: &wgpu::Surface<'_>,
        config: &WgpuSurfaceConfig,
        compositor_gpu: Option<&CompositorGpuHint>,
        reject_software: bool,
        display: Option<raw_window_handle::RawDisplayHandle>,
    ) -> anyhow::Result<(
        wgpu::Adapter,
        wgpu::Device,
        wgpu::Queue,
        bool,
        TextureFormat,
    )> {
        let mut adapters = Self::enumerate_adapters(instance).await?;

        if let Some(device_id) = device_id_filter {
            log::info!("GPUI_DEVICE_ID filter: {:#06x}", device_id);
        }

        Self::sort_adapters(&mut adapters, device_id_filter, compositor_gpu);

        // Log all available adapters (in sorted order)
        log::info!("Found {} GPU adapter(s):", adapters.len());
        for adapter in &adapters {
            let info = adapter.get_info();
            log::info!(
                "  - {} (vendor={:#06x}, device={:#06x}, backend={:?}, type={:?})",
                info.name,
                info.vendor,
                info.device,
                info.backend,
                info.device_type,
            );
        }

        // Applications often run without a logger, so the error has to say why each adapter
        // was rejected.
        let mut rejections = String::new();

        // Test each adapter by creating a device and configuring the surface
        for adapter in adapters {
            let info = adapter.get_info();

            if reject_software && !is_gpu(info.device_type) {
                log::info!(
                    "Skipping software renderer: {} ({:?})",
                    info.name,
                    info.backend
                );
                rejections.push_str(&format!(
                    "\n- {} ({:?}): skipped because it is a software renderer",
                    info.name, info.backend
                ));
                continue;
            }

            // Before any question about the surface, because the crash is in the answer.
            let x_server_has_glx = !X_SERVER_WITHOUT_GLX.load(Ordering::Relaxed);
            if crashes_on_window(&info, display, x_server_has_glx) {
                let reason = "left out because the X server has no GLX extension, without which \
                     NVIDIA's proprietary driver can crash";
                log::warn!("Adapter {} ({:?}) {reason}", info.name, info.backend);
                rejections.push_str(&format!("\n- {} ({:?}): {reason}", info.name, info.backend));
                continue;
            }

            log::info!("Testing adapter: {} ({:?})...", info.name, info.backend);

            match Self::try_adapter_with_surface(&adapter, surface, config).await {
                Ok((device, queue, dual_source_blending, color_atlas_texture_format)) => {
                    log::info!(
                        "Selected GPU (passed configuration test): {} ({:?})",
                        info.name,
                        info.backend
                    );
                    return Ok((
                        adapter,
                        device,
                        queue,
                        dual_source_blending,
                        color_atlas_texture_format,
                    ));
                }
                Err(e) => {
                    log::info!(
                        "  Adapter {} ({:?}) failed: {}, trying next...",
                        info.name,
                        info.backend,
                        e
                    );
                    // wgpu's validation errors span several lines and end with a newline.
                    let reason = format!("{e:#}");
                    rejections.push_str(&format!(
                        "\n- {} ({:?}): {}",
                        info.name,
                        info.backend,
                        reason.trim_end()
                    ));
                }
            }
        }

        anyhow::bail!("No GPU adapter found that can configure the display surface:{rejections}")
    }

    /// Lists the instance's adapters. If there are none, the error says why for each backend.
    #[cfg(not(target_family = "wasm"))]
    async fn enumerate_adapters(instance: &wgpu::Instance) -> anyhow::Result<Vec<wgpu::Adapter>> {
        let mut adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
        if adapters.is_empty() {
            // Enumeration doesn't say why it found nothing, but a failed request does.
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .map_err(|error| anyhow::anyhow!("No GPU adapters found: {error}"))?;
            adapters.push(adapter);
        }
        Ok(adapters)
    }

    /// Sort adapters into a single priority order. Tiers (from highest to lowest):
    ///
    /// 1. GPUI_DEVICE_ID match — explicit user override
    /// 2. Compositor GPU match — the GPU the display server is rendering on
    /// 3. Device type (Discrete > Integrated > Other > Virtual > Cpu).
    ///    "Other" ranks above "Virtual" because OpenGL seems to count as "Other".
    /// 4. Backend — prefer Vulkan/Metal/Dx12 over GL/etc.
    #[cfg(not(target_family = "wasm"))]
    fn sort_adapters(
        adapters: &mut [wgpu::Adapter],
        device_id_filter: Option<u32>,
        compositor_gpu: Option<&CompositorGpuHint>,
    ) {
        adapters.sort_by_key(|adapter| {
            let info = adapter.get_info();
            // Backends like OpenGL report device=0 for all adapters, so
            // device-based matching is only meaningful when non-zero.
            let device_known = info.device != 0;
            let user_override: u8 = match device_id_filter {
                Some(id) if device_known && info.device == id => 0,
                _ => 1,
            };
            let compositor_match: u8 = match compositor_gpu {
                Some(hint)
                    if device_known
                        && info.vendor == hint.vendor_id
                        && info.device == hint.device_id =>
                {
                    0
                }
                _ => 1,
            };
            let type_priority: u8 = match info.device_type {
                wgpu::DeviceType::DiscreteGpu => 0,
                wgpu::DeviceType::IntegratedGpu => 1,
                wgpu::DeviceType::Other => 2,
                wgpu::DeviceType::VirtualGpu => 3,
                wgpu::DeviceType::Cpu => 4,
            };
            let backend_priority: u8 = match info.backend {
                wgpu::Backend::Vulkan | wgpu::Backend::Metal | wgpu::Backend::Dx12 => 0,
                _ => 1,
            };

            (
                user_override,
                compositor_match,
                type_priority,
                backend_priority,
            )
        });
    }

    /// Try to use an adapter with a surface by creating a device and testing configuration.
    /// Returns the device and queue if successful, allowing them to be reused.
    #[cfg(not(target_family = "wasm"))]
    async fn try_adapter_with_surface(
        adapter: &wgpu::Adapter,
        surface: &wgpu::Surface<'_>,
        config: &WgpuSurfaceConfig,
    ) -> anyhow::Result<(wgpu::Device, wgpu::Queue, bool, TextureFormat)> {
        let caps = surface.get_capabilities(adapter);
        if caps.formats.is_empty() {
            anyhow::bail!("no compatible surface formats");
        }
        if caps.alpha_modes.is_empty() {
            anyhow::bail!("no compatible alpha modes");
        }

        let (device, queue, dual_source_blending, color_atlas_texture_format) =
            Self::create_device(adapter).await?;
        // Test with the configuration the renderer will use, so that it doesn't need to
        // configure the surface a second time.
        let (surface_config, _, _) =
            SurfaceRenderer::surface_configuration(surface, adapter, &device, config)?;
        let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let out_of_memory_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

        surface.configure(&device, &surface_config);

        let out_of_memory_error = out_of_memory_scope.pop().await;
        let error = error_scope.pop().await.or(out_of_memory_error);
        if let Some(e) = error {
            anyhow::bail!("surface configuration failed: {e}");
        }

        Ok((
            device,
            queue,
            dual_source_blending,
            color_atlas_texture_format,
        ))
    }

    fn select_color_texture_format(adapter: &wgpu::Adapter) -> anyhow::Result<wgpu::TextureFormat> {
        let required_usages = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let bgra_features = adapter.get_texture_format_features(wgpu::TextureFormat::Bgra8Unorm);
        let rgba_features = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba8Unorm);
        #[cfg(target_family = "wasm")]
        if adapter.get_info().backend == wgpu::Backend::Gl
            && rgba_features.allowed_usages.contains(required_usages)
        {
            return Ok(wgpu::TextureFormat::Rgba8Unorm);
        }
        if bgra_features.allowed_usages.contains(required_usages) {
            return Ok(wgpu::TextureFormat::Bgra8Unorm);
        }
        if rgba_features.allowed_usages.contains(required_usages) {
            let info = adapter.get_info();
            log::warn!(
                "Adapter {} ({:?}) does not support Bgra8Unorm atlas textures with usages {:?}; \
                 falling back to Rgba8Unorm atlas textures.",
                info.name,
                info.backend,
                required_usages,
            );
            return Ok(wgpu::TextureFormat::Rgba8Unorm);
        }

        let info = adapter.get_info();
        Err(anyhow::anyhow!(
            "Adapter {} ({:?}, device={:#06x}) does not support a usable color atlas texture \
             format with usages {:?}. Bgra8Unorm allowed usages: {:?}; \
             Rgba8Unorm allowed usages: {:?}.",
            info.name,
            info.backend,
            info.device,
            required_usages,
            bgra_features.allowed_usages,
            rgba_features.allowed_usages,
        ))
    }
    pub fn backend(&self) -> WgpuBackend {
        self.backend
    }

    pub fn uses_texture_instance_data(&self) -> bool {
        Self::requires_texture_instance_data(&self.adapter)
    }

    fn requires_texture_instance_data(adapter: &wgpu::Adapter) -> bool {
        if adapter.get_info().backend != wgpu::Backend::Gl {
            return false;
        }
        !gl_supports_instance_buffers(adapter.get_downlevel_capabilities().flags)
    }

    pub fn supports_dual_source_blending(&self) -> bool {
        self.dual_source_blending
    }

    pub fn color_texture_format(&self) -> wgpu::TextureFormat {
        self.color_texture_format
    }

    /// Returns true if the GPU device was lost (e.g., due to driver crash, suspend/resume).
    /// When this returns true, the context should be recreated.
    pub fn device_lost(&self) -> bool {
        self.errors.device_lost()
    }

    /// The device-wide error state, shared with renderers on this device.
    pub fn errors(&self) -> &Arc<DeviceErrorState> {
        &self.errors
    }

    /// The render pipelines compiled on this device so far.
    pub(crate) fn pipelines(&self) -> &SharedPipelines {
        &self.pipelines
    }
}

/// The limits to request from an adapter that allows `adapter_limits`.
///
/// Some Vulkan drivers allow fewer color attachments, storage buffers and storage textures than
/// `base_limits` has. GPUI doesn't need all of those, so it takes what the adapter allows.
fn required_limits(base_limits: wgpu::Limits, adapter_limits: &wgpu::Limits) -> wgpu::Limits {
    // The path shader reads this many.
    const MIN_STORAGE_BUFFERS: u32 = 3;

    let mut limits = base_limits
        .using_resolution(adapter_limits.clone())
        .using_alignment(adapter_limits.clone());
    limits.max_color_attachments = limits
        .max_color_attachments
        .min(adapter_limits.max_color_attachments);
    let storage_buffers = adapter_limits
        .max_storage_buffers_per_shader_stage
        .max(MIN_STORAGE_BUFFERS);
    for limit in [
        &mut limits.max_storage_buffers_per_shader_stage,
        &mut limits.max_storage_buffers_in_vertex_stage,
        &mut limits.max_storage_buffers_in_fragment_stage,
    ] {
        *limit = storage_buffers.min(*limit);
    }
    // Only backdrop effects write storage textures, and they check the limit of the device.
    for limit in [
        &mut limits.max_storage_textures_per_shader_stage,
        &mut limits.max_storage_textures_in_vertex_stage,
        &mut limits.max_storage_textures_in_fragment_stage,
    ] {
        *limit = adapter_limits
            .max_storage_textures_per_shader_stage
            .min(*limit);
    }
    limits
}

fn gl_supports_instance_buffers(flags: wgpu::DownlevelFlags) -> bool {
    // The path shaders bind arrays of 56-byte tiles and 40-byte curves. Even
    // with storage in both stages, some GL adapters reject those binding sizes.
    flags.contains(
        wgpu::DownlevelFlags::VERTEX_STORAGE
            | wgpu::DownlevelFlags::FRAGMENT_STORAGE
            | wgpu::DownlevelFlags::BUFFER_BINDINGS_NOT_16_BYTE_ALIGNED,
    )
}

/// The backends that GPUI can draw windows with.
#[cfg(not(target_family = "wasm"))]
const WINDOW_BACKENDS: wgpu::Backends = wgpu::Backends::VULKAN.union(wgpu::Backends::GL);

/// The backends to draw windows with, which `WGPU_BACKEND` can narrow down.
#[cfg(not(target_family = "wasm"))]
fn requested_backends() -> wgpu::Backends {
    let Some(requested) = wgpu::Backends::from_env() else {
        return WINDOW_BACKENDS;
    };
    // `wgpu` itself warns about a value without the name of any backend.
    if !requested.is_empty() && !requested.intersects(WINDOW_BACKENDS) {
        log::warn!(
            "Ignoring `WGPU_BACKEND`, because windows can't be drawn with {requested:?}, \
             only with {WINDOW_BACKENDS:?}"
        );
    }
    window_backends(requested)
}

/// The backends in `requested` that GPUI can draw windows with, or all of those without any.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn window_backends(requested: wgpu::Backends) -> wgpu::Backends {
    let usable = requested & WINDOW_BACKENDS;
    if usable.is_empty() {
        WINDOW_BACKENDS
    } else {
        usable
    }
}

#[cfg(not(target_family = "wasm"))]
fn parse_pci_id(id: &str) -> anyhow::Result<u32> {
    let mut id = id.trim();

    if id.starts_with("0x") || id.starts_with("0X") {
        id = &id[2..];
    }
    let is_hex_string = id.chars().all(|c| c.is_ascii_hexdigit());
    let is_4_chars = id.len() == 4;
    anyhow::ensure!(
        is_4_chars && is_hex_string,
        "Expected a 4 digit PCI ID in hexadecimal format"
    );

    u32::from_str_radix(id, 16).context("parsing PCI ID as hex")
}

/// Whether `info`, the adapter chosen from a Vulkan-only instance, is also the one the
/// selection in [`WgpuContext::sort_adapters`] would choose from a `VULKAN | GL` instance.
#[cfg(not(target_family = "wasm"))]
fn vulkan_choice_is_final(
    info: &wgpu::AdapterInfo,
    compositor_gpu: Option<&CompositorGpuHint>,
) -> bool {
    let outranks_gl = matches!(
        info.device_type,
        wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
    );
    let is_compositor_gpu = compositor_gpu.is_none_or(|hint| {
        info.device != 0 && info.vendor == hint.vendor_id && info.device == hint.device_id
    });
    outranks_gl && is_compositor_gpu
}

#[cfg(all(target_os = "linux", any(test, feature = "headless-renderer")))]
fn headless_vulkan_precedes_gl(info: &wgpu::AdapterInfo) -> bool {
    // wgpu's GLES backend reports IntegratedGpu, Other or Cpu. An integrated Vulkan
    // adapter wins the backend tiebreaker, but a Vulkan adapter of type Other can
    // lose to an integrated GLES adapter.
    matches!(
        info.device_type,
        wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
    )
}

/// An environment variable, and the value of it that keeps the Vulkan loader from loading
/// Mesa's drivers for GPUs on a machine without one. The loader loads every driver that is
/// installed, and keeps all of them for as long as the instance exists.
///
/// `None` when the machine may have a GPU, or when the environment already chooses drivers.
/// Setting the variable to this value isn't such a choice. Programs that inherit it run on the
/// same machine, so they need those drivers as little.
#[cfg(not(target_family = "wasm"))]
pub fn vulkan_driver_filter() -> Option<(&'static str, &'static str)> {
    driver_filter(Path::new("/"), |name| std::env::var_os(name))
}

#[cfg(not(target_family = "wasm"))]
fn driver_filter(
    root: &Path,
    value: impl Fn(&str) -> Option<OsString>,
) -> Option<(&'static str, &'static str)> {
    const FILTER: &str = "VK_LOADER_DRIVERS_DISABLE";
    const CHOICES: [&str; 5] = [
        FILTER,
        "VK_LOADER_DRIVERS_SELECT",
        "VK_DRIVER_FILES",
        "VK_ICD_FILENAMES",
        "VK_ADD_DRIVER_FILES",
    ];
    // The manifests of the drivers that can't do without a device that `may_have_gpu` looks
    // for. NVIDIA's driver isn't one of them, because it can create its device files itself.
    // The loader reads no more than 16 patterns.
    const DRIVERS: &str = "asahi_icd*,broadcom_icd*,dzn_icd*,freedreno_icd*,\
        gfxstream_vk_icd*,intel_hasvk_icd*,intel_icd*,nouveau_icd*,panfrost_icd*,\
        powervr_mesa_icd*,radeon_icd*,virtio_icd*";
    let is_chosen = CHOICES
        .iter()
        .any(|name| value(name).is_some_and(|value| *name != FILTER || value != DRIVERS));
    (!is_chosen && !may_have_gpu(root)).then_some((FILTER, DRIVERS))
}

/// Whether the machine with the root directory `root` may have a GPU.
///
/// The drivers in the Linux kernel create a DRM render node for every GPU. Drivers that
/// vendors ship themselves, and the one for GPUs of a Windows host, create other devices.
/// NVIDIA's driver may do so only when a program first uses it, so its card counts as well.
#[cfg(not(target_family = "wasm"))]
fn may_have_gpu(root: &Path) -> bool {
    const OTHER_DEVICES: [&str; 7] = [
        "nvidiactl",
        "nvmap",
        "dxg",
        "mali0",
        "kgsl-3d0",
        "pvrsrvkm",
        "galcore",
    ];
    let devices = root.join("dev");
    if !cfg!(target_os = "linux") || OTHER_DEVICES.iter().any(|name| devices.join(name).exists()) {
        return true;
    }
    // A sandbox can hide either directory.
    let nodes = ["dev/dri", "sys/class/drm"].map(|directory| root.join(directory).read_dir());
    let has_render_node = nodes.into_iter().any(|nodes| match nodes {
        Ok(nodes) => nodes.flatten().any(|node| {
            let name = node.file_name();
            name.to_string_lossy().starts_with("renderD")
                && !is_virtio_without_3d(&root.join("sys/class/drm").join(name).join("device"))
        }),
        Err(error) => error.kind() != std::io::ErrorKind::NotFound,
    });
    has_render_node || has_nvidia_gpu(root)
}

/// Whether NVIDIA's kernel module is loaded, or a display controller of NVIDIA is on the PCI bus.
/// A file that exists but can't be read counts as a sign of one.
#[cfg(not(target_family = "wasm"))]
fn has_nvidia_gpu(root: &Path) -> bool {
    let possible = |found: std::io::Result<bool>| {
        found.unwrap_or_else(|error| error.kind() != std::io::ErrorKind::NotFound)
    };
    let starts_with = |file: &Path, prefix| {
        possible(std::fs::read_to_string(file).map(|value| value.starts_with(prefix)))
    };
    let cards = root.join("sys/bus/pci/devices").read_dir();
    possible(root.join("proc/driver/nvidia").try_exists())
        || possible(cards.map(|cards| {
            cards.flatten().map(|card| card.path()).any(|card| {
                starts_with(&card.join("vendor"), "0x10de")
                    && starts_with(&card.join("class"), "0x03")
            })
        }))
}

/// Whether `device` holds the virtio GPU of a virtual machine whose host doesn't render for
/// it. Such a GPU has a render node all the same.
#[cfg(not(target_family = "wasm"))]
fn is_virtio_without_3d(device: &Path) -> bool {
    let mut children = device.read_dir().into_iter().flatten().flatten();
    children.any(|child| {
        let is_virtio = child.file_name().to_string_lossy().starts_with("virtio");
        // One digit for each feature bit. The first one is `VIRTIO_GPU_F_VIRGL`.
        let features = std::fs::read_to_string(child.path().join("features"));
        is_virtio && features.is_ok_and(|features| features.starts_with('0'))
    })
}

/// Whether an adapter draws on a GPU. Mesa's llvmpipe and lavapipe draw on the processor.
#[cfg(not(target_family = "wasm"))]
fn is_gpu(device_type: wgpu::DeviceType) -> bool {
    device_type != wgpu::DeviceType::Cpu
}

#[cfg(test)]
mod tests {
    use super::{
        CompositorGpuHint, DeviceErrorState, WgpuContext, crashes_on_window,
        gl_supports_instance_buffers, is_gpu, parse_pci_id, required_limits,
        vulkan_choice_is_final,
    };
    use crate::WgpuSurfaceConfig;
    use gpui::{DevicePixels, size};
    use raw_window_handle::{RawDisplayHandle, RawWindowHandle, WebDisplayHandle, WebWindowHandle};

    #[test]
    fn nvidias_proprietary_driver_is_left_out_only_on_x_without_glx() {
        use raw_window_handle::{
            RawDisplayHandle, WaylandDisplayHandle, XcbDisplayHandle, XlibDisplayHandle,
        };
        use wgpu::Backend::{Gl, Vulkan};

        let adapter = |driver: &str, backend| {
            let mut info = adapter_info(wgpu::DeviceType::DiscreteGpu, 0x10de, 0x2882);
            info.driver = driver.into();
            info.backend = backend;
            info
        };
        let proprietary = adapter("NVIDIA", Vulkan);
        let xcb = Some(RawDisplayHandle::Xcb(XcbDisplayHandle::new(None, 0)));
        let xlib = Some(RawDisplayHandle::Xlib(XlibDisplayHandle::new(None, 0)));
        let wayland = Some(RawDisplayHandle::Wayland(WaylandDisplayHandle::new(
            std::ptr::NonNull::dangling(),
        )));

        for x11 in [xcb, xlib] {
            assert!(crashes_on_window(&proprietary, x11, false));
            assert!(!crashes_on_window(&proprietary, x11, true));
        }
        assert!(!crashes_on_window(&proprietary, wayland, false));
        assert!(!crashes_on_window(&proprietary, None, false));
        for other in [
            adapter("NVK", Vulkan),
            adapter("", Gl),
            adapter("Intel open-source Mesa driver", Vulkan),
            adapter("llvmpipe", Vulkan),
        ] {
            assert!(!crashes_on_window(&other, xcb, false), "{}", other.driver);
        }
    }

    #[test]
    fn only_software_adapters_do_not_count_as_a_gpu() {
        use wgpu::DeviceType::{Cpu, DiscreteGpu, IntegratedGpu, Other, VirtualGpu};

        assert!(!is_gpu(Cpu));
        // OpenGL drivers report their GPU as `Other`.
        for device_type in [DiscreteGpu, IntegratedGpu, VirtualGpu, Other] {
            assert!(is_gpu(device_type), "{device_type:?}");
        }
    }

    #[test]
    fn gl_requires_texture_instances_for_16_byte_only_bindings() {
        use wgpu::DownlevelFlags as Flags;

        let storage = Flags::VERTEX_STORAGE | Flags::FRAGMENT_STORAGE;
        assert!(!gl_supports_instance_buffers(storage));
        assert!(gl_supports_instance_buffers(
            storage | Flags::BUFFER_BINDINGS_NOT_16_BYTE_ALIGNED
        ));
    }

    #[test]
    fn devices_can_be_created_on_adapters_with_few_fragment_outputs() {
        // What wgpu reports for lavapipe in Mesa 21.2. The driver allows 8 fragment outputs,
        // which wgpu divides between color attachments, storage buffers and storage textures.
        let old_lavapipe = |storage_buffers| wgpu::Limits {
            max_color_attachments: 2,
            max_storage_buffers_per_shader_stage: storage_buffers,
            max_storage_buffers_in_vertex_stage: storage_buffers,
            max_storage_buffers_in_fragment_stage: storage_buffers,
            max_storage_textures_per_shader_stage: 3,
            max_storage_textures_in_vertex_stage: 3,
            max_storage_textures_in_fragment_stage: 3,
            ..wgpu::Limits::defaults()
        };
        let request =
            |adapter: &wgpu::Limits| required_limits(wgpu::Limits::downlevel_defaults(), adapter);

        let adapter = old_lavapipe(3);
        let mut exceeded = Vec::new();
        request(&adapter).check_limits_with_fail_fn(&adapter, false, |name, _, _| {
            exceeded.push(name);
        });
        assert_eq!(exceeded, Vec::<&str>::new());

        // The path shader reads three storage buffers, so no device is created without them.
        let adapter = old_lavapipe(2);
        assert!(!request(&adapter).check_limits(&adapter));

        // Other adapters still get the defaults.
        let adapter = wgpu::Limits::defaults();
        assert_eq!(
            request(&adapter),
            wgpu::Limits::downlevel_defaults()
                .using_resolution(adapter.clone())
                .using_alignment(adapter)
        );
    }

    #[test]
    fn device_errors_are_observed_independently() {
        let errors = DeviceErrorState::default();
        let mut first = 0;
        let mut second = 0;
        assert_eq!(errors.observe_error(&mut first), None);
        errors.record("first".into());
        assert_eq!(errors.observe_error(&mut first).as_deref(), Some("first"));
        assert_eq!(errors.observe_error(&mut first), None);
        assert_eq!(errors.observe_error(&mut second).as_deref(), Some("first"));
        assert_eq!(errors.observe_error(&mut second), None);

        errors.record("second".into());
        assert_eq!(errors.observe_error(&mut second).as_deref(), Some("second"));
        assert_eq!(errors.observe_error(&mut first).as_deref(), Some("second"));
        assert_eq!(errors.observe_error(&mut first), None);
        assert_eq!(errors.observe_error(&mut second), None);
    }

    /// A device on every Vulkan adapter of this machine.
    #[cfg(not(target_family = "wasm"))]
    fn vulkan_devices() -> Vec<wgpu::Device> {
        let instance = super::WgpuContext::instance_with_backends(None, wgpu::Backends::VULKAN);
        gpui::block_on(instance.enumerate_adapters(wgpu::Backends::all()))
            .iter()
            .filter_map(|adapter| gpui::block_on(super::WgpuContext::create_device(adapter)).ok())
            .map(|(device, ..)| device)
            .collect()
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn vulkan_devices_are_created_without_checks_of_indirect_calls() {
        for device in vulkan_devices() {
            let Some(report) = device.generate_allocator_report() else {
                continue;
            };
            let names: Vec<_> = report
                .allocations
                .iter()
                .map(|allocation| allocation.name.as_str())
                .collect();
            assert!(
                !names.iter().any(|name| name.contains("Indirect")),
                "{names:?}"
            );
        }
    }

    // A window shows many pictures, needs a new texture for something else, and closes the pictures.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_small_texture_does_not_keep_the_memory_of_dropped_pages() {
        for device in vulkan_devices() {
            let texture = |side| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: side,
                        height: side,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Bgra8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            };
            let pages: Vec<_> = (0..24).map(|_| texture(1024)).collect();
            let _small = texture(256);
            drop(pages);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            if let Some(report) = device.generate_allocator_report() {
                assert!(
                    report.total_reserved_bytes <= 32 * 1024 * 1024,
                    "{} bytes are still reserved",
                    report.total_reserved_bytes
                );
            }
        }
    }

    #[test]
    fn device_errors_coalesce_and_new_observers_see_latest() {
        let errors = DeviceErrorState::default();
        errors.record("older".into());
        errors.record("latest".into());
        let mut generation = 0;
        assert_eq!(
            errors.observe_error(&mut generation).as_deref(),
            Some("latest")
        );
        assert_eq!(errors.observe_error(&mut generation), None);

        let replacement = DeviceErrorState::default();
        replacement.record("replacement".into());
        generation = 0;
        assert_eq!(
            replacement.observe_error(&mut generation).as_deref(),
            Some("replacement")
        );
        assert_eq!(replacement.observe_error(&mut generation), None);
    }

    fn adapter_info(device_type: wgpu::DeviceType, vendor: u32, device: u32) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: String::new(),
            vendor,
            device,
            device_type,
            device_pci_bus_id: String::new(),
            driver: String::new(),
            driver_info: String::new(),
            backend: wgpu::Backend::Vulkan,
            subgroup_min_size: 0,
            subgroup_max_size: 0,
            transient_saves_memory: None,
            limit_bucket: None,
        }
    }

    #[test]
    fn vulkan_choice_is_final_only_when_gl_cannot_outrank_it() {
        let hint = CompositorGpuHint {
            vendor_id: 0x1002,
            device_id: 0x15bf,
        };
        let integrated = adapter_info(wgpu::DeviceType::IntegratedGpu, 0x1002, 0x15bf);
        assert!(vulkan_choice_is_final(&integrated, None));
        assert!(vulkan_choice_is_final(&integrated, Some(&hint)));

        // Another GPU than the compositor's: the hint ranks the compositor's GPU first.
        let other_gpu = adapter_info(wgpu::DeviceType::DiscreteGpu, 0x10de, 0x2684);
        assert!(vulkan_choice_is_final(&other_gpu, None));
        assert!(!vulkan_choice_is_final(&other_gpu, Some(&hint)));

        let other = adapter_info(wgpu::DeviceType::Other, 0x1af4, 0x1050);
        assert!(!vulkan_choice_is_final(&other, None));

        // GL reports no device ID, so a virtual GPU behind GL's "other" type loses to it.
        let virtual_gpu = adapter_info(wgpu::DeviceType::VirtualGpu, 0x1af4, 0x1050);
        assert!(!vulkan_choice_is_final(&virtual_gpu, None));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_vulkan_only_skips_gles_when_it_cannot_outrank_vulkan() {
        use super::headless_vulkan_precedes_gl;
        use wgpu::DeviceType;

        for (device_type, preferred) in [
            (DeviceType::DiscreteGpu, true),
            (DeviceType::IntegratedGpu, true),
            (DeviceType::Other, false),
            (DeviceType::VirtualGpu, false),
            (DeviceType::Cpu, false),
        ] {
            assert_eq!(
                headless_vulkan_precedes_gl(&adapter_info(device_type, 0, 0)),
                preferred,
                "Vulkan {device_type:?} priority over GLES"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_gpu_shows_in_the_device_files() {
        let root = std::env::temp_dir().join(format!("gpui-may-have-gpu-{}", std::process::id()));
        let check = |files: &[(&str, &str)]| {
            for (path, content) in files {
                let path = root.join(path);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, content).unwrap();
            }
            let found = super::may_have_gpu(&root);
            std::fs::remove_dir_all(&root).unwrap();
            found
        };
        let card = ("dev/dri/card0", "");
        let render = ("dev/dri/renderD128", "");
        let other_render = ("dev/dri/renderD129", "");
        let hidden_render = ("sys/class/drm/renderD128/dev", "226:128\n");
        let virtio = "sys/class/drm/renderD128/device/virtio2/features";

        assert!(!check(&[("dev/null", "")]));
        assert!(!check(&[card, ("sys/class/drm/card0/dev", "226:0\n")]));
        assert!(check(&[card, render]));
        assert!(check(&[hidden_render]));
        assert!(check(&[("dev/nvidiactl", "")]));
        assert!(check(&[("dev/dxg", "")]));
        assert!(check(&[card, ("dev/dri/card1", ""), other_render]));

        let pci = |vendor, class| {
            check(&[
                card,
                ("sys/bus/pci/devices/0000:01:00.0/vendor", vendor),
                ("sys/bus/pci/devices/0000:01:00.0/class", class),
            ])
        };
        assert!(check(&[("proc/driver/nvidia/version", "")]));
        assert!(pci("0x10de\n", "0x030000\n"));
        assert!(pci("0x10de\n", "0x030200\n"));
        assert!(!pci("0x10de\n", "0x040300\n"));
        assert!(!pci("0x1234\n", "0x030000\n"));
        // Neither can be read as the directory that it should be.
        assert!(check(&[("sys/bus/pci/devices", "")]));
        assert!(check(&[("proc/driver", "")]));

        assert!(!check(&[card, render, (virtio, "0100000000\n")]));
        assert!(check(&[card, render, (virtio, "1100000000\n")]));
        assert!(check(&[render, other_render, (virtio, "0100000000\n")]));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn gpu_drivers_are_skipped_without_a_gpu() {
        let root = std::env::temp_dir().join(format!("gpui-driver-filter-{}", std::process::id()));
        let filter = super::driver_filter(&root, |_| None);
        let (_, drivers) = filter.unwrap();
        assert!(drivers.split(',').count() <= 16);
        let is_skipped = |manifest: &str| {
            let mut prefixes = drivers
                .split(',')
                .map(|driver| driver.strip_suffix('*').unwrap());
            prefixes.any(|prefix| manifest.starts_with(prefix))
        };
        assert!(is_skipped("radeon_icd.json"));
        assert!(is_skipped("intel_hasvk_icd.x86_64.json"));
        assert!(!is_skipped("lvp_icd.json"));
        assert!(!is_skipped("vk_swiftshader_icd.json"));
        assert!(!is_skipped("nvidia_icd.json"));

        for choice in [
            "VK_LOADER_DRIVERS_DISABLE",
            "VK_LOADER_DRIVERS_SELECT",
            "VK_DRIVER_FILES",
            "VK_ICD_FILENAMES",
            "VK_ADD_DRIVER_FILES",
        ] {
            let chosen = |name: &str| (name == choice).then(|| "virtio_icd*".into());
            assert_eq!(super::driver_filter(&root, chosen), None);
        }
        let set_by_gpui = |name: &str| {
            let (variable, drivers) = filter.unwrap();
            (name == variable).then(|| drivers.into())
        };
        assert_eq!(super::driver_filter(&root, set_by_gpui), filter);

        std::fs::create_dir_all(root.join("dev/dri/renderD128")).unwrap();
        let with_gpu = super::driver_filter(&root, |_| None);
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(with_gpu, None);
    }

    /// An instance with only wgpu's no-op backend. When enabled, the backend lists one software
    /// adapter, which can't present to any surface.
    fn noop_instance(enable: bool) -> wgpu::Instance {
        wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::NOOP,
            flags: wgpu::InstanceFlags::default(),
            backend_options: wgpu::BackendOptions {
                noop: wgpu::NoopBackendOptions {
                    enable,
                    device_type: Some(wgpu::DeviceType::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            display: None,
        })
    }

    fn noop_surface(instance: &wgpu::Instance) -> wgpu::Surface<'static> {
        // SAFETY: The instance only has the no-op backend, which never reads the handles.
        unsafe {
            instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(RawDisplayHandle::Web(WebDisplayHandle::new())),
                raw_window_handle: RawWindowHandle::Web(WebWindowHandle::new(0)),
            })
        }
        .unwrap()
    }

    const SURFACE_CONFIG: WgpuSurfaceConfig = WgpuSurfaceConfig {
        size: size(DevicePixels(1), DevicePixels(1)),
        transparent: false,
        preferred_present_mode: None,
    };

    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    #[test]
    fn recovery_waits_after_loss_and_after_each_failed_attempt() {
        use std::time::{Duration, Instant};

        let first = std::sync::Arc::new(DeviceErrorState::default());
        let second = first.clone();
        let start = Instant::now();
        let delay = Duration::from_millis(350);
        let just_before = delay - Duration::from_nanos(1);

        assert_eq!(first.recovery.lock().observe_loss(start), start + delay);
        assert_eq!(
            second.recovery.lock().observe_loss(start + just_before),
            start + delay
        );
        assert!(!first.begin_recovery_attempt(start));
        assert!(!second.begin_recovery_attempt(start + just_before));
        assert!(second.begin_recovery_attempt(start + delay));
        assert!(!first.begin_recovery_attempt(start + delay));

        let failed = start + delay + Duration::from_millis(40);
        second.defer_recovery(failed);
        assert!(!second.begin_recovery_attempt(failed + just_before));
        assert!(first.begin_recovery_attempt(failed + delay));
        assert!(!second.begin_recovery_attempt(failed + delay));
    }

    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    #[test]
    fn a_software_renderer_only_replaces_a_gpu_that_stays_away() {
        use std::time::{Duration, Instant};

        let errors = DeviceErrorState::default();
        let lost = Instant::now();
        assert!(!errors.recovery_accepts_software(lost));
        errors.recovery.lock().observe_loss(lost);
        // Attempts that fail don't start the wait again.
        errors.defer_recovery(lost + Duration::from_secs(4));
        let patience = Duration::from_secs(5);
        assert!(!errors.recovery_accepts_software(lost + patience - Duration::from_nanos(1)));
        assert!(errors.recovery_accepts_software(lost + patience));
    }

    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    #[test]
    fn a_window_can_open_and_resize_while_the_display_has_no_device() -> anyhow::Result<()> {
        use crate::{GpuContext, WgpuRenderer};
        use gpui::{AtlasKey, PlatformAtlas as _, RenderSvgParams};
        use raw_window_handle::{
            DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle,
        };
        use std::rc::Rc;

        #[derive(Clone, Debug)]
        struct Unmapped;
        impl HasWindowHandle for Unmapped {
            fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
                Err(HandleError::Unavailable)
            }
        }
        impl HasDisplayHandle for Unmapped {
            fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
                Err(HandleError::Unavailable)
            }
        }

        let (mut context, _) = WgpuContext::new_headless()?;
        context.errors = Default::default();
        context.errors.simulate_device_loss();
        let shared = GpuContext::default();
        shared.replace(Some(context));

        let mut window = WgpuRenderer::new(shared.clone(), &Unmapped, SURFACE_CONFIG, None)?;
        assert!(window.device_lost());
        let atlas = window.sprite_atlas().clone();
        let extent = size(DevicePixels(480), DevicePixels(270));
        window.update_drawable_size(extent);
        let icon = AtlasKey::Svg(RenderSvgParams {
            path: "icon.svg".into(),
            size: extent,
        });
        assert!(
            atlas
                .get_or_insert_with(icon, &mut || panic!("upload to lost device"))?
                .is_none()
        );
        assert!(window.recover(&Unmapped).is_err());
        assert!(
            shared
                .borrow()
                .as_ref()
                .is_some_and(WgpuContext::device_lost)
        );
        assert!(window.device_lost());
        assert_eq!(window.viewport_size(), extent);
        assert!(Rc::ptr_eq(window.sprite_atlas(), &atlas));
        Ok(())
    }

    #[test]
    fn selection_error_says_why_each_adapter_failed() {
        let instance = noop_instance(true);
        let surface = noop_surface(&instance);
        let error = WgpuContext::new(instance, &surface, &SURFACE_CONFIG, None)
            .err()
            .unwrap();
        assert_eq!(
            error.to_string(),
            "No GPU adapter found that can configure the display surface:\n\
             - noop wgpu backend (Noop): no compatible surface formats"
        );
    }

    #[test]
    fn selection_error_lists_skipped_software_adapters() {
        let instance = noop_instance(true);
        let surface = noop_surface(&instance);
        let error = WgpuContext::new_rejecting_software(instance, &surface, &SURFACE_CONFIG, None)
            .err()
            .unwrap();
        assert_eq!(
            error.to_string(),
            "No GPU adapter found that can configure the display surface:\n\
             - noop wgpu backend (Noop): skipped because it is a software renderer"
        );
    }

    #[test]
    fn selection_error_says_why_backends_have_no_adapters() {
        let error = gpui::block_on(WgpuContext::enumerate_adapters(&noop_instance(false)))
            .err()
            .unwrap()
            .to_string();
        assert!(error.starts_with("No GPU adapters found: "), "{error}");
        assert!(error.contains("noop not explicitly enabled"), "{error}");
    }

    #[test]
    fn test_parse_device_id() {
        assert!(parse_pci_id("0xABCD").is_ok());
        assert!(parse_pci_id("ABCD").is_ok());
        assert!(parse_pci_id("abcd").is_ok());
        assert!(parse_pci_id("1234").is_ok());
        assert!(parse_pci_id("123").is_err());
        assert_eq!(
            parse_pci_id(&format!("{:x}", 0x1234)).unwrap(),
            parse_pci_id(&format!("{:X}", 0x1234)).unwrap(),
        );

        assert_eq!(
            parse_pci_id(&format!("{:#x}", 0x1234)).unwrap(),
            parse_pci_id(&format!("{:#X}", 0x1234)).unwrap(),
        );
    }

    #[test]
    fn device_memory_hints_use_4_mib_initial_suballocation_blocks() {
        assert_eq!(
            super::WgpuContext::device_memory_hints(),
            wgpu::MemoryHints::Manual {
                suballocated_device_memory_block_size: (4 * 1024 * 1024)..(16 * 1024 * 1024),
            }
        );
        #[cfg(not(target_family = "wasm"))]
        if let Ok((context, _)) = super::WgpuContext::create_headless() {
            let buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("suballocation_block_probe"),
                size: 64 * 1024,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if let Some(report) = context.device.generate_allocator_report() {
                assert!(!report.blocks.is_empty());
                assert!(
                    report
                        .blocks
                        .iter()
                        .all(|block| block.size <= 4 * 1024 * 1024),
                    "expected initial suballocation blocks <= 4 MiB, got {:?}",
                    report
                        .blocks
                        .iter()
                        .map(|block| block.size)
                        .collect::<Vec<_>>()
                );
            }
            drop(buffer);
        }
    }
}
