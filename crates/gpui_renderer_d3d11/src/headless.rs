use std::rc::Rc;

use anyhow::{Context, Result};
use gpui::{DevicePixels, PlatformAtlas, Scene, Size};

use crate::FontRenderingParams;
use crate::directx_devices::DirectXDevices;
use crate::directx_renderer::D3D11Renderer;

/// Headless frames start from opaque black, like the Metal and wgpu headless renderers.
const CLEAR_COLOR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// Renders scenes into an offscreen Direct3D 11 texture, with the same pipelines
/// that draw GPUI windows on Windows.
pub struct D3D11HeadlessRenderer {
    renderer: D3D11Renderer,
    #[cfg(feature = "bench-support")]
    gpu_frame_profiler: profiler::GpuFrameProfiler,
}

impl D3D11HeadlessRenderer {
    /// Creates a renderer on the first adapter that supports GPUI's feature level.
    /// Machines without a GPU get the WARP software adapter.
    pub fn new() -> Result<Self> {
        let devices = DirectXDevices::new().context("Creating DirectX devices")?;
        let renderer = D3D11Renderer::new_offscreen(&devices, headless_font_rendering_params())
            .context("Creating headless DirectX renderer")?;
        Ok(Self {
            #[cfg(feature = "bench-support")]
            gpu_frame_profiler: profiler::GpuFrameProfiler::new(renderer.device_context().clone()),
            renderer,
        })
    }

    fn render(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        let max_dimension = self.renderer.sprite_atlas().max_texture_dimension();
        anyhow::ensure!(
            size.width.0 > 0
                && size.height.0 > 0
                && size.width <= max_dimension
                && size.height <= max_dimension,
            "invalid headless render target size: {size:?}"
        );
        self.renderer.try_resize(size)?;
        self.renderer.render(scene, CLEAR_COLOR)?;
        self.renderer.check_device()
    }

    #[cfg(test)]
    fn render_target(&self) -> Option<windows::Win32::Graphics::Direct3D11::ID3D11Texture2D> {
        self.renderer.render_target()
    }
}

/// Fixed text rendering parameters, so output doesn't depend on the machine's
/// ClearType settings. These match the wgpu renderer's defaults.
fn headless_font_rendering_params() -> FontRenderingParams {
    FontRenderingParams {
        gamma_ratios: gpui::get_gamma_correction_ratios(1.8),
        grayscale_enhanced_contrast: 1.0,
        subpixel_enhanced_contrast: 0.5,
        is_bgr: false,
    }
}

impl gpui::PlatformHeadlessRenderer for D3D11HeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<gpui::BgraImage> {
        self.render(scene, size)?;
        self.renderer
            .read_render_target(gpui::WindowBackgroundAppearance::Opaque)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        #[cfg(feature = "bench-support")]
        let frame = self.gpu_frame_profiler.begin_frame()?;
        self.render(scene, size)?;
        #[cfg(feature = "bench-support")]
        self.gpu_frame_profiler.end_frame(frame)?;
        // Submit the frame without waiting for it, like presenting a window would.
        self.renderer.flush();
        Ok(())
    }

    fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas> {
        self.renderer.sprite_atlas()
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> Result<gpui::GpuStats> {
        let stats = self.gpu_frame_profiler.take_stats()?;
        self.renderer.check_device()?;
        Ok(stats)
    }
}

#[cfg(feature = "bench-support")]
mod profiler {
    use std::collections::VecDeque;
    use std::time::{Duration, Instant};

    use anyhow::{Context, Result};
    use windows::Win32::Foundation::S_OK;
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_ASYNC_GETDATA_DONOTFLUSH, D3D11_QUERY_DATA_PIPELINE_STATISTICS,
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT, D3D11_QUERY_DESC, D3D11_QUERY_PIPELINE_STATISTICS,
        D3D11_QUERY_TIMESTAMP, D3D11_QUERY_TIMESTAMP_DISJOINT, ID3D11Asynchronous,
        ID3D11DeviceContext, ID3D11Query,
    };
    use windows::core::Interface;

    /// How long `take_stats` waits for the GPU to finish the pending frames.
    const READ_TIMEOUT: Duration = Duration::from_secs(30);

    /// The queries recorded around one frame.
    pub(super) struct FrameQueries {
        /// Makes the timestamps comparable and reports their frequency.
        disjoint: ID3D11Query,
        start: ID3D11Query,
        end: ID3D11Query,
        statistics: ID3D11Query,
    }

    /// One frame's results.
    struct FrameStats {
        frame_time: Option<Duration>,
        vertex_shader_invocations: u64,
        fragment_shader_invocations: u64,
    }

    /// Measures frames submitted by `render_scene` with GPU queries: a start and
    /// end timestamp and the pipeline statistics of each frame.
    ///
    /// Rendering never waits on the GPU. Finished frames are read as later frames
    /// are submitted, and the rest are waited for when stats are taken.
    pub(super) struct GpuFrameProfiler {
        device_context: ID3D11DeviceContext,
        /// Frames whose queries haven't been read yet, in submission order.
        pending: VecDeque<FrameQueries>,
        /// Read queries, reused by later frames.
        free: Vec<FrameQueries>,
        stats: gpui::GpuStats,
    }

    impl GpuFrameProfiler {
        pub(super) fn new(device_context: ID3D11DeviceContext) -> Self {
            Self {
                device_context,
                pending: VecDeque::new(),
                free: Vec::new(),
                stats: gpui::GpuStats::default(),
            }
        }

        pub(super) fn begin_frame(&mut self) -> Result<FrameQueries> {
            let frame = match self.free.pop() {
                Some(frame) => frame,
                None => self.create_frame_queries()?,
            };
            // SAFETY: the queries were created on this context's device, and every
            // `Begin` is paired with an `End` in `end_frame`.
            unsafe {
                self.device_context.Begin(&frame.disjoint);
                self.device_context.End(&frame.start);
                self.device_context.Begin(&frame.statistics);
            }
            Ok(frame)
        }

        pub(super) fn end_frame(&mut self, frame: FrameQueries) -> Result<()> {
            // SAFETY: `begin_frame` began these queries on this context.
            unsafe {
                self.device_context.End(&frame.statistics);
                self.device_context.End(&frame.end);
                self.device_context.End(&frame.disjoint);
            }
            self.pending.push_back(frame);
            // Read what has finished so a long measurement doesn't keep every
            // frame's queries alive.
            while let Some(frame) = self.pending.front() {
                let Some(stats) = self.read_frame(frame, false)? else {
                    break;
                };
                self.record(stats);
            }
            Ok(())
        }

        pub(super) fn take_stats(&mut self) -> Result<gpui::GpuStats> {
            let deadline = Instant::now() + READ_TIMEOUT;
            while let Some(frame) = self.pending.front() {
                // The first wait flushes the context, so the GPU has every frame.
                let stats = loop {
                    if let Some(stats) = self.read_frame(frame, true)? {
                        break stats;
                    }
                    anyhow::ensure!(
                        Instant::now() < deadline,
                        "timed out waiting for GPU frame queries"
                    );
                    std::thread::yield_now();
                };
                self.record(stats);
            }
            Ok(std::mem::take(&mut self.stats))
        }

        fn create_frame_queries(&self) -> Result<FrameQueries> {
            // SAFETY: every device context belongs to a device.
            let device = unsafe { self.device_context.GetDevice() }?;
            let create = |query| -> Result<ID3D11Query> {
                let desc = D3D11_QUERY_DESC {
                    Query: query,
                    MiscFlags: 0,
                };
                let mut query = None;
                // SAFETY: `desc` is a valid query description, and `CreateQuery`
                // writes the new query to `query`.
                unsafe { device.CreateQuery(&desc, Some(&mut query))? };
                query.context("creating GPU frame query")
            };
            Ok(FrameQueries {
                disjoint: create(D3D11_QUERY_TIMESTAMP_DISJOINT)?,
                start: create(D3D11_QUERY_TIMESTAMP)?,
                end: create(D3D11_QUERY_TIMESTAMP)?,
                statistics: create(D3D11_QUERY_PIPELINE_STATISTICS)?,
            })
        }

        /// Adds the oldest pending frame's stats and recycles its queries.
        fn record(&mut self, stats: FrameStats) {
            if let Some(frame_time) = stats.frame_time {
                self.stats.frame_times.push(frame_time);
            }
            self.stats
                .vertex_shader_invocations
                .push(stats.vertex_shader_invocations);
            self.stats
                .fragment_shader_invocations
                .push(stats.fragment_shader_invocations);
            let frame = self.pending.pop_front().unwrap();
            self.free.push(frame);
        }

        /// Returns a frame's stats, or `None` if the GPU hasn't finished the frame
        /// yet. `flush` submits pending work to the GPU so that a frame being
        /// waited on can finish.
        fn read_frame(&self, frame: &FrameQueries, flush: bool) -> Result<Option<FrameStats>> {
            // The disjoint query ends last, so once it's ready the others are too.
            let Some(disjoint) =
                self.query_data::<D3D11_QUERY_DATA_TIMESTAMP_DISJOINT>(&frame.disjoint, flush)?
            else {
                return Ok(None);
            };
            let start = self.query_data::<u64>(&frame.start, flush)?;
            let end = self.query_data::<u64>(&frame.end, flush)?;
            let statistics =
                self.query_data::<D3D11_QUERY_DATA_PIPELINE_STATISTICS>(&frame.statistics, flush)?;
            let (Some(start), Some(end), Some(statistics)) = (start, end, statistics) else {
                return Ok(None);
            };

            // A disjoint frame's timestamps aren't comparable, for example because
            // the GPU clock changed, so only its invocation counts are kept.
            let frame_time = (!disjoint.Disjoint.as_bool()
                && disjoint.Frequency > 0
                && end >= start)
                .then(|| Duration::from_secs_f64((end - start) as f64 / disjoint.Frequency as f64));
            Ok(Some(FrameStats {
                frame_time,
                vertex_shader_invocations: statistics.VSInvocations,
                fragment_shader_invocations: statistics.PSInvocations,
            }))
        }

        /// Returns a query's result, or `None` while the GPU is still working on it.
        fn query_data<T: Default>(&self, query: &ID3D11Query, flush: bool) -> Result<Option<T>> {
            let mut data = T::default();
            let flags = if flush {
                0
            } else {
                D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32
            };
            let query: ID3D11Asynchronous = query.cast()?;
            // SAFETY: `data` is a `T`, the result type of this query, and lives
            // for the whole call. The wrapper in `windows` maps `S_FALSE` (not
            // ready yet) to `Ok`, so this calls through the vtable to see it.
            let result = unsafe {
                (Interface::vtable(&self.device_context).GetData)(
                    Interface::as_raw(&self.device_context),
                    query.as_raw(),
                    (&raw mut data).cast(),
                    std::mem::size_of::<T>() as u32,
                    flags,
                )
            };
            result.ok().context("reading GPU frame query")?;
            Ok((result == S_OK).then_some(data))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        AtlasKey, AtlasTile, Bounds, ContentMask, Corners, PlatformHeadlessRenderer, ScaledPixels,
    };
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    use windows::core::{GUID, IUnknown, Interface};

    fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: gpui::Hsla) -> gpui::Quad {
        use gpui::{BorderStyle, Edges, Point, Quad};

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

    #[test]
    fn renderer_restores_rasterizer_after_another_renderer_drops() -> Result<()> {
        let devices = DirectXDevices::new()?;
        let mut renderer =
            D3D11Renderer::new_offscreen(&devices, headless_font_rendering_params())?;
        let mut other = D3D11Renderer::new_offscreen(&devices, headless_font_rendering_params())?;
        let scene = Scene::default();
        renderer.render(&scene, CLEAR_COLOR)?;
        // SAFETY: both renderers share this live immediate context on the test thread.
        let rasterizer = || unsafe { devices.device_context.RSGetState() };
        let expected = rasterizer().expect("first frame should bind a rasterizer");

        other.render(&scene, CLEAR_COLOR)?;
        drop(other);
        assert!(rasterizer().is_err(), "expected the default rasterizer");

        renderer.render(&scene, CLEAR_COLOR)?;
        assert_eq!(
            rasterizer().expect("next frame should rebind the rasterizer"),
            expected
        );
        Ok(())
    }

    #[test]
    fn dropping_a_renderer_destroys_its_target_view_without_another_frame() -> Result<()> {
        const MARKER: GUID = GUID::from_u128(0x6d0f4b0e_39d5_4a53_9d0c_0b7f0f6a3920);

        let devices = DirectXDevices::new()?;
        let mut renderer =
            D3D11Renderer::new_offscreen(&devices, headless_font_rendering_params())?;
        renderer.render(&Scene::default(), CLEAR_COLOR)?;

        // The view holds a reference to its private data until D3D11 destroys it.
        // SAFETY: the call has no preconditions.
        let marker: IUnknown = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }?.cast()?;
        let reference_count = || {
            let reference = std::mem::ManuallyDrop::new(marker.clone());
            // SAFETY: this releases the reference that `clone` just added.
            unsafe { (Interface::vtable(&*reference).Release)(Interface::as_raw(&*reference)) }
        };
        let unmarked = reference_count();
        // SAFETY: the slice provides one output slot and the view retains the marker.
        unsafe {
            let mut targets = [None];
            devices
                .device_context
                .OMGetRenderTargets(Some(&mut targets), None);
            let [target] = targets;
            let target = target.expect("render should bind a target view");
            target.SetPrivateDataInterface(&MARKER, &marker)?;
        }
        assert!(reference_count() > unmarked);

        drop(renderer);
        assert_eq!(reference_count(), unmarked);
        Ok(())
    }

    /// Rectangles skip the shader's work on corners and borders. An invisibly small corner
    /// radius makes the same rectangle take the long way.
    #[test]
    fn gradients_look_the_same_with_and_without_the_shortcut_for_rectangles() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?;
        let bounds = gpui::Bounds {
            origin: gpui::point(3.0.into(), 5.0.into()),
            size: gpui::size(50.0.into(), 40.0.into()),
        };
        let mut render = |background: gpui::Background, corner_radius: f32| {
            let mut scene = Scene::default();
            scene.insert_primitive(gpui::Quad {
                order: 0,
                border_style: gpui::BorderStyle::Solid,
                corner_curve: gpui::CornerCurve::Circular,
                bounds,
                content_mask: gpui::ContentMask { bounds },
                background,
                border_color: gpui::Hsla::default(),
                corner_radii: gpui::Corners::all(corner_radius.into()),
                border_widths: gpui::Edges::default(),
            });
            scene.finish();
            renderer.render_scene_to_image(&scene, device_size(60, 50))
        };
        for angle in [0.0, 45.0, 90.0, 200.0, -30.0, 400.0] {
            for color_space in [gpui::ColorSpace::Srgb, gpui::ColorSpace::Oklab] {
                for (start, end) in [(0.0, 1.0), (0.2, 0.7), (0.5, 0.5)] {
                    let background = gpui::linear_gradient(
                        angle,
                        gpui::linear_color_stop(gpui::red(), start),
                        gpui::linear_color_stop(gpui::blue().opacity(0.6), end),
                    )
                    .color_space(color_space);
                    let rectangle = render(background, 0.0)?;
                    assert!(
                        rectangle == render(background, 1e-6)?,
                        "{angle} degrees, {color_space:?}, stops at {start} and {end}"
                    );
                    assert!(rectangle != render(gpui::red().into(), 0.0)?);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn headless_renderer_reuses_target_for_same_size() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?;

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        let first = renderer.render_target();
        assert!(first.is_some());

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        assert_eq!(renderer.render_target(), first);

        renderer.render_scene(&Scene::default(), device_size(16, 17))?;
        assert_ne!(renderer.render_target(), first);
        Ok(())
    }

    #[test]
    fn targets_larger_than_a_texture_are_clamped() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?.renderer;
        renderer.try_resize(device_size(20_000, 16))?;
        renderer.render(&Scene::default(), CLEAR_COLOR)?;
        let image = renderer.read_render_target(gpui::WindowBackgroundAppearance::Opaque)?;
        assert_eq!(image.size(), device_size(16_384, 16));
        Ok(())
    }

    /// Pseudorandom numbers that are the same in every run.
    struct Random(u32);

    impl Random {
        fn below(&mut self, end: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 % end
        }

        fn bounds(&mut self) -> Bounds<ScaledPixels> {
            scaled_bounds(
                self.below(220) as f32 / 2.0 - 10.0,
                self.below(220) as f32 / 2.0 - 10.0,
                self.below(80) as f32 / 2.0,
                self.below(80) as f32 / 2.0,
            )
        }

        fn color(&mut self) -> gpui::Hsla {
            let alpha = [0.3, 0.7, 1.0][self.below(3) as usize];
            gpui::hsla(self.below(100) as f32 / 100.0, 1.0, 0.5, alpha)
        }

        fn primitive(&mut self, tile: gpui::AtlasTile) -> gpui::Primitive {
            let bounds = self.bounds();
            let content_mask = ContentMask {
                bounds: if self.below(3) == 0 {
                    self.bounds()
                } else {
                    scaled_bounds(0.0, 0.0, 128.0, 128.0)
                },
            };
            let color = self.color();
            let corner_radii = Corners::all((self.below(12) as f32).into());
            match self.below(5) {
                0 => gpui::Shadow {
                    order: 0,
                    blur_radius: (self.below(6) as f32).into(),
                    bounds,
                    corner_radii,
                    content_mask,
                    color,
                    shape_bounds: bounds,
                    shape_corner_radii: corner_radii,
                    inset: false.into(),
                    corner_curve: Default::default(),
                    pad: 0,
                }
                .into(),
                1 => gpui::Underline {
                    order: 0,
                    wave_thickness: 1.0.into(),
                    bounds,
                    content_mask,
                    color,
                    thickness: 1.0.into(),
                    wavy: (self.below(2) == 0).into(),
                }
                .into(),
                2 => gpui::PolychromeSprite {
                    order: 0,
                    corner_curve: Default::default(),
                    pad: 0,
                    tile,
                    grayscale: false.into(),
                    opacity: 0.8,
                    bounds,
                    content_mask,
                    corner_radii,
                }
                .into(),
                _ => gpui::Quad {
                    order: 0,
                    border_style: gpui::BorderStyle::Solid,
                    corner_curve: Default::default(),
                    bounds,
                    content_mask,
                    background: color.into(),
                    border_color: self.color(),
                    corner_radii,
                    border_widths: gpui::Edges::all((self.below(3) as f32).into()),
                }
                .into(),
            }
        }
    }

    fn scaled_bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: gpui::point(x.into(), y.into()),
            size: gpui::size(width.into(), height.into()),
        }
    }

    fn scene(primitives: &[gpui::Primitive]) -> Scene {
        let mut scene = Scene::default();
        for primitive in primitives {
            scene.insert_primitive(primitive.clone());
        }
        scene.finish();
        scene
    }

    #[test]
    fn opaque_pass_covers_only_the_solid_interior_of_shaped_quads() -> Result<()> {
        use gpui::{BorderStyle, CornerCurve, Edges, WindowBackgroundAppearance};

        let mut renderer = D3D11HeadlessRenderer::new()?.renderer;
        renderer.try_resize(device_size(128, 128))?;
        for curve in [CornerCurve::Circular, CornerCurve::Continuous] {
            for (width, height) in [(118.5, 50.0), (50.0, 118.5)] {
                let mut card = solid_quad(3.25, 4.5, width, height, gpui::red());
                card.corner_curve = curve;
                card.corner_radii = Corners {
                    top_left: 18.0.into(),
                    top_right: 7.5.into(),
                    bottom_right: 12.0.into(),
                    bottom_left: 0.0.into(),
                };
                card.border_style = BorderStyle::Dashed;
                card.border_color = gpui::green();
                card.border_widths = Edges {
                    top: 1.5.into(),
                    right: 3.25.into(),
                    bottom: 0.0.into(),
                    left: 2.0.into(),
                };
                card.content_mask.bounds = scaled_bounds(6.75, 7.25, 103.0, 105.0);
                let mut behind = solid_quad(0.0, 0.0, 128.0, 128.0, gpui::blue());
                behind.background = gpui::checkerboard(gpui::blue(), 5.0);
                let above = solid_quad(21.0, 28.0, 64.0, 46.0, gpui::green().opacity(0.5));
                let scene = scene(&[behind.into(), card.into(), above.into()]);
                let (opaque, expected) = renderer.isolated_quad_passes(&scene)?;
                let center = (4 + height as usize / 2) * 128 + 3 + width as usize / 2;
                assert_eq!(opaque.pixels()[center], [0, 0, 255, 255]);
                assert_eq!(opaque.pixels()[0], [0; 4]);
                renderer.render(&scene, [0.0; 4])?;
                let actual = renderer.read_render_target(WindowBackgroundAppearance::Opaque)?;
                assert!(actual == expected, "{curve:?} {width}x{height}");
            }
        }
        Ok(())
    }

    fn insert_image(renderer: &D3D11Renderer, key: &AtlasKey, bgra: [u8; 4]) -> Result<AtlasTile> {
        let bytes = bgra.repeat(16 * 16);
        renderer
            .sprite_atlas()
            .get_or_insert_with(key.clone(), &mut || {
                Ok(Some((device_size(16, 16), bytes.as_slice().into())))
            })?
            .context("the atlas has no room for the image")
    }

    fn image_key(id: usize) -> AtlasKey {
        AtlasKey::Image(gpui::RenderImageParams {
            image_id: gpui::ImageId(id),
            frame_index: 0,
        })
    }

    /// Redraws what changed, and returns the result next to a frame drawn from scratch.
    fn partial_and_full(
        renderer: &mut D3D11Renderer,
        scene: &Scene,
    ) -> Result<(gpui::BgraImage, gpui::BgraImage)> {
        let opaque = gpui::WindowBackgroundAppearance::Opaque;
        renderer.render_changes(scene, CLEAR_COLOR, 1)?;
        let partial = renderer.read_render_target(opaque)?;
        renderer.render_region(scene, CLEAR_COLOR, None)?;
        Ok((partial, renderer.read_render_target(opaque)?))
    }

    #[test]
    fn distant_changes_leave_the_gap_untouched() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?.renderer;
        renderer.try_resize(device_size(640, 480))?;
        let make_scene = |offset: f32, middle| {
            scene(&[
                solid_quad(0.0, 0.0, 640.0, 480.0, gpui::black()).into(),
                solid_quad(8.0 + offset, 8.0, 24.0, 24.0, gpui::red().opacity(0.6)).into(),
                solid_quad(16.0, 12.0, 22.0, 22.0, gpui::blue().opacity(0.5)).into(),
                solid_quad(580.0 - offset, 440.0, 24.0, 24.0, gpui::blue()).into(),
                solid_quad(120.0, 180.0, 400.0, 120.0, middle).into(),
            ])
        };
        renderer.render_changes(&make_scene(0.0, gpui::green()), CLEAR_COLOR, 1)?;
        // Mark the gap without advancing the history. Painting it again would erase the mark.
        renderer.render_region(&make_scene(0.0, gpui::red()), CLEAR_COLOR, None)?;
        renderer.render_changes(&make_scene(12.5, gpui::green()), CLEAR_COLOR, 1)?;
        let partial = renderer.read_render_target(gpui::WindowBackgroundAppearance::Opaque)?;
        // Without depth-only ClearView the bounding scissor repaints the middle too.
        let middle = if renderer.supports_sparse_damage() {
            gpui::red()
        } else {
            gpui::green()
        };
        renderer.render_region(&make_scene(12.5, middle), CLEAR_COLOR, None)?;
        let expected = renderer.read_render_target(gpui::WindowBackgroundAppearance::Opaque)?;
        assert!(
            partial == expected,
            "unexpected pixels after redrawing two distant corners"
        );
        Ok(())
    }

    #[test]
    fn redrawing_changes_matches_redrawing_everything() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?.renderer;
        renderer.try_resize(device_size(128, 128))?;
        let tile = insert_image(&renderer, &image_key(1), [40, 90, 200, 255])?;
        let mut random = Random(0x5eed);
        let mut primitives = (0..24).map(|_| random.primitive(tile)).collect::<Vec<_>>();
        for frame in 0..200 {
            for _ in 0..=random.below(2) {
                let at = random.below(primitives.len() as u32) as usize;
                let other = random.below(primitives.len() as u32) as usize;
                match random.below(4) {
                    0 => primitives.swap(at, other),
                    1 => primitives[at] = random.primitive(tile),
                    2 => primitives.insert(at, random.primitive(tile)),
                    _ => drop(primitives.remove(at)),
                }
                if primitives.len() < 12 {
                    primitives.push(random.primitive(tile));
                }
            }
            let (partial, full) = partial_and_full(&mut renderer, &scene(&primitives))?;
            assert!(partial == full, "frame {frame} differs");
        }
        Ok(())
    }

    #[test]
    fn sprites_are_redrawn_when_their_atlas_tile_is_replaced() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?.renderer;
        renderer.try_resize(device_size(64, 64))?;
        let (kept, replaced) = (image_key(1), image_key(2));
        insert_image(&renderer, &kept, [0, 0, 0, 255])?;
        let sprite = |tile, offset| {
            let bounds = scaled_bounds(offset, offset, 16.0, 16.0);
            gpui::Primitive::from(gpui::PolychromeSprite {
                order: 0,
                corner_curve: Default::default(),
                pad: 0,
                tile,
                grayscale: false.into(),
                opacity: 1.0,
                bounds,
                content_mask: ContentMask { bounds },
                corner_radii: Corners::default(),
            })
        };

        let red = insert_image(&renderer, &replaced, [0, 0, 255, 255])?;
        let sprites = scene(&[sprite(red, 4.0), sprite(red, 44.0)]);
        let (before, _) = partial_and_full(&mut renderer, &sprites)?;
        renderer.sprite_atlas().remove(&replaced);
        let blue = insert_image(&renderer, &replaced, [255, 0, 0, 255])?;
        assert_eq!(red.bounds, blue.bounds, "the atlas should reuse the tile");
        let (partial, full) = partial_and_full(&mut renderer, &sprites)?;
        assert!(partial == full);
        assert!(partial != before);
        Ok(())
    }

    #[cfg(feature = "bench-support")]
    #[test]
    fn headless_renderer_measures_each_rendered_frame_on_the_gpu() -> Result<()> {
        let mut renderer = D3D11HeadlessRenderer::new()?;

        let mut quad_scene = Scene::default();
        quad_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        quad_scene.finish();

        let mut two_quad_scene = Scene::default();
        two_quad_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        two_quad_scene.insert_primitive(solid_quad(0.0, 0.0, 16.0, 16.0, gpui::blue()));
        two_quad_scene.finish();

        let frame_count = 9;
        for frame in 0..frame_count {
            let scene = if frame % 2 == 0 {
                &quad_scene
            } else {
                &two_quad_scene
            };
            renderer.render_scene(scene, device_size(32, 32))?;
        }
        // Readback frames aren't measured.
        renderer.render_scene_to_image(&quad_scene, device_size(32, 32))?;

        let stats = renderer.take_gpu_stats()?;
        // Frames whose timestamps were disjoint have no time.
        assert!(stats.frame_times.len() <= frame_count);
        assert_eq!(stats.vertex_shader_invocations.len(), frame_count);
        assert_eq!(stats.fragment_shader_invocations.len(), frame_count);
        // Invocations are deterministic, and drawing another quad runs more shaders.
        for (frame, invocations) in stats.vertex_shader_invocations.iter().enumerate() {
            assert_eq!(invocations, &stats.vertex_shader_invocations[frame % 2]);
        }
        if let [quad_frame, two_quad_frame, ..] = stats.vertex_shader_invocations.as_slice() {
            assert!(two_quad_frame > quad_frame && *quad_frame > 0);
        }

        let stats = renderer.take_gpu_stats()?;
        assert!(stats.frame_times.is_empty());
        assert!(stats.vertex_shader_invocations.is_empty());
        Ok(())
    }
}
