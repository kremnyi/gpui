use anyhow::{Context as _, Result};
use etagere::{AtlasAllocator, size2};
use gpui::{
    AtlasBackend, AtlasInvalidationFlag, AtlasKey, AtlasState, AtlasTextureId, AtlasTextureKind,
    AtlasTextureList, AtlasTile, Bounds, DevicePixels, PlatformAtlas, Point, Size,
};
#[cfg(not(target_family = "wasm"))]
use parking_lot::Mutex;
use std::{borrow::Cow, cell::RefCell, ops, sync::Arc};
#[cfg(not(target_family = "wasm"))]
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use crate::WgpuContext;

const DEFAULT_ATLAS_SIZE: Size<DevicePixels> = Size {
    width: DevicePixels(1024),
    height: DevicePixels(1024),
};

const INITIAL_NON_IMAGE_ATLAS_SIZE: Size<DevicePixels> = Size {
    width: DevicePixels(512),
    height: DevicePixels(512),
};

const DEDICATED_TEXTURE_THRESHOLD: i32 = 512;
const MAX_PACKED_TILES_PER_TEXTURE: u32 = 16_384;
const MAX_IMAGE_UPLOAD_BYTES: usize = 256 * 1024;
/// wgpu keeps the staging memory and destination textures of queued writes until the
/// next submit, and no frame is submitted while a window is hidden, so the atlas submits
/// past this much.
const MAX_STAGED_UPLOAD_BYTES: usize = 32 * 1024 * 1024;

fn is_dedicated_size(size: Size<DevicePixels>) -> bool {
    size.width.0 > DEDICATED_TEXTURE_THRESHOLD || size.height.0 > DEDICATED_TEXTURE_THRESHOLD
}

fn device_size_to_etagere(size: Size<DevicePixels>) -> etagere::Size {
    size2(size.width.0, size.height.0)
}

fn etagere_point_to_device(point: etagere::Point) -> Point<DevicePixels> {
    Point {
        x: DevicePixels(point.x),
        y: DevicePixels(point.y),
    }
}

#[cfg(not(target_family = "wasm"))]
#[derive(Default)]
struct ReclaimPollState {
    running: bool,
    pending: Option<Arc<AtomicBool>>,
    stopped: bool,
}

pub struct WgpuAtlas {
    state: RefCell<AtlasState<WgpuAtlasTextures>>,
    glyphs_invalidated: AtlasInvalidationFlag,
}

#[cfg(not(target_family = "wasm"))]
impl Drop for WgpuAtlas {
    fn drop(&mut self) {
        self.state.get_mut().backend.reclaim_poll.lock().stopped = true;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WgpuAtlasMemoryStats {
    pub packed_bytes: usize,
    pub dedicated_bytes: usize,
    pub image_bytes: usize,
    /// Bytes written to the queue since the last frame or forced submit.
    pub pending_upload_bytes: usize,
    pub live_textures: usize,
    pub peak_bytes: usize,
    pub dropped_textures: u64,
}

impl WgpuAtlasMemoryStats {
    pub fn total_bytes(&self) -> usize {
        self.packed_bytes.saturating_add(self.dedicated_bytes)
    }
}

struct WgpuAtlasTextures {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    max_texture_size: u32,
    color_texture_format: wgpu::TextureFormat,
    storage: WgpuAtlasStorage,
    image_strip: Option<(AtlasTextureId, Bounds<DevicePixels>)>,
    strip_bytes: Vec<u8>,
    pending_upload_bytes: usize,
    /// Textures released while writes were queued, which may still be allocated.
    released_texture_bytes: usize,
    live_packed_bytes: usize,
    live_dedicated_bytes: usize,
    live_image_bytes: usize,
    live_textures: usize,
    peak_bytes: usize,
    next_texture_generation: u64,
    dropped_textures: bool,
    /// Whether tiles were written or cleared since the last frame.
    tiles_changed: bool,
    dropped_texture_count: u64,
    #[cfg(not(target_family = "wasm"))]
    reclaim_poll: Arc<Mutex<ReclaimPollState>>,
}

pub struct WgpuTextureInfo {
    pub view: wgpu::TextureView,
    /// Distinguishes new textures that reuse an [`AtlasTextureId`].
    pub generation: u64,
}

impl WgpuAtlas {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        color_texture_format: wgpu::TextureFormat,
    ) -> Self {
        let max_texture_size = device.limits().max_texture_dimension_2d;
        let state = AtlasState::new(WgpuAtlasTextures {
            device,
            queue,
            max_texture_size,
            color_texture_format,
            storage: WgpuAtlasStorage::default(),
            image_strip: None,
            strip_bytes: Vec::new(),
            pending_upload_bytes: 0,
            released_texture_bytes: 0,
            live_packed_bytes: 0,
            live_dedicated_bytes: 0,
            live_image_bytes: 0,
            live_textures: 0,
            peak_bytes: 0,
            next_texture_generation: 0,
            dropped_textures: false,
            tiles_changed: false,
            dropped_texture_count: 0,
            #[cfg(not(target_family = "wasm"))]
            reclaim_poll: Arc::new(Mutex::new(ReclaimPollState::default())),
        });
        let glyphs_invalidated = state.glyphs_invalidated_flag();
        WgpuAtlas {
            state: RefCell::new(state),
            glyphs_invalidated,
        }
    }

    pub fn from_context(context: &WgpuContext) -> Self {
        Self::new(
            context.device.clone(),
            context.queue.clone(),
            context.color_texture_format(),
        )
    }

    /// Call before submitting a frame, which also submits the queued tile uploads.
    pub fn before_frame(&self) {
        let textures = &mut self.state.borrow_mut().backend;
        textures.flush_image_strip();
        textures.reset_queued_bytes();
        textures.tiles_changed = false;
    }

    /// Whether the next frame is needed even if its scene is the same: a tile was written, or
    /// dropped textures wait to be released.
    pub fn changed_since_frame(&self) -> bool {
        let textures = &self.state.borrow().backend;
        textures.tiles_changed || textures.dropped_textures
    }

    pub fn take_dropped_textures(&self) -> bool {
        std::mem::take(&mut self.state.borrow_mut().backend.dropped_textures)
    }

    pub fn memory_stats(&self) -> WgpuAtlasMemoryStats {
        let backend = &self.state.borrow().backend;
        WgpuAtlasMemoryStats {
            packed_bytes: backend.live_packed_bytes,
            dedicated_bytes: backend.live_dedicated_bytes,
            image_bytes: backend.live_image_bytes,
            pending_upload_bytes: backend.pending_upload_bytes,
            live_textures: backend.live_textures,
            peak_bytes: backend.peak_bytes,
            dropped_textures: backend.dropped_texture_count,
        }
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn schedule_reclaim_poll(&self) {
        let (device, queue, reclaim_poll) = {
            let state = self.state.borrow();
            (
                Arc::clone(&state.backend.device),
                Arc::clone(&state.backend.queue),
                Arc::clone(&state.backend.reclaim_poll),
            )
        };
        Self::schedule_reclaim_poll_with(device, queue, reclaim_poll);
    }

    #[cfg(not(target_family = "wasm"))]
    fn schedule_reclaim_poll_with(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        reclaim_poll: Arc<Mutex<ReclaimPollState>>,
    ) {
        let done = Arc::new(AtomicBool::new(false));
        queue.on_submitted_work_done({
            let done = Arc::clone(&done);
            move || {
                done.store(true, Ordering::Release);
            }
        });

        let mut state = reclaim_poll.lock();
        if state.stopped {
            return;
        }
        state.pending = Some(done);
        if state.running {
            return;
        }
        state.running = true;
        drop(state);

        if let Err(error) = std::thread::Builder::new()
            .name("wgpu-atlas-reclaim".to_owned())
            .spawn({
                let reclaim_poll = Arc::clone(&reclaim_poll);
                move || {
                    loop {
                        let mut target_done = {
                            let mut state = reclaim_poll.lock();
                            if state.stopped {
                                state.running = false;
                                break;
                            }
                            let Some(done) = state.pending.take() else {
                                state.running = false;
                                break;
                            };
                            done
                        };
                        let mut delay_ms = 16u64;
                        loop {
                            if target_done.load(Ordering::Acquire) {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(delay_ms));
                            {
                                let mut state = reclaim_poll.lock();
                                if state.stopped {
                                    state.running = false;
                                    return;
                                }
                            }
                            match device.poll(wgpu::PollType::Poll) {
                                Ok(wgpu::PollStatus::QueueEmpty) => break,
                                Ok(_) => {
                                    if target_done.load(Ordering::Acquire) {
                                        break;
                                    }
                                    let mut state = reclaim_poll.lock();
                                    if state.stopped {
                                        state.running = false;
                                        return;
                                    }
                                    if let Some(newer_done) = state.pending.take() {
                                        target_done = newer_done;
                                        delay_ms = 16;
                                    } else {
                                        delay_ms = (delay_ms * 2).min(250);
                                    }
                                }
                                Err(error) => {
                                    log::debug!("wgpu atlas reclaim poll stopped: {error}");
                                    reclaim_poll.lock().running = false;
                                    return;
                                }
                            }
                        }
                    }
                }
            })
        {
            log::warn!("failed to spawn wgpu atlas reclaim thread: {error}");
            reclaim_poll.lock().running = false;
        }
    }

    /// Returns the view backing `id`, or `None` once every tile in it has been
    /// removed. A scene can still reference such a texture when a cached view
    /// replays a paint from before the image was dropped, so callers must skip
    /// those sprites rather than assume the texture exists.
    pub fn get_texture_info(&self, id: AtlasTextureId) -> Option<WgpuTextureInfo> {
        let mut state = self.state.borrow_mut();
        state.backend.flush_image_strip();
        let texture = state.backend.storage.get(id)?;
        Some(WgpuTextureInfo {
            view: texture.view.clone(),
            generation: texture.generation,
        })
    }

    /// Clears all cached textures and tiles, forcing them to be recreated.
    /// Use this for incremental recovery when the device is still valid.
    pub fn clear(&self) {
        self.state.borrow_mut().clear(|textures| {
            textures.dropped_textures |= textures.storage.has_live_textures();
            textures.tiles_changed = true;
            textures.storage = WgpuAtlasStorage::default();
            textures.reset_queued_bytes();
            textures.live_packed_bytes = 0;
            textures.live_dedicated_bytes = 0;
            textures.live_image_bytes = 0;
            textures.live_textures = 0;
        });
    }

    /// Handles device lost by clearing all textures and cached tiles.
    /// The atlas will lazily recreate textures as needed on subsequent frames.
    pub fn handle_device_lost(&self, context: &WgpuContext) {
        self.state.borrow_mut().clear(|textures| {
            textures.device = context.device.clone();
            textures.queue = context.queue.clone();
            textures.max_texture_size = textures.device.limits().max_texture_dimension_2d;
            textures.color_texture_format = context.color_texture_format();
            textures.storage = WgpuAtlasStorage::default();
            textures.reset_queued_bytes();
            textures.live_packed_bytes = 0;
            textures.live_dedicated_bytes = 0;
            textures.live_image_bytes = 0;
            textures.live_textures = 0;
            textures.dropped_textures = false;
            textures.tiles_changed = true;
            #[cfg(not(target_family = "wasm"))]
            {
                textures.reclaim_poll.lock().stopped = true;
                textures.reclaim_poll = Arc::new(Mutex::new(ReclaimPollState::default()));
            }
        });
    }
}

impl PlatformAtlas for WgpuAtlas {
    fn get_or_insert_svg_with(
        &self,
        key: gpui::RenderSvgParams,
        build: &mut dyn FnMut() -> Result<Option<gpui::SvgAlphaMask>>,
    ) -> Result<Option<gpui::AtlasEntry>> {
        self.state.borrow_mut().get_or_insert_svg_with(key, build)
    }

    fn max_texture_dimension(&self) -> DevicePixels {
        DevicePixels(self.state.borrow().backend.max_texture_size as i32)
    }

    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
    ) -> Result<Option<AtlasTile>> {
        self.state.borrow_mut().get_or_insert_with(key, build)
    }

    fn remove(&self, key: &AtlasKey) {
        #[cfg(not(target_family = "wasm"))]
        let reclaim_targets = {
            let mut state = self.state.borrow_mut();
            let dropped_before = state.backend.dropped_texture_count;
            state.remove(key);
            (state.backend.dropped_texture_count != dropped_before).then(|| {
                (
                    Arc::clone(&state.backend.device),
                    Arc::clone(&state.backend.queue),
                    Arc::clone(&state.backend.reclaim_poll),
                )
            })
        };
        #[cfg(target_family = "wasm")]
        self.state.borrow_mut().remove(key);
        #[cfg(not(target_family = "wasm"))]
        if let Some((device, queue, reclaim_poll)) = reclaim_targets {
            match device.poll(wgpu::PollType::Poll) {
                Ok(wgpu::PollStatus::QueueEmpty) => {}
                Ok(_) => Self::schedule_reclaim_poll_with(device, queue, reclaim_poll),
                Err(error) => log::debug!("wgpu atlas remove poll skipped: {error}"),
            }
        }
    }

    fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
        #[cfg(not(target_family = "wasm"))]
        let reclaim_targets = {
            let mut state = self.state.borrow_mut();
            let dropped_before = state.backend.dropped_texture_count;
            state.remove_where(predicate);
            (state.backend.dropped_texture_count != dropped_before).then(|| {
                (
                    Arc::clone(&state.backend.device),
                    Arc::clone(&state.backend.queue),
                    Arc::clone(&state.backend.reclaim_poll),
                )
            })
        };
        #[cfg(target_family = "wasm")]
        self.state.borrow_mut().remove_where(predicate);
        #[cfg(not(target_family = "wasm"))]
        if let Some((device, queue, reclaim_poll)) = reclaim_targets {
            match device.poll(wgpu::PollType::Poll) {
                Ok(wgpu::PollStatus::QueueEmpty) => {}
                Ok(_) => Self::schedule_reclaim_poll_with(device, queue, reclaim_poll),
                Err(error) => log::debug!("wgpu atlas remove_where poll skipped: {error}"),
            }
        }
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.state.borrow().texture_bytes(texture_id)
    }

    fn take_glyphs_invalidated(&self) -> bool {
        self.glyphs_invalidated.take()
    }
}

impl AtlasBackend for WgpuAtlasTextures {
    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        is_image: bool,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> Result<AtlasTile> {
        let tile = self
            .allocate(size, kind, is_image)
            .context("failed to allocate")?;
        self.upload_texture(tile.texture_id, tile.bounds, bytes);
        Ok(tile)
    }

    fn remove(&mut self, tile: AtlasTile) {
        let id = tile.texture_id;
        let Some(texture_slot) = self.storage[id.kind].textures.get_mut(id.index as usize) else {
            return;
        };

        if let Some(mut texture) = texture_slot.take() {
            texture.allocator.deallocate(tile.tile_id.into());
            texture.decrement_ref_count();
            if texture.is_unreferenced() {
                if self.image_strip.is_some_and(|(target, _)| target == id) {
                    self.pending_upload_bytes -= self.strip_bytes.len();
                    self.image_strip = None;
                    self.strip_bytes.clear();
                }
                if texture.dedicated {
                    self.live_dedicated_bytes =
                        self.live_dedicated_bytes.saturating_sub(texture.byte_size);
                } else {
                    self.live_packed_bytes =
                        self.live_packed_bytes.saturating_sub(texture.byte_size);
                }
                if texture.is_image {
                    self.live_image_bytes = self.live_image_bytes.saturating_sub(texture.byte_size);
                }
                self.live_textures = self.live_textures.saturating_sub(1);
                self.dropped_textures = true;
                self.dropped_texture_count = self.dropped_texture_count.wrapping_add(1);
                self.storage[id.kind]
                    .free_list
                    .push(texture.id.index as usize);
                if self.pending_upload_bytes > 0 {
                    self.released_texture_bytes = self
                        .released_texture_bytes
                        .saturating_add(texture.byte_size);
                    self.submit_past_limit();
                }
            } else {
                *texture_slot = Some(texture);
            }
        }
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.storage
            .get(texture_id)
            .map_or(0, |texture| texture.byte_size)
    }
}

impl WgpuAtlasTextures {
    fn allocate(
        &mut self,
        size: Size<DevicePixels>,
        texture_kind: AtlasTextureKind,
        is_image: bool,
    ) -> Option<AtlasTile> {
        let max_texture_size = self.max_texture_size as i32;
        if size.width.0 <= 0
            || size.height.0 <= 0
            || size.width.0 > max_texture_size
            || size.height.0 > max_texture_size
        {
            return None;
        }
        let dedicated = is_dedicated_size(size);
        if !dedicated {
            let textures = &mut self.storage[texture_kind];

            if let Some(tile) = textures
                .iter_mut()
                .rev()
                .filter(|texture| !texture.dedicated && texture.is_image == is_image)
                .find_map(|texture| texture.allocate(size))
            {
                return Some(tile);
            }
        }

        let texture = self.push_texture(size, texture_kind, dedicated, is_image);
        texture.allocate(size)
    }

    fn packed_page_size(
        &self,
        kind: AtlasTextureKind,
        is_image: bool,
        tile_width: DevicePixels,
    ) -> Size<DevicePixels> {
        let mut pages = self.storage[kind]
            .textures
            .iter()
            .flatten()
            .filter(|texture| !texture.dedicated && texture.is_image == is_image);
        if !is_image && pages.next().is_none() {
            return INITIAL_NON_IMAGE_ATLAS_SIZE;
        }
        let half_width = DEFAULT_ATLAS_SIZE.width.0 / 2;
        if is_image
            && tile_width.0 >= 16
            && half_width % tile_width.0 == 0
            && pages.nth(1).is_none()
        {
            return Size {
                width: DevicePixels(half_width),
                ..DEFAULT_ATLAS_SIZE
            };
        }
        DEFAULT_ATLAS_SIZE
    }

    fn push_texture(
        &mut self,
        min_size: Size<DevicePixels>,
        kind: AtlasTextureKind,
        dedicated: bool,
        is_image: bool,
    ) -> &mut WgpuAtlasTexture {
        let max_texture_size = self.max_texture_size as i32;
        let max_atlas_size = Size {
            width: DevicePixels(max_texture_size),
            height: DevicePixels(max_texture_size),
        };

        let size = if dedicated {
            min_size.min(&max_atlas_size)
        } else {
            self.packed_page_size(kind, is_image, min_size.width)
                .min(&max_atlas_size)
        };
        let format = match kind {
            AtlasTextureKind::Monochrome => wgpu::TextureFormat::R8Unorm,
            AtlasTextureKind::Subpixel | AtlasTextureKind::Polychrome => self.color_texture_format,
        };
        let bytes_per_pixel = match format {
            wgpu::TextureFormat::R8Unorm => 1usize,
            _ => 4usize,
        };
        let byte_size = (size.width.0 as usize)
            .saturating_mul(size.height.0 as usize)
            .saturating_mul(bytes_per_pixel);

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("atlas"),
            size: wgpu::Extent3d {
                width: size.width.0 as u32,
                height: size.height.0 as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let texture_list = &mut self.storage[kind];
        let index = texture_list.free_list.pop();
        let generation = self.next_texture_generation;
        self.next_texture_generation = self.next_texture_generation.wrapping_add(1);

        let atlas_texture = WgpuAtlasTexture {
            id: AtlasTextureId {
                index: index.unwrap_or(texture_list.textures.len()) as u32,
                kind,
            },
            generation,
            dedicated,
            is_image,
            byte_size,
            allocator: AtlasAllocator::with_options(
                device_size_to_etagere(size),
                &etagere::AllocatorOptions {
                    vertical_shelves: is_image && !dedicated,
                    ..etagere::DEFAULT_OPTIONS
                },
            ),
            format,
            texture,
            view,
            live_atlas_keys: 0,
        };

        if dedicated {
            self.live_dedicated_bytes = self.live_dedicated_bytes.saturating_add(byte_size);
        } else {
            self.live_packed_bytes = self.live_packed_bytes.saturating_add(byte_size);
        }
        if is_image {
            self.live_image_bytes = self.live_image_bytes.saturating_add(byte_size);
        }
        self.live_textures = self.live_textures.saturating_add(1);
        let total = self
            .live_packed_bytes
            .saturating_add(self.live_dedicated_bytes);
        if total > self.peak_bytes {
            self.peak_bytes = total;
        }

        if let Some(ix) = index {
            texture_list.textures[ix] = Some(atlas_texture);
            texture_list
                .textures
                .get_mut(ix)
                .and_then(|t| t.as_mut())
                .expect("texture must exist")
        } else {
            texture_list.textures.push(Some(atlas_texture));
            texture_list
                .textures
                .last_mut()
                .and_then(|t| t.as_mut())
                .expect("texture must exist")
        }
    }

    fn upload_texture(&mut self, id: AtlasTextureId, bounds: Bounds<DevicePixels>, bytes: &[u8]) {
        let Some(texture) = self.storage.get(id) else {
            return;
        };
        let can_batch = texture.is_image
            && !texture.dedicated
            && bytes.len() <= MAX_IMAGE_UPLOAD_BYTES / 2
            && bytes.len()
                == bounds.size.width.0 as usize
                    * bounds.size.height.0 as usize
                    * texture.bytes_per_pixel() as usize;
        if can_batch {
            if let Some((target, strip)) = &mut self.image_strip
                && *target == id
                && strip.left() == bounds.left()
                && strip.size.width == bounds.size.width
                && strip.bottom() == bounds.top()
                && self.strip_bytes.len() + bytes.len() <= MAX_IMAGE_UPLOAD_BYTES
            {
                strip.size.height += bounds.size.height;
            } else {
                self.flush_image_strip();
                self.image_strip = Some((id, bounds));
            }
            self.strip_bytes.extend_from_slice(bytes);
        } else {
            if self.image_strip.is_some_and(|(target, _)| target == id) {
                self.flush_image_strip();
            }
            self.write_texture(id, bounds, bytes);
        }
        self.tiles_changed = true;
        self.pending_upload_bytes = self.pending_upload_bytes.saturating_add(bytes.len());
        self.submit_past_limit();
    }

    fn flush_image_strip(&mut self) {
        if let Some((id, bounds)) = self.image_strip.take() {
            self.write_texture(id, bounds, &self.strip_bytes);
            self.strip_bytes.clear();
        }
    }

    fn write_texture(&self, id: AtlasTextureId, bounds: Bounds<DevicePixels>, bytes: &[u8]) {
        let Some(texture) = self.storage.get(id) else {
            return;
        };
        let data = swizzle_upload_data(bytes, texture.format);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: bounds.origin.x.0 as u32,
                    y: bounds.origin.y.0 as u32,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bounds.size.width.0 as u32 * texture.bytes_per_pixel() as u32),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: bounds.size.width.0 as u32,
                height: bounds.size.height.0 as u32,
                depth_or_array_layers: 1,
            },
        );
    }

    fn submit_past_limit(&mut self) {
        let held = self
            .pending_upload_bytes
            .saturating_add(self.released_texture_bytes);
        if held >= MAX_STAGED_UPLOAD_BYTES {
            self.flush_image_strip();
            self.queue.submit([]);
            self.reset_queued_bytes();
        }
    }

    fn reset_queued_bytes(&mut self) {
        self.image_strip = None;
        self.strip_bytes.clear();
        self.pending_upload_bytes = 0;
        self.released_texture_bytes = 0;
    }
}

#[derive(Default)]
struct WgpuAtlasStorage {
    monochrome_textures: AtlasTextureList<WgpuAtlasTexture>,
    subpixel_textures: AtlasTextureList<WgpuAtlasTexture>,
    polychrome_textures: AtlasTextureList<WgpuAtlasTexture>,
}

impl ops::Index<AtlasTextureKind> for WgpuAtlasStorage {
    type Output = AtlasTextureList<WgpuAtlasTexture>;
    fn index(&self, kind: AtlasTextureKind) -> &Self::Output {
        match kind {
            AtlasTextureKind::Monochrome => &self.monochrome_textures,
            AtlasTextureKind::Subpixel => &self.subpixel_textures,
            AtlasTextureKind::Polychrome => &self.polychrome_textures,
        }
    }
}

impl ops::IndexMut<AtlasTextureKind> for WgpuAtlasStorage {
    fn index_mut(&mut self, kind: AtlasTextureKind) -> &mut Self::Output {
        match kind {
            AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
            AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
            AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
        }
    }
}

impl WgpuAtlasStorage {
    fn get(&self, id: AtlasTextureId) -> Option<&WgpuAtlasTexture> {
        self[id.kind]
            .textures
            .get(id.index as usize)
            .and_then(|t| t.as_ref())
    }

    fn has_live_textures(&self) -> bool {
        self.monochrome_textures
            .textures
            .iter()
            .any(Option::is_some)
            || self.subpixel_textures.textures.iter().any(Option::is_some)
            || self
                .polychrome_textures
                .textures
                .iter()
                .any(Option::is_some)
    }
}

struct WgpuAtlasTexture {
    id: AtlasTextureId,
    generation: u64,
    dedicated: bool,
    is_image: bool,
    byte_size: usize,
    allocator: AtlasAllocator,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    format: wgpu::TextureFormat,
    live_atlas_keys: u32,
}

impl WgpuAtlasTexture {
    fn allocate(&mut self, size: Size<DevicePixels>) -> Option<AtlasTile> {
        if !self.dedicated && self.live_atlas_keys >= MAX_PACKED_TILES_PER_TEXTURE {
            return None;
        }
        let allocation = self.allocator.allocate(device_size_to_etagere(size))?;
        let tile = AtlasTile {
            texture_id: self.id,
            tile_id: allocation.id.into(),
            padding: 0,
            bounds: Bounds {
                origin: etagere_point_to_device(allocation.rectangle.min),
                size,
            },
        };
        self.live_atlas_keys += 1;
        Some(tile)
    }

    fn bytes_per_pixel(&self) -> u8 {
        match self.format {
            wgpu::TextureFormat::R8Unorm => 1,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm => 4,
            _ => 4,
        }
    }

    fn decrement_ref_count(&mut self) {
        self.live_atlas_keys -= 1;
    }

    fn is_unreferenced(&self) -> bool {
        self.live_atlas_keys == 0
    }
}

fn swizzle_upload_data<'a>(bytes: &'a [u8], format: wgpu::TextureFormat) -> Cow<'a, [u8]> {
    match format {
        wgpu::TextureFormat::Rgba8Unorm => {
            let mut data = bytes.to_vec();
            for pixel in data.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
            Cow::Owned(data)
        }
        _ => Cow::Borrowed(bytes),
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use gpui::block_on;
    use gpui::{ImageId, RenderImageParams};
    use std::sync::Arc;

    fn test_device_and_queue() -> anyhow::Result<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
        let (_, _, device, queue) = test_device(None)?;
        Ok((Arc::new(device), Arc::new(queue)))
    }

    fn test_device(
        max_texture_size: Option<u32>,
    ) -> anyhow::Result<(wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
        block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                flags: wgpu::InstanceFlags::default(),
                backend_options: wgpu::BackendOptions::default(),
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                display: None,
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                })
                .await
                .map_err(|error| anyhow::anyhow!("failed to request adapter: {error}"))?;
            let mut required_limits = wgpu::Limits::downlevel_defaults()
                .using_resolution(adapter.limits())
                .using_alignment(adapter.limits());
            if let Some(limit) = max_texture_size {
                required_limits.max_texture_dimension_2d = limit;
            }
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("wgpu_atlas_test_device"),
                    required_features: wgpu::Features::empty(),
                    required_limits,
                    memory_hints: WgpuContext::device_memory_hints(),
                    trace: wgpu::Trace::Off,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    default_queue: wgpu::QueueDescriptor::default(),
                })
                .await
                .map_err(|error| anyhow::anyhow!("failed to request device: {error}"))?;
            Ok((instance, adapter, device, queue))
        })
    }

    #[test]
    fn device_replacement_updates_texture_limit() -> anyhow::Result<()> {
        let context = |limit| -> anyhow::Result<_> {
            let (instance, adapter, device, queue) = test_device(Some(limit))?;
            Ok(WgpuContext::from_native_adapter_and_device(
                instance,
                adapter,
                device,
                queue,
                false,
                wgpu::TextureFormat::Bgra8Unorm,
            ))
        };
        let small = context(1024)?;
        let large = context(2048)?;
        let atlas = WgpuAtlas::from_context(&small);
        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let size = Size {
            width: DevicePixels(1025),
            height: DevicePixels(1),
        };
        let insert = || {
            atlas.get_or_insert_with(key.clone(), &mut || {
                Ok(Some((size, Cow::Owned(vec![0; 1025 * 4]))))
            })
        };

        assert!(insert().is_err());
        atlas.handle_device_lost(&large);
        assert!(insert()?.is_some());
        atlas.handle_device_lost(&small);
        assert!(insert().is_err());
        Ok(())
    }

    #[test]
    fn adjacent_images_share_one_upload_until_their_page_is_released() -> anyhow::Result<()> {
        check_adjacent_image_uploads(None)
    }

    #[test]
    fn interleaved_mask_keeps_adjacent_images_pending_until_page_release() -> anyhow::Result<()> {
        check_adjacent_image_uploads(Some(gpui::RenderSvgParams {
            path: "mask".into(),
            size: gpui::size(DevicePixels(16), DevicePixels(16)),
        }))
    }

    fn check_adjacent_image_uploads(mask: Option<gpui::RenderSvgParams>) -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let size = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        let key = |id| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(id),
                frame_index: 0,
            })
        };
        let insert = |id| {
            atlas
                .get_or_insert_with(key(id), &mut || {
                    Ok(Some((size, Cow::Owned(vec![id as u8; 64 * 64 * 4]))))
                })?
                .context("missing image")
        };

        let first = insert(1)?;
        let mut mask_bytes = 0;
        if let Some(mask) = &mask {
            mask_bytes = (mask.size.width.0 * mask.size.height.0) as usize;
            atlas
                .get_or_insert_with(AtlasKey::Svg(mask.clone()), &mut || {
                    Ok(Some((mask.size, Cow::Owned(vec![0x80; mask_bytes]))))
                })?
                .context("missing mask")?;
        }
        let second = insert(2)?;
        {
            let textures = &atlas.state.borrow().backend;
            let (target, strip) = textures.image_strip.context("missing pending upload")?;
            assert_eq!(target, first.texture_id);
            assert_eq!(target, second.texture_id);
            assert_eq!(strip.origin, first.bounds.origin);
            assert_eq!(strip.size.width, size.width);
            assert_eq!(strip.size.height, DevicePixels(128));
            assert_eq!(strip.bottom(), second.bounds.bottom());
            assert_eq!(textures.strip_bytes.len(), 2 * 64 * 64 * 4);
            let (top, bottom) = textures.strip_bytes.split_at(64 * 64 * 4);
            assert!(top.iter().all(|&byte| byte == 1));
            assert!(bottom.iter().all(|&byte| byte == 2));
        }

        atlas.remove(&key(1));
        atlas.remove(&key(2));
        assert_eq!(atlas.memory_stats().pending_upload_bytes, mask_bytes);
        let replacement = insert(3)?;
        assert_eq!(replacement.texture_id, first.texture_id);
        assert_eq!(
            atlas.state.borrow().backend.strip_bytes,
            vec![3; 64 * 64 * 4]
        );
        atlas.before_frame();
        assert!(atlas.state.borrow().backend.image_strip.is_none());
        assert_eq!(atlas.memory_stats().pending_upload_bytes, 0);
        atlas.remove(&key(3));
        if let Some(mask) = mask {
            atlas.remove(&AtlasKey::Svg(mask));
        }
        assert_eq!(atlas.memory_stats().total_bytes(), 0);
        Ok(())
    }

    #[test]
    fn direct_upload_to_same_image_page_flushes_pending_strip() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let insert = |side: i32| {
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(side as usize),
                frame_index: 0,
            });
            let size = gpui::size(DevicePixels(side), DevicePixels(side));
            let pixels = vec![0x7f; (side * side * 4) as usize];
            atlas
                .get_or_insert_with(key, &mut || Ok(Some((size, Cow::Borrowed(&pixels)))))?
                .context("missing image")
        };
        let first = insert(64)?;
        assert!(atlas.state.borrow().backend.image_strip.is_some());
        let large = insert(256)?;
        assert_eq!(first.texture_id, large.texture_id);
        assert!(atlas.state.borrow().backend.image_strip.is_none());
        assert_eq!(
            atlas.memory_stats().pending_upload_bytes,
            (64 * 64 + 256 * 256) * 4
        );
        Ok(())
    }

    #[test]
    fn before_frame_skips_uploads_for_removed_texture() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;

        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let size = Size {
            width: DevicePixels(1),
            height: DevicePixels(1),
        };
        let mut build = || Ok(Some((size, Cow::Owned(vec![0, 0, 0, 255]))));

        // Regression test: before the fix, this panicked in flush_uploads
        atlas
            .get_or_insert_with(key.clone(), &mut build)?
            .expect("tile should be created");
        atlas.remove(&key);
        atlas.before_frame();
        Ok(())
    }

    #[test]
    fn reused_texture_id_has_new_generation() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let size = Size {
            width: DevicePixels(700),
            height: DevicePixels(700),
        };
        let make_key = |image_id| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image_id),
                frame_index: 0,
            })
        };
        let insert = |key: AtlasKey| {
            atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((
                        size,
                        Cow::Owned(vec![0; size.width.0 as usize * size.height.0 as usize * 4]),
                    )))
                })
                .expect("allocation should succeed")
                .expect("callback returns Some")
        };

        let first_key = make_key(1);
        let first_tile = insert(first_key.clone());
        let first_generation = atlas
            .get_texture_info(first_tile.texture_id)
            .context("first texture should exist")?
            .generation;
        atlas.remove(&first_key);
        assert!(atlas.get_texture_info(first_tile.texture_id).is_none());

        let second_tile = insert(make_key(2));
        let second_generation = atlas
            .get_texture_info(second_tile.texture_id)
            .context("second texture should exist")?
            .generation;

        assert_eq!(second_tile.texture_id, first_tile.texture_id);
        assert_ne!(second_generation, first_generation);
        Ok(())
    }

    #[test]
    fn swizzle_upload_data_preserves_bgra_uploads() {
        let input = vec![0x10, 0x20, 0x30, 0x40];
        assert_eq!(
            swizzle_upload_data(&input, wgpu::TextureFormat::Bgra8Unorm).as_ref(),
            input.as_slice()
        );
    }

    #[test]
    fn swizzle_upload_data_converts_bgra_to_rgba() {
        let input = vec![0x10, 0x20, 0x30, 0x40, 0xAA, 0xBB, 0xCC, 0xDD];
        assert_eq!(
            swizzle_upload_data(&input, wgpu::TextureFormat::Rgba8Unorm).as_ref(),
            &[0x30, 0x20, 0x10, 0x40, 0xCC, 0xBB, 0xAA, 0xDD]
        );
    }

    #[test]
    fn oversized_tiles_use_dedicated_exact_size_textures() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let wide = Size {
            width: DevicePixels(1400),
            height: DevicePixels(300),
        };
        let small = Size {
            width: DevicePixels(32),
            height: DevicePixels(32),
        };

        let wide_key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let small_key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(2),
            frame_index: 0,
        });

        let wide_tile = atlas
            .get_or_insert_with(wide_key.clone(), &mut || {
                Ok(Some((wide, Cow::Owned(vec![0u8; 1400 * 300 * 4]))))
            })?
            .context("wide tile should be allocated")?;
        let small_tile = atlas
            .get_or_insert_with(small_key, &mut || {
                Ok(Some((small, Cow::Owned(vec![0u8; 32 * 32 * 4]))))
            })?
            .context("small tile should be allocated")?;

        assert_ne!(wide_tile.texture_id, small_tile.texture_id);
        {
            let state = atlas.state.borrow();
            let wide_texture = state
                .backend
                .storage
                .get(wide_tile.texture_id)
                .context("wide texture should exist")?;
            assert_eq!(wide_texture.texture.width(), 1400);
            assert_eq!(wide_texture.texture.height(), 300);
        }

        assert!(!atlas.take_dropped_textures());
        atlas.remove(&wide_key);
        assert!(atlas.get_texture_info(wide_tile.texture_id).is_none());
        assert!(atlas.get_texture_info(small_tile.texture_id).is_some());
        assert!(atlas.take_dropped_textures());
        assert!(!atlas.take_dropped_textures());
        Ok(())
    }

    #[test]
    fn transient_and_small_keeper_cycles_do_not_fragment_pages() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let make_key = |image_id: usize| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image_id),
                frame_index: 0,
            })
        };
        let insert = |key: AtlasKey, size: Size<DevicePixels>| {
            let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
            atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
                })
                .expect("allocation should succeed")
                .expect("callback returns Some")
        };

        for (base_id, transient_side) in [(0usize, 1000i32), (100usize, 500i32)] {
            let transient_size = Size {
                width: DevicePixels(transient_side),
                height: DevicePixels(transient_side),
            };
            let keeper_size = Size {
                width: DevicePixels(8),
                height: DevicePixels(8),
            };
            for step in 0..17 {
                let transient_key = make_key(base_id + step * 2);
                let keeper_key = make_key(base_id + step * 2 + 1);
                insert(transient_key.clone(), transient_size);
                insert(keeper_key, keeper_size);
                atlas.remove(&transient_key);
            }
        }

        let live_polychrome_textures = atlas
            .state
            .borrow()
            .backend
            .storage
            .polychrome_textures
            .textures
            .iter()
            .filter(|slot| slot.is_some())
            .count();
        assert_eq!(live_polychrome_textures, 1);
        Ok(())
    }

    #[test]
    fn clear_reports_glyphs_invalidated_once() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        assert!(!atlas.take_glyphs_invalidated());
        atlas.clear();
        assert!(atlas.take_glyphs_invalidated());
        assert!(!atlas.take_glyphs_invalidated());
        Ok(())
    }

    #[test]
    fn packed_image_pages_grow_with_the_live_set() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let size = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        let pixels = vec![0x7f; 64 * 64 * 4];
        let key = |id| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(id),
                frame_index: 0,
            })
        };
        let insert = |id| {
            atlas
                .get_or_insert_with(key(id), &mut || Ok(Some((size, Cow::Borrowed(&pixels)))))?
                .context("missing image")
        };

        let half_page = 512 * 1024 * 4;
        for id in 0..128 {
            insert(id)?;
        }
        assert_eq!(atlas.memory_stats().image_bytes, half_page);
        assert_eq!(atlas.memory_stats().live_textures, 1);
        for id in 128..256 {
            insert(id)?;
        }
        assert_eq!(atlas.memory_stats().image_bytes, 2 * half_page);
        assert_eq!(atlas.memory_stats().live_textures, 2);
        for id in 256..512 {
            insert(id)?;
        }
        assert_eq!(atlas.memory_stats().image_bytes, 4 * half_page);
        assert_eq!(atlas.memory_stats().live_textures, 3);

        atlas.before_frame();
        for id in 0..512 {
            atlas.remove(&key(id));
        }
        assert_eq!(atlas.memory_stats().image_bytes, 0);
        insert(512)?;
        assert_eq!(atlas.memory_stats().image_bytes, half_page);
        Ok(())
    }

    #[test]
    fn packed_images_keep_columns_that_straddle_the_half_page() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let size = Size {
            width: DevicePixels(320),
            height: DevicePixels(320),
        };
        let pixels = vec![0x7f; 320 * 320 * 4];
        for id in 0..9 {
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(id),
                frame_index: 0,
            });
            atlas
                .get_or_insert_with(key, &mut || Ok(Some((size, Cow::Borrowed(&pixels)))))?
                .context("missing image")?;
        }
        assert_eq!(atlas.memory_stats().live_textures, 1);
        assert_eq!(atlas.memory_stats().image_bytes, 1024 * 1024 * 4);
        Ok(())
    }

    #[test]
    fn memory_stats_track_packed_dedicated_and_pending_uploads() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let small_key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let large_key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(2),
            frame_index: 0,
        });
        let small = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        let large = Size {
            width: DevicePixels(700),
            height: DevicePixels(300),
        };
        let small_bytes = 64 * 64 * 4;
        let large_bytes = 700 * 300 * 4;

        atlas.get_or_insert_with(small_key.clone(), &mut || {
            Ok(Some((small, Cow::Owned(vec![1u8; small_bytes]))))
        })?;
        atlas.get_or_insert_with(large_key.clone(), &mut || {
            Ok(Some((large, Cow::Owned(vec![2u8; large_bytes]))))
        })?;

        let stats = atlas.memory_stats();
        assert_eq!(stats.packed_bytes, 512 * 1024 * 4);
        assert_eq!(stats.dedicated_bytes, large_bytes);
        assert_eq!(stats.image_bytes, stats.total_bytes());
        assert_eq!(stats.pending_upload_bytes, small_bytes + large_bytes);
        assert_eq!(stats.live_textures, 2);
        assert_eq!(stats.peak_bytes, stats.total_bytes());
        assert!(atlas.changed_since_frame());

        atlas.before_frame();
        assert_eq!(atlas.memory_stats().pending_upload_bytes, 0);
        assert!(!atlas.changed_since_frame());

        atlas.remove(&small_key);
        atlas.remove(&large_key);
        let after = atlas.memory_stats();
        assert_eq!(after.packed_bytes, 0);
        assert_eq!(after.dedicated_bytes, 0);
        assert_eq!(after.image_bytes, 0);
        assert_eq!(after.live_textures, 0);
        assert_eq!(after.dropped_textures, 2);
        assert_eq!(after.peak_bytes, stats.packed_bytes + large_bytes);
        Ok(())
    }

    #[test]
    fn avatar_churn_10000_sprites_stays_bounded() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let sprite_size = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        let payload = vec![0x7Fu8; 64 * 64 * 4];
        let window_size = 100usize;
        let total_sprites = 10_000usize;
        let passes = 5usize;
        let mut live_keys = std::collections::VecDeque::with_capacity(window_size);
        let mut max_resident_image_bytes = 0usize;

        for pass in 0..passes {
            for i in 0..(total_sprites / passes) {
                let id = pass * (total_sprites / passes) + i;
                let key = AtlasKey::Image(RenderImageParams {
                    image_id: ImageId(id),
                    frame_index: 0,
                });
                atlas.get_or_insert_with(key.clone(), &mut || {
                    Ok(Some((sprite_size, Cow::Borrowed(&payload))))
                })?;
                live_keys.push_back(key);
                if live_keys.len() > window_size {
                    if let Some(old) = live_keys.pop_front() {
                        atlas.remove(&old);
                    }
                }
                if i % window_size == 0 {
                    atlas.before_frame();
                    let s = atlas.memory_stats();
                    if s.image_bytes > max_resident_image_bytes {
                        max_resident_image_bytes = s.image_bytes;
                    }
                }
            }
        }

        atlas.before_frame();
        while let Some(old) = live_keys.pop_front() {
            atlas.remove(&old);
        }

        let final_stats = atlas.memory_stats();
        assert!(
            max_resident_image_bytes <= 32 * 1024 * 1024,
            "resident image bytes exceeded 32 MiB: {max_resident_image_bytes}"
        );
        assert_eq!(final_stats.image_bytes, 0);
        assert_eq!(final_stats.packed_bytes, 0);
        assert_eq!(final_stats.dedicated_bytes, 0);
        assert_eq!(final_stats.pending_upload_bytes, 0);
        Ok(())
    }

    #[test]
    fn clear_resets_accounting_and_pending_upload_bytes() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(99),
            frame_index: 0,
        });
        let size = Size {
            width: DevicePixels(32),
            height: DevicePixels(32),
        };
        atlas.get_or_insert_with(key, &mut || {
            Ok(Some((size, Cow::Owned(vec![3u8; 32 * 32 * 4]))))
        })?;
        assert!(atlas.memory_stats().total_bytes() > 0);
        assert!(atlas.memory_stats().pending_upload_bytes > 0);

        atlas.clear();
        let stats = atlas.memory_stats();
        assert_eq!(stats.total_bytes(), 0);
        assert_eq!(stats.image_bytes, 0);
        assert_eq!(stats.pending_upload_bytes, 0);
        assert_eq!(stats.live_textures, 0);
        Ok(())
    }

    #[test]
    fn device_lost_resets_accounting_and_advances_generation() -> anyhow::Result<()> {
        let (instance, adapter, device, queue) = test_device(None)?;
        let context = WgpuContext::from_native_adapter_and_device(
            instance,
            adapter,
            device,
            queue,
            false,
            wgpu::TextureFormat::Bgra8Unorm,
        );
        let atlas = WgpuAtlas::from_context(&context);

        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(7),
            frame_index: 0,
        });
        let size = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        let first_tile = atlas
            .get_or_insert_with(key.clone(), &mut || {
                Ok(Some((size, Cow::Owned(vec![5u8; 64 * 64 * 4]))))
            })?
            .context("first tile should be allocated")?;
        let first_generation = atlas
            .get_texture_info(first_tile.texture_id)
            .context("first texture should exist")?
            .generation;

        atlas.handle_device_lost(&context);

        let after_loss = atlas.memory_stats();
        assert_eq!(after_loss.total_bytes(), 0);
        assert_eq!(after_loss.image_bytes, 0);
        assert_eq!(after_loss.pending_upload_bytes, 0);
        assert_eq!(after_loss.live_textures, 0);
        assert!(atlas.get_texture_info(first_tile.texture_id).is_none());

        let second_tile = atlas
            .get_or_insert_with(key, &mut || {
                Ok(Some((size, Cow::Owned(vec![6u8; 64 * 64 * 4]))))
            })?
            .context("reallocated tile should succeed")?;
        let second_generation = atlas
            .get_texture_info(second_tile.texture_id)
            .context("reallocated texture should exist")?
            .generation;
        assert_ne!(second_generation, first_generation);
        Ok(())
    }

    #[test]
    fn staged_uploads_are_submitted_past_the_limit() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let size = Size {
            width: DevicePixels(512),
            height: DevicePixels(512),
        };
        let bytes = vec![0u8; 512 * 512 * 4];

        // Twice the limit, with no frame in between.
        for image in 0..2 * MAX_STAGED_UPLOAD_BYTES / bytes.len() {
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image),
                frame_index: 0,
            });
            atlas
                .get_or_insert_with(key.clone(), &mut || Ok(Some((size, Cow::Borrowed(&bytes)))))?;
            atlas.remove(&key);
            assert!(atlas.memory_stats().pending_upload_bytes < MAX_STAGED_UPLOAD_BYTES);
        }
        Ok(())
    }

    #[test]
    fn textures_released_without_a_frame_stay_bounded() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let size = Size {
            width: DevicePixels(8),
            height: DevicePixels(8),
        };
        let bytes = [0u8; 8 * 8 * 4];

        // Each tile is alone in its page, so every removal releases 4 MiB.
        for image in 0..64 {
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image),
                frame_index: 0,
            });
            atlas
                .get_or_insert_with(key.clone(), &mut || Ok(Some((size, Cow::Borrowed(&bytes)))))?;
            atlas.remove(&key);
            assert!(atlas.state.borrow().backend.released_texture_bytes < MAX_STAGED_UPLOAD_BYTES);
        }
        Ok(())
    }

    #[test]
    fn non_image_pages_start_at_512_grow_to_1024_and_reset_after_eviction() -> anyhow::Result<()> {
        use gpui::{FontId, GlyphId, Pixels, RenderGlyphParams, RenderSvgParams, SharedString};

        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let subpixel_key = AtlasKey::Glyph(RenderGlyphParams {
            font_id: FontId(0),
            glyph_id: GlyphId(1),
            font_size: Pixels::from(14.0),
            subpixel_variant: Point::default(),
            scale_factor: 1.0,
            is_emoji: false,
            subpixel_rendering: true,
            dilation: 0,
        });
        let emoji_key = AtlasKey::Glyph(RenderGlyphParams {
            font_id: FontId(1),
            glyph_id: GlyphId(2),
            font_size: Pixels::from(18.0),
            subpixel_variant: Point::default(),
            scale_factor: 1.0,
            is_emoji: true,
            subpixel_rendering: false,
            dilation: 0,
        });
        let svg_key = |index: usize| {
            AtlasKey::Svg(RenderSvgParams {
                path: SharedString::from(format!("svg-{index}")),
                size: Size {
                    width: DevicePixels(256),
                    height: DevicePixels(256),
                },
            })
        };

        let subpixel_tile = atlas
            .get_or_insert_with(subpixel_key, &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(12),
                        height: DevicePixels(18),
                    },
                    Cow::Owned(vec![1u8; 12 * 18 * 4]),
                )))
            })?
            .context("subpixel tile")?;
        let emoji_tile = atlas
            .get_or_insert_with(emoji_key, &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(24),
                        height: DevicePixels(24),
                    },
                    Cow::Owned(vec![2u8; 24 * 24 * 4]),
                )))
            })?
            .context("emoji tile")?;
        let first_svg_tile = atlas
            .get_or_insert_with(svg_key(0), &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(256),
                        height: DevicePixels(256),
                    },
                    Cow::Owned(vec![3u8; 256 * 256]),
                )))
            })?
            .context("first svg tile")?;

        assert_eq!(atlas.texture_bytes(subpixel_tile.texture_id), 512 * 512 * 4);
        assert_eq!(atlas.texture_bytes(emoji_tile.texture_id), 512 * 512 * 4);
        assert_eq!(atlas.texture_bytes(first_svg_tile.texture_id), 512 * 512);
        assert_eq!(
            atlas.memory_stats().packed_bytes,
            512 * 512 * 4 + 512 * 512 * 4 + 512 * 512
        );

        let image_key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let image_tile = atlas
            .get_or_insert_with(image_key, &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(64),
                        height: DevicePixels(64),
                    },
                    Cow::Owned(vec![4u8; 64 * 64 * 4]),
                )))
            })?
            .context("image tile")?;
        assert_ne!(image_tile.texture_id, emoji_tile.texture_id);
        assert_eq!(atlas.texture_bytes(image_tile.texture_id), 512 * 1024 * 4);

        for index in 1..4 {
            let tile = atlas
                .get_or_insert_with(svg_key(index), &mut || {
                    Ok(Some((
                        Size {
                            width: DevicePixels(256),
                            height: DevicePixels(256),
                        },
                        Cow::Owned(vec![3u8; 256 * 256]),
                    )))
                })?
                .context("packed 512 page svg tile")?;
            assert_eq!(tile.texture_id, first_svg_tile.texture_id);
        }

        let grown_svg_tile = atlas
            .get_or_insert_with(svg_key(4), &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(256),
                        height: DevicePixels(256),
                    },
                    Cow::Owned(vec![3u8; 256 * 256]),
                )))
            })?
            .context("second monochrome page svg tile")?;
        assert_ne!(grown_svg_tile.texture_id, first_svg_tile.texture_id);
        assert_eq!(atlas.texture_bytes(grown_svg_tile.texture_id), 1024 * 1024);

        atlas.remove_where(&mut |key| matches!(key, AtlasKey::Svg(_)));
        assert_eq!(atlas.texture_bytes(first_svg_tile.texture_id), 0);
        assert_eq!(atlas.texture_bytes(grown_svg_tile.texture_id), 0);

        let reset_svg_tile = atlas
            .get_or_insert_with(svg_key(99), &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(24),
                        height: DevicePixels(24),
                    },
                    Cow::Owned(vec![5u8; 24 * 24]),
                )))
            })?
            .context("reset svg tile")?;
        assert_eq!(atlas.texture_bytes(reset_svg_tile.texture_id), 512 * 512);
        Ok(())
    }
}
