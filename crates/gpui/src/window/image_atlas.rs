use super::frame_records::FrameRecords;
use crate::{
    AtlasKey, AtlasTextureId, AtlasTextureKind, AtlasTile, DevicePixels, ImageId, ParsedSvg,
    PlatformAtlas, RenderImage, RenderImageParams, Size, Window,
};
use anyhow::Result;
use gpui_util::{
    ResultExt,
    collections::{FxHashMap, FxHashSet},
};
use std::{
    borrow::Cow,
    collections::hash_map::Entry,
    sync::{Arc, Weak},
};

pub(super) const MAX_INACTIVE_IMAGE_ATLAS_BYTES: usize = 64 * 1024 * 1024;

/// Unused glyphs and SVGs stay in the atlas until at least this many bytes are added.
pub(super) const MIN_SPRITE_EVICTION_BYTES: usize = 8 * 1024 * 1024;

/// Identifies an image tile in [`WindowImageAtlasCache`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum ImageTileKey {
    Frame(RenderImageParams),
    Svg(SvgRasterKey),
}

impl ImageTileKey {
    #[cfg(test)]
    pub(super) fn frame_id(self) -> (ImageId, usize) {
        match self {
            Self::Frame(params) => (params.image_id, params.frame_index),
            Self::Svg(key) => (key.image_id, 0),
        }
    }

    fn image_id(self) -> ImageId {
        match self {
            Self::Frame(params) => params.image_id,
            Self::Svg(key) => key.image_id,
        }
    }
}

/// An SVG image rasterized at the size it is painted at.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct SvgRasterKey {
    image_id: ImageId,
    size: Size<DevicePixels>,
}

struct ResidentImageTile {
    /// Where the tile is stored in the sprite atlas.
    params: RenderImageParams,
    texture_id: AtlasTextureId,
    bytes: usize,
    last_used_frame: u64,
    drop_requested: bool,
    animation_over_budget: bool,
}

#[derive(Default)]
struct InactiveTextureGroup {
    has_active: bool,
    has_inactive: bool,
    max_last_used_frame: u64,
    bytes: usize,
    eviction_index: Option<usize>,
}

struct ImageOwner {
    id: ImageId,
    image: Weak<RenderImage>,
    tiles: usize,
}

#[derive(Default)]
struct ImageOwners {
    indices: FxHashMap<ImageId, usize>,
    entries: Vec<ImageOwner>,
    checked_generation: usize,
}

impl ImageOwners {
    fn add_tile(&mut self, data: &Arc<RenderImage>) {
        let index = self.indices.entry(data.id).or_insert_with(|| {
            let index = self.entries.len();
            self.entries.push(ImageOwner {
                id: data.id,
                image: Arc::downgrade(data),
                tiles: 0,
            });
            index
        });
        self.entries[*index].tiles += 1;
    }

    fn remove_tile(&mut self, key: ImageTileKey) {
        let id = key.image_id();
        let index = self.indices[&id];
        let owner = &mut self.entries[index];
        owner.tiles -= 1;
        if owner.tiles == 0 {
            self.indices.remove(&id);
            self.entries.swap_remove(index);
            if let Some(moved) = self.entries.get(index) {
                self.indices.insert(moved.id, index);
            }
        }
    }

    fn is_dropped(&self, key: ImageTileKey) -> bool {
        self.entries[self.indices[&key.image_id()]]
            .image
            .strong_count()
            == 0
    }

    fn any_dropped(&mut self) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        let generation = RenderImage::drop_generation();
        if self.checked_generation == generation {
            return false;
        }
        if self
            .entries
            .iter()
            .any(|entry| entry.image.strong_count() == 0)
        {
            // A paint record may still pin the tile. Retry even without another drop.
            return true;
        }
        self.checked_generation = generation;
        false
    }
}

pub(super) struct WindowImageAtlasCache {
    frame_counter: u64,
    max_inactive_bytes: usize,
    resident_tiles: FxHashMap<ImageTileKey, ResidentImageTile>,
    owners: ImageOwners,
}

impl WindowImageAtlasCache {
    pub(super) fn new(max_inactive_bytes: usize) -> Self {
        Self {
            frame_counter: 0,
            max_inactive_bytes,
            resident_tiles: FxHashMap::default(),
            owners: ImageOwners::default(),
        }
    }

    fn record_tile(
        &mut self,
        data: &Arc<RenderImage>,
        key: ImageTileKey,
        params: RenderImageParams,
        sprite_atlas: &dyn PlatformAtlas,
        tile: AtlasTile,
    ) {
        let size = tile.bounds.size;
        let tile_bytes = (size.width.0.max(0) as usize)
            .saturating_mul(size.height.0.max(0) as usize)
            .saturating_mul(4);
        let bytes = if size.width.0 > 512 || size.height.0 > 512 {
            sprite_atlas.texture_bytes(tile.texture_id).max(tile_bytes)
        } else {
            tile_bytes
        };
        let frame_count = data.frame_count();
        let entry = self.resident_tiles.entry(key);
        let drop_requested = match &entry {
            Entry::Occupied(entry) => entry.get().drop_requested,
            Entry::Vacant(_) => {
                self.owners.add_tile(data);
                false
            }
        };
        entry.insert_entry(ResidentImageTile {
            params,
            texture_id: tile.texture_id,
            bytes,
            last_used_frame: self.frame_counter,
            drop_requested,
            animation_over_budget: frame_count > 1
                && bytes.saturating_mul(frame_count) > self.max_inactive_bytes,
        });
    }

    fn svg_tile(
        &mut self,
        key: SvgRasterKey,
        sprite_atlas: &dyn PlatformAtlas,
    ) -> Option<(ImageTileKey, RenderImageParams, AtlasTile)> {
        let key = ImageTileKey::Svg(key);
        let params = self.resident_tiles.get(&key)?.params;
        let tile = sprite_atlas
            .get_or_insert_with(AtlasKey::from(params), &mut || Ok(None))
            .log_err()
            .flatten();
        if tile.is_none() {
            self.remove_tile(key);
        }
        Some((key, params, tile?))
    }

    fn request_drop(
        &mut self,
        data: &RenderImage,
        sprite_atlas: &dyn PlatformAtlas,
        rendered_painted: &[ImageTileKey],
        records: &FrameRecords,
    ) {
        for frame_index in 0..data.frame_count() {
            let params = RenderImageParams {
                image_id: data.id,
                frame_index,
            };
            let key = ImageTileKey::Frame(params);
            if rendered_painted.contains(&key) || records.contains_painted_image(key) {
                if let Some(tile) = self.resident_tiles.get_mut(&key) {
                    tile.drop_requested = true;
                }
            } else {
                self.remove_tile(key);
                sprite_atlas.remove(&AtlasKey::from(params));
            }
        }
        if data.svg.is_some() {
            self.retain_tiles(sprite_atlas, |key, tile, _| {
                if !matches!(key, ImageTileKey::Svg(key) if key.image_id == data.id) {
                    return true;
                }
                if rendered_painted.contains(key) || records.contains_painted_image(*key) {
                    tile.drop_requested = true;
                    return true;
                }
                false
            });
        }
    }

    pub(super) fn finish_frame(
        &mut self,
        sprite_atlas: &dyn PlatformAtlas,
        rendered_painted: &[ImageTileKey],
    ) {
        self.frame_counter = self.frame_counter.wrapping_add(1);
        if self.resident_tiles.is_empty() {
            return;
        }
        let current_frame = self.frame_counter;

        for key in rendered_painted {
            if let Some(tile) = self.resident_tiles.get_mut(key) {
                tile.last_used_frame = current_frame;
            }
        }

        let mut has_inactive = false;
        self.retain_tiles(sprite_atlas, |key, tile, owners| {
            if tile.last_used_frame == current_frame {
                return true;
            }
            if tile.drop_requested || tile.animation_over_budget || owners.is_dropped(*key) {
                return false;
            }
            has_inactive = true;
            true
        });

        if !has_inactive {
            return;
        }
        let mut texture_groups = FxHashMap::<AtlasTextureId, InactiveTextureGroup>::default();
        for tile in self.resident_tiles.values() {
            let group = texture_groups.entry(tile.texture_id).or_default();
            if tile.last_used_frame == current_frame {
                group.has_active = true;
            } else {
                group.has_inactive = true;
                group.max_last_used_frame = group.max_last_used_frame.max(tile.last_used_frame);
                group.bytes = group.bytes.saturating_add(tile.bytes);
            }
        }

        let mut total_inactive_bytes = 0usize;
        for (&texture_id, group) in &mut texture_groups {
            if !group.has_active {
                let bytes = sprite_atlas.texture_bytes(texture_id);
                if bytes != 0 {
                    group.bytes = bytes;
                }
            }
            total_inactive_bytes = total_inactive_bytes.saturating_add(group.bytes);
        }
        if total_inactive_bytes <= self.max_inactive_bytes {
            return;
        }

        let mut evictions = texture_groups
            .iter()
            .filter(|(_, group)| group.has_inactive)
            .map(|(&id, group)| (group.max_last_used_frame, id, Vec::new()))
            .collect::<Vec<_>>();
        evictions.sort_unstable_by_key(|(frame, _, _)| *frame);
        for (index, (_, id, _)) in evictions.iter().enumerate() {
            if total_inactive_bytes <= self.max_inactive_bytes {
                break;
            }
            let group = texture_groups.get_mut(id).expect("group from this frame");
            group.eviction_index = Some(index);
            total_inactive_bytes = total_inactive_bytes.saturating_sub(group.bytes);
        }
        for (&key, tile) in &self.resident_tiles {
            if tile.last_used_frame != current_frame
                && let Some(index) = texture_groups[&tile.texture_id].eviction_index
            {
                evictions[index].2.push(key);
            }
        }
        for key in evictions.into_iter().flat_map(|(_, _, keys)| keys) {
            if let Some(tile) = self.remove_tile(key) {
                sprite_atlas.remove(&AtlasKey::from(tile.params));
            }
        }
    }

    fn reap_dropped_images(
        &mut self,
        sprite_atlas: &dyn PlatformAtlas,
        rendered_painted: &[ImageTileKey],
        records: &FrameRecords,
    ) {
        if !self.owners.any_dropped() {
            return;
        }
        self.retain_tiles(sprite_atlas, |key, _, owners| {
            !owners.is_dropped(*key)
                || rendered_painted.contains(key)
                || records.contains_painted_image(*key)
        });
    }

    fn remove_tile(&mut self, key: ImageTileKey) -> Option<ResidentImageTile> {
        let tile = self.resident_tiles.remove(&key)?;
        self.owners.remove_tile(key);
        Some(tile)
    }

    fn retain_tiles(
        &mut self,
        sprite_atlas: &dyn PlatformAtlas,
        mut keep: impl FnMut(&ImageTileKey, &mut ResidentImageTile, &ImageOwners) -> bool,
    ) {
        self.resident_tiles.retain(|key, tile| {
            if keep(key, tile, &self.owners) {
                return true;
            }
            self.owners.remove_tile(*key);
            sprite_atlas.remove(&AtlasKey::from(tile.params));
            false
        });
    }
}

/// Shrinks straight-alpha BGRA `pixels` so that neither side is longer than `max_dimension`.
///
/// Each output pixel is the average of the source pixels it covers, weighted by their alpha.
fn shrink_to_fit(
    size: Size<DevicePixels>,
    pixels: &[u8],
    max_dimension: DevicePixels,
) -> (Size<DevicePixels>, Cow<'_, [u8]>) {
    let longest = size.width.max(size.height);
    if longest <= max_dimension || max_dimension.0 <= 0 {
        return (size, Cow::Borrowed(pixels));
    }
    let shrunk = size.map(|side| {
        let side = i64::from(side.0) * i64::from(max_dimension.0) / i64::from(longest.0);
        DevicePixels(side.max(1) as i32)
    });
    let covered = |index: i32, source: DevicePixels, output: DevicePixels| {
        let edge =
            |index: i32| (i64::from(index) * i64::from(source.0) / i64::from(output.0)) as usize;
        edge(index)..edge(index + 1)
    };

    let row_len = size.width.0 as usize;
    let (pixels, _) = pixels.as_chunks::<4>();
    let mut output = Vec::with_capacity(shrunk.width.0 as usize * shrunk.height.0 as usize * 4);
    for y in 0..shrunk.height.0 {
        let rows = covered(y, size.height, shrunk.height);
        for x in 0..shrunk.width.0 {
            let columns = covered(x, size.width, shrunk.width);
            let mut color_sum = [0u64; 3];
            let mut alpha_sum = 0u64;
            for row in rows.clone() {
                let row = &pixels[row * row_len..][..row_len];
                for [blue, green, red, alpha] in &row[columns.clone()] {
                    let alpha = u64::from(*alpha);
                    alpha_sum += alpha;
                    for (sum, channel) in color_sum.iter_mut().zip([blue, green, red]) {
                        *sum += u64::from(*channel) * alpha;
                    }
                }
            }
            let count = (rows.len() * columns.len()) as u64;
            let weight = alpha_sum.max(1);
            output.extend(color_sum.map(|sum| ((sum + weight / 2) / weight) as u8));
            output.push(((alpha_sum + count / 2) / count) as u8);
        }
    }
    (shrunk, Cow::Owned(output))
}

impl Window {
    pub(super) fn image_tile_for_paint(
        &mut self,
        image: &Arc<RenderImage>,
        frame_index: usize,
        svg_size: Option<Size<DevicePixels>>,
    ) -> Result<Option<AtlasTile>> {
        let raster = svg_size.and_then(|size| self.svg_raster(image, size));
        let (key, params, tile) = match raster {
            Some(raster) => raster,
            None => {
                let params = RenderImageParams {
                    image_id: image.id,
                    frame_index,
                };
                let max_dimension = self.sprite_atlas.max_texture_dimension();
                let tile = self
                    .sprite_atlas
                    .get_or_insert_with(params.into(), &mut || {
                        let bytes = image
                            .as_bytes(frame_index)
                            .expect("It's the caller's job to pass a valid frame index");
                        let size = image.size(frame_index);
                        Ok(Some(shrink_to_fit(size, bytes, max_dimension)))
                    })?;
                let Some(tile) = tile else {
                    return Ok(None);
                };
                (ImageTileKey::Frame(params), params, tile)
            }
        };
        if tile.bounds.is_empty() {
            return Ok(None);
        }
        self.rendered_frame.records.push_painted_image(key);
        self.image_atlas_cache
            .record_tile(image, key, params, self.sprite_atlas.as_ref(), tile);
        Ok(Some(tile))
    }

    fn svg_raster(
        &mut self,
        image: &Arc<RenderImage>,
        size: Size<DevicePixels>,
    ) -> Option<(ImageTileKey, RenderImageParams, AtlasTile)> {
        let sprite_atlas = self.sprite_atlas.as_ref();
        let cache = &mut self.image_atlas_cache;
        let key = SvgRasterKey {
            image_id: image.id,
            size: ParsedSvg::paint_raster_size(size, sprite_atlas.max_texture_dimension()),
        };
        if let Some(raster) = cache.svg_tile(key, sprite_atlas) {
            return Some(raster);
        }
        let svg = image.svg.as_ref()?;
        let (size, bytes) = svg.rasterize_for_paint(key.size).log_err()?;
        let params = RenderImageParams {
            image_id: ImageId::next(),
            frame_index: 0,
        };
        let tile = sprite_atlas
            .get_or_insert_with(AtlasKey::from(params), &mut || {
                Ok(Some((size, Cow::Borrowed(&bytes))))
            })
            .log_err()
            .flatten()?;
        Some((ImageTileKey::Svg(key), params, tile))
    }

    /// Evicts glyphs and SVGs that the current frame doesn't show, once enough were added since
    /// the last time. Text and icons that change size add new tiles for every size.
    pub(super) fn evict_unused_sprites(&mut self) {
        if self.glyph_cache.added_tile_bytes <= self.glyph_cache.max_added_tile_bytes {
            return;
        }
        // Views that are reused in later frames keep the tiles they were painted with.
        let painted = self.rendered_frame.records.painted_tiles();
        let is_painted = |tile: AtlasTile| painted.contains(&(tile.texture_id, tile.tile_id));

        let mut unused = FxHashSet::default();
        self.sprite_atlas.remove_where(&mut |key| {
            if !matches!(key, AtlasKey::Image(_)) {
                unused.insert(key.clone());
            }
            false
        });
        let mut painted_bytes = 0;
        unused.retain(|key| {
            let tile = self
                .sprite_atlas
                .get_or_insert_with(key.clone(), &mut || Ok(None))
                .log_err()
                .flatten();
            let Some(tile) = tile.filter(|tile| is_painted(*tile)) else {
                return true;
            };
            let bytes_per_pixel = match key.texture_kind() {
                AtlasTextureKind::Monochrome => 1,
                AtlasTextureKind::Polychrome | AtlasTextureKind::Subpixel => 4,
            };
            let size = tile.bounds.size;
            painted_bytes += size.width.0 as usize * size.height.0 as usize * bytes_per_pixel;
            false
        });

        // The flag also reports a cleared atlas, whose tiles the glyph cache must forget.
        if self.sprite_atlas.take_glyphs_invalidated() {
            self.glyph_cache.clear();
        }
        self.sprite_atlas
            .remove_where(&mut |key| unused.contains(key));
        self.sprite_atlas.take_glyphs_invalidated();
        self.glyph_cache
            .entries
            .retain(|_, glyph| glyph.tile.is_some_and(is_painted));
        self.glyph_cache.added_tile_bytes = 0;
        // Allow for as much as is in use, so that a large frame doesn't evict every time.
        self.glyph_cache.max_added_tile_bytes = painted_bytes.max(MIN_SPRITE_EVICTION_BYTES);
    }

    /// Removes an image from the sprite atlas.
    pub fn drop_image(&mut self, data: Arc<RenderImage>) -> Result<()> {
        self.image_atlas_cache.request_drop(
            &data,
            self.sprite_atlas.as_ref(),
            &self.rendered_frame.painted_images,
            &self.rendered_frame.records,
        );

        Ok(())
    }

    pub(crate) fn reap_dropped_images(&mut self) {
        self.image_atlas_cache.reap_dropped_images(
            self.sprite_atlas.as_ref(),
            &self.rendered_frame.painted_images,
            &self.rendered_frame.records,
        );
    }

    #[cfg(test)]
    pub(crate) fn set_max_inactive_image_atlas_bytes(&mut self, max_bytes: usize) {
        self.image_atlas_cache.max_inactive_bytes = max_bytes;
    }

    #[cfg(test)]
    pub(crate) fn has_atlas_key(&self, key: &AtlasKey) -> bool {
        self.sprite_atlas.contains(key)
    }

    #[cfg(any(test, feature = "test-support"))]
    #[expect(missing_docs)]
    pub fn has_image_frame_atlas_entry(&self, image_id: ImageId, frame_index: usize) -> bool {
        let contains = |params: RenderImageParams| self.sprite_atlas.contains(&params.into());
        contains(RenderImageParams {
            image_id,
            frame_index,
        }) || frame_index == 0
            && self
                .image_atlas_cache
                .resident_tiles
                .iter()
                .any(|(key, tile)| {
                    matches!(key, ImageTileKey::Svg(key) if key.image_id == image_id)
                        && contains(tile.params)
                })
    }

    /// Returns whether every frame of an image is present in the sprite atlas.
    #[cfg(any(test, feature = "test-support"))]
    pub fn has_image_atlas_entry(&self, data: &RenderImage) -> bool {
        data.frame_count() > 0
            && (0..data.frame_count()).all(|frame| self.has_image_frame_atlas_entry(data.id, frame))
    }
}

#[cfg(test)]
mod tests {
    use crate::window::tests::PaintTestView;
    use crate::{
        AppContext as _, AtlasKey, Bounds, ContentMask, Context, Corners, DevicePixels, Entity,
        FontId, GlyphId, IntoElement, ParentElement, Pixels, PlatformAtlas as _, Point, Render,
        RenderGlyphParams, RenderImage, RenderSvgParams, ScaledPixels, SharedString, Styled,
        TestAppContext, Window, canvas, div, point, prelude::FluentBuilder as _, px, size,
    };
    use std::{
        borrow::Cow,
        cell::{Cell, RefCell},
        rc::Rc,
        sync::Arc,
    };

    #[gpui::test]
    fn image_crop_skips_empty_source_tile(cx: &mut TestAppContext) {
        let image = make_test_render_image(1, 4, 4);
        let (_, cx) = cx.add_window_view(|window, _| {
            let params = crate::RenderImageParams {
                image_id: image.id,
                frame_index: 0,
            };
            let tile = window
                .sprite_atlas
                .get_or_insert_with(AtlasKey::from(params), &mut || {
                    Ok(Some((
                        size(DevicePixels(0), DevicePixels(4)),
                        Cow::Borrowed(&[]),
                    )))
                })
                .unwrap()
                .expect("headless atlas should return a tile");
            assert!(tile.bounds.is_empty());
            AtlasTestView {
                image: Some(image),
                frame_index: Rc::new(Cell::new(0)),
                cached_child: None,
            }
        });

        cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            assert!(window.rendered_frame.scene.polychrome_sprites.is_empty());
        });
    }

    #[gpui::test]
    fn test_large_animated_image_evicts_inactive_frames(cx: &mut TestAppContext) {
        let animation = make_test_render_image(3, 16, 16);
        let animation_id = animation.id;
        let active_frame = Rc::new(Cell::new(0usize));

        let (view, cx) = cx.add_window_view(|window, _| {
            window.set_max_inactive_image_atlas_bytes(2048);
            AtlasTestView {
                image: Some(animation.clone()),
                frame_index: active_frame.clone(),
                cached_child: None,
            }
        });

        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 0)));
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 1)));

        active_frame.set(1);
        view.update(cx, |_, cx| cx.notify());
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 0)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 1)));

        active_frame.set(2);
        view.update(cx, |_, cx| cx.notify());
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 0)));
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 1)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 2)));
    }

    #[gpui::test]
    fn test_small_animated_image_retains_frames_within_budget(cx: &mut TestAppContext) {
        let animation = make_test_render_image(3, 4, 4);
        let animation_id = animation.id;
        let active_frame = Rc::new(Cell::new(0usize));

        let (view, cx) = cx.add_window_view(|window, _| {
            window.set_max_inactive_image_atlas_bytes(4096);
            AtlasTestView {
                image: Some(animation.clone()),
                frame_index: active_frame.clone(),
                cached_child: None,
            }
        });

        for frame_index in 0..3 {
            active_frame.set(frame_index);
            view.update(cx, |_, cx| cx.notify());
            cx.update(|window, cx| window.draw(cx).clear(cx));
        }

        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 0)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 1)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(animation_id, 2)));
        assert_eq!(Arc::weak_count(&animation), 1);
        cx.update(|window, _| window.drop_image(animation.clone()).unwrap());
        assert_eq!(Arc::weak_count(&animation), 1);
        view.update(cx, |view, cx| {
            view.image = None;
            cx.notify();
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert_eq!(Arc::weak_count(&animation), 0);
    }

    #[gpui::test]
    fn test_inactive_static_images_evict_lru_above_budget(cx: &mut TestAppContext) {
        let image_a = make_test_render_image(1, 16, 16);
        let image_b = make_test_render_image(1, 16, 16);
        let image_c = make_test_render_image(1, 16, 16);
        let frame_index = Rc::new(Cell::new(0usize));

        let (view, cx) = cx.add_window_view(|window, _| {
            window.set_max_inactive_image_atlas_bytes(1024);
            AtlasTestView {
                image: Some(image_a.clone()),
                frame_index: frame_index.clone(),
                cached_child: None,
            }
        });

        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_a.id, 0)));

        view.update(cx, |view, cx| {
            view.image = Some(image_b.clone());
            cx.notify();
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_a.id, 0)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_b.id, 0)));

        view.update(cx, |view, cx| {
            view.image = Some(image_c.clone());
            cx.notify();
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(image_a.id, 0)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_b.id, 0)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_c.id, 0)));
        assert_eq!(Arc::weak_count(&image_a), 0);

        view.update(cx, |view, cx| {
            view.image = None;
            cx.notify();
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        let id = image_c.id;
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(id, 0)));
        drop(image_c);
        cx.update(|_, _| {});
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(id, 0)));
    }

    #[gpui::test]
    fn test_fully_clipped_images_skip_atlas_and_paint_recording(cx: &mut TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| {
            PaintTestView(Rc::new(|window| {
                let mask = ContentMask {
                    bounds: Bounds::new(point(px(0.), px(0.)), size(px(16.), px(16.))),
                };
                window.with_content_mask(Some(mask), |window| {
                    for (left, visible) in [(12., true), (16., false), (20., false)] {
                        let image = make_test_render_image(1, 8, 8);
                        let image_id = image.id;
                        let bounds = Bounds::new(point(px(left), px(0.)), size(px(8.), px(8.)));
                        let mut painted_buf = Vec::new();
                        window
                            .rendered_frame
                            .records
                            .collect_painted_images(&mut painted_buf);
                        let painted_images = painted_buf.len();
                        let sprites = window.rendered_frame.scene.polychrome_sprites.len();

                        window
                            .paint_image(bounds, bounds, Corners::default(), image, 0, false)
                            .unwrap();

                        window
                            .rendered_frame
                            .records
                            .collect_painted_images(&mut painted_buf);
                        assert_eq!(
                            window.has_image_frame_atlas_entry(image_id, 0),
                            visible,
                            "atlas entry at x={left}"
                        );
                        assert_eq!(
                            painted_buf.len() - painted_images,
                            usize::from(visible),
                            "paint record at x={left}"
                        );
                        assert_eq!(
                            window.rendered_frame.scene.polychrome_sprites.len() - sprites,
                            usize::from(visible),
                            "sprite at x={left}"
                        );
                    }
                });
            }))
        });

        cx.update(|window, cx| window.draw(cx).clear(cx));
    }

    #[gpui::test]
    fn test_dropping_last_render_image_arc_reaps_atlas_entry(cx: &mut TestAppContext) {
        let image = make_test_render_image(1, 8, 8);
        let image_id = image.id;
        let frame_index = Rc::new(Cell::new(0usize));

        let (view, cx) = cx.add_window_view(|_, _| AtlasTestView {
            image: Some(image.clone()),
            frame_index: frame_index.clone(),
            cached_child: None,
        });

        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));

        view.update(cx, |view, cx| {
            view.image = None;
            cx.notify();
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));

        drop(image);
        cx.update(|_, _| {});
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));
    }

    #[gpui::test]
    fn test_drop_image_survives_repaint_until_inactive(cx: &mut TestAppContext) {
        let image = make_test_render_image(1, 8, 8);
        let (view, cx) = cx.add_window_view(|_, _| AtlasTestView {
            image: Some(image.clone()),
            frame_index: Default::default(),
            cached_child: None,
        });

        cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            window.drop_image(image.clone()).unwrap();
            assert!(window.has_image_atlas_entry(&image));

            window.refresh();
            window.draw(cx).clear(cx);
            assert!(window.has_image_atlas_entry(&image));
        });

        view.update(cx, |view, cx| {
            view.image = None;
            cx.notify();
        });
        cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            assert!(!window.has_image_atlas_entry(&image));
        });
        assert_eq!(Arc::weak_count(&image), 0);
    }

    #[gpui::test]
    fn test_app_drop_image_with_none_reaches_current_window_and_respects_cached_paint(
        cx: &mut TestAppContext,
    ) {
        let image = make_test_render_image(1, 8, 8);
        let image_id = image.id;
        let frame_index = Rc::new(Cell::new(0usize));
        let child_render_count = Rc::new(Cell::new(0usize));

        let (view, cx) = cx.add_window_view(|_, cx| {
            let cached_child = cx.new(|_| CachedImageChild {
                image: Some(image.clone()),
                render_count: child_render_count.clone(),
            });
            AtlasTestView {
                image: None,
                frame_index: frame_index.clone(),
                cached_child: Some(cached_child),
            }
        });

        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert_eq!(child_render_count.get(), 1);
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));

        cx.update(|_, cx| cx.drop_image(image.clone(), None));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));

        view.update(cx, |_, cx| cx.notify());
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert_eq!(child_render_count.get(), 1);
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));

        view.update(cx, |view, cx| {
            view.cached_child = None;
            cx.notify();
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
        assert!(!cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));
        drop(image);
    }

    #[gpui::test]
    fn test_scale_factor_change_evicts_stale_glyphs_and_svgs(cx: &mut TestAppContext) {
        let image = make_test_render_image(1, 8, 8);
        let image_id = image.id;
        let frame_index = Rc::new(Cell::new(0usize));

        let (_view, cx) = cx.add_window_view(|_, _| AtlasTestView {
            image: Some(image.clone()),
            frame_index: frame_index.clone(),
            cached_child: None,
        });

        let initial_scale = cx.update(|window, _| window.scale_factor());
        let stale_glyph = AtlasKey::Glyph(RenderGlyphParams {
            font_id: FontId(0),
            glyph_id: GlyphId(1),
            font_size: px(14.),
            subpixel_variant: Point::default(),
            scale_factor: initial_scale,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        });
        let stale_svg = AtlasKey::Svg(RenderSvgParams {
            path: SharedString::from("icons/test.svg"),
            size: size(DevicePixels(32), DevicePixels(32)),
        });

        cx.update(|window, cx| {
            window
                .sprite_atlas
                .get_or_insert_with(stale_glyph.clone(), &mut || {
                    Ok(Some((
                        size(DevicePixels(8), DevicePixels(8)),
                        Cow::Owned(vec![255; 64]),
                    )))
                })
                .unwrap();
            window
                .sprite_atlas
                .get_or_insert_with(stale_svg.clone(), &mut || {
                    Ok(Some((
                        size(DevicePixels(32), DevicePixels(32)),
                        Cow::Owned(vec![255; 32 * 32]),
                    )))
                })
                .unwrap();
            window.draw(cx).clear(cx);
        });

        assert!(cx.update(|window, _| window.has_atlas_key(&stale_glyph)));
        assert!(cx.update(|window, _| window.has_atlas_key(&stale_svg)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));

        cx.update(|window, cx| {
            window.set_scale_factor(initial_scale + 1.0);
            window.draw(cx).clear(cx);
        });

        assert!(!cx.update(|window, _| window.has_atlas_key(&stale_glyph)));
        assert!(!cx.update(|window, _| window.has_atlas_key(&stale_svg)));
        assert!(cx.update(|window, _| window.has_image_frame_atlas_entry(image_id, 0)));
    }

    /// Paints an icon and a glyph at the size in `extent`, in black, and a cached child in white.
    struct SizedSprites {
        extent: Rc<Cell<f32>>,
        child: Option<Entity<SizedSprites>>,
    }

    impl Render for SizedSprites {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let extent = self.extent.get();
            let color = if self.child.is_some() {
                crate::black()
            } else {
                crate::white()
            };
            let sprites = canvas(
                |_, _, _| {},
                move |_, _, window, cx| {
                    let icon = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 8 8"><path d="M0 0h8v8H0z"/></svg>"#;
                    window
                        .paint_svg(
                            Bounds::new(Point::default(), size(px(extent), px(extent))),
                            "icon.svg".into(),
                            Some(icon),
                            crate::TransformationMatrix::unit(),
                            color,
                            cx,
                        )
                        .unwrap();
                    let origin = point(px(20.), px(20.));
                    window
                        .paint_glyph(origin, FontId(1), GlyphId(1), px(extent), color)
                        .unwrap();
                },
            )
            .size_full();
            let style = crate::StyleRefinement::default().absolute().size_full();
            div()
                .size_full()
                .child(sprites)
                .children(self.child.clone().map(|child| child.cached(style)))
        }
    }

    #[gpui::test]
    fn sprites_of_past_sizes_leave_the_atlas(cx: &mut TestAppContext) {
        let text_system = crate::text_system::font_resolution_tests::CountingTextSystem::new(1);
        let mut test_cx = TestAppContext::build_with_text_system(
            cx.dispatcher.clone(),
            None,
            Arc::new(text_system),
        );
        let extent = Rc::new(Cell::new(0.));
        let (view, cx) = test_cx.add_window_view(|_, cx| SizedSprites {
            extent: extent.clone(),
            child: Some(cx.new(|_| SizedSprites {
                extent: Rc::new(Cell::new(16.)),
                child: None,
            })),
        });

        let mut child_tiles = None;
        let mut most_sprites = 0;
        for frame in 0..60 {
            // Every fourth frame returns to the first size, whose sprites may be gone by then.
            let step = if frame % 4 == 3 { 0 } else { frame };
            extent.set(200. + step as f32);
            view.update(cx, |_, cx| cx.notify());
            cx.update(|window, cx| {
                window.draw(cx).clear(cx);
                let mut keys = Vec::new();
                window.sprite_atlas.remove_where(&mut |key| {
                    keys.push(key.clone());
                    false
                });
                most_sprites = most_sprites.max(keys.len());
                let tiles: Vec<_> = keys
                    .into_iter()
                    .filter_map(|key| {
                        window
                            .sprite_atlas
                            .get_or_insert_with(key, &mut || Ok(None))
                            .unwrap()
                    })
                    .collect();
                let painted = &window.rendered_frame.scene.monochrome_sprites;
                assert_eq!(painted.len(), 4);
                assert!(painted.iter().all(|sprite| tiles.contains(&sprite.tile)));
                let child: Vec<_> = painted
                    .iter()
                    .filter(|sprite| sprite.color == crate::white())
                    .map(|sprite| sprite.tile)
                    .collect();
                assert_eq!(child.len(), 2);
                assert_eq!(*child_tiles.get_or_insert(child.clone()), child);
            });
        }
        assert!(
            most_sprites < 60,
            "{most_sprites} sprites stayed in the atlas"
        );
        test_cx.quit();
    }

    fn test_svg_image(cx: &TestAppContext) -> Arc<RenderImage> {
        cx.read(crate::App::svg_renderer)
            .render_single_frame(
                br#"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"/>"#,
                1.0,
            )
            .unwrap()
    }

    struct CroppedSvg {
        image: Arc<RenderImage>,
        clip: Bounds<Pixels>,
        full: Bounds<Pixels>,
    }

    impl Render for CroppedSvg {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let Self { image, clip, full } = self;
            let (image, clip, full) = (image.clone(), *clip, *full);
            canvas(
                |_, _, _| (),
                move |_, _, window, _| {
                    window
                        .paint_image(clip, full, Corners::default(), image, 0, false)
                        .unwrap();
                },
            )
            .size_full()
        }
    }

    #[gpui::test]
    fn exact_svg_crop_stays_inside_the_fractional_image_edge(cx: &mut TestAppContext) {
        let image = test_svg_image(cx);
        let window = cx.add_empty_window();
        window.simulate_scale_factor_change(1.25);
        let full = Bounds::new(Point::default(), size(px(10.8), px(8.)));
        let view = window.update(|window, cx| {
            window.replace_root(cx, |_, _| CroppedSvg {
                image,
                clip: full,
                full,
            })
        });
        window.run_until_parked();
        window.update(|window, cx| {
            let tile = window.rendered_frame.scene.polychrome_sprites[0].tile;
            assert_eq!(tile.bounds.size, size(DevicePixels(13), DevicePixels(10)));
            view.update(cx, |view, _| {
                view.clip = Bounds::new(point(px(2.1), px(0.)), size(px(20.), px(8.)));
            });
            window.draw(cx).clear(cx);
            let crop = window.rendered_frame.scene.polychrome_sprites[0];
            assert_eq!(crop.tile.bounds.bottom_right(), tile.bounds.bottom_right());
            assert_eq!(
                crop.bounds.origin,
                point(ScaledPixels(3.), ScaledPixels(0.))
            );
            assert_eq!(
                crop.tile.bounds.size,
                size(DevicePixels(10), DevicePixels(10))
            );
            assert_eq!(
                crop.bounds.size.map(DevicePixels::from),
                crop.tile.bounds.size
            );
        });
    }

    #[gpui::test]
    fn capped_svg_crops_include_the_last_texel(cx: &mut TestAppContext) {
        let image = cx.read(crate::App::svg_renderer).render_single_frame(
            br#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"><rect x="65" width="35" height="100"/></svg>"#,
            1.,
        ).unwrap();
        let window = cx.add_empty_window();
        window.simulate_scale_factor_change(1.);
        let full = Bounds::new(point(px(-1.), px(-9999.)), size(px(2.), px(10000.)));
        let atlas = Rc::new(ImageUploadAtlas::default());
        let view = window.update(|window, cx| {
            window.sprite_atlas = atlas.clone();
            window.replace_root(cx, |_, _| CroppedSvg {
                image,
                clip: full,
                full,
            })
        });
        window.run_until_parked();
        window.update(|window, cx| {
            let tile = window.rendered_frame.scene.polychrome_sprites[0].tile;
            assert_eq!(tile.bounds.size, size(DevicePixels(1), DevicePixels(8192)));
            assert!(atlas.uploads.borrow().contains(&(tile.bounds.size, true)));
            view.update(cx, |view, _| {
                view.clip = Bounds::new(Point::default(), size(px(1.), px(1.)));
            });
            window.draw(cx).clear(cx);
            let crop = window.rendered_frame.scene.polychrome_sprites[0].tile;
            assert_eq!(crop.bounds.size, size(DevicePixels(1), DevicePixels(1)));
            assert_eq!(crop.bounds.bottom_right(), tile.bounds.bottom_right());
        });
    }

    #[gpui::test]
    fn equivalent_capped_svg_sizes_reuse_the_raster(cx: &mut TestAppContext) {
        let image = test_svg_image(cx);
        for ((w, h), (w2, h2), (width, height)) in [
            ((5120, 5120), (6144, 6144), (4096, 4096)),
            ((1, 10000), (1, 12000), (1, 8192)),
        ] {
            let window = cx.add_empty_window();
            window.simulate_scale_factor_change(1.);
            let full = Bounds::new(Point::default(), size(px(w as f32), px(h as f32)));
            let view = window.update(|window, cx| {
                window.replace_root(cx, |_, _| CroppedSvg {
                    image: image.clone(),
                    clip: full,
                    full,
                })
            });
            window.run_until_parked();
            window.update(|window, cx| {
                let tile = window.rendered_frame.scene.polychrome_sprites[0].tile;
                assert_eq!(
                    tile.bounds.size,
                    size(DevicePixels(width), DevicePixels(height))
                );
                view.update(cx, |view, _| {
                    view.full.size = size(px(w2 as f32), px(h2 as f32));
                    view.clip = view.full;
                });
                window.draw(cx).clear(cx);
                let sprite = window.rendered_frame.scene.polychrome_sprites[0];
                assert_eq!(
                    sprite.bounds.size.map(DevicePixels::from),
                    size(DevicePixels(w2), DevicePixels(h2))
                );
                assert_eq!(sprite.tile, tile);
            });
        }
    }

    #[gpui::test]
    fn svg_image_respects_atlas_limit(cx: &mut TestAppContext) {
        let image = test_svg_image(cx);
        let window = cx.add_empty_window();
        window.simulate_scale_factor_change(1.);
        let atlas = Rc::new(ImageUploadAtlas {
            limit: Some(DevicePixels(32)),
            ..Default::default()
        });
        window.update(|window, cx| {
            window.sprite_atlas = atlas.clone();
            let full = Bounds::new(Point::default(), size(px(80.), px(40.)));
            let view = window.replace_root(cx, |_, _| CroppedSvg {
                image: image.clone(),
                clip: full,
                full,
            });
            for width in [80., 80., 100.] {
                view.update(cx, |view, _| {
                    view.full.size = size(px(width), px(width / 2.));
                    view.clip = view.full;
                });
                window.draw(cx).clear(cx);
                let sprite = window.rendered_frame.scene.polychrome_sprites[0];
                assert_eq!(
                    sprite.tile.bounds.size,
                    size(DevicePixels(32), DevicePixels(16))
                );
                assert_eq!(
                    sprite.bounds.size,
                    size(ScaledPixels(width), ScaledPixels(width / 2.))
                );
            }
            assert_eq!(atlas.uploads.borrow().len(), 1);
            atlas.remove_where(&mut |_| true);
            atlas.reject_next.set(true);
            window.draw(cx).clear(cx);
            assert_eq!(
                window.rendered_frame.scene.polychrome_sprites[0]
                    .tile
                    .bounds
                    .size,
                size(DevicePixels(16), DevicePixels(16))
            );
            window.draw(cx).clear(cx);
            assert_eq!(
                window.rendered_frame.scene.polychrome_sprites[0]
                    .tile
                    .bounds
                    .size,
                size(DevicePixels(32), DevicePixels(16))
            );
            assert_eq!(Arc::weak_count(&image), 1);
            window.drop_image(image.clone()).unwrap();
            assert_eq!(Arc::weak_count(&image), 1);
            view.update(cx, |view, _| view.clip = Bounds::default());
            window.draw(cx).clear(cx);
            assert_eq!(Arc::weak_count(&image), 0);
        });
    }

    #[gpui::test]
    fn monochrome_svg_respects_atlas_limit(cx: &mut TestAppContext) {
        struct Portrait;
        impl Render for Portrait {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                canvas(
                    |_, _, _| (),
                    |_, _, window, cx| {
                        window.paint_svg(
                            Bounds::new(point(px(0.), px(20.)), size(px(30.), px(30.))),
                            "portrait".into(),
                            Some(br#"<svg xmlns="http://www.w3.org/2000/svg" width="1" height="3"/>"#),
                            crate::TransformationMatrix::unit(),
                            crate::white(),
                            cx,
                        ).unwrap();
                    },
                ).size_full()
            }
        }
        let window = cx.add_empty_window();
        window.simulate_scale_factor_change(1.);
        let atlas = Rc::new(ImageUploadAtlas {
            limit: Some(DevicePixels(64)),
            ..Default::default()
        });
        window.update(|window, cx| {
            window.sprite_atlas = atlas.clone();
            window.replace_root(cx, |_, _| Portrait);
            for _ in 0..2 {
                window.draw(cx).clear(cx);
                let sprite = &window.rendered_frame.scene.monochrome_sprites[0];
                assert_eq!(
                    sprite.tile.bounds.size,
                    size(DevicePixels(21), DevicePixels(64))
                );
                assert_eq!(
                    sprite.bounds.size,
                    size(ScaledPixels(30.), ScaledPixels(90.))
                );
                assert_eq!(sprite.bounds.origin.y, ScaledPixels(-10.));
            }
            assert_eq!(atlas.uploads.borrow().len(), 1);
            atlas.remove_where(&mut |_| true);
            window.draw(cx).clear(cx);
            assert_eq!(atlas.uploads.borrow().len(), 2);
        });
    }

    #[gpui::test]
    fn image_larger_than_the_atlas_limit_is_shrunk_to_fit(cx: &mut TestAppContext) {
        let (red, clear_blue, green) = ([0, 0, 255, 255], [255, 0, 0, 0], [0, 255, 0, 255]);
        let pixels = [
            [red, clear_blue, green, green],
            [clear_blue, red, green, green],
        ];
        let frame = crate::ImageFrame::from_bgra(
            4,
            2,
            pixels.as_flattened().as_flattened().to_vec(),
            std::time::Duration::ZERO,
        )
        .unwrap();
        let image = Arc::new(RenderImage::from_frames([frame]));
        let atlas = Rc::new(ImageUploadAtlas {
            limit: Some(DevicePixels(2)),
            ..Default::default()
        });
        let window = cx.add_empty_window();
        window.update(|window, cx| {
            window.sprite_atlas = atlas.clone();
            window.replace_root(cx, |_, _| AtlasTestView {
                image: Some(image),
                frame_index: Rc::new(Cell::new(0)),
                cached_child: None,
            });
            window.draw(cx).clear(cx);

            let sprites = &window.rendered_frame.scene.polychrome_sprites;
            assert_eq!(sprites.len(), 1);
            assert_eq!(
                sprites[0].tile.bounds.size,
                size(DevicePixels(2), DevicePixels(1))
            );
            // Transparent pixels lower the alpha, but don't tint the color.
            assert_eq!(
                *atlas.last_pixels.borrow(),
                [0, 0, 255, 128, 0, 255, 0, 255]
            );
        });
    }

    #[derive(Default)]
    struct ImageUploadAtlas {
        atlas: crate::HeadlessAtlas,
        limit: Option<DevicePixels>,
        reject_next: Cell<bool>,
        uploads: RefCell<Vec<(crate::Size<DevicePixels>, bool)>>,
        last_pixels: RefCell<Vec<u8>>,
    }

    impl crate::PlatformAtlas for ImageUploadAtlas {
        fn max_texture_dimension(&self) -> DevicePixels {
            self.limit
                .unwrap_or_else(|| self.atlas.max_texture_dimension())
        }

        fn get_or_insert_with<'a>(
            &self,
            key: AtlasKey,
            build: &mut dyn FnMut() -> anyhow::Result<
                Option<(crate::Size<DevicePixels>, Cow<'a, [u8]>)>,
            >,
        ) -> anyhow::Result<Option<crate::AtlasTile>> {
            let limit = self.max_texture_dimension();
            self.atlas.get_or_insert_with(key, &mut || {
                let Some((size, bytes)) = build()? else {
                    return Ok(None);
                };
                let covered = bytes.chunks_exact(4).any(|pixel| pixel[3] > 0);
                self.uploads.borrow_mut().push((size, covered));
                *self.last_pixels.borrow_mut() = bytes.to_vec();
                if size.width.max(size.height) > limit || self.reject_next.take() {
                    return Ok(None);
                }
                Ok(Some((size, bytes)))
            })
        }

        fn remove(&self, key: &AtlasKey) {
            self.atlas.remove(key);
        }

        fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
            self.atlas.remove_where(predicate);
        }

        fn texture_bytes(&self, texture_id: crate::AtlasTextureId) -> usize {
            self.atlas.texture_bytes(texture_id)
        }

        fn take_glyphs_invalidated(&self) -> bool {
            self.atlas.take_glyphs_invalidated()
        }
    }

    #[gpui::test]
    fn fully_clipped_svg_skips_requests_and_releases_active_tiles(cx: &mut TestAppContext) {
        struct MaskedImage(Arc<RenderImage>, bool);

        impl Render for MaskedImage {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let image = self.0.clone();
                let clipped = self.1;
                canvas(
                    |_, _, _| (),
                    move |bounds, _, window, _| {
                        let mask = ContentMask {
                            bounds: Bounds::new(bounds.top_right(), bounds.size),
                        };
                        window.with_content_mask(clipped.then_some(mask), |window| {
                            window
                                .paint_image(bounds, bounds, Corners::default(), image, 0, false)
                                .unwrap();
                        });
                    },
                )
                .size(px(32.))
            }
        }

        let image = test_svg_image(cx);
        let (root, cx) = cx.add_window_view(|_, _| MaskedImage(image.clone(), true));
        cx.update(|window, _| {
            window.set_max_inactive_image_atlas_bytes(0);
            assert!(!window.has_image_atlas_entry(&image));
        });
        for clipped in [false, true] {
            root.update(cx, |root, cx| {
                root.1 = clipped;
                cx.notify();
            });
            cx.run_until_parked();
            cx.update(|window, _| {
                assert_eq!(window.has_image_atlas_entry(&image), !clipped);
                assert_eq!(window.rendered_frame.painted_images.is_empty(), clipped);
                assert_eq!(Arc::weak_count(&image), usize::from(!clipped));
            });
        }
    }

    #[gpui::test]
    fn test_paint_image_skips_missing_atlas_tile(cx: &mut TestAppContext) {
        let image = make_test_render_image(1, 8, 8);
        let params = crate::RenderImageParams {
            image_id: image.id,
            frame_index: 0,
        };
        let atlas = Rc::new(FixedTextureBytesAtlas::new(0));
        let window = cx.add_empty_window();
        window.update(|window, cx| {
            window.sprite_atlas = atlas.clone();
            window.replace_root(cx, |_, _| AtlasTestView {
                image: Some(image),
                frame_index: Rc::new(Cell::new(0)),
                cached_child: None,
            });

            window.draw(cx).clear(cx);
            assert!(window.rendered_frame.scene.polychrome_sprites.is_empty());
            assert!(window.rendered_frame.painted_images.is_empty());

            atlas.insert_image_on_texture(params, 0).unwrap();
            window.draw(cx).clear(cx);
            assert_eq!(window.rendered_frame.scene.polychrome_sprites.len(), 1);
        });
    }

    #[test]
    fn a_drop_reaches_each_atlas_and_waits_for_the_last_paint() {
        let image = make_test_render_image(1, 8, 8);
        let params = crate::RenderImageParams {
            image_id: image.id,
            frame_index: 0,
        };
        let key = super::ImageTileKey::Frame(params);
        let records = super::FrameRecords::default();
        let make_cache = || {
            let atlas = FixedTextureBytesAtlas::new(1024);
            let mut cache = super::WindowImageAtlasCache::new(4096);
            let tile = atlas.insert_image_on_texture(params, 0).unwrap();
            cache.record_tile(&image, key, params, &atlas, tile);
            cache.reap_dropped_images(&atlas, &[], &records);
            assert!(atlas.contains(&params.into()));
            (cache, atlas)
        };
        let (mut first, first_atlas) = make_cache();
        let (mut second, second_atlas) = make_cache();

        drop(image);
        first.reap_dropped_images(&first_atlas, &[key], &records);
        second.reap_dropped_images(&second_atlas, &[], &records);
        assert!(first_atlas.contains(&params.into()));
        assert!(!second_atlas.contains(&params.into()));

        first.reap_dropped_images(&first_atlas, &[], &records);
        assert!(!first_atlas.contains(&params.into()));
    }

    #[test]
    fn an_unwrapped_image_loses_its_inactive_tile_on_the_next_frame() {
        let atlas = FixedTextureBytesAtlas::new(1024);
        let mut cache = super::WindowImageAtlasCache::new(4096);
        let image = make_test_render_image(1, 8, 8);
        let params = crate::RenderImageParams {
            image_id: image.id,
            frame_index: 0,
        };
        let key = super::ImageTileKey::Frame(params);
        let tile = atlas.insert_image_on_texture(params, 0).unwrap();
        cache.record_tile(&image, key, params, &atlas, tile);
        cache.finish_frame(&atlas, &[key]);

        // Unwrapping invalidates the weak reference without dropping the image.
        let image = Arc::try_unwrap(image).unwrap();
        cache.finish_frame(&atlas, &[]);
        assert!(!atlas.contains(&params.into()));
        drop(image);
    }

    #[test]
    fn dropping_an_animation_releases_its_weak_reference_with_the_last_tile() {
        let atlas = FixedTextureBytesAtlas::new(1024);
        let mut cache = super::WindowImageAtlasCache::new(4096);
        let image = make_test_render_image(2, 8, 8);
        let keys = [0, 1].map(|frame_index| {
            let params = crate::RenderImageParams {
                image_id: image.id,
                frame_index,
            };
            let tile = atlas.insert_image_on_texture(params, 0).unwrap();
            let key = super::ImageTileKey::Frame(params);
            cache.record_tile(&image, key, params, &atlas, tile);
            key
        });

        let records = super::FrameRecords::default();
        cache.request_drop(&image, &atlas, &keys[..1], &records);
        assert!(cache.resident_tiles.contains_key(&keys[0]));
        assert!(!cache.resident_tiles.contains_key(&keys[1]));
        assert_eq!(Arc::weak_count(&image), 1);

        cache.request_drop(&image, &atlas, &[], &records);
        assert!(cache.resident_tiles.is_empty());
        assert_eq!(Arc::weak_count(&image), 0);
    }

    #[test]
    fn test_inactive_budget_accounts_for_retained_texture_bytes() {
        const TEXTURE_BYTES: usize = 4 * 1024 * 1024;
        let atlas = FixedTextureBytesAtlas::new(TEXTURE_BYTES);
        let mut cache = super::WindowImageAtlasCache::new(TEXTURE_BYTES);

        let image_a = make_test_render_image(1, 8, 8);
        let image_b = make_test_render_image(1, 8, 8);
        let params_a = crate::RenderImageParams {
            image_id: image_a.id,
            frame_index: 0,
        };
        let params_b = crate::RenderImageParams {
            image_id: image_b.id,
            frame_index: 0,
        };

        let tile_a = atlas
            .insert_image_on_texture(params_a, 0)
            .expect("tile a inserted");
        let key_a = super::ImageTileKey::Frame(params_a);
        cache.record_tile(&image_a, key_a, params_a, &atlas, tile_a);
        cache.finish_frame(&atlas, &[key_a]);

        let tile_b = atlas
            .insert_image_on_texture(params_b, 1)
            .expect("tile b inserted");
        let key_b = super::ImageTileKey::Frame(params_b);
        cache.record_tile(&image_b, key_b, params_b, &atlas, tile_b);
        cache.finish_frame(&atlas, &[key_b]);

        assert!(atlas.contains(&AtlasKey::from(params_a)));
        assert!(atlas.contains(&AtlasKey::from(params_b)));

        cache.finish_frame(&atlas, &[]);

        assert!(!atlas.contains(&AtlasKey::from(params_a)));
        assert!(atlas.contains(&AtlasKey::from(params_b)));
    }

    #[test]
    fn mixed_texture_charges_only_inactive_tiles_and_keeps_its_painted_tile() {
        let atlas = FixedTextureBytesAtlas::new(4096);
        let mut cache = super::WindowImageAtlasCache::new(2 * 8 * 8 * 4);
        let images = std::array::from_fn::<_, 3, _>(|_| make_test_render_image(1, 8, 8));
        let [a, b, active] = images
            .each_ref()
            .map(|image| atlas.record(&mut cache, image, 0));
        cache.finish_frame(&atlas, &[a, b, active]);
        cache.finish_frame(&atlas, &[active]);
        assert_eq!(cache.resident_tiles.len(), 3);

        cache.max_inactive_bytes -= 1;
        cache.finish_frame(&atlas, &[active]);
        assert_eq!(cache.resident_tiles.len(), 1);
        assert!(cache.resident_tiles.contains_key(&active));
        assert!(atlas.contains(&AtlasKey::from(cache.resident_tiles[&active].params)));
        assert_eq!(atlas.keys.borrow().len(), 1);
    }

    #[test]
    fn inactive_textures_are_evicted_together_by_their_most_recent_tile() {
        let atlas = FixedTextureBytesAtlas::new(4096);
        let mut cache = super::WindowImageAtlasCache::new(4096 + 8 * 8 * 4);
        let images = std::array::from_fn::<_, 4, _>(|_| make_test_render_image(1, 8, 8));
        let [a, b, c, d] =
            [0, 1, 2, 3].map(|i| atlas.record(&mut cache, &images[i], (i / 2) as u32));
        cache.finish_frame(&atlas, &[a, b, c, d]);
        cache.finish_frame(&atlas, &[b, c, d]);
        cache.finish_frame(&atlas, &[b]);
        assert_eq!(cache.resident_tiles.len(), 4);
        cache.finish_frame(&atlas, &[]);
        assert_eq!(cache.resident_tiles.len(), 2);
        assert!(cache.resident_tiles.contains_key(&a));
        assert!(cache.resident_tiles.contains_key(&b));
        assert_eq!(atlas.keys.borrow().len(), 2);
    }

    #[test]
    fn unavailable_texture_size_falls_back_to_the_inactive_tile_bytes() {
        let atlas = FixedTextureBytesAtlas::new(0);
        let mut cache = super::WindowImageAtlasCache::new(8 * 8 * 4);
        let image = make_test_render_image(1, 8, 8);
        atlas.record(&mut cache, &image, 0);
        cache.finish_frame(&atlas, &[]);
        assert_eq!(cache.resident_tiles.len(), 1);
        cache.max_inactive_bytes -= 1;
        cache.finish_frame(&atlas, &[]);
        assert!(cache.resident_tiles.is_empty());
        assert!(atlas.keys.borrow().is_empty());
    }

    #[test]
    fn test_large_animated_frame_is_charged_for_its_whole_texture() {
        const TEXTURE_BYTES: usize = 4 * 1024 * 1024;
        let atlas = FixedTextureBytesAtlas::new(TEXTURE_BYTES);
        let mut cache = super::WindowImageAtlasCache::new(TEXTURE_BYTES);

        // The frames' own pixels fit the budget, but their two textures don't.
        let image = make_test_render_image(2, 513, 1);
        let params = crate::RenderImageParams {
            image_id: image.id,
            frame_index: 0,
        };
        let mut tile = atlas
            .insert_image_on_texture(params, 0)
            .expect("tile inserted");
        tile.bounds.size = image.size(0);
        let key = super::ImageTileKey::Frame(params);
        cache.record_tile(&image, key, params, &atlas, tile);
        cache.finish_frame(&atlas, &[key]);
        assert!(atlas.contains(&AtlasKey::from(params)));

        cache.finish_frame(&atlas, &[]);
        assert!(!atlas.contains(&AtlasKey::from(params)));
    }

    struct FixedTextureBytesAtlas {
        texture_bytes: usize,
        keys: RefCell<super::FxHashMap<AtlasKey, crate::AtlasTile>>,
    }

    impl FixedTextureBytesAtlas {
        fn record(
            &self,
            cache: &mut super::WindowImageAtlasCache,
            image: &Arc<RenderImage>,
            texture_index: u32,
        ) -> super::ImageTileKey {
            let params = crate::RenderImageParams {
                image_id: image.id,
                frame_index: 0,
            };
            let key = super::ImageTileKey::Frame(params);
            let tile = self.insert_image_on_texture(params, texture_index).unwrap();
            cache.record_tile(image, key, params, self, tile);
            key
        }

        fn new(texture_bytes: usize) -> Self {
            Self {
                texture_bytes,
                keys: RefCell::default(),
            }
        }

        fn insert_image_on_texture(
            &self,
            params: crate::RenderImageParams,
            texture_index: u32,
        ) -> Option<crate::AtlasTile> {
            let tile = crate::AtlasTile {
                texture_id: crate::AtlasTextureId {
                    index: texture_index,
                    kind: crate::AtlasTextureKind::Polychrome,
                },
                tile_id: crate::TileId(texture_index + 1),
                padding: 0,
                bounds: Bounds {
                    origin: Point::default(),
                    size: size(DevicePixels(8), DevicePixels(8)),
                },
            };
            self.keys.borrow_mut().insert(AtlasKey::from(params), tile);
            Some(tile)
        }
    }

    impl crate::PlatformAtlas for FixedTextureBytesAtlas {
        fn get_or_insert_with<'a>(
            &self,
            key: AtlasKey,
            _build: &mut dyn FnMut() -> anyhow::Result<
                Option<(crate::Size<DevicePixels>, Cow<'a, [u8]>)>,
            >,
        ) -> anyhow::Result<Option<crate::AtlasTile>> {
            Ok(self.keys.borrow().get(&key).copied())
        }

        fn remove(&self, key: &AtlasKey) {
            self.keys.borrow_mut().remove(key);
        }

        fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
            self.keys.borrow_mut().retain(|key, _| !predicate(key));
        }

        fn texture_bytes(&self, texture_id: crate::AtlasTextureId) -> usize {
            let has_tile = self
                .keys
                .borrow()
                .values()
                .any(|tile| tile.texture_id == texture_id);
            if has_tile { self.texture_bytes } else { 0 }
        }

        fn take_glyphs_invalidated(&self) -> bool {
            false
        }

        fn contains(&self, key: &AtlasKey) -> bool {
            self.keys.borrow().contains_key(key)
        }
    }

    struct AtlasTestView {
        image: Option<Arc<RenderImage>>,
        frame_index: Rc<Cell<usize>>,
        cached_child: Option<Entity<CachedImageChild>>,
    }

    impl Render for AtlasTestView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let image = self.image.clone();
            let frame_index = self.frame_index.get();
            div()
                .size(px(64.))
                .when_some(image, |element, image| {
                    element.child(
                        crate::canvas(
                            |_, _, _| {},
                            move |bounds, _, window, _| {
                                window
                                    .paint_image(
                                        bounds,
                                        bounds,
                                        Corners::default(),
                                        image,
                                        frame_index,
                                        false,
                                    )
                                    .unwrap();
                            },
                        )
                        .size(px(64.)),
                    )
                })
                .when_some(self.cached_child.clone(), |element, child| {
                    element.child(child.cached(crate::StyleRefinement::default().size(px(32.))))
                })
        }
    }

    struct CachedImageChild {
        image: Option<Arc<RenderImage>>,
        render_count: Rc<Cell<usize>>,
    }

    impl Render for CachedImageChild {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            self.render_count.set(self.render_count.get() + 1);
            let image = self.image.clone();
            div().size(px(32.)).when_some(image, |element, image| {
                element.child(
                    crate::canvas(
                        |_, _, _| {},
                        move |bounds, _, window, _| {
                            window
                                .paint_image(bounds, bounds, Corners::default(), image, 0, false)
                                .unwrap();
                        },
                    )
                    .size(px(32.)),
                )
            })
        }
    }

    fn make_test_render_image(frame_count: usize, width: u32, height: u32) -> Arc<RenderImage> {
        Arc::new(RenderImage::for_test(frame_count, width, height))
    }
}
