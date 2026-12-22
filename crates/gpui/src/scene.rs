// todo("windows"): remove
#![cfg_attr(windows, allow(dead_code))]

mod bounds_tree;
mod composite;
mod painted_frame;

use composite::CompositeState;
pub use composite::{CompositeCounters, CompositeGroup, CompositePath};
#[cfg(any(test, feature = "test-support"))]
pub use composite::{CompositeImage, max_channel_delta};
pub use painted_frame::PaintedFrame;

use bounds_tree::BoundsTree;
use gpui_util::canonical_float_bits;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    AtlasTextureId, AtlasTile, Background, Bounds, Corners, Edges, Hsla, Path, PathCurve, PathTile,
    Pixels, Point, ScaledPixels, TimedTransformation, TransformationMatrix, path::PathTiles,
};
use smallvec::SmallVec;
use std::{
    borrow::Cow,
    collections::VecDeque,
    fmt::Debug,
    hash::{Hash, Hasher},
    ops::Range,
    rc::Rc,
    time::Duration,
};

#[expect(missing_docs)]
pub type DrawOrder = u32;

/// Indicates which region of the window is visible. Content falling outside of this mask will not be
/// rendered. Currently, only rectangular content masks are supported, but we give the mask its own type
/// to leave room to support more complex shapes in the future.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct ContentMask<P: Clone + Debug + Default + PartialEq> {
    /// The bounds
    pub bounds: Bounds<P>,
}

impl ContentMask<Pixels> {
    /// Scale the content mask's pixel units by the given scaling factor.
    pub fn scale(&self, factor: f32) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: self.bounds.scale(factor),
        }
    }

    /// Intersect the content mask with the given content mask.
    pub fn intersect(&self, other: &Self) -> Self {
        let bounds = self.bounds.intersect(&other.bounds);
        ContentMask { bounds }
    }
}

/// A boolean stored as a `u32` so that GPU-facing structs contain no
/// compiler-inserted padding bytes, which would be undefined behavior to
/// reinterpret as `&[u8]` when writing instance buffers. Guaranteed to be
/// `0` or `1` by construction; shaders read it as a `u32`/`uint`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct PaddedBool32(u32);

impl From<bool> for PaddedBool32 {
    fn from(value: bool) -> Self {
        PaddedBool32(value as u32)
    }
}

impl PaddedBool32 {
    /// The wrapped boolean.
    pub fn as_bool(self) -> bool {
        self.0 != 0
    }
}

struct Layer {
    primitives: SmallVec<[Range<usize>; 1]>,
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    /// Whether a native view was painted in the layer, which then can't be
    /// drawn as one: what was painted after the view has to cover it.
    has_native_view: bool,
}

#[derive(Default)]
#[expect(missing_docs)]
pub struct Scene {
    /// Transient buffer holding primitives only while nested layers are open.
    layer_primitives: Vec<Primitive>,
    primitive_bounds: BoundsTree,
    layer_stack: Vec<usize>,
    layers: VecDeque<Layer>,
    /// First-seen `(NativeViewId, HitboxId)` pairs in exact paint order, used by
    /// `keep_first_painted_native_views` when a native view is painted more than once.
    native_view_paint_order: SmallVec<[(NativeViewId, HitboxId); 4]>,
    pub shadows: Vec<Shadow>,
    pub quads: Vec<Quad>,
    pub paths: Vec<PaintedPath>,
    pub underlines: Vec<Underline>,
    pub monochrome_sprites: Vec<MonochromeSprite>,
    pub subpixel_sprites: Vec<SubpixelSprite>,
    pub polychrome_sprites: Vec<PolychromeSprite>,
    pub customs: Vec<PaintCustom>,
    pub surfaces: Vec<PaintSurface>,
    pub native_views: Vec<PaintNativeView>,
    animations: Vec<SpriteAnimation>,
    culled_primitives: usize,
    culled_layers: usize,
    /// Reusable scratch buffers for index-keyed sorting in [`Self::finish`].
    sort_scratch: SortScratch,
    composite: CompositeState,
}

#[derive(Default)]
struct SortScratch {
    keys: Vec<(u64, u32)>,
    counts: Vec<u32>,
    perm: Vec<u32>,
}

#[expect(missing_docs)]
impl Scene {
    pub fn clear(&mut self) {
        self.layer_primitives.clear();
        self.native_view_paint_order.clear();
        self.primitive_bounds.clear();
        self.layer_stack.clear();
        self.layers.clear();
        self.paths.clear();
        self.shadows.clear();
        self.quads.clear();
        self.underlines.clear();
        self.monochrome_sprites.clear();
        self.subpixel_sprites.clear();
        self.polychrome_sprites.clear();
        self.customs.clear();
        self.surfaces.clear();
        self.native_views.clear();
        self.animations.clear();
        self.culled_primitives = 0;
        self.culled_layers = 0;
        self.composite.reset_frame();
    }

    pub fn culled_primitives(&self) -> usize {
        self.culled_primitives
    }

    pub fn culled_layers(&self) -> usize {
        self.culled_layers
    }

    /// How long the window may wait between presents of this scene while only
    /// its animations need a frame: `None` when nothing in it animates, and
    /// zero when an animation wants every frame.
    pub(crate) fn animation_frame_interval(&self) -> Option<Duration> {
        self.animations
            .iter()
            .map(|animation| {
                animation
                    .transformation
                    .min_frame_interval()
                    .unwrap_or_default()
            })
            .min()
    }

    /// Moves every animated sprite to its pose at `elapsed` time on the app's
    /// synced animation clock, without the scene being rebuilt.
    pub(crate) fn advance_animations(&mut self, elapsed: Duration) {
        for animation in &self.animations {
            let Some(sprite) = self.monochrome_sprites.get_mut(animation.sprite_index) else {
                continue;
            };
            let pose = animation.transformation.at(elapsed);
            sprite.transformation = pose.into_matrix(animation.center, animation.scale_factor);
            sprite.color = animation.base_color.opacity(pose.alpha_factor());
        }
    }

    pub fn len(&self) -> usize {
        self.shadows.len()
            + self.quads.len()
            + self.paths.len()
            + self.underlines.len()
            + self.monochrome_sprites.len()
            + self.subpixel_sprites.len()
            + self.polychrome_sprites.len()
            + self.customs.len()
            + self.surfaces.len()
            + self.native_views.len()
    }

    pub fn push_layer(&mut self) {
        self.layer_stack.push(self.layers.len());
        self.layers.push_back(Layer {
            primitives: SmallVec::new(),
            bounds: Bounds::default(),
            max_kind: PrimitiveKind::Shadow,
            max_shared_kind: PrimitiveKind::NativeView,
            has_native_view: false,
        });
        if self.composite.recording {
            self.composite.push_group();
        }
    }

    /// Opens a nested clip or opacity group without starting a new scene layer.
    pub fn push_composite_group(&mut self) {
        if self.composite.recording {
            self.composite.push_group();
        }
    }

    pub fn pop_layer(&mut self) {
        self.layer_stack.pop();
        if self.composite.recording {
            self.composite.pop_group();
        }
        if self.layer_stack.is_empty() {
            let layer_primitives = std::mem::take(&mut self.layer_primitives);
            while let Some(layer) = self.layers.pop_front() {
                self.insert_layer(layer, &layer_primitives);
            }
            self.layer_primitives = layer_primitives;
            self.layer_primitives.clear();
        }
    }

    /// Closes the nested clip or opacity group opened by [`Self::push_composite_group`].
    pub fn pop_composite_group(&mut self) {
        if self.composite.recording {
            self.composite.pop_group();
        }
    }

    fn insert_layer(&mut self, layer: Layer, layer_primitives: &[Primitive]) {
        if layer.primitives.is_empty() {
            self.culled_layers = self.culled_layers.saturating_add(1);
            return;
        }
        if layer.has_native_view {
            self.insert_layer_around_native_views(layer, layer_primitives);
            return;
        }
        let order =
            self.primitive_bounds
                .insert(layer.bounds, layer.max_kind, layer.max_shared_kind);
        for range in layer.primitives {
            for primitive in &layer_primitives[range] {
                self.push_primitive(primitive, order);
            }
        }
    }

    /// Inserts a layer that a native view was painted in.
    ///
    /// A layer's primitives share one place in the drawing order, where they
    /// are drawn by kind and not in the order they were painted. A native
    /// view erases what is drawn before it, so the layer is inserted in parts:
    /// what was painted before each view, the view, and what was painted after.
    fn insert_layer_around_native_views(&mut self, layer: Layer, layer_primitives: &[Primitive]) {
        let mut part = Vec::new();
        for index in layer.primitives.into_iter().flatten() {
            let primitive = &layer_primitives[index];
            if primitive.kind() == PrimitiveKind::NativeView {
                self.insert_layer_part(&part);
                part.clear();
                self.insert_layer_part(&[primitive]);
            } else {
                part.push(primitive);
            }
        }
        self.insert_layer_part(&part);
    }

    fn insert_layer_part(&mut self, primitives: &[&Primitive]) {
        let Some(first) = primitives.first() else {
            return;
        };
        let mut bounds = first.clipped_bounds();
        let mut max_kind = PrimitiveKind::Shadow;
        let mut max_shared_kind = PrimitiveKind::NativeView;
        for primitive in primitives {
            let kind = primitive.kind();
            bounds = bounds.join(&primitive.clipped_bounds());
            max_kind = max_kind.max(kind);
            max_shared_kind = max_shared_kind.min(kind.max_shared_kind());
        }
        let order = self
            .primitive_bounds
            .insert(bounds, max_kind, max_shared_kind);
        for primitive in primitives {
            self.push_primitive(primitive, order);
        }
    }

    pub fn insert_primitive(&mut self, primitive: impl Into<Primitive>) {
        self.try_insert_primitive(Cow::Owned(primitive.into()), None);
    }

    pub(crate) fn record_culled_primitive(&mut self) {
        self.culled_primitives = self.culled_primitives.saturating_add(1);
    }

    /// Returns whether the primitive was kept, rather than clipped away.
    ///
    /// `animated_bounds` is the area an animated primitive moves through, which
    /// decides its visibility and draw order in place of its current bounds.
    fn try_insert_primitive(
        &mut self,
        primitive: Cow<'_, Primitive>,
        animated_bounds: Option<Bounds<ScaledPixels>>,
    ) -> bool {
        if self.composite.recording {
            return self.try_insert_recorded_primitive(primitive);
        }

        let clipped_bounds = match animated_bounds {
            Some(bounds) => bounds.intersect(&primitive.content_mask().bounds),
            None => primitive.clipped_bounds(),
        };
        if clipped_bounds.is_empty() {
            self.record_culled_primitive();
            return false;
        }

        let kind = primitive.kind();
        if let Primitive::NativeView(native_view) = primitive.as_ref()
            && !self
                .native_view_paint_order
                .iter()
                .any(|(id, _)| *id == native_view.id)
        {
            self.native_view_paint_order
                .push((native_view.id, native_view.hitbox_id));
        }
        if let Some(&layer) = self.layer_stack.last() {
            let layer = &mut self.layers[layer];
            layer.bounds = layer.bounds.join(&clipped_bounds);
            layer.max_kind = layer.max_kind.max(kind);
            layer.max_shared_kind = layer.max_shared_kind.min(kind.max_shared_kind());
            layer.has_native_view |= kind == PrimitiveKind::NativeView;
            let index = self.layer_primitives.len();
            self.layer_primitives.push(primitive.into_owned());
            match layer.primitives.last_mut() {
                Some(range) if range.end == index => range.end += 1,
                _ => layer.primitives.push(index..index + 1),
            }
        } else {
            let order = self
                .primitive_bounds
                .insert(clipped_bounds, kind, kind.max_shared_kind());
            self.push_primitive(&primitive, order);
        }
        true
    }

    fn try_insert_recorded_primitive(&mut self, primitive: Cow<'_, Primitive>) -> bool {
        if !self.recorded_primitive_is_visible(primitive.as_ref()) {
            self.record_culled_primitive();
            return false;
        }
        let mut primitive = primitive.into_owned();
        if !self.apply_nested_clip(&mut primitive) {
            self.record_culled_primitive();
            return false;
        }
        let clipped_bounds = primitive.clipped_bounds();
        if clipped_bounds.is_empty() {
            self.record_culled_primitive();
            return false;
        }
        self.record_composite_content(clipped_bounds);

        let kind = primitive.kind();
        if let Primitive::NativeView(native_view) = &primitive
            && !self
                .native_view_paint_order
                .iter()
                .any(|(id, _)| *id == native_view.id)
        {
            self.native_view_paint_order
                .push((native_view.id, native_view.hitbox_id));
        }
        if let Some(&layer) = self.layer_stack.last() {
            let layer = &mut self.layers[layer];
            layer.bounds = layer.bounds.join(&clipped_bounds);
            layer.max_kind = layer.max_kind.max(kind);
            layer.max_shared_kind = layer.max_shared_kind.min(kind.max_shared_kind());
            layer.has_native_view |= kind == PrimitiveKind::NativeView;
            let index = self.layer_primitives.len();
            self.layer_primitives.push(primitive);
            match layer.primitives.last_mut() {
                Some(range) if range.end == index => range.end += 1,
                _ => layer.primitives.push(index..index + 1),
            }
        } else {
            let order = self
                .primitive_bounds
                .insert(clipped_bounds, kind, kind.max_shared_kind());
            self.push_primitive(&primitive, order);
        }
        true
    }

    #[inline]
    fn push_primitive(&mut self, primitive: &Primitive, order: DrawOrder) {
        match primitive {
            Primitive::Shadow(shadow) => self.shadows.push(Shadow { order, ..*shadow }),
            Primitive::Quad(quad) => self.quads.push(Quad { order, ..*quad }),
            Primitive::Path(path) => {
                let mut path = path.clone();
                path.order = order;
                self.paths.push(path);
            }
            Primitive::Underline(underline) => self.underlines.push(Underline {
                order,
                ..*underline
            }),
            Primitive::MonochromeSprite(sprite) => self
                .monochrome_sprites
                .push(MonochromeSprite { order, ..*sprite }),
            Primitive::SubpixelSprite(sprite) => self
                .subpixel_sprites
                .push(SubpixelSprite { order, ..*sprite }),
            Primitive::PolychromeSprite(sprite) => self
                .polychrome_sprites
                .push(PolychromeSprite { order, ..*sprite }),
            Primitive::Custom(custom) => {
                let mut custom = custom.clone();
                custom.order = order;
                self.customs.push(custom);
            }
            Primitive::Surface(surface) => {
                let mut surface = surface.clone();
                surface.order = order;
                self.surfaces.push(surface);
            }
            Primitive::NativeView(native_view) => self.native_views.push(PaintNativeView {
                order,
                ..*native_view
            }),
        }
    }

    pub(crate) fn replay_operations<C: Copy>(
        &mut self,
        mut operations: &[PaintOperation<C>],
        on_child: &mut impl FnMut(&mut Self, C),
    ) {
        while let [operation, rest @ ..] = operations {
            match operation {
                PaintOperation::Primitive(primitive) => {
                    self.try_insert_primitive(Cow::Borrowed(primitive), None);
                    operations = rest;
                }
                PaintOperation::AnimatedSprite(sprite, animation) => {
                    self.insert_animated_sprite(*sprite, *animation);
                    operations = rest;
                }
                PaintOperation::FlatLayer(header) => {
                    let body_len = header.len as usize;
                    if self.layer_stack.is_empty() {
                        if body_len > 0 {
                            let order = self.primitive_bounds.insert(
                                header.bounds,
                                header.max_kind,
                                header.max_shared_kind,
                            );
                            for op in &rest[..body_len] {
                                if let PaintOperation::Primitive(primitive) = op {
                                    self.push_primitive(primitive, order);
                                }
                            }
                        } else {
                            self.culled_layers = self.culled_layers.saturating_add(1);
                        }
                        // Skip the layer body and its matching trailing EndLayer.
                        operations = &rest[body_len + 1..];
                    } else {
                        self.push_layer();
                        operations = rest;
                    }
                }
                PaintOperation::StartLayer => {
                    self.push_layer();
                    operations = rest;
                }
                PaintOperation::EndLayer => {
                    self.pop_layer();
                    operations = rest;
                }
                PaintOperation::Child(child) => {
                    on_child(self, *child);
                    operations = rest;
                }
            }
        }
    }

    pub(crate) fn insert_animated_sprite(
        &mut self,
        mut sprite: MonochromeSprite,
        mut animation: SpriteAnimation,
    ) {
        sprite.animation = SpriteAnimationId(self.animations.len() as u32);
        animation.base_color = sprite.color;
        let animated_bounds = animation.transformation.swept_bounds(
            sprite.bounds,
            animation.center,
            animation.scale_factor,
        );
        if self.try_insert_primitive(Cow::Owned(sprite.into()), Some(animated_bounds)) {
            self.animations.push(animation);
        }
    }

    pub fn finish(&mut self) {
        debug_assert!(self.layer_stack.is_empty(), "unbalanced scene layers");
        let scratch = &mut self.sort_scratch;
        sort_in_place(&mut self.shadows, scratch, |shadow| (shadow.order, 0));
        sort_in_place(&mut self.quads, scratch, |quad| (quad.order, 0));
        self.paths.sort_by_key(|path| path.order);
        sort_in_place(&mut self.underlines, scratch, |underline| {
            (underline.order, 0)
        });
        sort_in_place(&mut self.monochrome_sprites, scratch, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        sort_in_place(&mut self.subpixel_sprites, scratch, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        sort_in_place(&mut self.polychrome_sprites, scratch, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        self.customs.sort_by_key(|custom| custom.order);
        self.surfaces.sort_by_key(|surface| surface.order);
        self.native_views
            .sort_by_key(|native_view| native_view.order);
        self.keep_first_painted_native_views();
        self.cull_occluded();
        if self.composite.recording {
            self.finish_composite();
        }

        // Sorting and culling moved the sprites, so animations learn where theirs ended up.
        if !self.animations.is_empty() {
            for (index, sprite) in self.monochrome_sprites.iter().enumerate() {
                if let Some(animation) = self.animations.get_mut(sprite.animation.0 as usize) {
                    animation.sprite_index = index;
                }
            }
        }
    }

    /// Removes primitives strictly behind and completely contained within a later
    /// opaque, unrounded, borderless solid quad (inset by 1 px for edge safety).
    fn cull_occluded(&mut self) {
        const MAX_OCCLUDERS: usize = 8;
        if !self.native_views.is_empty() || self.quads.is_empty() {
            return;
        }
        let has_reading_custom = self.customs.iter().any(|custom| custom.reads_target);
        let mut occluders: SmallVec<[Occluder; MAX_OCCLUDERS]> = SmallVec::new();
        let mut smallest_index = 0usize;
        let mut smallest_area = f32::INFINITY;
        for (quad_index, quad) in self.quads.iter().enumerate().rev() {
            if let Some(occluder) = Occluder::from_quad(quad_index, quad) {
                if occluders.len() == MAX_OCCLUDERS && occluder.area <= smallest_area {
                    continue;
                }
                if has_reading_custom
                    && self.customs.iter().any(|custom| {
                        custom.reads_target
                            && custom.order < quad.order
                            && custom
                                .bounds
                                .intersect(&custom.content_mask.bounds)
                                .intersects(&quad.bounds)
                    })
                {
                    continue;
                }
                if occluders
                    .iter()
                    .any(|existing| existing.contains(&occluder))
                {
                    continue;
                }
                if occluders.len() == MAX_OCCLUDERS {
                    occluders.remove(smallest_index);
                    occluders.push(occluder);
                    let (idx, occ) = occluders
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| a.area.total_cmp(&b.area))
                        .expect("non-empty occluders");
                    smallest_index = idx;
                    smallest_area = occ.area;
                } else {
                    let idx = occluders.len();
                    if occluder.area < smallest_area {
                        smallest_index = idx;
                        smallest_area = occluder.area;
                    }
                    occluders.push(occluder);
                }
            }
        }
        if occluders.is_empty() {
            return;
        }

        // `occluders` stays sorted by strictly descending `quad_index` and non-increasing `order`,
        // so `prefix_unions[k]` is the tight union of `occluders[..=k]`.
        let mut prefix_unions = [(0.0f32, 0.0f32, 0.0f32, 0.0f32); MAX_OCCLUDERS];
        let mut union_left = f32::INFINITY;
        let mut union_top = f32::INFINITY;
        let mut union_right = f32::NEG_INFINITY;
        let mut union_bottom = f32::NEG_INFINITY;
        for (index, occluder) in occluders.iter().enumerate() {
            union_left = union_left.min(occluder.left);
            union_top = union_top.min(occluder.top);
            union_right = union_right.max(occluder.right);
            union_bottom = union_bottom.max(occluder.bottom);
            prefix_unions[index] = (union_left, union_top, union_right, union_bottom);
        }

        let max_order = occluders[0].order;
        let max_quad_index = occluders[0].quad_index;
        let mut culled = 0usize;

        // Every primitive vector below is sorted ascending by `order`, so only a prefix can
        // sit behind any occluder, and the active occluder prefix shrinks monotonically as
        // `order` (or `quad_index`) advances.
        culled += cull_copy_by_order(
            &mut self.shadows,
            &occluders,
            &prefix_unions,
            true,
            |s| s.order,
            |s| Some(s.bounds),
            |s| &s.content_mask,
        );

        if max_quad_index > 0 {
            if occluders.len() == 1 {
                let occ = occluders[0];
                culled += cull_copy_prefix(&mut self.quads, max_quad_index, |_, quad| {
                    is_occluded_by_single(&occ, quad.bounds, &quad.content_mask)
                });
            } else {
                let mut active_len = occluders.len();
                let mut active_union = prefix_unions[active_len - 1];
                let mut last_quad_index = occluders[active_len - 1].quad_index;
                culled += cull_copy_prefix(&mut self.quads, max_quad_index, |idx, quad| {
                    if idx >= last_quad_index && active_len > 1 {
                        while active_len > 1 && occluders[active_len - 1].quad_index <= idx {
                            active_len -= 1;
                        }
                        active_union = prefix_unions[active_len - 1];
                        last_quad_index = occluders[active_len - 1].quad_index;
                    }
                    is_occluded_by_active(
                        &occluders[..active_len],
                        active_union,
                        quad.bounds,
                        &quad.content_mask,
                    )
                });
            }
        }

        let path_limit = prefix_len_lt(&self.paths, max_order, |path| path.order);
        if path_limit > 0 {
            if occluders.len() == 1 {
                let occ = occluders[0];
                culled += cull_prefix_drop(&mut self.paths, path_limit, |path| {
                    is_occluded_by_single(&occ, path.bounds, &path.paint.content_mask)
                });
            } else {
                let mut active_len = occluders.len();
                let mut active_union = prefix_unions[active_len - 1];
                let mut last_order = occluders[active_len - 1].order;
                culled += cull_prefix_drop(&mut self.paths, path_limit, |path| {
                    if path.order >= last_order && active_len > 1 {
                        while active_len > 1 && occluders[active_len - 1].order <= path.order {
                            active_len -= 1;
                        }
                        active_union = prefix_unions[active_len - 1];
                        last_order = occluders[active_len - 1].order;
                    }
                    is_occluded_by_active(
                        &occluders[..active_len],
                        active_union,
                        path.bounds,
                        &path.paint.content_mask,
                    )
                });
            }
        }

        culled += cull_copy_by_order(
            &mut self.underlines,
            &occluders,
            &prefix_unions,
            false,
            |u| u.order,
            |u| Some(u.bounds),
            |u| &u.content_mask,
        );

        let has_animations = !self.animations.is_empty();
        culled += cull_copy_by_order(
            &mut self.monochrome_sprites,
            &occluders,
            &prefix_unions,
            false,
            |s| s.order,
            |s| {
                if has_animations && s.animation != SpriteAnimationId::NONE {
                    return None;
                }
                Some(if s.transformation.is_unit() {
                    s.bounds
                } else {
                    s.transformation.transform_bounds(s.bounds)
                })
            },
            |s| &s.content_mask,
        );

        culled += cull_copy_by_order(
            &mut self.subpixel_sprites,
            &occluders,
            &prefix_unions,
            false,
            |s| s.order,
            |s| {
                Some(if s.transformation.is_unit() {
                    s.bounds
                } else {
                    s.transformation.transform_bounds(s.bounds)
                })
            },
            |s| &s.content_mask,
        );

        culled += cull_copy_by_order(
            &mut self.polychrome_sprites,
            &occluders,
            &prefix_unions,
            false,
            |s| s.order,
            |s| Some(s.bounds),
            |s| &s.content_mask,
        );

        self.culled_primitives = self.culled_primitives.saturating_add(culled);
    }

    /// Drops every occurrence of a native view but the one painted first,
    /// because a platform view can only be in one place.
    ///
    /// That is the occurrence whose hitbox takes the view's mouse input. It
    /// isn't always the first in the drawing order, which depends on what each
    /// occurrence overlaps.
    fn keep_first_painted_native_views(&mut self) {
        let native_views = &self.native_views;
        let is_repeated = native_views.iter().enumerate().any(|(index, native_view)| {
            native_views[..index]
                .iter()
                .any(|earlier| earlier.id == native_view.id)
        });
        if !is_repeated {
            return;
        }
        let first_painted = &self.native_view_paint_order;
        self.native_views
            .retain(|native_view| first_painted.contains(&(native_view.id, native_view.hitbox_id)));
    }

    #[cfg_attr(
        all(
            any(target_os = "linux", target_os = "freebsd"),
            not(any(feature = "x11", feature = "wayland"))
        ),
        allow(dead_code)
    )]
    pub fn batches(&self) -> impl Iterator<Item = PrimitiveBatch> + '_ {
        BatchIterator {
            shadows: &self.shadows,
            shadows_start: 0,
            quads: &self.quads,
            quads_start: 0,
            paths: &self.paths,
            paths_start: 0,
            underlines: &self.underlines,
            underlines_start: 0,
            monochrome_sprites: &self.monochrome_sprites,
            monochrome_sprites_start: 0,
            subpixel_sprites: &self.subpixel_sprites,
            subpixel_sprites_start: 0,
            polychrome_sprites: &self.polychrome_sprites,
            polychrome_sprites_start: 0,
            customs: &self.customs,
            customs_start: 0,
            surfaces: &self.surfaces,
            surfaces_start: 0,
            native_views: &self.native_views,
            native_views_start: 0,
        }
    }
}

/// Sorts small index permutations instead of the primitives themselves, then moves each
/// primitive into place once. Primitives are large, so a comparison sort that shuffles them
/// directly spends most of its time copying. Ties keep insertion order, as `sort_by_key`
/// does.
fn sort_in_place<T: Copy>(
    primitives: &mut [T],
    scratch: &mut SortScratch,
    key: impl Fn(&T) -> (u32, u32),
) {
    if primitives.is_sorted_by_key(&key) {
        return;
    }

    let len = primitives.len();
    let (mut min_major, mut min_minor) = key(&primitives[0]);
    let (mut max_major, mut max_minor) = (min_major, min_minor);
    for primitive in &primitives[1..] {
        let (major, minor) = key(primitive);
        min_major = min_major.min(major);
        max_major = max_major.max(major);
        min_minor = min_minor.min(minor);
        max_minor = max_minor.max(minor);
    }

    let max_buckets = len.saturating_mul(2).clamp(64, 8192);
    let major_span = ((max_major - min_major) as usize).checked_add(1);
    let minor_span = ((max_minor - min_minor) as usize).checked_add(1);
    let bucket_count = major_span
        .zip(minor_span)
        .and_then(|(maj, min)| maj.checked_mul(min));

    if len >= 16
        && let Some(bucket_count) = bucket_count
        && bucket_count <= max_buckets
    {
        let minor_span = minor_span.unwrap();
        scratch.counts.clear();
        scratch.counts.resize(bucket_count, 0);
        if minor_span == 1 {
            for primitive in primitives.iter() {
                let (major, _) = key(primitive);
                scratch.counts[(major - min_major) as usize] += 1;
            }
        } else {
            for primitive in primitives.iter() {
                let (major, minor) = key(primitive);
                let bucket =
                    (major - min_major) as usize * minor_span + (minor - min_minor) as usize;
                scratch.counts[bucket] += 1;
            }
        }

        let mut offset = 0u32;
        for count in &mut scratch.counts {
            let bucket_len = *count;
            *count = offset;
            offset += bucket_len;
        }

        if scratch.perm.len() < len {
            scratch.perm.resize(len, 0);
        }
        let perm = &mut scratch.perm[..len];
        if minor_span == 1 {
            for (index, primitive) in primitives.iter().enumerate() {
                let (major, _) = key(primitive);
                let bucket = (major - min_major) as usize;
                let target = scratch.counts[bucket] as usize;
                scratch.counts[bucket] = target as u32 + 1;
                perm[target] = index as u32;
            }
        } else {
            for (index, primitive) in primitives.iter().enumerate() {
                let (major, minor) = key(primitive);
                let bucket =
                    (major - min_major) as usize * minor_span + (minor - min_minor) as usize;
                let target = scratch.counts[bucket] as usize;
                scratch.counts[bucket] = target as u32 + 1;
                perm[target] = index as u32;
            }
        }

        apply_permutation(primitives, perm);
        return;
    }

    let keys = &mut scratch.keys;
    keys.clear();
    keys.extend(primitives.iter().enumerate().map(|(index, primitive)| {
        let (major, minor) = key(primitive);
        ((major as u64) << 32 | minor as u64, index as u32)
    }));
    keys.sort_unstable();

    // `keys[target].1` is the source index for `target`. Follow each cycle of that
    // permutation, marking visited slots by pointing them at themselves.
    for start in 0..len {
        if keys[start].1 as usize == start {
            continue;
        }
        let displaced = primitives[start];
        let mut target = start;
        loop {
            let source = keys[target].1 as usize;
            keys[target].1 = target as u32;
            if source == start {
                primitives[target] = displaced;
                break;
            }
            primitives[target] = primitives[source];
            target = source;
        }
    }
}

fn apply_permutation<T: Copy>(primitives: &mut [T], perm: &mut [u32]) {
    // `perm[target]` is the source index for `target`. Follow each cycle of that
    // permutation, marking visited slots by pointing them at themselves.
    for start in 0..primitives.len() {
        if perm[start] as usize == start {
            continue;
        }
        let displaced = primitives[start];
        let mut target = start;
        loop {
            let source = perm[target] as usize;
            perm[target] = target as u32;
            if source == start {
                primitives[target] = displaced;
                break;
            }
            primitives[target] = primitives[source];
            target = source;
        }
    }
}

/// The depth step between consecutive quads in a frame with `quad_count` quads.
pub fn quad_depth_scale(quad_count: usize) -> f32 {
    let denominator = (quad_count.min((1 << 24) - 1) + 1).next_power_of_two();
    1.0 / denominator as f32
}

/// Maps a quad's index in [`Scene::quads`] to depth, with greater values closer.
pub fn quad_depth(quad_id: u32, scale: f32) -> f32 {
    ((quad_id + 1) as f32 * scale).min(1.0)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Default)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
enum PrimitiveKind {
    Shadow,
    #[default]
    Quad,
    Path,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
    Custom,
    Surface,
    NativeView,
}

impl PrimitiveKind {
    /// We guarantee that overlapping primitives are drawn in paint order.
    /// But, to improve GPU draw batching, the renderer sorts primitives that
    /// share a draw order by kind, then by atlas texture, and only then in
    /// paint order. So, a primitive can only share the draw order of the
    /// topmost primitive it overlaps if that primitive's kind is at most the
    /// one returned here. Otherwise, it needs a new draw order.
    fn max_shared_kind(self) -> Self {
        match self {
            Self::MonochromeSprite => Self::Underline,
            Self::SubpixelSprite => Self::MonochromeSprite,
            Self::PolychromeSprite => Self::SubpixelSprite,
            kind @ (Self::Shadow
            | Self::Quad
            | Self::Path
            | Self::Underline
            | Self::Custom
            | Self::Surface
            | Self::NativeView) => kind,
        }
    }
}

/// Precomputed summary for a non-nested layer whose body holds only non-empty,
/// non-native-view primitives, enabling single-pass replay without re-scanning bounds.
#[derive(Clone, Copy)]
pub(crate) struct FlatLayerHeader {
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    len: u32,
}

#[derive(Clone)]
pub(crate) enum PaintOperation<C = ()> {
    Primitive(Primitive),
    AnimatedSprite(MonochromeSprite, SpriteAnimation),
    StartLayer,
    FlatLayer(FlatLayerHeader),
    EndLayer,
    Child(C),
}

/// Tracks an open `StartLayer` while recording paint operations so non-nested
/// layers collapse to [`PaintOperation::FlatLayer`] in O(1) on `pop_layer`
/// without re-scanning recorded primitives.
#[derive(Clone, Copy)]
pub(crate) struct OpenLayer {
    start_ix: usize,
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    len: u32,
    flat: bool,
}

impl OpenLayer {
    #[inline]
    pub(crate) fn new(start_ix: usize) -> Self {
        Self {
            start_ix,
            bounds: Bounds::default(),
            max_kind: PrimitiveKind::Shadow,
            max_shared_kind: PrimitiveKind::NativeView,
            len: 0,
            flat: true,
        }
    }

    #[inline]
    pub(crate) fn invalidate(&mut self) {
        self.flat = false;
    }

    #[inline]
    pub(crate) fn record_primitive(
        &mut self,
        primitive: &Primitive,
        clipped_bounds: Bounds<ScaledPixels>,
    ) {
        if !self.flat {
            return;
        }
        let kind = primitive.kind();
        if kind == PrimitiveKind::NativeView {
            self.flat = false;
            return;
        }
        let Some(next_len) = self.len.checked_add(1) else {
            self.flat = false;
            return;
        };
        self.bounds = if self.len == 0 {
            clipped_bounds
        } else {
            self.bounds.join(&clipped_bounds)
        };
        self.max_kind = self.max_kind.max(kind);
        self.max_shared_kind = self.max_shared_kind.min(kind.max_shared_kind());
        self.len = next_len;
    }

    #[inline]
    pub(crate) fn finish<C>(self, operations: &mut [PaintOperation<C>]) {
        if self.flat {
            operations[self.start_ix] = PaintOperation::FlatLayer(FlatLayerHeader {
                bounds: self.bounds,
                max_kind: self.max_kind,
                max_shared_kind: self.max_shared_kind,
                len: self.len,
            });
        }
    }
}

#[derive(Clone)]
#[expect(missing_docs)]
pub enum Primitive {
    Shadow(Shadow),
    Quad(Quad),
    Path(PaintedPath),
    Underline(Underline),
    MonochromeSprite(MonochromeSprite),
    SubpixelSprite(SubpixelSprite),
    PolychromeSprite(PolychromeSprite),
    Custom(PaintCustom),
    Surface(PaintSurface),
    NativeView(PaintNativeView),
}

#[expect(missing_docs)]
impl Primitive {
    fn kind(&self) -> PrimitiveKind {
        match self {
            Primitive::Shadow(_) => PrimitiveKind::Shadow,
            Primitive::Quad(_) => PrimitiveKind::Quad,
            Primitive::Path(_) => PrimitiveKind::Path,
            Primitive::Underline(_) => PrimitiveKind::Underline,
            Primitive::MonochromeSprite(_) => PrimitiveKind::MonochromeSprite,
            Primitive::SubpixelSprite(_) => PrimitiveKind::SubpixelSprite,
            Primitive::PolychromeSprite(_) => PrimitiveKind::PolychromeSprite,
            Primitive::Custom(_) => PrimitiveKind::Custom,
            Primitive::Surface(_) => PrimitiveKind::Surface,
            Primitive::NativeView(_) => PrimitiveKind::NativeView,
        }
    }

    pub fn bounds(&self) -> &Bounds<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.bounds,
            Primitive::Quad(quad) => &quad.bounds,
            Primitive::Path(path) => &path.bounds,
            Primitive::Underline(underline) => &underline.bounds,
            Primitive::MonochromeSprite(sprite) => &sprite.bounds,
            Primitive::SubpixelSprite(sprite) => &sprite.bounds,
            Primitive::PolychromeSprite(sprite) => &sprite.bounds,
            Primitive::Custom(custom) => &custom.bounds,
            Primitive::Surface(surface) => &surface.bounds,
            Primitive::NativeView(native_view) => &native_view.bounds,
        }
    }

    fn transformation(&self) -> TransformationMatrix {
        match self {
            Primitive::MonochromeSprite(sprite) => sprite.transformation,
            Primitive::SubpixelSprite(sprite) => sprite.transformation,
            Primitive::Shadow(_)
            | Primitive::Quad(_)
            | Primitive::Path(_)
            | Primitive::Underline(_)
            | Primitive::PolychromeSprite(_)
            | Primitive::Custom(_)
            | Primitive::Surface(_)
            | Primitive::NativeView(_) => TransformationMatrix::unit(),
        }
    }

    #[inline]
    pub(crate) fn clipped_bounds(&self) -> Bounds<ScaledPixels> {
        let bounds = match self {
            Primitive::MonochromeSprite(sprite) if !sprite.transformation.is_unit() => {
                sprite.transformation.transform_bounds(sprite.bounds)
            }
            Primitive::SubpixelSprite(sprite) if !sprite.transformation.is_unit() => {
                sprite.transformation.transform_bounds(sprite.bounds)
            }
            _ => *self.bounds(),
        };
        bounds.intersect(&self.content_mask().bounds)
    }

    pub fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.content_mask,
            Primitive::Quad(quad) => &quad.content_mask,
            Primitive::Path(path) => &path.paint.content_mask,
            Primitive::Underline(underline) => &underline.content_mask,
            Primitive::MonochromeSprite(sprite) => &sprite.content_mask,
            Primitive::SubpixelSprite(sprite) => &sprite.content_mask,
            Primitive::PolychromeSprite(sprite) => &sprite.content_mask,
            Primitive::Custom(custom) => &custom.content_mask,
            Primitive::Surface(surface) => &surface.content_mask,
            Primitive::NativeView(native_view) => &native_view.content_mask,
        }
    }

    pub(crate) fn content_mask_mut(&mut self) -> &mut ContentMask<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &mut shadow.content_mask,
            Primitive::Quad(quad) => &mut quad.content_mask,
            Primitive::Path(path) => &mut path.paint.content_mask,
            Primitive::Underline(underline) => &mut underline.content_mask,
            Primitive::MonochromeSprite(sprite) => &mut sprite.content_mask,
            Primitive::SubpixelSprite(sprite) => &mut sprite.content_mask,
            Primitive::PolychromeSprite(sprite) => &mut sprite.content_mask,
            Primitive::Custom(custom) => &mut custom.content_mask,
            Primitive::Surface(surface) => &mut surface.content_mask,
            Primitive::NativeView(native_view) => &mut native_view.content_mask,
        }
    }
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
struct BatchIterator<'a> {
    shadows: &'a [Shadow],
    shadows_start: usize,
    quads: &'a [Quad],
    quads_start: usize,
    paths: &'a [PaintedPath],
    paths_start: usize,
    underlines: &'a [Underline],
    underlines_start: usize,
    monochrome_sprites: &'a [MonochromeSprite],
    monochrome_sprites_start: usize,
    subpixel_sprites: &'a [SubpixelSprite],
    subpixel_sprites_start: usize,
    polychrome_sprites: &'a [PolychromeSprite],
    polychrome_sprites_start: usize,
    customs: &'a [PaintCustom],
    customs_start: usize,
    surfaces: &'a [PaintSurface],
    surfaces_start: usize,
    native_views: &'a [PaintNativeView],
    native_views_start: usize,
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[inline]
fn advance_batch_end<T>(
    slice: &[T],
    start: usize,
    max_order: DrawOrder,
    order: impl Fn(&T) -> DrawOrder,
) -> usize {
    let next = start + 1;
    if next >= slice.len() || order(&slice[next]) > max_order {
        return next;
    }
    if order(&slice[slice.len() - 1]) <= max_order {
        return slice.len();
    }
    next + slice[next..].partition_point(|item| order(item) <= max_order)
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[inline]
fn advance_sprite_batch_end<T>(
    slice: &[T],
    start: usize,
    max_order: DrawOrder,
    texture_id: AtlasTextureId,
    order_and_texture: impl Fn(&T) -> (DrawOrder, AtlasTextureId),
) -> usize {
    let mut end = start + 1;
    while end < slice.len() {
        let (order, tex) = order_and_texture(&slice[end]);
        if order > max_order || tex != texture_id {
            break;
        }
        end += 1;
    }
    end
}

impl<'a> Iterator for BatchIterator<'a> {
    type Item = PrimitiveBatch;

    fn next(&mut self) -> Option<Self::Item> {
        let mut min1_key = u64::MAX;
        let mut min1_kind = PrimitiveKind::Shadow;
        let mut min2_key = u64::MAX;

        macro_rules! check_kind {
            ($slice:expr, $start:expr, $kind:expr) => {
                if let Some(item) = $slice.get($start) {
                    let key = ((item.order as u64) << 4) | ($kind as u64);
                    if key < min1_key {
                        min2_key = min1_key;
                        min1_key = key;
                        min1_kind = $kind;
                    } else if key < min2_key {
                        min2_key = key;
                    }
                }
            };
        }

        check_kind!(self.shadows, self.shadows_start, PrimitiveKind::Shadow);
        check_kind!(self.quads, self.quads_start, PrimitiveKind::Quad);
        check_kind!(self.paths, self.paths_start, PrimitiveKind::Path);
        check_kind!(
            self.underlines,
            self.underlines_start,
            PrimitiveKind::Underline
        );
        check_kind!(
            self.monochrome_sprites,
            self.monochrome_sprites_start,
            PrimitiveKind::MonochromeSprite
        );
        check_kind!(
            self.subpixel_sprites,
            self.subpixel_sprites_start,
            PrimitiveKind::SubpixelSprite
        );
        check_kind!(
            self.polychrome_sprites,
            self.polychrome_sprites_start,
            PrimitiveKind::PolychromeSprite
        );
        check_kind!(self.customs, self.customs_start, PrimitiveKind::Custom);
        check_kind!(self.surfaces, self.surfaces_start, PrimitiveKind::Surface);
        check_kind!(
            self.native_views,
            self.native_views_start,
            PrimitiveKind::NativeView
        );

        if min1_key == u64::MAX {
            return None;
        }

        let batch_kind = min1_kind;
        let max_order = if min2_key == u64::MAX {
            u32::MAX
        } else {
            let second_order = (min2_key >> 4) as u32;
            let second_kind = min2_key & 0xF;
            if (batch_kind as u64) < second_kind {
                second_order
            } else {
                second_order - 1
            }
        };

        match batch_kind {
            PrimitiveKind::Shadow => {
                let start = self.shadows_start;
                let end = advance_batch_end(self.shadows, start, max_order, |s| s.order);
                self.shadows_start = end;
                Some(PrimitiveBatch::Shadows(start..end))
            }
            PrimitiveKind::Quad => {
                let start = self.quads_start;
                let end = advance_batch_end(self.quads, start, max_order, |q| q.order);
                self.quads_start = end;
                Some(PrimitiveBatch::Quads(start..end))
            }
            PrimitiveKind::Path => {
                let start = self.paths_start;
                let end = advance_batch_end(self.paths, start, max_order, |p| p.order);
                self.paths_start = end;
                Some(PrimitiveBatch::Paths(start..end))
            }
            PrimitiveKind::Underline => {
                let start = self.underlines_start;
                let end = advance_batch_end(self.underlines, start, max_order, |u| u.order);
                self.underlines_start = end;
                Some(PrimitiveBatch::Underlines(start..end))
            }
            PrimitiveKind::MonochromeSprite => {
                let start = self.monochrome_sprites_start;
                let texture_id = self.monochrome_sprites[start].tile.texture_id;
                let end = advance_sprite_batch_end(
                    self.monochrome_sprites,
                    start,
                    max_order,
                    texture_id,
                    |s| (s.order, s.tile.texture_id),
                );
                self.monochrome_sprites_start = end;
                Some(PrimitiveBatch::MonochromeSprites {
                    texture_id,
                    range: start..end,
                })
            }
            PrimitiveKind::SubpixelSprite => {
                let start = self.subpixel_sprites_start;
                let texture_id = self.subpixel_sprites[start].tile.texture_id;
                let end = advance_sprite_batch_end(
                    self.subpixel_sprites,
                    start,
                    max_order,
                    texture_id,
                    |s| (s.order, s.tile.texture_id),
                );
                self.subpixel_sprites_start = end;
                Some(PrimitiveBatch::SubpixelSprites {
                    texture_id,
                    range: start..end,
                })
            }
            PrimitiveKind::PolychromeSprite => {
                let start = self.polychrome_sprites_start;
                let texture_id = self.polychrome_sprites[start].tile.texture_id;
                let end = advance_sprite_batch_end(
                    self.polychrome_sprites,
                    start,
                    max_order,
                    texture_id,
                    |s| (s.order, s.tile.texture_id),
                );
                self.polychrome_sprites_start = end;
                Some(PrimitiveBatch::PolychromeSprites {
                    texture_id,
                    range: start..end,
                })
            }
            PrimitiveKind::Custom => {
                let start = self.customs_start;
                let end = advance_batch_end(self.customs, start, max_order, |c| c.order);
                self.customs_start = end;
                Some(PrimitiveBatch::Customs(start..end))
            }
            PrimitiveKind::Surface => {
                let start = self.surfaces_start;
                let end = advance_batch_end(self.surfaces, start, max_order, |s| s.order);
                self.surfaces_start = end;
                Some(PrimitiveBatch::Surfaces(start..end))
            }
            PrimitiveKind::NativeView => {
                let start = self.native_views_start;
                let end = advance_batch_end(self.native_views, start, max_order, |n| n.order);
                self.native_views_start = end;
                Some(PrimitiveBatch::NativeViews(start..end))
            }
        }
    }
}

#[derive(Debug)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[allow(missing_docs)]
pub enum PrimitiveBatch {
    Shadows(Range<usize>),
    Quads(Range<usize>),
    Paths(Range<usize>),
    Underlines(Range<usize>),
    MonochromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    SubpixelSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    PolychromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    Customs(Range<usize>),
    Surfaces(Range<usize>),
    NativeViews(Range<usize>),
}

impl PrimitiveBatch {
    #[expect(missing_docs)]
    pub fn label(&self) -> String {
        match self {
            Self::Shadows(range) => format!("shadows ({})", range.len()),
            Self::Quads(range) => format!("quads ({})", range.len()),
            Self::Paths(range) => format!("paths ({})", range.len()),
            Self::Underlines(range) => format!("underlines ({})", range.len()),
            Self::MonochromeSprites { texture_id, range } => {
                format!(
                    "monochrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::SubpixelSprites { texture_id, range } => {
                format!(
                    "subpixel sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::PolychromeSprites { texture_id, range } => {
                format!(
                    "polychrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::Customs(range) => format!("customs ({})", range.len()),
            Self::Surfaces(range) => format!("surfaces ({})", range.len()),
            Self::NativeViews(range) => format!("native views ({})", range.len()),
        }
    }
}

#[derive(Default, Debug, Copy, Clone, PartialEq, Hash)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Quad {
    pub order: DrawOrder,
    pub border_style: BorderStyle,
    pub corner_curve: CornerCurve,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub background: Background,
    pub border_color: Hsla,
    pub corner_radii: Corners<ScaledPixels>,
    pub border_widths: Edges<ScaledPixels>,
}

impl From<Quad> for Primitive {
    fn from(quad: Quad) -> Self {
        Primitive::Quad(quad)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Hash)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Underline {
    pub order: DrawOrder,
    /// The requested thickness in device pixels, before `thickness` is rounded to whole device
    /// pixels. A wavy underline's period and amplitude scale with it, so the wave keeps its
    /// logical size at every scale factor.
    pub wave_thickness: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub thickness: ScaledPixels,
    pub wavy: PaddedBool32,
}

impl From<Underline> for Primitive {
    fn from(underline: Underline) -> Self {
        Primitive::Underline(underline)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Hash)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Shadow {
    pub order: DrawOrder,
    pub blur_radius: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub shape_bounds: Bounds<ScaledPixels>,
    pub shape_corner_radii: Corners<ScaledPixels>,
    pub inset: PaddedBool32,
    pub corner_curve: CornerCurve,
    pub pad: u16, // align to 8 bytes
}

impl From<Shadow> for Primitive {
    fn from(shadow: Shadow) -> Self {
        Primitive::Shadow(shadow)
    }
}

/// The style of a border.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[repr(u16)]
pub enum BorderStyle {
    /// A solid border.
    #[default]
    Solid = 0,
    /// A dashed border.
    Dashed = 1,
}

/// The curve that rounded corners follow.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum CornerCurve {
    /// A quarter of a circle.
    #[default]
    Circular = 0,
    /// The curve that Core Animation draws for `kCACornerCurveContinuous`. It leaves the edges
    /// up to about 1.53 radii before the corner, or halfway along a side shorter than that.
    Continuous = 1,
}

#[derive(Copy, Clone, Debug, PartialEq, Hash)]
#[repr(C)]
#[expect(missing_docs)]
pub struct MonochromeSprite {
    pub order: DrawOrder,
    pub animation: SpriteAnimationId,
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

/// Refers to an animation of the scene a sprite is inserted into.
///
/// A single `u32` so it fits the sprite's existing padding and leaves the
/// instance layout unchanged on every backend; renderers ignore it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct SpriteAnimationId(u32);

impl SpriteAnimationId {
    /// No animation.
    pub const NONE: Self = Self(u32::MAX);
}

impl Default for SpriteAnimationId {
    fn default() -> Self {
        Self::NONE
    }
}

/// A [`TimedTransformation`] the window applies to a sprite right before
/// every present, so the scene can be presented again without being redrawn.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SpriteAnimation {
    transformation: TimedTransformation,
    center: Point<Pixels>,
    scale_factor: f32,
    base_color: Hsla,
    sprite_index: usize,
}

impl SpriteAnimation {
    pub(crate) fn new(
        transformation: TimedTransformation,
        center: Point<Pixels>,
        scale_factor: f32,
    ) -> Self {
        Self {
            transformation,
            center,
            scale_factor,
            base_color: Hsla::default(),
            sprite_index: usize::MAX,
        }
    }
}

impl From<MonochromeSprite> for Primitive {
    fn from(sprite: MonochromeSprite) -> Self {
        Primitive::MonochromeSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Hash)]
#[repr(C)]
#[expect(missing_docs)]
pub struct SubpixelSprite {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

impl From<SubpixelSprite> for Primitive {
    fn from(sprite: SubpixelSprite) -> Self {
        Primitive::SubpixelSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PolychromeSprite {
    pub order: DrawOrder,
    pub corner_curve: CornerCurve,
    #[doc = "Reserved. Initialize to zero for straight alpha and use `with_premultiplied_alpha` to opt in."]
    pub pad: u16,
    pub tile: AtlasTile,
    pub grayscale: PaddedBool32,
    pub opacity: f32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
}

impl PolychromeSprite {
    #[doc = "Filter premultiplied BGRA texels before converting the sample to straight alpha."]
    pub fn with_premultiplied_alpha(mut self) -> Self {
        self.pad = 1;
        self
    }
}

impl Hash for PolychromeSprite {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let Self {
            order,
            corner_curve,
            pad,
            tile,
            grayscale,
            opacity,
            bounds,
            content_mask,
            corner_radii,
        } = self;
        order.hash(state);
        corner_curve.hash(state);
        pad.hash(state);
        tile.hash(state);
        grayscale.hash(state);
        canonical_float_bits(*opacity).hash(state);
        bounds.hash(state);
        content_mask.hash(state);
        corner_radii.hash(state);
    }
}

impl From<PolychromeSprite> for Primitive {
    fn from(sprite: PolychromeSprite) -> Self {
        Primitive::PolychromeSprite(sprite)
    }
}

#[derive(Clone, Copy)]
#[allow(missing_docs)]
pub struct CustomPass<'a> {
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub source: &'static str,
    pub vertex: &'static str,
    pub fragment: &'static str,
    pub uniforms: &'a [f32],
    pub vertices: &'a [f32],
    pub vertex_count: u32,
}

#[derive(Clone)]
#[allow(missing_docs)]
pub struct PaintCustom {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub reads_target: bool,
    pub data: Rc<dyn std::any::Any>,
}

#[allow(missing_docs)]
impl PaintCustom {
    pub fn scissor(&self, width: u32, height: u32) -> Option<[u32; 4]> {
        let clip = self.bounds.intersect(&self.content_mask.bounds);
        let x = clip.origin.x.0.round() as u32;
        let y = clip.origin.y.0.round() as u32;
        let right = (clip.right().0.round() as u32).min(width);
        let bottom = (clip.bottom().0.round() as u32).min(height);
        (x < right && y < bottom).then(|| [x, y, right - x, bottom - y])
    }
}

impl From<PaintCustom> for Primitive {
    fn from(custom: PaintCustom) -> Self {
        Primitive::Custom(custom)
    }
}

#[derive(Clone, Debug)]
#[allow(missing_docs)]
pub struct PaintSurface {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub image_buffer: objc2_core_foundation::CFRetained<objc2_core_video::CVPixelBuffer>,
}

impl From<PaintSurface> for Primitive {
    fn from(surface: PaintSurface) -> Self {
        Primitive::Surface(surface)
    }
}

/// Identifies a [`crate::Hitbox`] within its window.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct HitboxId(u64);

impl HitboxId {
    pub(crate) const FIRST: Self = Self(0);

    pub(crate) fn next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }

    /// A placeholder for tests where the identity of the hitbox does not matter.
    #[cfg(any(test, feature = "test-support"))]
    pub const fn placeholder() -> Self {
        Self::FIRST
    }
}

/// Identifies a [`crate::NativeView`] within its window.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct NativeViewId(u64);

impl NativeViewId {
    pub(crate) const FIRST: Self = Self(0);

    pub(crate) fn next(self) -> Self {
        Self(self.0 + 1)
    }

    /// Makes an ID for a test that needs one without a window to attach a view to.
    #[cfg(any(test, feature = "test-support"))]
    pub fn for_test(id: u64) -> Self {
        Self(id)
    }
}

/// Where a platform view shows through the scene.
///
/// The view sits beneath the window's rendered content, so the renderer
/// erases everything painted earlier within these bounds, and everything
/// painted later covers the view. The view is therefore treated as opaque.
#[derive(Clone, Copy, Debug)]
pub struct PaintNativeView {
    /// The view's position among the scene's other primitives.
    pub order: DrawOrder,
    /// The view these bounds belong to.
    pub id: NativeViewId,
    /// The hitbox that decides whether a mouse position reaches the view.
    pub hitbox_id: HitboxId,
    /// Where the view is laid out, before clipping.
    pub bounds: Bounds<ScaledPixels>,
    /// The clip applied to the view.
    pub content_mask: ContentMask<ScaledPixels>,
    /// The color to show where the view has not caught up with these bounds,
    /// or a transparent color for none.
    pub background: Hsla,
}

impl From<PaintNativeView> for Primitive {
    fn from(native_view: PaintNativeView) -> Self {
        Primitive::NativeView(native_view)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Hash)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathPaint {
    /// The path's bounds, in device pixels.
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Background,
    pub even_odd: PaddedBool32,
    pub pad: u32, // align to 8 bytes
}

#[derive(Clone, Debug, PartialEq)]
#[expect(missing_docs)]
pub struct PaintedPath {
    order: DrawOrder,
    bounds: Bounds<ScaledPixels>,
    tiles: Rc<PathTiles>,
    paint: PathPaint,
}

#[expect(missing_docs)]
impl PaintedPath {
    /// Bins `path` into tiles, to be filled with `color` within `content_mask`.
    pub fn new(
        path: Path,
        scale_factor: f32,
        content_mask: ContentMask<Pixels>,
        color: Background,
    ) -> Self {
        Self::scaled(path, scale_factor, content_mask.scale(scale_factor), color)
    }

    /// Like [`Self::new`], with a `content_mask` already in device pixels.
    pub(crate) fn scaled(
        path: Path,
        scale_factor: f32,
        content_mask: ContentMask<ScaledPixels>,
        color: Background,
    ) -> Self {
        let mut tiles = path.bin(scale_factor);
        tiles.retain_visible(content_mask.bounds);
        let paint = PathPaint {
            bounds: tiles.bounds(),
            content_mask,
            color,
            even_odd: path.even_odd().into(),
            pad: 0,
        };
        Self {
            order: 0,
            bounds: tiles.painted_bounds(),
            tiles: Rc::new(tiles),
            paint,
        }
    }

    pub fn bounds(&self) -> Bounds<ScaledPixels> {
        self.bounds
    }

    pub fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        &self.paint.content_mask
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.tiles().len()
    }

    pub fn append_to(
        &self,
        paints: &mut Vec<PathPaint>,
        curves: &mut Vec<PathCurve>,
        tiles: &mut Vec<PathTile>,
    ) {
        let paint_index = paints.len() as u32;
        let curve_start = curves.len() as u32;
        paints.push(self.paint);
        curves.extend_from_slice(self.tiles.curves());
        tiles.extend(self.tiles.tiles().iter().map(|tile| PathTile {
            paint: paint_index,
            curve_start: curve_start + tile.curve_start,
            ..*tile
        }));
    }
}

impl From<PaintedPath> for Primitive {
    fn from(path: PaintedPath) -> Self {
        Primitive::Path(path)
    }
}

#[derive(Copy, Clone, Debug)]
struct Occluder {
    quad_index: usize,
    order: DrawOrder,
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
    area: f32,
}

impl Occluder {
    #[inline]
    fn contains(&self, other: &Self) -> bool {
        other.left >= self.left
            && other.top >= self.top
            && other.right <= self.right
            && other.bottom <= self.bottom
    }

    #[inline]
    fn from_quad(quad_index: usize, quad: &Quad) -> Option<Self> {
        // Reject quads too small to reach 64 px after clipping and the 1 px AA inset
        // before touching style fields or computing the clipped rectangle.
        if !(quad.bounds.size.width.0 >= 65.5 && quad.bounds.size.height.0 >= 65.5) {
            return None;
        }
        if quad.background.tag != crate::color::BackgroundTag::Solid
            || quad.background.solid.a < 1.0
            || quad.corner_radii.top_left.0 > 0.0
            || quad.corner_radii.top_right.0 > 0.0
            || quad.corner_radii.bottom_right.0 > 0.0
            || quad.corner_radii.bottom_left.0 > 0.0
            || quad.border_widths.top.0 > 0.0
            || quad.border_widths.right.0 > 0.0
            || quad.border_widths.bottom.0 > 0.0
            || quad.border_widths.left.0 > 0.0
        {
            return None;
        }
        // Intersect with content_mask and inset by 1 px so subpixel / AA edge pixels are never culled.
        let bounds = quad.bounds;
        let mask = quad.content_mask.bounds;
        let left = bounds.origin.x.0.max(mask.origin.x.0) + 1.0;
        let top = bounds.origin.y.0.max(mask.origin.y.0) + 1.0;
        let right = (bounds.origin.x.0 + bounds.size.width.0)
            .min(mask.origin.x.0 + mask.size.width.0)
            - 1.0;
        let bottom = (bounds.origin.y.0 + bounds.size.height.0)
            .min(mask.origin.y.0 + mask.size.height.0)
            - 1.0;
        let width = right - left;
        let height = bottom - top;
        // Skip tiny occluders so dense text scenes with many row fills avoid scanning them.
        if !(width >= 64.0 && height >= 64.0) {
            return None;
        }
        Some(Self {
            quad_index,
            order: quad.order,
            left,
            top,
            right,
            bottom,
            area: width * height,
        })
    }
}

#[inline]
fn cull_copy_by_order<T: Copy>(
    items: &mut Vec<T>,
    occluders: &[Occluder],
    prefix_unions: &[(f32, f32, f32, f32)],
    allow_equal_order: bool,
    order_of: impl Fn(&T) -> DrawOrder,
    bounds_of: impl Fn(&T) -> Option<Bounds<ScaledPixels>>,
    mask_of: impl Fn(&T) -> &ContentMask<ScaledPixels>,
) -> usize {
    let max_order = occluders[0].order;
    let limit = if allow_equal_order {
        prefix_len_le(items, max_order, &order_of)
    } else {
        prefix_len_lt(items, max_order, &order_of)
    };
    if limit == 0 {
        return 0;
    }
    if occluders.len() == 1 {
        let occ = occluders[0];
        return cull_copy_prefix(items, limit, |_, item| {
            let Some(bounds) = bounds_of(item) else {
                return false;
            };
            is_occluded_by_single(&occ, bounds, mask_of(item))
        });
    }
    let mut active_len = occluders.len();
    let mut active_union = prefix_unions[active_len - 1];
    let mut last_order = occluders[active_len - 1].order;
    cull_copy_prefix(items, limit, |_, item| {
        let Some(bounds) = bounds_of(item) else {
            return false;
        };
        let order = order_of(item);
        let past_last = if allow_equal_order {
            order > last_order
        } else {
            order >= last_order
        };
        if past_last && active_len > 1 {
            while active_len > 1
                && (occluders[active_len - 1].order < order
                    || (!allow_equal_order && occluders[active_len - 1].order == order))
            {
                active_len -= 1;
            }
            active_union = prefix_unions[active_len - 1];
            last_order = occluders[active_len - 1].order;
        }
        is_occluded_by_active(
            &occluders[..active_len],
            active_union,
            bounds,
            mask_of(item),
        )
    })
}

#[inline]
fn prefix_len_lt<T>(items: &[T], max_order: DrawOrder, order: impl Fn(&T) -> DrawOrder) -> usize {
    if items.first().is_none_or(|item| order(item) >= max_order) {
        0
    } else if order(items.last().unwrap()) < max_order {
        items.len()
    } else {
        items.partition_point(|item| order(item) < max_order)
    }
}

#[inline]
fn prefix_len_le<T>(items: &[T], max_order: DrawOrder, order: impl Fn(&T) -> DrawOrder) -> usize {
    if items.first().is_none_or(|item| order(item) > max_order) {
        0
    } else if order(items.last().unwrap()) <= max_order {
        items.len()
    } else {
        items.partition_point(|item| order(item) <= max_order)
    }
}

#[inline]
fn cull_copy_prefix<T: Copy>(
    items: &mut Vec<T>,
    limit: usize,
    mut should_cull: impl FnMut(usize, &T) -> bool,
) -> usize {
    let prefix = &mut items[..limit];
    let mut write = 0usize;
    for read in 0..prefix.len() {
        if !should_cull(read, &prefix[read]) {
            if write != read {
                prefix[write] = prefix[read];
            }
            write += 1;
        }
    }
    let removed = limit - write;
    if removed > 0 {
        let len = items.len();
        items.copy_within(limit..len, write);
        items.truncate(len - removed);
    }
    removed
}

fn cull_prefix_drop<T>(
    items: &mut Vec<T>,
    limit: usize,
    mut should_cull: impl FnMut(&T) -> bool,
) -> usize {
    let prefix = &mut items[..limit];
    let mut write = 0usize;
    for read in 0..prefix.len() {
        if !should_cull(&prefix[read]) {
            if write != read {
                prefix.swap(write, read);
            }
            write += 1;
        }
    }
    let removed = limit - write;
    if removed > 0 {
        items.drain(write..limit);
    }
    removed
}

#[inline(always)]
fn clipped_rect(
    bounds: Bounds<ScaledPixels>,
    content_mask: &ContentMask<ScaledPixels>,
) -> Option<(f32, f32, f32, f32)> {
    let left = bounds.origin.x.0.max(content_mask.bounds.origin.x.0);
    let top = bounds.origin.y.0.max(content_mask.bounds.origin.y.0);
    let right = (bounds.origin.x.0 + bounds.size.width.0)
        .min(content_mask.bounds.origin.x.0 + content_mask.bounds.size.width.0);
    let bottom = (bounds.origin.y.0 + bounds.size.height.0)
        .min(content_mask.bounds.origin.y.0 + content_mask.bounds.size.height.0);
    (right > left && bottom > top).then_some((left, top, right, bottom))
}

#[inline(always)]
fn is_occluded_by_single(
    occ: &Occluder,
    bounds: Bounds<ScaledPixels>,
    content_mask: &ContentMask<ScaledPixels>,
) -> bool {
    let Some((left, top, right, bottom)) = clipped_rect(bounds, content_mask) else {
        return true;
    };
    left >= occ.left && top >= occ.top && right <= occ.right && bottom <= occ.bottom
}

#[inline(always)]
fn is_occluded_by_active(
    active: &[Occluder],
    union: (f32, f32, f32, f32),
    bounds: Bounds<ScaledPixels>,
    content_mask: &ContentMask<ScaledPixels>,
) -> bool {
    let Some((left, top, right, bottom)) = clipped_rect(bounds, content_mask) else {
        return true;
    };
    if left < union.0 || top < union.1 || right > union.2 || bottom > union.3 {
        return false;
    }
    if active.len() == 1 {
        return true;
    }
    for occ in active {
        if left >= occ.left && top >= occ.top && right <= occ.right && bottom <= occ.bottom {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{point, size};

    fn square(x: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(0.)),
            size: size(ScaledPixels(10.), ScaledPixels(10.)),
        }
    }

    fn quad(x: f32) -> Quad {
        Quad {
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            ..Default::default()
        }
    }

    fn underline(x: f32) -> Underline {
        Underline {
            order: 0,
            wave_thickness: ScaledPixels(1.),
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            color: Hsla::default(),
            thickness: ScaledPixels(1.),
            wavy: false.into(),
        }
    }

    #[test]
    fn counts_finished_instances_not_layer_commands_or_batches() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(quad(100.));
        scene.insert_primitive(underline(200.));
        scene.pop_layer();
        scene.finish();
        let counts = scene.primitive_counts();
        assert_eq!(counts.quads, 2);
        assert_eq!(counts.underlines, 1);
        assert_eq!(counts.total(), 3);
        scene.clear();
        assert_eq!(scene.primitive_counts().total(), 0);
    }

    fn batch_labels(scene: &mut Scene) -> Vec<String> {
        scene.finish();
        scene.batches().map(|batch| batch.label()).collect()
    }

    fn draw_orders(scene: &Scene) -> [Vec<DrawOrder>; 3] {
        [
            scene.quads.iter().map(|quad| quad.order).collect(),
            scene
                .underlines
                .iter()
                .map(|underline| underline.order)
                .collect(),
            scene.native_views.iter().map(|view| view.order).collect(),
        ]
    }

    #[test]
    fn a_native_view_in_a_layer_is_covered_by_what_the_layer_paints_after_it() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id: HitboxId::placeholder(),
            bounds: square(0.),
            content_mask: ContentMask { bounds: square(0.) },
            background: Hsla::default(),
        });
        scene.insert_primitive(quad(0.));
        // A quad beside the view shares nothing with it, so it isn't held back.
        scene.insert_primitive(quad(20.));
        scene.pop_layer();
        assert_eq!(
            batch_labels(&mut scene),
            ["quads (1)", "native views (1)", "quads (2)"]
        );
    }

    #[test]
    fn a_native_view_painted_twice_is_kept_where_it_was_painted_first() {
        let native_view = |hitbox_id: HitboxId, x: f32| PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id,
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            background: Hsla::default(),
        };
        let first_hitbox = HitboxId::placeholder();
        let second_hitbox = first_hitbox.next();
        let mut scene = Scene::default();
        // The quad can't be drawn with the underline it covers, so the first
        // occurrence, painted over both, is drawn after the second, which
        // overlaps nothing.
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(native_view(first_hitbox, 0.));
        scene.insert_primitive(native_view(second_hitbox, 20.));
        scene.finish();

        let shown = scene
            .native_views
            .iter()
            .map(|native_view| native_view.bounds)
            .collect::<Vec<_>>();
        assert_eq!(shown, [square(0.)]);
    }

    #[test]
    fn layers_are_drawn_in_paint_order() {
        // A quad painted after a layer goes above it.
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(underline(5.));
        scene.pop_layer();
        scene.insert_primitive(quad(5.));
        assert_eq!(
            batch_labels(&mut scene),
            ["quads (1)", "underlines (2)", "quads (1)"]
        );

        // A layer goes above the layer painted before it.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.pop_layer();
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (1)", "quads (1)"]);
    }

    #[test]
    fn nested_layers_are_drawn_above_their_parents() {
        // A layer has one draw order, so what it paints after a nested layer
        // still goes below that layer.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        scene.insert_primitive(underline(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (2)", "quads (1)"]);

        // The same holds when the nested layer shares its parent's order.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        scene.insert_primitive(quad(8.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["quads (3)"]);
        assert_eq!(
            scene
                .quads
                .iter()
                .map(|quad| quad.bounds)
                .collect::<Vec<_>>(),
            [square(0.), square(8.), square(5.)]
        );

        // A layer goes above the layers nested in the layer before it.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.pop_layer();
        scene.pop_layer();
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (1)", "quads (1)"]);
    }

    #[test]
    fn replayed_layers_preserve_batching_across_frames() {
        let native_view = PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id: HitboxId::placeholder(),
            bounds: square(0.),
            content_mask: ContentMask { bounds: square(0.) },
            background: Hsla::default(),
        };

        let mut direct = Scene::default();
        direct.insert_primitive(quad(0.));
        // Flat layer (fast path on replay).
        direct.push_layer();
        direct.insert_primitive(underline(0.));
        direct.insert_primitive(underline(5.));
        direct.pop_layer();
        // Empty layer.
        direct.push_layer();
        direct.pop_layer();
        // Nested layer (fallback path on replay).
        direct.push_layer();
        direct.insert_primitive(underline(0.));
        direct.push_layer();
        direct.insert_primitive(quad(5.));
        direct.pop_layer();
        direct.insert_primitive(underline(5.));
        direct.pop_layer();
        // Layer with a native view (fallback path on replay).
        direct.push_layer();
        direct.insert_primitive(quad(0.));
        direct.insert_primitive(native_view);
        direct.insert_primitive(quad(0.));
        direct.pop_layer();

        let mut operations: Vec<PaintOperation<()>> = Vec::new();
        let mut open_layers: Vec<OpenLayer> = Vec::new();
        let push_layer = |ops: &mut Vec<PaintOperation<()>>, layers: &mut Vec<OpenLayer>| {
            if let Some(outer) = layers.last_mut() {
                outer.invalidate();
            }
            layers.push(OpenLayer::new(ops.len()));
            ops.push(PaintOperation::StartLayer);
        };
        let push_primitive = |ops: &mut Vec<PaintOperation<()>>,
                              layers: &mut Vec<OpenLayer>,
                              primitive: Primitive| {
            let clipped = primitive.clipped_bounds();
            if let Some(layer) = layers.last_mut() {
                layer.record_primitive(&primitive, clipped);
            }
            ops.push(PaintOperation::Primitive(primitive));
        };
        let pop_layer = |ops: &mut Vec<PaintOperation<()>>, layers: &mut Vec<OpenLayer>| {
            if let Some(layer) = layers.pop() {
                layer.finish(ops);
            }
            ops.push(PaintOperation::EndLayer);
        };

        push_primitive(&mut operations, &mut open_layers, quad(0.).into());
        // Flat layer (collapsed into FlatLayer header).
        push_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, underline(0.).into());
        push_primitive(&mut operations, &mut open_layers, underline(5.).into());
        pop_layer(&mut operations, &mut open_layers);
        assert!(matches!(operations[1], PaintOperation::FlatLayer(_)));
        // Empty layer (collapsed into empty FlatLayer header).
        push_layer(&mut operations, &mut open_layers);
        pop_layer(&mut operations, &mut open_layers);
        // Nested layer (stays StartLayer).
        push_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, underline(0.).into());
        push_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, quad(5.).into());
        pop_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, underline(5.).into());
        pop_layer(&mut operations, &mut open_layers);
        // Layer with a native view (stays StartLayer).
        push_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, quad(0.).into());
        push_primitive(&mut operations, &mut open_layers, native_view.into());
        push_primitive(&mut operations, &mut open_layers, quad(0.).into());
        pop_layer(&mut operations, &mut open_layers);

        let expected = batch_labels(&mut direct);

        // Replay twice in a row to verify repeated replays preserve batching.
        for _ in 0..2 {
            let mut replayed = Scene::default();
            replayed.replay_operations(&operations, &mut |_, _| {});
            assert_eq!(batch_labels(&mut replayed), expected);
            assert_eq!(draw_orders(&replayed), draw_orders(&direct));
        }

        // Replaying a flat layer inside an already-open layer falls back cleanly.
        let mut nested = Scene::default();
        nested.push_layer();
        nested.replay_operations(&operations, &mut |_, _| {});
        nested.pop_layer();
        nested.finish();
        assert_eq!(nested.quads.len(), direct.quads.len());
        assert_eq!(nested.underlines.len(), direct.underlines.len());
        assert_eq!(nested.native_views.len(), direct.native_views.len());
    }

    #[gpui::test]
    fn views_report_culled_primitives_and_custom_passes(cx: &mut crate::TestAppContext) {
        use crate::{AppContext as _, IntoElement, Styled as _, px};

        struct Culled;
        impl crate::Render for Culled {
            fn render(
                &mut self,
                _: &mut crate::Window,
                _: &mut crate::Context<Self>,
            ) -> impl IntoElement {
                crate::canvas(
                    |_, _, _| {},
                    |_, _, window, _| {
                        window.paint_layer(|window| {
                            window.paint_quad(crate::fill(
                                Bounds::new(point(px(-100.), px(0.)), size(px(10.), px(10.))),
                                crate::red(),
                            ));
                        });
                    },
                )
                .size_full()
            }
        }

        let window = cx.add_window(|_, _| Culled);
        cx.update_window(window.into(), |_, window, cx| {
            window.refresh();
            window.draw(cx).clear(cx);
            let scene = &mut window.rendered_frame.scene;
            assert_eq!(scene.culled_primitives(), 1);
            assert_eq!(scene.culled_layers(), 1);

            let before = scene.len();
            let bounds = square(0.);
            scene.insert_primitive(PaintCustom {
                order: 0,
                bounds,
                content_mask: ContentMask { bounds },
                reads_target: false,
                data: Rc::new(()),
            });
            assert_eq!(scene.len(), before + 1);
            assert_eq!(scene.primitive_counts().customs, 1);
        })
        .unwrap();
    }

    #[test]
    fn fully_clipped_nested_layers_are_culled_without_disturbing_draw_order() {
        use crate::px;
        let mut scene = Scene::default();
        let mut reference = Scene::default();

        for i in 0..100 {
            scene.push_layer();
            let hidden = i % 2 == 0;
            let bounds = Bounds {
                origin: point(px(if hidden { 2500. } else { i as f32 }), px(0.)),
                size: size(px(10.), px(10.)),
            };
            let content_mask = ContentMask {
                bounds: Bounds {
                    origin: point(px(0.), px(0.)),
                    size: size(px(1920.), px(1080.)),
                },
            };
            scene.insert_primitive(Quad {
                order: 0,
                border_style: BorderStyle::Solid,
                corner_curve: Default::default(),
                bounds: bounds.scale(1.),
                content_mask: content_mask.scale(1.),
                background: Hsla::default().into(),
                border_color: Hsla::default(),
                corner_radii: Corners::default(),
                border_widths: Edges::default(),
            });
            scene.pop_layer();

            if !hidden {
                reference.push_layer();
                reference.insert_primitive(Quad {
                    order: 0,
                    border_style: BorderStyle::Solid,
                    corner_curve: Default::default(),
                    bounds: bounds.scale(1.),
                    content_mask: content_mask.scale(1.),
                    background: Hsla::default().into(),
                    border_color: Hsla::default(),
                    corner_radii: Corners::default(),
                    border_widths: Edges::default(),
                });
                reference.pop_layer();
            }
        }

        scene.finish();
        reference.finish();

        assert_eq!(scene.culled_primitives(), 50);
        assert_eq!(scene.culled_layers(), 50);
        assert_eq!(scene.quads.len(), 50);
        assert_eq!(scene.quads.len(), reference.quads.len());
        assert_eq!(draw_orders(&scene), draw_orders(&reference));

        scene.clear();
        assert_eq!(scene.culled_primitives(), 0);
        assert_eq!(scene.culled_layers(), 0);
    }

    fn test_quad(x: f32, y: f32, w: f32, h: f32, alpha: f32) -> Quad {
        Quad {
            bounds: Bounds {
                origin: point(ScaledPixels(x), ScaledPixels(y)),
                size: size(ScaledPixels(w), ScaledPixels(h)),
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                    size: size(ScaledPixels(1920.), ScaledPixels(1080.)),
                },
            },
            background: Hsla {
                h: 0.55,
                s: 0.4,
                l: 0.5,
                a: alpha,
            }
            .into(),
            ..Default::default()
        }
    }

    #[test]
    fn occluded_nested_layers_are_culled_preserving_draw_order() {
        let mut scene = Scene::default();
        for i in 0..100 {
            let x = 200. + (i % 10) as f32 * 40.;
            let y = 200. + (i / 10) as f32 * 30.;
            scene.push_layer();
            scene.insert_primitive(test_quad(x, y, 60., 40., 0.5));
            scene.insert_primitive(Underline {
                order: 0,
                wave_thickness: ScaledPixels(2.),
                bounds: Bounds {
                    origin: point(ScaledPixels(x + 4.), ScaledPixels(y + 10.)),
                    size: size(ScaledPixels(40.), ScaledPixels(2.)),
                },
                content_mask: ContentMask {
                    bounds: Bounds {
                        origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                        size: size(ScaledPixels(1920.), ScaledPixels(1080.)),
                    },
                },
                color: Hsla {
                    h: 0.1,
                    s: 0.8,
                    l: 0.5,
                    a: 0.8,
                },
                thickness: ScaledPixels(2.),
                wavy: PaddedBool32(0),
            });
            scene.pop_layer();
        }
        // Visible quad outside the opaque cover.
        scene.insert_primitive(test_quad(10., 10., 50., 50., 0.7));
        // Opaque panel covering all 100 nested groups.
        scene.insert_primitive(test_quad(150., 150., 600., 400., 1.0));
        scene.finish();

        assert_eq!(scene.culled_primitives(), 200);
        assert_eq!(scene.quads.len(), 2);
        assert!(scene.underlines.is_empty());
        assert!(scene.quads[0].order < scene.quads[1].order);
    }

    #[test]
    fn rounded_bordered_and_translucent_quads_do_not_occlude() {
        let mut scene = Scene::default();
        scene.insert_primitive(test_quad(50., 50., 40., 40., 0.5));
        let mut rounded = test_quad(20., 20., 120., 120., 1.0);
        rounded.corner_radii = Corners::all(ScaledPixels(4.));
        scene.insert_primitive(rounded);
        let mut bordered = test_quad(20., 20., 120., 120., 1.0);
        bordered.border_widths = Edges::all(ScaledPixels(1.));
        scene.insert_primitive(bordered);
        scene.insert_primitive(test_quad(20., 20., 120., 120., 0.99));
        scene.finish();

        assert_eq!(scene.culled_primitives(), 0);
        assert_eq!(scene.quads.len(), 4);
    }

    #[test]
    fn quads_with_a_continuous_corner_do_not_occlude() {
        let culled = |radii: [f32; 4]| {
            let mut scene = Scene::default();
            for (x, y) in [(22., 22.), (128., 22.), (128., 128.), (22., 128.)] {
                scene.insert_primitive(test_quad(x, y, 10., 10., 1.0));
            }
            let [top_left, top_right, bottom_right, bottom_left] = radii.map(ScaledPixels);
            scene.insert_primitive(Quad {
                corner_radii: Corners {
                    top_left,
                    top_right,
                    bottom_right,
                    bottom_left,
                },
                corner_curve: CornerCurve::Continuous,
                ..test_quad(20., 20., 120., 120., 1.0)
            });
            scene.finish();
            scene.culled_primitives()
        };
        assert_eq!(culled([0.; 4]), 4);
        assert_eq!(culled([40.; 4]), 0);
        for corner in 0..4 {
            let mut radii = [0.; 4];
            radii[corner] = 40.;
            assert_eq!(culled(radii), 0);
        }
    }

    #[test]
    fn partially_overlapping_and_edge_primitives_are_kept() {
        let mut scene = Scene::default();
        // Crosses the left edge of the 1 px inset occluder (x=101).
        scene.insert_primitive(test_quad(100., 120., 20., 20., 0.5));
        // Completely inside the 1 px inset occluder [101..199, 101..199].
        scene.insert_primitive(test_quad(102., 120., 20., 20., 0.5));
        // Opaque occluder [100..200, 100..200].
        scene.insert_primitive(test_quad(100., 100., 100., 100., 1.0));
        scene.finish();

        assert_eq!(scene.culled_primitives(), 1);
        assert_eq!(scene.quads.len(), 2);
    }

    #[test]
    fn native_view_disables_occlusion_culling() {
        let mut scene = Scene::default();
        scene.insert_primitive(test_quad(120., 120., 20., 20., 0.5));
        scene.insert_primitive(PaintNativeView {
            order: 0,
            id: NativeViewId(1),
            hitbox_id: HitboxId::FIRST,
            bounds: Bounds {
                origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                size: size(ScaledPixels(10.), ScaledPixels(10.)),
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                    size: size(ScaledPixels(1920.), ScaledPixels(1080.)),
                },
            },
            background: Hsla::default(),
        });
        scene.insert_primitive(test_quad(100., 100., 100., 100., 1.0));
        scene.finish();

        assert_eq!(scene.culled_primitives(), 0);
        assert_eq!(scene.quads.len(), 2);
    }

    #[test]
    fn animated_sprite_behind_opaque_quad_is_kept() {
        let mut scene = Scene::default();
        let sprite = MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile: AtlasTile {
                texture_id: AtlasTextureId {
                    index: 0,
                    kind: crate::AtlasTextureKind::Monochrome,
                },
                tile_id: crate::TileId(0),
                padding: 0,
                bounds: Bounds::default(),
            },
            bounds: Bounds {
                origin: point(ScaledPixels(120.), ScaledPixels(120.)),
                size: size(ScaledPixels(20.), ScaledPixels(20.)),
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                    size: size(ScaledPixels(1920.), ScaledPixels(1080.)),
                },
            },
            color: Hsla {
                h: 0.0,
                s: 0.0,
                l: 1.0,
                a: 1.0,
            },
            transformation: TransformationMatrix::unit(),
        };
        let timed = crate::TimedTransformation::new(std::time::Duration::from_secs(2))
            .from(crate::Transformation::translate(point(
                crate::px(0.),
                crate::px(0.),
            )))
            .to(crate::Transformation::translate(point(
                crate::px(300.),
                crate::px(0.),
            )));
        let animation = SpriteAnimation::new(timed, point(crate::px(130.), crate::px(130.)), 1.0);
        scene.insert_animated_sprite(sprite, animation);
        scene.insert_primitive(test_quad(100., 100., 100., 100., 1.0));
        scene.finish();

        assert_eq!(scene.monochrome_sprites.len(), 1);
        assert_eq!(scene.culled_primitives(), 0);
        scene.advance_animations(std::time::Duration::from_secs(1));
        assert!(scene.monochrome_sprites[0].transformation.translation[0] > 100.0);
    }

    #[test]
    fn animated_sprite_stays_below_a_later_quad_it_moves_under() {
        use crate::{AtlasTextureKind, Transformation, px};
        let bounds = square(0.);
        let timed = TimedTransformation::new(Duration::from_secs(1))
            .to(Transformation::translate(point(px(50.), px(0.))));
        let mut scene = Scene::default();
        scene.insert_animated_sprite(
            MonochromeSprite {
                order: 0,
                animation: SpriteAnimationId::NONE,
                tile: AtlasTile {
                    texture_id: AtlasTextureId {
                        index: 0,
                        kind: AtlasTextureKind::Monochrome,
                    },
                    tile_id: crate::TileId(0),
                    padding: 0,
                    bounds: Bounds::default(),
                },
                bounds,
                content_mask: ContentMask {
                    bounds: Bounds::new(bounds.origin, size(ScaledPixels(100.), ScaledPixels(10.))),
                },
                color: Hsla::default(),
                transformation: TransformationMatrix::unit(),
            },
            SpriteAnimation::new(timed, point(px(5.), px(5.)), 1.),
        );
        scene.insert_primitive(quad(50.));
        assert_eq!(
            batch_labels(&mut scene),
            ["monochrome sprites (1) on atlas 0", "quads (1)"]
        );
    }

    #[test]
    fn large_panel_under_twelve_opaque_cards_still_culls_background() {
        let mut scene = Scene::default();
        for i in 0..100 {
            let x = 120. + ((i % 10) as f32) * 140.;
            let y = 100. + ((i / 10) as f32) * 78.;
            scene.push_layer();
            scene.insert_primitive(test_quad(x, y, 100., 60., 0.5));
            scene.insert_primitive(Underline {
                order: 0,
                wave_thickness: ScaledPixels(2.),
                bounds: Bounds {
                    origin: point(ScaledPixels(x + 8.), ScaledPixels(y + 20.)),
                    size: size(ScaledPixels(60.), ScaledPixels(2.)),
                },
                content_mask: ContentMask {
                    bounds: Bounds {
                        origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                        size: size(ScaledPixels(1920.), ScaledPixels(1080.)),
                    },
                },
                color: Hsla {
                    h: 0.1,
                    s: 0.8,
                    l: 0.5,
                    a: 0.8,
                },
                thickness: ScaledPixels(2.),
                wavy: PaddedBool32(0),
            });
            scene.pop_layer();
        }
        // Large opaque panel covering all 100 nested groups.
        scene.insert_primitive(test_quad(80., 60., 1600., 960., 1.0));
        // Twelve smaller opaque cards drawn on top of the panel.
        for i in 0..12 {
            let x = 120. + ((i % 4) as f32) * 320.;
            let y = 120. + ((i / 4) as f32) * 260.;
            scene.insert_primitive(test_quad(x, y, 220., 190., 1.0));
        }
        scene.finish();

        assert_eq!(scene.culled_primitives(), 200);
        assert_eq!(scene.quads.len(), 13);
        assert!(scene.underlines.is_empty());
    }

    #[test]
    fn sort_in_place_matches_stable_sort_across_dense_sparse_and_small_inputs() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Item {
            major: u32,
            minor: u32,
            seq: usize,
        }

        let cases: [Vec<(u32, u32)>; 5] = [
            // Small (< 16): comparison-sort fallback.
            vec![(3, 1), (1, 0), (3, 0), (2, 2), (1, 0), (2, 0)],
            // Dense single-key (minor_span == 1): counting-sort path with ties.
            (0..96).map(|i| (((i * 37) % 11) as u32 + 1, 0)).collect(),
            // Dense two-key (order, texture_id): counting-sort path with ties.
            (0..200)
                .map(|i| (((i * 29) % 13) as u32 + 1, (i % 4) as u32))
                .collect(),
            // Sparse extreme keys (overflow-safe fallback).
            (0..32)
                .map(|i| {
                    let major = match i % 4 {
                        0 => u32::MAX,
                        1 => 0,
                        2 => u32::MAX - 1,
                        _ => 100_000,
                    };
                    (major, (i % 3) as u32)
                })
                .collect(),
            // Already sorted.
            (0..40).map(|i| (i / 4, i % 4)).collect(),
        ];

        let mut scratch = SortScratch::default();
        for case in cases {
            let mut actual: Vec<Item> = case
                .iter()
                .enumerate()
                .map(|(seq, &(major, minor))| Item { major, minor, seq })
                .collect();
            let mut expected = actual.clone();
            expected.sort_by_key(|item| (item.major, item.minor));
            sort_in_place(&mut actual, &mut scratch, |item| (item.major, item.minor));
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn cull_occluded_prefix_and_active_occluders_preserve_tail_and_order_rules() {
        let viewport = ContentMask {
            bounds: Bounds {
                origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                size: size(ScaledPixels(1920.), ScaledPixels(1080.)),
            },
        };
        let make_rect = |x: f32, y: f32, w: f32, h: f32| Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: size(ScaledPixels(w), ScaledPixels(h)),
        };
        let make_tile = |index: u32, kind: crate::AtlasTextureKind| AtlasTile {
            texture_id: AtlasTextureId { index, kind },
            tile_id: crate::TileId(index),
            padding: 0,
            bounds: Bounds::default(),
        };

        // Case 1: Single full-viewport background occluder at quad_index 0, order 1.
        // Nothing sits behind it, so every later primitive must survive untouched.
        let mut bg_only = Scene::default();
        bg_only.insert_primitive(test_quad(0., 0., 800., 600., 1.0));
        bg_only.insert_primitive(test_quad(40., 40., 50., 50., 0.5));
        bg_only.insert_primitive(Underline {
            order: 0,
            wave_thickness: ScaledPixels(1.),
            bounds: make_rect(40., 40., 50., 2.),
            content_mask: viewport,
            color: Hsla::default(),
            thickness: ScaledPixels(1.),
            wavy: PaddedBool32(0),
        });
        bg_only.finish();
        assert_eq!(bg_only.culled_primitives(), 0);
        assert_eq!(bg_only.quads.len(), 2);
        assert_eq!(bg_only.underlines.len(), 1);

        // Case 2: Multiple occluders at distinct orders with culled prefixes and kept tails
        // across shadows, quads, paths (non-Copy), underlines, and all sprite kinds.
        let mut scene = Scene::default();
        let make_path = |x: f32, y: f32, w: f32, h: f32| {
            let mut builder = crate::PathBuilder::fill();
            builder.move_to(point(crate::px(x), crate::px(y)));
            builder.line_to(point(crate::px(x + w), crate::px(y)));
            builder.line_to(point(crate::px(x + w), crate::px(y + h)));
            builder.close();
            PaintedPath::new(
                builder.build().unwrap(),
                1.0,
                ContentMask {
                    bounds: Bounds {
                        origin: point(crate::px(0.), crate::px(0.)),
                        size: size(crate::px(1920.), crate::px(1080.)),
                    },
                },
                Hsla::default().into(),
            )
        };

        // Early primitives inside occluder A [100..300, 100..300] (inset [101..299]).
        scene.insert_primitive(test_quad(120., 120., 40., 40., 0.5)); // culled by A
        scene.insert_primitive(make_path(120., 120., 40., 40.)); // culled by A
        scene.insert_primitive(Underline {
            order: 0,
            wave_thickness: ScaledPixels(1.),
            bounds: make_rect(120., 120., 40., 2.),
            content_mask: viewport,
            color: Hsla::default(),
            thickness: ScaledPixels(1.),
            wavy: PaddedBool32(0),
        }); // culled by A
        scene.insert_primitive(MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile: make_tile(0, crate::AtlasTextureKind::Monochrome),
            bounds: make_rect(120., 120., 20., 20.),
            content_mask: viewport,
            color: Hsla::default(),
            transformation: TransformationMatrix::unit(),
        }); // culled by A
        scene.insert_primitive(MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile: make_tile(1, crate::AtlasTextureKind::Monochrome),
            bounds: make_rect(120., 120., 20., 20.),
            content_mask: viewport,
            color: Hsla::default(),
            transformation: TransformationMatrix::unit()
                .translate(point(ScaledPixels(700.), ScaledPixels(0.))),
        }); // shifted outside A and B -> kept
        scene.insert_primitive(SubpixelSprite {
            order: 0,
            pad: 0,
            tile: make_tile(0, crate::AtlasTextureKind::Subpixel),
            bounds: make_rect(120., 120., 20., 20.),
            content_mask: viewport,
            color: Hsla::default(),
            transformation: TransformationMatrix::unit(),
        }); // culled by A
        scene.insert_primitive(PolychromeSprite {
            order: 0,
            corner_curve: CornerCurve::Circular,
            pad: 0,
            tile: make_tile(0, crate::AtlasTextureKind::Polychrome),
            bounds: make_rect(120., 120., 20., 20.),
            content_mask: viewport,
            corner_radii: Corners::default(),
            grayscale: PaddedBool32(0),
            opacity: 1.0,
        }); // culled by A

        // Occluder A covers [100..300, 100..300].
        scene.insert_primitive(test_quad(100., 100., 200., 200., 1.0));

        // Shadow at same order as occluder B (placed in a layer with B): shadows draw
        // before quads of the same order, so this shadow MUST be culled by B.
        scene.push_layer();
        scene.insert_primitive(Shadow {
            order: 0,
            blur_radius: ScaledPixels(2.),
            bounds: make_rect(420., 120., 40., 40.),
            corner_radii: Corners::default(),
            content_mask: viewport,
            color: Hsla::default(),
            shape_bounds: make_rect(420., 120., 40., 40.),
            shape_corner_radii: Corners::default(),
            inset: PaddedBool32(0),
            corner_curve: CornerCurve::Circular,
            pad: 0,
        });
        // Occluder B covers [280..580, 100..300], overlapping A so this layer gets a strictly higher order.
        scene.insert_primitive(test_quad(280., 100., 300., 200., 1.0));
        // Underline at the same order as B draws AFTER quads of that order -> kept!
        scene.insert_primitive(Underline {
            order: 0,
            wave_thickness: ScaledPixels(1.),
            bounds: make_rect(420., 120., 40., 2.),
            content_mask: viewport,
            color: Hsla::default(),
            thickness: ScaledPixels(1.),
            wavy: PaddedBool32(0),
        });
        scene.pop_layer();

        // Tail primitives painted AFTER occluder B (higher order than max_order) -> all kept!
        scene.insert_primitive(Shadow {
            order: 0,
            blur_radius: ScaledPixels(2.),
            bounds: make_rect(430., 130., 30., 30.),
            corner_radii: Corners::default(),
            content_mask: viewport,
            color: Hsla::default(),
            shape_bounds: make_rect(430., 130., 30., 30.),
            shape_corner_radii: Corners::default(),
            inset: PaddedBool32(0),
            corner_curve: CornerCurve::Circular,
            pad: 0,
        });
        scene.insert_primitive(make_path(430., 130., 30., 30.));
        scene.insert_primitive(test_quad(430., 130., 30., 30., 0.5));

        scene.finish();

        // Culled: 1 quad + 1 path + 1 underline + 1 mono + 1 subpixel + 1 poly (by A) + 1 shadow (by B) = 7.
        assert_eq!(scene.culled_primitives(), 7);
        assert_eq!(scene.shadows.len(), 1);
        assert_eq!(scene.quads.len(), 3); // A, B, tail quad
        assert_eq!(scene.paths.len(), 1); // tail path
        assert_eq!(scene.underlines.len(), 1); // equal-order underline on B
        assert_eq!(scene.monochrome_sprites.len(), 1); // translated sprite
        assert!(scene.subpixel_sprites.is_empty());
        assert!(scene.polychrome_sprites.is_empty());
    }

    #[test]
    fn batches_groups_mixed_kinds_ties_and_textures_in_draw_order() {
        let viewport = ContentMask {
            bounds: Bounds {
                origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                size: size(ScaledPixels(1920.), ScaledPixels(1080.)),
            },
        };
        let make_mono = |x: f32, tex: u32| MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile: AtlasTile {
                texture_id: AtlasTextureId {
                    index: tex,
                    kind: crate::AtlasTextureKind::Monochrome,
                },
                tile_id: crate::TileId(tex),
                padding: 0,
                bounds: Bounds::default(),
            },
            bounds: square(x),
            content_mask: viewport,
            color: Hsla::default(),
            transformation: TransformationMatrix::unit(),
        };

        let mut scene = Scene::default();
        // Order 1: shadow + 2 quads + 2 underlines + monochrome sprites across 2 textures.
        scene.push_layer();
        scene.insert_primitive(Shadow {
            order: 0,
            blur_radius: ScaledPixels(1.),
            bounds: square(0.),
            corner_radii: Corners::default(),
            content_mask: viewport,
            color: Hsla::default(),
            shape_bounds: square(0.),
            shape_corner_radii: Corners::default(),
            inset: PaddedBool32(0),
            corner_curve: CornerCurve::Circular,
            pad: 0,
        });
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(quad(20.));
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(underline(20.));
        scene.insert_primitive(make_mono(0., 1));
        scene.insert_primitive(make_mono(20., 0));
        scene.insert_primitive(make_mono(40., 1));
        scene.pop_layer();
        // Order 2: non-overlapping quads that each overlap the order-1 layer -> one tail batch of 3.
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(quad(20.));
        scene.insert_primitive(quad(40.));
        scene.finish();

        let batches: Vec<PrimitiveBatch> = scene.batches().collect();
        assert_eq!(
            batches.iter().map(|b| b.label()).collect::<Vec<_>>(),
            [
                "shadows (1)",
                "quads (2)",
                "underlines (2)",
                "monochrome sprites (1) on atlas 0",
                "monochrome sprites (2) on atlas 1",
                "quads (3)",
            ]
        );
        // Verify exact texture grouping on monochrome sprites: tex 0 first (1 sprite), then tex 1 (2 sprites).
        match &batches[3] {
            PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                assert_eq!(texture_id.index, 0);
                assert_eq!(*range, 0..1);
            }
            other => panic!("expected monochrome sprites batch, got {other:?}"),
        }
        match &batches[4] {
            PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                assert_eq!(texture_id.index, 1);
                assert_eq!(*range, 1..3);
            }
            other => panic!("expected monochrome sprites batch, got {other:?}"),
        }
    }
}
