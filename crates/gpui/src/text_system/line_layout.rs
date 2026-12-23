use crate::{
    Bounds, FontId, GlyphId, Pixels, PlatformTextSystem, Point, SharedString, Size, TextAlign,
    point, px, size,
};
use gpui_util::collections::{FxHashMap, FxHashSet};
use itertools::Itertools;
use smallvec::SmallVec;
use std::{
    borrow::Borrow,
    cell::RefCell,
    cmp,
    hash::{Hash, Hasher},
    ops::Range,
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};
use unicode_segmentation::UnicodeSegmentation;

use super::LineWrapper;

/// A laid out and styled line of text
#[derive(Default, Debug)]
pub struct LineLayout {
    /// The font size for this line
    pub font_size: Pixels,
    /// The width of the line
    pub width: Pixels,
    /// The ascent of the line
    pub ascent: Pixels,
    /// The descent of the line
    pub descent: Pixels,
    /// The shaped runs that make up this line
    pub runs: Vec<ShapedRun>,
    /// The length of the line in utf-8 bytes
    pub len: usize,
}

/// A run of text that has been shaped .
#[derive(Debug, Clone)]
pub struct ShapedRun {
    /// The font id for this run
    pub font_id: FontId,
    /// The glyphs that make up this run
    pub glyphs: ShapedGlyphs,
}

/// Glyphs in paint order, with the order of their source byte indices and x positions recorded.
#[derive(Clone, Debug, Default)]
pub struct ShapedGlyphs {
    glyphs: Vec<ShapedGlyph>,
    order: GlyphIndexOrder,
    position_order: GlyphPositionOrder,
}

/// Whether glyph x positions are finite and non-decreasing in paint order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum GlyphPositionOrder {
    /// Every glyph has a finite x position and positions never decrease.
    #[default]
    NonDecreasing,
    /// At least one position is non-finite or decreases in paint order.
    Unordered,
}

impl GlyphPositionOrder {
    fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::NonDecreasing, Self::NonDecreasing) => Self::NonDecreasing,
            (Self::Unordered, _) | (_, Self::Unordered) => Self::Unordered,
        }
    }
}

/// Order of source byte indices when visiting glyphs in paint order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum GlyphIndexOrder {
    /// The sequence is empty or all indices are equal.
    #[default]
    Constant,
    /// Indices never decrease, and at least one pair increases.
    Ascending,
    /// Indices never increase, and at least one pair decreases.
    Descending,
    /// Indices both increase and decrease.
    Unordered,
}

impl GlyphIndexOrder {
    fn between(first: usize, second: usize) -> Self {
        match first.cmp(&second) {
            cmp::Ordering::Less => Self::Ascending,
            cmp::Ordering::Equal => Self::Constant,
            cmp::Ordering::Greater => Self::Descending,
        }
    }

    fn combine(self, other: Self) -> Self {
        use GlyphIndexOrder::{Ascending, Constant, Descending, Unordered};
        match (self, other) {
            (Constant, order) | (order, Constant) => order,
            (Ascending, Ascending) => Ascending,
            (Descending, Descending) => Descending,
            (Ascending, Descending | Unordered)
            | (Descending, Ascending | Unordered)
            | (Unordered, Ascending | Descending | Unordered) => Unordered,
        }
    }
}

impl ShapedGlyphs {
    fn classify_positions(glyphs: &[ShapedGlyph]) -> GlyphPositionOrder {
        if let Some(first) = glyphs.first()
            && !first.position.x.0.is_finite()
        {
            return GlyphPositionOrder::Unordered;
        }
        if glyphs.windows(2).any(|pair| {
            !pair[1].position.x.0.is_finite() || pair[0].position.x.0 > pair[1].position.x.0
        }) {
            GlyphPositionOrder::Unordered
        } else {
            GlyphPositionOrder::NonDecreasing
        }
    }

    fn refresh_position_order(&mut self) {
        self.position_order = Self::classify_positions(&self.glyphs);
    }

    fn positions_fit(&self, width: Pixels) -> bool {
        match self.position_order {
            GlyphPositionOrder::NonDecreasing => {
                self.last().is_none_or(|glyph| glyph.position.x <= width)
            }
            GlyphPositionOrder::Unordered => self.iter().all(|glyph| glyph.position.x <= width),
        }
    }

    /// Reuse a glyph buffer, scanning its indices in paint order to classify their order.
    pub fn from_vec(glyphs: Vec<ShapedGlyph>) -> Self {
        let mut order = GlyphIndexOrder::Constant;
        for pair in glyphs.windows(2) {
            order = order.combine(GlyphIndexOrder::between(pair[0].index, pair[1].index));
            if order == GlyphIndexOrder::Unordered {
                break;
            }
        }
        let position_order = Self::classify_positions(&glyphs);
        Self {
            glyphs,
            order,
            position_order,
        }
    }

    /// Create an empty sequence with room for at least `capacity` glyphs.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            glyphs: Vec::with_capacity(capacity),
            order: GlyphIndexOrder::Constant,
            position_order: GlyphPositionOrder::NonDecreasing,
        }
    }

    /// Recover the glyph buffer for edits that may change its order.
    pub fn into_vec(self) -> Vec<ShapedGlyph> {
        self.glyphs
    }

    pub(crate) fn positions_mut(&mut self) -> impl Iterator<Item = &mut Point<Pixels>> {
        self.position_order = GlyphPositionOrder::Unordered;
        self.glyphs.iter_mut().map(|glyph| &mut glyph.position)
    }

    /// Append a glyph in paint order.
    pub fn push(&mut self, glyph: ShapedGlyph) {
        if let Some(last) = self.glyphs.last() {
            self.order = self
                .order
                .combine(GlyphIndexOrder::between(last.index, glyph.index));
            if !glyph.position.x.0.is_finite() || last.position.x.0 > glyph.position.x.0 {
                self.position_order = GlyphPositionOrder::Unordered;
            }
        } else if !glyph.position.x.0.is_finite() {
            self.position_order = GlyphPositionOrder::Unordered;
        }
        self.glyphs.push(glyph);
    }

    /// Move another sequence of glyphs onto the end of this one.
    pub fn append(&mut self, other: &mut Self) {
        if let (Some(last), Some(first)) = (self.glyphs.last(), other.glyphs.first()) {
            self.order = self
                .order
                .combine(GlyphIndexOrder::between(last.index, first.index));
            if last.position.x.0 > first.position.x.0 {
                self.position_order = GlyphPositionOrder::Unordered;
            }
        }
        self.order = self.order.combine(std::mem::take(&mut other.order));
        self.position_order = self
            .position_order
            .combine(std::mem::take(&mut other.position_order));
        self.glyphs.append(&mut other.glyphs);
    }

    /// Move a segment's glyphs into the coordinate space of its containing line.
    pub fn translate(&mut self, text_offset: usize, x_offset: Pixels) {
        for glyph in &mut self.glyphs {
            glyph.index += text_offset;
            glyph.position.x += x_offset;
        }
        if self.position_order == GlyphPositionOrder::NonDecreasing
            && (!x_offset.0.is_finite()
                || self
                    .glyphs
                    .first()
                    .is_some_and(|glyph| !glyph.position.x.0.is_finite())
                || self
                    .glyphs
                    .last()
                    .is_some_and(|glyph| !glyph.position.x.0.is_finite()))
        {
            self.position_order = GlyphPositionOrder::Unordered;
        }
    }

    fn split_at_index(&self, byte_index: usize, x_offset: Pixels) -> (Self, Self) {
        let rebase = |glyph: &ShapedGlyph| ShapedGlyph {
            index: glyph.index - byte_index,
            position: point(glyph.position.x - x_offset, glyph.position.y),
            ..*glyph
        };
        let (left, right) = match self.order {
            GlyphIndexOrder::Constant | GlyphIndexOrder::Ascending => {
                self.split_at(self.partition_point(|glyph| glyph.index < byte_index))
            }
            GlyphIndexOrder::Descending => {
                let (right, left) =
                    self.split_at(self.partition_point(|glyph| glyph.index >= byte_index));
                (left, right)
            }
            GlyphIndexOrder::Unordered => {
                let mut left = Self::default();
                let mut right = Self::default();
                for glyph in self.iter() {
                    if glyph.index < byte_index {
                        left.push(glyph.clone());
                    } else {
                        right.push(rebase(glyph));
                    }
                }
                return (left, right);
            }
        };
        let order = |slice: &[ShapedGlyph]| {
            if slice.first().map(|g| g.index) == slice.last().map(|g| g.index) {
                GlyphIndexOrder::Constant
            } else {
                self.order
            }
        };
        let left_position_order = match self.position_order {
            GlyphPositionOrder::NonDecreasing => GlyphPositionOrder::NonDecreasing,
            GlyphPositionOrder::Unordered => Self::classify_positions(left),
        };
        let right_glyphs: Vec<ShapedGlyph> = right.iter().map(rebase).collect();
        let right_position_order = match self.position_order {
            GlyphPositionOrder::Unordered => Self::classify_positions(&right_glyphs),
            GlyphPositionOrder::NonDecreasing if !x_offset.0.is_finite() => {
                Self::classify_positions(&right_glyphs)
            }
            GlyphPositionOrder::NonDecreasing => {
                if right_glyphs
                    .first()
                    .is_some_and(|glyph| !glyph.position.x.0.is_finite())
                    || right_glyphs
                        .last()
                        .is_some_and(|glyph| !glyph.position.x.0.is_finite())
                {
                    GlyphPositionOrder::Unordered
                } else {
                    GlyphPositionOrder::NonDecreasing
                }
            }
        };
        (
            Self {
                glyphs: left.to_vec(),
                order: order(left),
                position_order: left_position_order,
            },
            Self {
                glyphs: right_glyphs,
                order: order(right),
                position_order: right_position_order,
            },
        )
    }
}

impl std::ops::Deref for ShapedGlyphs {
    type Target = [ShapedGlyph];

    fn deref(&self) -> &Self::Target {
        &self.glyphs
    }
}

impl FromIterator<ShapedGlyph> for ShapedGlyphs {
    fn from_iter<T: IntoIterator<Item = ShapedGlyph>>(iter: T) -> Self {
        let iter = iter.into_iter();
        let mut result = Self::with_capacity(iter.size_hint().0);
        for glyph in iter {
            result.push(glyph);
        }
        result
    }
}

impl<'a> IntoIterator for &'a ShapedGlyphs {
    type Item = &'a ShapedGlyph;
    type IntoIter = std::slice::Iter<'a, ShapedGlyph>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for ShapedGlyphs {
    type Item = ShapedGlyph;
    type IntoIter = std::vec::IntoIter<ShapedGlyph>;

    fn into_iter(self) -> Self::IntoIter {
        self.glyphs.into_iter()
    }
}

/// A single glyph, ready to paint.
#[derive(Clone, Debug)]
pub struct ShapedGlyph {
    /// The ID for this glyph, as determined by the text system.
    pub id: GlyphId,

    /// The position of this glyph in its containing line.
    pub position: Point<Pixels>,

    /// The index of this glyph in the original text.
    pub index: usize,

    /// Whether this glyph is an emoji
    pub is_emoji: bool,
}

impl LineLayout {
    fn glyph_for_index(&self, index: usize) -> Option<WrapBoundary> {
        let mut best = None;
        let mut best_index = usize::MAX;
        for (run_ix, run) in self.runs.iter().enumerate() {
            let glyphs = &run.glyphs;
            let glyph_ix = match glyphs.order {
                GlyphIndexOrder::Constant | GlyphIndexOrder::Ascending => {
                    glyphs.partition_point(|g| g.index < index)
                }
                GlyphIndexOrder::Descending => {
                    let Some(last) = glyphs.partition_point(|g| g.index >= index).checked_sub(1)
                    else {
                        continue;
                    };
                    glyphs.partition_point(|g| g.index > glyphs[last].index)
                }
                GlyphIndexOrder::Unordered => {
                    let Some((ix, _)) = glyphs
                        .iter()
                        .enumerate()
                        .filter(|(_, g)| g.index >= index)
                        .min_by_key(|(_, g)| g.index)
                    else {
                        continue;
                    };
                    ix
                }
            };
            let Some(glyph) = glyphs.get(glyph_ix) else {
                continue;
            };
            if glyph.index < best_index {
                best = Some(WrapBoundary { run_ix, glyph_ix });
                if glyph.index == index {
                    break;
                }
                best_index = glyph.index;
            }
        }
        best
    }

    fn glyph(&self, at: WrapBoundary) -> &ShapedGlyph {
        &self.runs[at.run_ix].glyphs[at.glyph_ix]
    }

    pub(crate) fn is_byte_ordered(&self) -> bool {
        let mut last = 0;
        for run in &self.runs {
            let Some(first) = run.glyphs.first() else {
                continue;
            };
            if first.index < last
                || matches!(
                    run.glyphs.order,
                    GlyphIndexOrder::Descending | GlyphIndexOrder::Unordered
                )
            {
                return false;
            }
            last = run.glyphs.last().unwrap().index;
        }
        true
    }

    fn is_rtl(&self) -> bool {
        let mut order = GlyphIndexOrder::Constant;
        let mut last = None;
        for run in &self.runs {
            let Some(first) = run.glyphs.first() else {
                continue;
            };
            if let Some(index) = last {
                order = order.combine(GlyphIndexOrder::between(index, first.index));
            }
            order = order.combine(run.glyphs.order);
            match order {
                GlyphIndexOrder::Ascending | GlyphIndexOrder::Unordered => return false,
                GlyphIndexOrder::Descending | GlyphIndexOrder::Constant => {}
            }
            last = run.glyphs.last().map(|glyph| glyph.index);
        }
        order == GlyphIndexOrder::Descending
    }

    /// Returns true if the line has at least one glyph, all glyph byte indices are
    /// non-decreasing, and all glyph x positions are finite, non-decreasing, and
    /// bounded by `self.width`.
    fn is_monotonic_ltr(&self) -> bool {
        if !self.width.0.is_finite() {
            return false;
        }
        let mut prev_index = 0usize;
        let mut prev_x = f32::NEG_INFINITY;
        let mut has_glyph = false;
        for run in &self.runs {
            let Some(first) = run.glyphs.first() else {
                continue;
            };
            if run.glyphs.position_order != GlyphPositionOrder::NonDecreasing
                || matches!(
                    run.glyphs.order,
                    GlyphIndexOrder::Descending | GlyphIndexOrder::Unordered
                )
            {
                return false;
            }
            if has_glyph && (first.index < prev_index || first.position.x.0 < prev_x) {
                return false;
            }
            let last = run.glyphs.last().unwrap();
            prev_index = last.index;
            prev_x = last.position.x.0;
            has_glyph = true;
        }
        has_glyph && prev_x <= self.width.0
    }

    /// Returns true if the line has strictly descending glyph byte indices (at least
    /// two distinct indices) and finite, non-decreasing x positions bounded by `self.width`.
    fn is_monotonic_rtl(&self) -> bool {
        if !self.width.0.is_finite() {
            return false;
        }
        let mut first_index = None;
        let mut prev_index = usize::MAX;
        let mut prev_x = f32::NEG_INFINITY;
        for run in &self.runs {
            let Some(first) = run.glyphs.first() else {
                continue;
            };
            if run.glyphs.position_order != GlyphPositionOrder::NonDecreasing
                || matches!(
                    run.glyphs.order,
                    GlyphIndexOrder::Ascending | GlyphIndexOrder::Unordered
                )
            {
                return false;
            }
            if first_index.is_some() && (first.index > prev_index || first.position.x.0 < prev_x) {
                return false;
            }
            first_index.get_or_insert(first.index);
            let last = run.glyphs.last().unwrap();
            prev_index = last.index;
            prev_x = last.position.x.0;
        }
        first_index.is_some_and(|first| prev_index < first && prev_x <= self.width.0)
    }

    fn is_monotonic_ltr_caret(&self) -> bool {
        self.is_monotonic_ltr()
            && self
                .runs
                .iter()
                .rev()
                .find_map(|run| run.glyphs.last())
                .is_some_and(|last| last.index < self.len)
    }

    fn step_monotonic_ltr_caret(
        &self,
        index: usize,
        direction: VisualCaretDirection,
        count: usize,
    ) -> Option<usize> {
        if index > self.len {
            return None;
        }
        if index == self.len {
            if count == 0 {
                return Some(self.len);
            }
            return match direction {
                VisualCaretDirection::Right => None,
                VisualCaretDirection::Left => {
                    let (mut run_ix, last_run) = self
                        .runs
                        .iter()
                        .enumerate()
                        .rev()
                        .find(|(_, run)| !run.glyphs.is_empty())?;
                    let mut glyph_ix = last_run.glyphs.len() - 1;
                    let mut current = last_run.glyphs[glyph_ix].index;
                    for _ in 1..count {
                        (run_ix, glyph_ix, current) =
                            prev_ltr_cluster(&self.runs, run_ix, glyph_ix, current)?;
                    }
                    Some(current)
                }
            };
        }

        let mut target_run = None;
        let mut first_non_empty = None;
        for (run_ix, run) in self.runs.iter().enumerate() {
            let Some(first) = run.glyphs.first() else {
                continue;
            };
            first_non_empty.get_or_insert(run_ix);
            if first.index <= index {
                target_run = Some(run_ix);
            } else {
                break;
            }
        }
        let (mut run_ix, mut glyph_ix, mut current) = match target_run {
            Some(run_ix) => {
                let glyphs = &self.runs[run_ix].glyphs;
                let pos = if glyphs.len() >= BINARY_SEARCH_THRESHOLD {
                    partition_point_branchless(glyphs, |g| g.index <= index)
                } else {
                    glyphs.partition_point(|g| g.index <= index)
                };
                let glyph_ix = pos - 1;
                (run_ix, glyph_ix, glyphs[glyph_ix].index)
            }
            None => {
                let run_ix = first_non_empty?;
                (run_ix, 0, self.runs[run_ix].glyphs[0].index)
            }
        };

        if count == 0 {
            return Some(current);
        }
        match direction {
            VisualCaretDirection::Left => {
                for _ in 0..count {
                    (run_ix, glyph_ix, current) =
                        prev_ltr_cluster(&self.runs, run_ix, glyph_ix, current)?;
                }
                Some(current)
            }
            VisualCaretDirection::Right => {
                for step in 0..count {
                    if let Some(next) = next_ltr_cluster(&self.runs, run_ix, glyph_ix, current) {
                        (run_ix, glyph_ix, current) = next;
                    } else if step + 1 == count {
                        return Some(self.len);
                    } else {
                        return None;
                    }
                }
                Some(current)
            }
        }
    }

    fn step_descending_caret(
        &self,
        index: usize,
        direction: VisualCaretDirection,
        count: usize,
    ) -> Option<usize> {
        if index > self.len {
            return None;
        }
        if index == self.len {
            if count == 0 {
                return Some(self.len);
            }
            return match direction {
                VisualCaretDirection::Left => None,
                VisualCaretDirection::Right => {
                    let (mut run_ix, first_run) = self
                        .runs
                        .iter()
                        .enumerate()
                        .find(|(_, run)| !run.glyphs.is_empty())?;
                    let mut glyph_ix = 0;
                    let mut current = first_run.glyphs[0].index;
                    for _ in 1..count {
                        (run_ix, glyph_ix, current) =
                            next_rtl_cluster(&self.runs, run_ix, glyph_ix, current)?;
                    }
                    Some(current)
                }
            };
        }

        // Glyphs are in descending byte order: find the largest cluster index <= `index`,
        // or the smallest cluster index (last glyph) if `index` is smaller than all of them.
        let mut target_run = None;
        let mut last_non_empty = None;
        for (run_ix, run) in self.runs.iter().enumerate() {
            let Some(last) = run.glyphs.last() else {
                continue;
            };
            last_non_empty = Some(run_ix);
            if last.index <= index && target_run.is_none() {
                target_run = Some(run_ix);
            }
        }
        let (mut run_ix, mut glyph_ix, mut current) = match target_run {
            Some(run_ix) => {
                let glyphs = &self.runs[run_ix].glyphs;
                let pos = if glyphs.len() >= BINARY_SEARCH_THRESHOLD {
                    partition_point_branchless(glyphs, |g| g.index > index)
                } else {
                    glyphs.partition_point(|g| g.index > index)
                };
                (run_ix, pos, glyphs[pos].index)
            }
            None => {
                let run_ix = last_non_empty?;
                let glyphs = &self.runs[run_ix].glyphs;
                let glyph_ix = glyphs.len() - 1;
                (run_ix, glyph_ix, glyphs[glyph_ix].index)
            }
        };

        if count == 0 {
            return Some(current);
        }
        match direction {
            // In RTL, moving visually Left advances toward larger logical byte offsets (ending at `self.len`).
            VisualCaretDirection::Left => {
                for step in 0..count {
                    if let Some(prev) = prev_rtl_cluster(&self.runs, run_ix, glyph_ix, current) {
                        (run_ix, glyph_ix, current) = prev;
                    } else if step + 1 == count {
                        return Some(self.len);
                    } else {
                        return None;
                    }
                }
                Some(current)
            }
            // In RTL, moving visually Right advances toward smaller logical byte offsets.
            VisualCaretDirection::Right => {
                for _ in 0..count {
                    (run_ix, glyph_ix, current) =
                        next_rtl_cluster(&self.runs, run_ix, glyph_ix, current)?;
                }
                Some(current)
            }
        }
    }

    /// The distance from the top of a line of the given height to the baseline its glyphs
    /// are painted on.
    pub(crate) fn baseline_offset(&self, line_height: Pixels) -> Pixels {
        let padding_top = (line_height - self.ascent - self.descent) / 2.;
        padding_top + self.ascent
    }

    /// The index for the character at the given x coordinate
    pub fn index_for_x(&self, x: Pixels) -> Option<usize> {
        (x < self.width).then(|| PlacedRow::unwrapped(self, Point::default()).index_for_x(x))
    }

    /// closest_index_for_x returns the character boundary closest to the given x coordinate
    /// (e.g. to handle aligning up/down arrow keys)
    pub fn closest_index_for_x(&self, x: Pixels) -> usize {
        PlacedRow::unwrapped(self, Point::default()).closest_index_for_x(x)
    }

    /// The x position of the character at the given index
    pub fn x_for_index(&self, index: usize) -> Pixels {
        self.glyph_for_index(index)
            .map_or(self.width, |at| self.glyph(at).position.x)
    }

    /// The corresponding Font at the given index
    pub fn font_id_for_index(&self, index: usize) -> Option<FontId> {
        self.glyph_for_index(index)
            .map(|at| self.runs[at.run_ix].font_id)
    }

    /// Writing direction of the shaped run that paints the cluster at `index`.
    ///
    /// `index` is a UTF-8 byte offset. The result comes from the paint order of
    /// neighboring shaped clusters, so mixed-direction lines keep a separate
    /// direction for each shaped run. Returns `None` when the line has no
    /// glyphs or `index` is past the end of the text.
    pub fn run_direction_for_index(&self, index: usize) -> Option<WritingDirection> {
        if index > self.len || self.runs.iter().all(|run| run.glyphs.is_empty()) {
            return None;
        }
        if self.is_byte_ordered() {
            return Some(WritingDirection::LeftToRight);
        }
        if self.is_rtl() {
            return Some(WritingDirection::RightToLeft);
        }
        run_direction_from_clusters(&line_clusters(self), index, self.len)
    }

    /// Move a caret `count` steps in visual order and return the resulting
    /// UTF-8 byte offset.
    ///
    /// Stops sit on shaped cluster boundaries. Returns `None` when the caret
    /// would leave the line. `count` of zero returns `index` when it is a
    /// cluster boundary or can be snapped to one.
    pub fn visual_index_from(
        &self,
        index: usize,
        direction: VisualCaretDirection,
        count: usize,
    ) -> Option<usize> {
        if self.is_monotonic_ltr_caret() {
            return self.step_monotonic_ltr_caret(index, direction, count);
        }
        let clusters = line_clusters(self);
        if clusters.paint.is_empty() {
            return (index == 0 && count == 0).then_some(0);
        }
        let indices = logical_cluster_indices(&clusters);
        let current = snap_cluster_index(&indices, index, self.len)?;
        if count == 0 {
            return Some(current);
        }
        if clusters.order == GlyphIndexOrder::Descending {
            return visual_index_in_rtl_line(&indices, current, direction, count, self.len);
        }
        let stops = visual_caret_stops(&clusters, &clusters, &indices, self.len, self.width);
        let current = if stops.contains(&current) {
            current
        } else if current == self.len {
            *stops.last()?
        } else {
            current
        };
        visual_index_from_stops(&stops, current, direction, count)
    }

    /// Returns the caret rectangle at `index`, or `None` when `index` is past the end.
    pub fn caret_bounds_for_index(
        &self,
        index: usize,
        line_height: Pixels,
    ) -> Option<Bounds<Pixels>> {
        PlacedLine::new(self, &[], line_height, TextAlign::Left, self.width)
            .caret_bounds(index, WrapAffinity::Upstream)
    }

    /// Returns selection rectangles for `range` in document order.
    ///
    /// Each rectangle covers a paint-contiguous span of selected clusters on one
    /// row. Mixed-direction lines can yield more than one rectangle. The first
    /// rectangle contains the range start and the last contains the range end.
    pub fn selection_bounds_for_range(
        &self,
        range: Range<usize>,
        line_height: Pixels,
    ) -> Vec<Bounds<Pixels>> {
        PlacedLine::new(self, &[], line_height, TextAlign::Left, self.width).selection_bounds(range)
    }

    /// Split this layout at a byte index, returning `(prefix, suffix)`.
    ///
    /// - `prefix` contains glyphs for bytes `[0, byte_index)`.
    ///   Its width equals the x-advance up to the split point.
    /// - `suffix` contains glyphs for bytes `[byte_index, len)` with positions
    ///   shifted left so the first glyph starts at x=0, and byte indices rebased to 0.
    /// - `font_size`, `ascent`, and `descent` are copied to both halves.
    pub fn split_at(&self, byte_index: usize) -> (LineLayout, LineLayout) {
        let ordered = self.is_byte_ordered();
        let x_offset = if ordered {
            self.x_for_index(byte_index)
        } else {
            Pixels::ZERO
        };

        // Partition glyph runs. A single run may contribute glyphs to both halves.
        let mut left_runs = Vec::new();
        let mut right_runs = Vec::new();

        for run in &self.runs {
            let (left_glyphs, right_glyphs) = run.glyphs.split_at_index(byte_index, x_offset);

            if !left_glyphs.is_empty() {
                left_runs.push(ShapedRun {
                    font_id: run.font_id,
                    glyphs: left_glyphs,
                });
            }

            if !right_glyphs.is_empty() {
                right_runs.push(ShapedRun {
                    font_id: run.font_id,
                    glyphs: right_glyphs,
                });
            }
        }

        let mut left = LineLayout {
            font_size: self.font_size,
            width: x_offset,
            ascent: self.ascent,
            descent: self.descent,
            runs: left_runs,
            len: byte_index,
        };

        let mut right = LineLayout {
            font_size: self.font_size,
            width: self.width - x_offset,
            ascent: self.ascent,
            descent: self.descent,
            runs: right_runs,
            len: self.len - byte_index,
        };

        if !ordered {
            let mut prefix = left
                .runs
                .iter_mut()
                .flat_map(|run| run.glyphs.positions_mut());
            let mut suffix = right
                .runs
                .iter_mut()
                .flat_map(|run| run.glyphs.positions_mut());
            let mut glyphs = self.runs.iter().flat_map(|run| &run.glyphs).peekable();
            let mut start = Pixels::ZERO;
            right.width = Pixels::ZERO;
            while let Some(glyph) = glyphs.next() {
                let in_prefix = glyph.index < byte_index;
                let (position, width) = if in_prefix {
                    (prefix.next().unwrap(), &mut left.width)
                } else {
                    (suffix.next().unwrap(), &mut right.width)
                };
                position.x = *width + (glyph.position.x - start);
                if glyphs
                    .peek()
                    .is_some_and(|g| (g.index < byte_index) == in_prefix)
                {
                    continue;
                }
                let end = glyphs.peek().map_or(self.width, |g| g.position.x);
                *width += end - start;
                start = end;
            }
            drop((prefix, suffix));
            for run in left.runs.iter_mut().chain(&mut right.runs) {
                run.glyphs.refresh_position_order();
            }
        }
        (left, right)
    }

    /// Joins the start of this line with `tail`, which is the text from `tail_start` shaped on
    /// its own. Returns `None` unless both have the same glyphs from `tail_start` to `join`.
    fn continued_by(&self, tail: &LineLayout, tail_start: usize, join: usize) -> Option<Self> {
        if !self.is_byte_ordered() || !tail.is_byte_ordered() {
            return None;
        }
        let tail_join = join - tail_start;
        let offset = self.glyph_x_at(join)? - tail.glyph_x_at(tail_join)?;
        let same_glyphs = self
            .glyphs_between(tail_start, join)
            .zip_longest(tail.glyphs_between(0, tail_join))
            .all(|pair| {
                let Some(((old_font, old), (new_font, new))) = pair.both() else {
                    return false;
                };
                old_font == new_font
                    && old.id == new.id
                    && old.index == new.index + tail_start
                    && old.is_emoji == new.is_emoji
                    && (old.position.x - new.position.x - offset).abs() <= JOIN_TOLERANCE
                    && (old.position.y - new.position.y).abs() <= JOIN_TOLERANCE
            });
        if !same_glyphs {
            return None;
        }

        let mut runs = Vec::<ShapedRun>::with_capacity(self.runs.len() + tail.runs.len());
        for run in &self.runs {
            let end = run.glyphs.partition_point(|glyph| glyph.index < join);
            if end > 0 {
                runs.push(ShapedRun {
                    font_id: run.font_id,
                    glyphs: ShapedGlyphs::from_vec(run.glyphs[..end].to_vec()),
                });
            }
        }
        for run in &tail.runs {
            let start = run.glyphs.partition_point(|glyph| glyph.index < tail_join);
            if start == run.glyphs.len() {
                continue;
            }
            let mut glyphs = ShapedGlyphs::from_vec(run.glyphs[start..].to_vec());
            glyphs.translate(tail_start, offset);
            match runs.last_mut() {
                Some(last) if last.font_id == run.font_id => last.glyphs.append(&mut glyphs),
                _ => runs.push(ShapedRun {
                    font_id: run.font_id,
                    glyphs,
                }),
            }
        }
        // A font that is no longer in the line may be the one that made it this tall.
        self.runs
            .iter()
            .all(|old| runs.iter().any(|run| run.font_id == old.font_id))
            .then(|| Self {
                font_size: self.font_size,
                width: tail.width + offset,
                ascent: self.ascent.max(tail.ascent),
                descent: self.descent.max(tail.descent),
                runs,
                len: tail_start + tail.len,
            })
    }

    /// The glyphs of a line in byte order with indices from `start` to `end`, both included.
    fn glyphs_between(
        &self,
        start: usize,
        end: usize,
    ) -> impl Iterator<Item = (FontId, &ShapedGlyph)> {
        self.runs.iter().flat_map(move |run| {
            let first = run.glyphs.partition_point(|glyph| glyph.index < start);
            let last = run.glyphs.partition_point(|glyph| glyph.index <= end);
            run.glyphs[first..last]
                .iter()
                .map(|glyph| (run.font_id, glyph))
        })
    }

    /// The position of the first glyph of the cluster that starts at `index`.
    fn glyph_x_at(&self, index: usize) -> Option<Pixels> {
        self.runs.iter().find_map(|run| {
            let glyph_ix = run.glyphs.partition_point(|glyph| glyph.index < index);
            let glyph = run.glyphs.get(glyph_ix)?;
            (glyph.index == index).then_some(glyph.position.x)
        })
    }

    #[cfg(test)]
    fn compute_wrap_boundaries(
        &self,
        text: &str,
        wrap_width: Pixels,
        max_lines: Option<usize>,
    ) -> SmallVec<[WrapBoundary; 1]> {
        let plan = self.wrap_plan(text);
        self.wrap(&plan, wrap_width, max_lines)
    }

    fn wrap_plan(&self, text: &str) -> WrapPlan {
        if !self.is_byte_ordered() {
            return self.indexed_wrap_plan(text);
        }
        fn at(
            indices: &mut std::iter::Peekable<impl Iterator<Item = usize>>,
            index: usize,
        ) -> bool {
            while indices.next_if(|&i| i < index).is_some() {}
            indices.peek() == Some(&index)
        }

        let ascii = text.is_ascii();
        let mut graphemes = text.grapheme_indices(true).map(|(i, _)| i).peekable();
        let mut breaks = LineWrapper::break_indices(text).peekable();
        let mut cluster = 0;
        let mut segment = 0;
        let mut previous_segment = None;
        self.build_wrap_plan(
            |index| {
                if ascii || at(&mut graphemes, index) {
                    cluster = index;
                }
                cluster
            },
            |index| {
                if at(&mut breaks, index) {
                    segment = index;
                }
                text.as_bytes()[index] != b' '
                    && previous_segment
                        .replace(segment)
                        .is_some_and(|last| last != segment)
            },
        )
    }

    fn indexed_wrap_plan(&self, text: &str) -> WrapPlan {
        let mut cluster_starts = SmallVec::<[usize; 128]>::from_elem(text.len(), text.len());
        for glyph in self.runs.iter().flat_map(|run| &run.glyphs) {
            cluster_starts[glyph.index] = glyph.index;
        }
        if !text.is_ascii() {
            let mut start = 0;
            for (index, grapheme) in text.grapheme_indices(true) {
                if cluster_starts[index] == index {
                    start = index;
                }
                for (offset, _) in grapheme.char_indices().skip(1) {
                    cluster_starts[index + offset] = start;
                }
            }
        }
        let mut break_indices: SmallVec<[usize; 32]> = LineWrapper::break_indices(text)
            .filter(|&i| cluster_starts.get(i) == Some(&i))
            .collect();
        let mut current_segment: Option<Range<usize>> = None;
        let rtl = self.is_rtl();
        self.build_wrap_plan(
            |index| cluster_starts[index],
            |index| {
                if rtl {
                    while break_indices.last().is_some_and(|&offset| offset > index) {
                        break_indices.pop();
                    }
                    return break_indices.last() == Some(&index);
                }
                if text.as_bytes()[index] == b' '
                    || current_segment
                        .as_ref()
                        .is_some_and(|segment| segment.contains(&index))
                {
                    return false;
                }
                // Detect transitions between line-break segments rather than matching glyph
                // indices directly, to accommodate RTL text. Workaround for the lack of complete
                // UAX #9 support.
                let segment = break_indices.partition_point(|break_index| *break_index <= index);
                let start = segment
                    .checked_sub(1)
                    .and_then(|previous| break_indices.get(previous))
                    .copied()
                    .unwrap_or(0);
                let end = break_indices.get(segment).copied().unwrap_or(text.len());
                current_segment.replace(start..end).is_some()
            },
        )
    }

    fn build_wrap_plan(
        &self,
        mut cluster_start: impl FnMut(usize) -> usize,
        mut preferred: impl FnMut(usize) -> bool,
    ) -> WrapPlan {
        let glyph_count: usize = self.runs.iter().map(|run| run.glyphs.len()).sum();
        let word_count = glyph_count.div_ceil(64);
        let inline = glyph_count <= 64;
        let mut inline_preferred = 0u64;
        let mut inline_continuation = 0u64;
        let mut has_continuation = false;
        let mut continuation_bits = Vec::new();
        let mut words = if inline {
            Vec::new()
        } else {
            vec![0u64; word_count]
        };
        let preferred_slice: &mut [u64] = if inline {
            std::slice::from_mut(&mut inline_preferred)
        } else {
            words.as_mut_slice()
        };

        let mut previous = None;
        for (glyph_ix, glyph) in self.runs.iter().flat_map(|run| &run.glyphs).enumerate() {
            let index = cluster_start(glyph.index);
            if previous.replace(index) == Some(index) {
                if !has_continuation {
                    if !inline {
                        continuation_bits.resize(word_count, 0);
                    }
                    has_continuation = true;
                }
                let continuation_slice = if inline {
                    std::slice::from_mut(&mut inline_continuation)
                } else {
                    continuation_bits.as_mut_slice()
                };
                continuation_slice[glyph_ix / 64] |= 1u64 << (glyph_ix % 64);
                continue;
            }
            if preferred(index) {
                preferred_slice[glyph_ix / 64] |= 1u64 << (glyph_ix % 64);
            }
        }

        if inline {
            if !has_continuation {
                WrapPlan::InlinePreferred(inline_preferred)
            } else if glyph_count <= 32 {
                debug_assert!(inline_preferred <= u64::from(u32::MAX));
                debug_assert!(inline_continuation <= u64::from(u32::MAX));
                WrapPlan::InlineWithContinuations {
                    preferred: inline_preferred as u32,
                    continuation: inline_continuation as u32,
                }
            } else {
                WrapPlan::Heap(Box::new(HeapWrapPlan {
                    words: Box::new([inline_preferred, inline_continuation]),
                    has_continuation: true,
                }))
            }
        } else if has_continuation {
            words.reserve_exact(word_count);
            words.extend_from_slice(&continuation_bits[..word_count]);
            WrapPlan::Heap(Box::new(HeapWrapPlan {
                words: words.into_boxed_slice(),
                has_continuation: true,
            }))
        } else {
            WrapPlan::Heap(Box::new(HeapWrapPlan {
                words: words.into_boxed_slice(),
                has_continuation: false,
            }))
        }
    }

    fn wrap(
        &self,
        plan: &WrapPlan,
        wrap_width: Pixels,
        max_lines: Option<usize>,
    ) -> SmallVec<[WrapBoundary; 1]> {
        if max_lines.is_some_and(|limit| limit <= 1) {
            return SmallVec::new();
        }
        if self.is_rtl() {
            return self.wrap_rtl(plan, wrap_width, max_lines);
        }
        if let [run] = self.runs.as_slice() {
            let glyphs = &run.glyphs;
            if let Some(last) = glyphs.last()
                && glyphs.position_order == GlyphPositionOrder::NonDecreasing
                && wrap_width.0.is_finite()
                && self.width.0.is_finite()
                && self.width >= last.position.x
            {
                return self.wrap_monotonic_single_run(glyphs, plan, wrap_width, max_lines);
            }
        }
        self.wrap_linear(plan, wrap_width, max_lines)
    }

    fn wrap_rtl(
        &self,
        plan: &WrapPlan,
        wrap_width: Pixels,
        max_lines: Option<usize>,
    ) -> SmallVec<[WrapBoundary; 1]> {
        use super::line_wrapper::WrapState;

        let max_boundaries = max_lines.map_or(usize::MAX, |limit| limit.saturating_sub(1));
        if max_boundaries == 0 {
            return SmallVec::new();
        }
        let bitsets = plan.bitsets();
        let (preferred, continuation) = bitsets.slices();
        let mut flat_ix = self.runs.iter().map(|run| run.glyphs.len()).sum::<usize>();
        if flat_ix == 0 {
            return SmallVec::new();
        }
        let mut boundaries = SmallVec::new();
        let mut right = (
            cmp::Reverse(WrapBoundary {
                run_ix: self.runs.len(),
                glyph_ix: 0,
            }),
            -self.width,
        );
        let mut wrapping = WrapState::at(right);
        'clusters: for (run_ix, run) in self.runs.iter().enumerate().rev() {
            for (glyph_ix, glyph) in run.glyphs.iter().enumerate().rev() {
                flat_ix -= 1;
                let word_ix = flat_ix / 64;
                let bit = 1u64 << (flat_ix % 64);
                if continuation.is_some_and(|bits| bits[word_ix] & bit != 0) {
                    continue;
                }
                if preferred[word_ix] & bit != 0 {
                    wrapping.prefer(right);
                }
                let end = -glyph.position.x;
                while let Some((cmp::Reverse(boundary), _)) =
                    wrapping.next_break(right, end, wrap_width)
                {
                    if boundaries.len() >= max_boundaries {
                        break 'clusters;
                    }
                    boundaries.push(boundary);
                }
                right = (cmp::Reverse(WrapBoundary { run_ix, glyph_ix }), end);
            }
        }
        boundaries.reverse();
        boundaries
    }

    fn wrap_monotonic_single_run(
        &self,
        glyphs: &[ShapedGlyph],
        plan: &WrapPlan,
        wrap_width: Pixels,
        max_lines: Option<usize>,
    ) -> SmallVec<[WrapBoundary; 1]> {
        let mut boundaries = SmallVec::new();
        let bitsets = plan.bitsets();
        let (preferred, continuation) = bitsets.slices();
        let len = glyphs.len();
        let mut row_start = 0usize;
        let mut start_x = Pixels::ZERO;
        let max_boundaries = max_lines.map_or(usize::MAX, |limit| limit - 1);
        let mut search_from = match continuation {
            Some(cont) => WrapPlan::next_non_continuation(cont, 1, len),
            None => 1,
        };

        #[inline(always)]
        fn push_boundary(
            boundaries: &mut SmallVec<[WrapBoundary; 1]>,
            max_boundaries: usize,
            glyphs: &[ShapedGlyph],
            row_start: &mut usize,
            start_x: &mut Pixels,
            glyph_ix: usize,
        ) -> bool {
            if boundaries.len() >= max_boundaries {
                return false;
            }
            boundaries.push(WrapBoundary {
                run_ix: 0,
                glyph_ix,
            });
            *row_start = glyph_ix;
            *start_x = glyphs[glyph_ix].position.x;
            true
        }

        while search_from < len && self.width - start_x > wrap_width {
            let overflow_ix = match continuation {
                Some(cont) => self.find_overflow_with_continuations(
                    glyphs,
                    cont,
                    search_from,
                    start_x,
                    wrap_width,
                ),
                None => {
                    self.find_overflow_no_continuations(glyphs, search_from, start_x, wrap_width)
                }
            };
            if overflow_ix >= len {
                break;
            }

            let emergency_ix = match WrapPlan::last_preferred(preferred, row_start + 1, overflow_ix)
            {
                Some(pref_ix) => {
                    if !push_boundary(
                        &mut boundaries,
                        max_boundaries,
                        glyphs,
                        &mut row_start,
                        &mut start_x,
                        pref_ix,
                    ) {
                        return boundaries;
                    }
                    if pref_ix < overflow_ix {
                        let next_cluster = match continuation {
                            Some(cont) => {
                                WrapPlan::next_non_continuation(cont, overflow_ix + 1, len)
                            }
                            None => overflow_ix + 1,
                        };
                        let end = if next_cluster < len {
                            glyphs[next_cluster].position.x
                        } else {
                            self.width
                        };
                        (end - start_x > wrap_width).then_some(overflow_ix)
                    } else {
                        None
                    }
                }
                None => Some(overflow_ix),
            };

            if let Some(emergency_ix) = emergency_ix
                && !push_boundary(
                    &mut boundaries,
                    max_boundaries,
                    glyphs,
                    &mut row_start,
                    &mut start_x,
                    emergency_ix,
                )
            {
                return boundaries;
            }

            search_from = match continuation {
                Some(cont) => WrapPlan::next_non_continuation(cont, overflow_ix + 1, len),
                None => overflow_ix + 1,
            };
        }

        boundaries
    }

    #[inline]
    fn find_overflow_no_continuations(
        &self,
        glyphs: &[ShapedGlyph],
        search_from: usize,
        start_x: Pixels,
        wrap_width: Pixels,
    ) -> usize {
        let len = glyphs.len();
        let cluster_end = |ix: usize| -> Pixels {
            if ix + 1 < len {
                glyphs[ix + 1].position.x
            } else {
                self.width
            }
        };
        if cluster_end(search_from) - start_x > wrap_width {
            return search_from;
        }
        let mut lo = search_from + 1;
        let mut step = 1usize;
        let mut hi = len;
        while lo < len {
            let probe = lo.saturating_add(step - 1).min(len - 1);
            if cluster_end(probe) - start_x > wrap_width {
                hi = probe;
                break;
            }
            lo = probe + 1;
            step = step.saturating_mul(2);
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if cluster_end(mid) - start_x > wrap_width {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    #[inline]
    fn find_overflow_with_continuations(
        &self,
        glyphs: &[ShapedGlyph],
        continuation: &[u64],
        search_from: usize,
        start_x: Pixels,
        wrap_width: Pixels,
    ) -> usize {
        let len = glyphs.len();
        let cluster_end = |cluster_start: usize| -> (usize, Pixels) {
            let next = WrapPlan::next_non_continuation(continuation, cluster_start + 1, len);
            let end = if next < len {
                glyphs[next].position.x
            } else {
                self.width
            };
            (next, end)
        };

        let (mut lo, first_end) = cluster_end(search_from);
        if first_end - start_x > wrap_width {
            return search_from;
        }
        let mut step = 1usize;
        let mut hi = len;
        while lo < len {
            let probe = lo.saturating_add(step - 1).min(len - 1);
            let cluster_start = WrapPlan::prev_non_continuation(continuation, probe).unwrap_or(lo);
            let (next_cluster, end) = cluster_end(cluster_start);
            if end - start_x > wrap_width {
                hi = cluster_start;
                break;
            }
            lo = next_cluster;
            step = step.saturating_mul(2);
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let cluster_start = WrapPlan::prev_non_continuation(continuation, mid).unwrap_or(lo);
            let (next_cluster, end) = cluster_end(cluster_start);
            if end - start_x > wrap_width {
                hi = cluster_start;
            } else {
                lo = next_cluster.min(hi);
            }
        }
        lo
    }

    fn wrap_linear(
        &self,
        plan: &WrapPlan,
        wrap_width: Pixels,
        max_lines: Option<usize>,
    ) -> SmallVec<[WrapBoundary; 1]> {
        use super::line_wrapper::WrapState;

        let max_boundaries = max_lines.map_or(usize::MAX, |limit| limit.saturating_sub(1));
        if max_boundaries == 0 {
            return SmallVec::new();
        }
        let bitsets = plan.bitsets();
        let (preferred, continuation) = bitsets.slices();
        let Some(&first_preferred) = preferred.first() else {
            return SmallVec::new();
        };

        let mut boundaries = SmallVec::new();
        let mut wrapping = WrapState::new(WrapBoundary {
            run_ix: 0,
            glyph_ix: 0,
        });
        let mut prev: Option<(WrapBoundary, bool, Pixels)> = None;
        let mut word_ix = 0usize;
        let mut mask = 1u64;
        let mut pref_word = first_preferred;
        let mut cont_word = continuation
            .and_then(|bits| bits.first().copied())
            .unwrap_or(0);
        #[inline(always)]
        fn push_breaks(
            wrapping: &mut super::line_wrapper::WrapState<WrapBoundary>,
            boundaries: &mut SmallVec<[WrapBoundary; 1]>,
            max_boundaries: usize,
            (prev_at, prev_pref, prev_x): (WrapBoundary, bool, Pixels),
            next_x: Pixels,
            wrap_width: Pixels,
        ) -> bool {
            if prev_pref {
                wrapping.prefer((prev_at, prev_x));
            }
            while let Some((boundary, _)) =
                wrapping.next_break((prev_at, prev_x), next_x, wrap_width)
            {
                if boundaries.len() >= max_boundaries {
                    return false;
                }
                boundaries.push(boundary);
            }
            true
        }

        for (run_ix, run) in self.runs.iter().enumerate() {
            for (glyph_ix, glyph) in run.glyphs.iter().enumerate() {
                if mask == 0 {
                    word_ix += 1;
                    mask = 1;
                    pref_word = preferred[word_ix];
                    cont_word = continuation.map_or(0, |bits| bits[word_ix]);
                }
                let is_cont = cont_word & mask != 0;
                let is_pref = pref_word & mask != 0;
                mask <<= 1;
                if is_cont {
                    continue;
                }
                let at = WrapBoundary { run_ix, glyph_ix };
                let x = glyph.position.x;
                if let Some(prev_item) = prev
                    && !push_breaks(
                        &mut wrapping,
                        &mut boundaries,
                        max_boundaries,
                        prev_item,
                        x,
                        wrap_width,
                    )
                {
                    return boundaries;
                }
                prev = Some((at, is_pref, x));
            }
        }
        if let Some(prev_item) = prev {
            push_breaks(
                &mut wrapping,
                &mut boundaries,
                max_boundaries,
                prev_item,
                self.width,
                wrap_width,
            );
        }

        boundaries
    }
}

/// A line of text that has been wrapped to fit a given width
#[derive(Default, Debug)]
pub struct WrappedLineLayout {
    /// The line layout, pre-wrapping.
    pub unwrapped_layout: Arc<LineLayout>,

    /// The boundaries at which the line was wrapped
    pub wrap_boundaries: SmallVec<[WrapBoundary; 1]>,

    /// The width of the line, if it was wrapped
    pub wrap_width: Option<Pixels>,
}

/// A boundary at which a line was wrapped
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WrapBoundary {
    /// Индекс набора глифов, в котором начинается правый фрагмент строки.
    pub run_ix: usize,
    /// Индекс первого глифа правого фрагмента внутри набора.
    pub glyph_ix: usize,
}

/// Selects a caret position at a soft wrap in paint order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WrapAffinity {
    /// Place the caret at the end of the preceding row.
    #[default]
    Upstream,
    /// Place the caret at the start of the following row.
    Downstream,
}

/// Direction of a shaped run, taken from glyph order rather than Unicode
/// character classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WritingDirection {
    /// Clusters in this run advance toward increasing x.
    LeftToRight,
    /// Clusters in this run advance toward decreasing x.
    RightToLeft,
}

/// Horizontal caret movement in visual order, independent of logical indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisualCaretDirection {
    /// Move toward decreasing x.
    Left,
    /// Move toward increasing x.
    Right,
}

fn prev_ltr_cluster(
    runs: &[ShapedRun],
    mut run_ix: usize,
    mut glyph_ix: usize,
    current: usize,
) -> Option<(usize, usize, usize)> {
    loop {
        while glyph_ix > 0 {
            glyph_ix -= 1;
            let idx = runs[run_ix].glyphs[glyph_ix].index;
            if idx < current {
                return Some((run_ix, glyph_ix, idx));
            }
        }
        if run_ix == 0 {
            return None;
        }
        run_ix -= 1;
        glyph_ix = runs[run_ix].glyphs.len();
    }
}

fn next_ltr_cluster(
    runs: &[ShapedRun],
    mut run_ix: usize,
    mut glyph_ix: usize,
    current: usize,
) -> Option<(usize, usize, usize)> {
    glyph_ix += 1;
    loop {
        let glyphs = &runs[run_ix].glyphs;
        while glyph_ix < glyphs.len() {
            let idx = glyphs[glyph_ix].index;
            if idx > current {
                return Some((run_ix, glyph_ix, idx));
            }
            glyph_ix += 1;
        }
        run_ix += 1;
        if run_ix >= runs.len() {
            return None;
        }
        glyph_ix = 0;
    }
}

fn prev_rtl_cluster(
    runs: &[ShapedRun],
    mut run_ix: usize,
    mut glyph_ix: usize,
    current: usize,
) -> Option<(usize, usize, usize)> {
    loop {
        while glyph_ix > 0 {
            glyph_ix -= 1;
            let idx = runs[run_ix].glyphs[glyph_ix].index;
            if idx > current {
                return Some((run_ix, glyph_ix, idx));
            }
        }
        if run_ix == 0 {
            return None;
        }
        run_ix -= 1;
        glyph_ix = runs[run_ix].glyphs.len();
    }
}

fn next_rtl_cluster(
    runs: &[ShapedRun],
    mut run_ix: usize,
    mut glyph_ix: usize,
    current: usize,
) -> Option<(usize, usize, usize)> {
    glyph_ix += 1;
    loop {
        let glyphs = &runs[run_ix].glyphs;
        while glyph_ix < glyphs.len() {
            let idx = glyphs[glyph_ix].index;
            if idx < current {
                return Some((run_ix, glyph_ix, idx));
            }
            glyph_ix += 1;
        }
        run_ix += 1;
        if run_ix >= runs.len() {
            return None;
        }
        glyph_ix = 0;
    }
}

#[derive(Clone, Copy)]
struct ShapedCluster {
    index: usize,
    x: Pixels,
    run_order: GlyphIndexOrder,
}

#[derive(Default)]
struct CaretClusters {
    paint: Vec<ShapedCluster>,
    order: GlyphIndexOrder,
    by_offset: FxHashMap<usize, usize>,
}

impl CaretClusters {
    fn paint_index(&self, offset: usize) -> Option<usize> {
        match self.order {
            GlyphIndexOrder::Constant | GlyphIndexOrder::Ascending => {
                self.paint.binary_search_by_key(&offset, |c| c.index).ok()
            }
            GlyphIndexOrder::Descending => {
                self.paint.binary_search_by(|c| offset.cmp(&c.index)).ok()
            }
            GlyphIndexOrder::Unordered => self.by_offset.get(&offset).copied(),
        }
    }

    fn push(&mut self, cluster: ShapedCluster) {
        if let Some(last) = self.paint.last() {
            if last.index == cluster.index {
                return;
            }
            if self.order != GlyphIndexOrder::Unordered {
                self.order = self
                    .order
                    .combine(GlyphIndexOrder::between(last.index, cluster.index));
                if self.order == GlyphIndexOrder::Unordered {
                    self.by_offset.reserve(self.paint.capacity());
                    self.by_offset
                        .extend(self.paint.iter().enumerate().map(|(ix, c)| (c.index, ix)));
                }
            }
        }
        if self.order == GlyphIndexOrder::Unordered {
            let std::collections::hash_map::Entry::Vacant(slot) =
                self.by_offset.entry(cluster.index)
            else {
                return;
            };
            slot.insert(self.paint.len());
        }
        self.paint.push(cluster);
    }
}

fn clusters_in_paint_order<'a>(
    glyph_count: usize,
    runs: impl IntoIterator<Item = (GlyphIndexOrder, &'a [ShapedGlyph])>,
) -> CaretClusters {
    let mut clusters = CaretClusters::default();
    clusters.paint.reserve(glyph_count);
    for (run_order, glyphs) in runs {
        for glyph in glyphs {
            clusters.push(ShapedCluster {
                index: glyph.index,
                x: glyph.position.x,
                run_order,
            });
        }
    }
    clusters
}

fn glyph_slice_order(glyphs: &[ShapedGlyph]) -> GlyphIndexOrder {
    let mut order = GlyphIndexOrder::Constant;
    for pair in glyphs.windows(2) {
        order = order.combine(GlyphIndexOrder::between(pair[0].index, pair[1].index));
        if order == GlyphIndexOrder::Unordered {
            break;
        }
    }
    order
}

fn line_clusters(layout: &LineLayout) -> CaretClusters {
    clusters_in_paint_order(
        layout.runs.iter().map(|run| run.glyphs.len()).sum(),
        layout
            .runs
            .iter()
            .map(|run| (run.glyphs.order, &run.glyphs[..])),
    )
}

fn logical_cluster_indices(clusters: &CaretClusters) -> Vec<usize> {
    let mut indices = clusters
        .paint
        .iter()
        .map(|cluster| cluster.index)
        .collect::<Vec<_>>();
    indices.sort_unstable();
    indices.dedup();
    indices
}

fn snap_cluster_index(indices: &[usize], index: usize, len: usize) -> Option<usize> {
    if index > len {
        return None;
    }
    if index == len {
        return Some(len);
    }
    indices
        .iter()
        .copied()
        .rev()
        .find(|&cluster| cluster <= index)
        .or_else(|| indices.first().copied())
        .or(Some(0))
}

fn cluster_writing_direction(clusters: &CaretClusters, index: usize) -> Option<WritingDirection> {
    let paint_ix = clusters.paint_index(index)?;
    let paint_clusters = &clusters.paint;
    let cluster = paint_clusters[paint_ix];
    match cluster.run_order {
        GlyphIndexOrder::Descending => Some(WritingDirection::RightToLeft),
        GlyphIndexOrder::Ascending => Some(WritingDirection::LeftToRight),
        GlyphIndexOrder::Constant | GlyphIndexOrder::Unordered => {
            Some(direction_from_paint_neighbors(paint_clusters, paint_ix))
        }
    }
}

/// Direction of a mixed or single-cluster run, taken from neighboring paint-order indices.
///
/// A cluster is right-to-left when its logical index decreases toward the next painted
/// cluster, or when it continues a decreasing sequence. A local peak is left-to-right
/// only when the drop continues into a longer right-to-left stretch, as with European
/// digits before Arabic letters. Otherwise the peak is the first painted cluster of a
/// right-to-left run.
fn direction_from_paint_neighbors(
    paint_clusters: &[ShapedCluster],
    paint_ix: usize,
) -> WritingDirection {
    let index = paint_clusters[paint_ix].index;
    let incoming_decreases = paint_ix
        .checked_sub(1)
        .is_some_and(|previous| paint_clusters[previous].index > index);
    if incoming_decreases {
        return WritingDirection::RightToLeft;
    }
    let Some(next) = paint_clusters.get(paint_ix + 1) else {
        return WritingDirection::LeftToRight;
    };
    if next.index >= index {
        return WritingDirection::LeftToRight;
    }
    if paint_ix == 0 {
        return WritingDirection::RightToLeft;
    }
    let decrease_continues = paint_clusters
        .get(paint_ix + 2)
        .is_some_and(|after_next| after_next.index < next.index);
    if decrease_continues {
        WritingDirection::LeftToRight
    } else {
        WritingDirection::RightToLeft
    }
}

fn cluster_advance(paint_clusters: &[ShapedCluster], paint_ix: usize, end_x: Pixels) -> Pixels {
    (paint_clusters
        .get(paint_ix + 1)
        .map(|next| next.x)
        .unwrap_or(end_x)
        - paint_clusters[paint_ix].x)
        .max(Pixels::ZERO)
}

fn visual_caret_stops(
    paint_clusters: &CaretClusters,
    line_clusters: &CaretClusters,
    indices: &[usize],
    len: usize,
    end_x: Pixels,
) -> Vec<usize> {
    let mut points = Vec::with_capacity(paint_clusters.paint.len() + 1);
    for (ix, cluster) in paint_clusters.paint.iter().enumerate() {
        let Some(direction) = cluster_writing_direction(line_clusters, cluster.index) else {
            continue;
        };
        let left = cluster.x;
        let right = || left + cluster_advance(&paint_clusters.paint, ix, end_x);
        if cluster.index != len {
            let x = match direction {
                WritingDirection::LeftToRight => left,
                WritingDirection::RightToLeft => right(),
            };
            points.push((x, cluster.index));
        }
        if Some(&cluster.index) == indices.last() {
            let x = match direction {
                WritingDirection::LeftToRight => right(),
                WritingDirection::RightToLeft => left,
            };
            points.push((x, len));
        }
    }
    points.sort_by(|left, right| {
        left.0
            .partial_cmp(&right.0)
            .unwrap_or(cmp::Ordering::Equal)
            .then(left.1.cmp(&right.1))
    });
    points.into_iter().map(|(_, offset)| offset).collect()
}

fn step_visual_stops(
    stops: &[usize],
    index: usize,
    direction: VisualCaretDirection,
) -> Option<usize> {
    let position = stops.iter().position(|&stop| stop == index)?;
    match direction {
        VisualCaretDirection::Left => position.checked_sub(1).map(|previous| stops[previous]),
        VisualCaretDirection::Right => stops.get(position + 1).copied(),
    }
}

fn run_direction_from_clusters(
    clusters: &CaretClusters,
    index: usize,
    len: usize,
) -> Option<WritingDirection> {
    if clusters.paint.is_empty() {
        return None;
    }
    let indices = logical_cluster_indices(clusters);
    let cluster_index = if index == len {
        *indices.last()?
    } else {
        snap_cluster_index(&indices, index, len)?
    };
    cluster_writing_direction(clusters, cluster_index)
}

fn visual_index_from_stops(
    stops: &[usize],
    index: usize,
    direction: VisualCaretDirection,
    count: usize,
) -> Option<usize> {
    let position = stops.iter().position(|&stop| stop == index)?;
    let target = match direction {
        VisualCaretDirection::Left => position.checked_sub(count)?,
        VisualCaretDirection::Right => position.checked_add(count)?,
    };
    stops.get(target).copied()
}

/// Moving left follows the source order, even between clusters at the same position.
fn visual_index_in_rtl_line(
    indices: &[usize],
    index: usize,
    direction: VisualCaretDirection,
    count: usize,
    len: usize,
) -> Option<usize> {
    let start = indices.partition_point(|&offset| offset < index);
    let target = match direction {
        VisualCaretDirection::Left => start.checked_add(count)?,
        VisualCaretDirection::Right => start.checked_sub(count)?,
    };
    if target == indices.len() {
        Some(len)
    } else {
        indices.get(target).copied()
    }
}

/// A visual row borrowing its glyphs from the original shaped line.
#[derive(Clone, Copy, Debug)]
pub struct VisualRow<'a> {
    layout: &'a LineLayout,
    start: Option<WrapBoundary>,
    end: Option<WrapBoundary>,
    wrapped_rtl: bool,
}

impl<'a> VisualRow<'a> {
    fn rows(
        layout: &'a LineLayout,
        boundaries: &'a [WrapBoundary],
        wrapped_rtl: bool,
    ) -> impl ExactSizeIterator<Item = Self> {
        (0..boundaries.len() + 1).map(move |row| {
            let i = if wrapped_rtl {
                boundaries.len() - row
            } else {
                row
            };
            Self {
                layout,
                start: i.checked_sub(1).map(|previous| boundaries[previous]),
                end: boundaries.get(i).copied(),
                wrapped_rtl,
            }
        })
    }

    fn rtl_left_index(self) -> usize {
        let Some(at) = self.start else {
            return self.layout.len;
        };
        if let Some(previous) = at.glyph_ix.checked_sub(1) {
            return self.layout.runs[at.run_ix].glyphs[previous].index;
        }
        self.layout.runs[..at.run_ix]
            .iter()
            .rev()
            .find_map(|run| run.glyphs.last())
            .map_or(self.layout.len, |glyph| glyph.index)
    }

    fn rtl_right_index(self) -> usize {
        self.runs()
            .next_back()
            .map_or(0, |(_, glyphs)| glyphs[glyphs.len() - 1].index)
    }

    /// Returns the nonempty run fragments in paint order, with unwrapped glyph positions.
    pub fn runs(self) -> impl DoubleEndedIterator<Item = (FontId, &'a [ShapedGlyph])> {
        let first = self.start.map_or(0, |at| at.run_ix);
        let limit = self.end.map_or(self.layout.runs.len(), |at| at.run_ix + 1);
        (first..limit).filter_map(move |ix| {
            let run = &self.layout.runs[ix];
            let start = self
                .start
                .filter(|at| at.run_ix == ix)
                .map_or(0, |at| at.glyph_ix);
            let end = self
                .end
                .filter(|at| at.run_ix == ix)
                .map_or(run.glyphs.len(), |at| at.glyph_ix);
            (start < end).then(|| (run.font_id, &run.glyphs[start..end]))
        })
    }

    #[inline]
    fn run_slices(
        self,
    ) -> impl DoubleEndedIterator<Item = (&'a [ShapedGlyph], GlyphPositionOrder)> {
        let first = self.start.map_or(0, |at| at.run_ix);
        let limit = self.end.map_or(self.layout.runs.len(), |at| at.run_ix + 1);
        (first..limit).filter_map(move |ix| {
            let run = &self.layout.runs[ix];
            let start = self
                .start
                .filter(|at| at.run_ix == ix)
                .map_or(0, |at| at.glyph_ix);
            let end = self
                .end
                .filter(|at| at.run_ix == ix)
                .map_or(run.glyphs.len(), |at| at.glyph_ix);
            (start < end).then(|| (&run.glyphs[start..end], run.glyphs.position_order))
        })
    }

    /// Returns the row's horizontal offset in the unwrapped line.
    pub fn start_x(self) -> Pixels {
        self.start
            .map_or(Pixels::ZERO, |at| self.layout.glyph(at).position.x)
    }

    fn end_index(self) -> usize {
        self.end
            .map_or(self.layout.len, |at| self.layout.glyph(at).index)
    }

    fn unwrapped_rtl_caret_edges(self) -> Option<(usize, usize)> {
        if self.start.is_some() || self.end.is_some() {
            return None;
        }
        let mut first_index = None;
        let mut last_index = self.layout.len;
        let mut last_x = Pixels::ZERO;
        for run in &self.layout.runs {
            let Some(first) = run.glyphs.first() else {
                continue;
            };
            if first.index > last_index
                || first.position.x < last_x
                || run.glyphs.position_order == GlyphPositionOrder::Unordered
                || !matches!(
                    run.glyphs.order,
                    GlyphIndexOrder::Descending | GlyphIndexOrder::Constant
                )
            {
                return None;
            }
            first_index.get_or_insert(first.index);
            let last = run.glyphs.last()?;
            last_index = last.index;
            last_x = last.position.x;
        }
        (last_index < first_index? && last_x <= self.layout.width)
            .then_some((self.layout.len, last_index))
    }

    /// Returns the row's actual advance, independent of the wrapping constraint.
    pub fn width(self) -> Pixels {
        let end = self
            .end
            .map_or(self.layout.width, |at| self.layout.glyph(at).position.x);
        (end.min(self.layout.width) - self.start_x()).max(Pixels::ZERO)
    }
}

#[derive(Clone, Copy)]
pub(super) struct PlacedRow<'a> {
    pub(super) row: VisualRow<'a>,
    pub(super) origin: Point<Pixels>,
    start_x: Pixels,
}

/// Minimum run-fragment length where binary search beats a linear scan.
const BINARY_SEARCH_THRESHOLD: usize = 24;

#[inline]
fn partition_point_branchless<T>(mut slice: &[T], mut pred: impl FnMut(&T) -> bool) -> usize {
    let mut base = 0usize;
    while slice.len() > 1 {
        let half = slice.len() / 2;
        let rest = slice.len() - half;
        let take_right = pred(&slice[half]);
        base = std::hint::select_unpredictable(take_right, base + half, base);
        slice = std::hint::select_unpredictable(take_right, &slice[half..], &slice[..rest]);
    }
    base + usize::from(slice.first().is_some_and(pred))
}

impl<'a> PlacedRow<'a> {
    fn unwrapped(layout: &'a LineLayout, origin: Point<Pixels>) -> Self {
        Self {
            row: VisualRow {
                layout,
                start: None,
                end: None,
                wrapped_rtl: false,
            },
            origin,
            start_x: Pixels::ZERO,
        }
    }

    #[inline]
    pub(super) fn glyph_x(self, glyph: &ShapedGlyph) -> Pixels {
        self.origin.x + (glyph.position.x - self.start_x)
    }

    pub(super) fn end_x(self) -> Pixels {
        self.origin.x + self.row.width()
    }

    fn glyph_index_at_edge(self, direction: VisualCaretDirection) -> usize {
        match direction {
            VisualCaretDirection::Left => self
                .row
                .runs()
                .next()
                .map_or(0, |(_, glyphs)| glyphs[0].index),
            VisualCaretDirection::Right => self.row.end_index(),
        }
    }

    fn caret_index_at_edge(self, direction: VisualCaretDirection) -> usize {
        match self.row.unwrapped_rtl_caret_edges() {
            Some((left, right)) => match direction {
                VisualCaretDirection::Left => left,
                VisualCaretDirection::Right => right,
            },
            None => self.glyph_index_at_edge(direction),
        }
    }

    fn closest_caret_index_for_x(self, x: Pixels) -> usize {
        let index = self.closest_index_for_x(x);
        let Some((mut preceding, right)) = self.row.unwrapped_rtl_caret_edges() else {
            return index;
        };
        if index == preceding {
            return right;
        }
        for (_, glyphs) in self.row.runs() {
            let Some(last) = glyphs.last() else {
                continue;
            };
            if last.index <= index {
                let first = glyphs.partition_point(|glyph| glyph.index > index);
                return first
                    .checked_sub(1)
                    .map_or(preceding, |previous| glyphs[previous].index);
            }
            preceding = last.index;
        }
        index
    }

    fn rtl_caret_x(self, index: usize) -> Pixels {
        for (_, glyphs) in self.row.runs() {
            if glyphs.last().is_some_and(|glyph| glyph.index < index) {
                let next = glyphs.partition_point(|glyph| glyph.index >= index);
                return self.glyph_x(&glyphs[next]);
            }
        }
        self.end_x()
    }

    #[inline]
    fn closer_index(
        previous_index: usize,
        previous_x: Pixels,
        next_index: usize,
        next_x: f32,
        x: Pixels,
    ) -> usize {
        let next_is_closer = if next_x.is_finite() && previous_x.0.is_finite() && x.0.is_finite() {
            next_x - x.0 < x.0 - previous_x.0
        } else {
            Pixels(next_x) - x < x - previous_x
        };
        std::hint::select_unpredictable(next_is_closer, next_index, previous_index)
    }

    #[inline]
    fn index_for_x(self, x: Pixels) -> usize {
        let origin_x = self.origin.x.0;
        let start_x = self.start_x.0;
        let x_val = x.0;
        let fast_float = origin_x.is_finite() && start_x.is_finite() && x_val.is_finite();
        for (glyphs, position_order) in self.row.run_slices().rev() {
            match (position_order, fast_float) {
                (GlyphPositionOrder::NonDecreasing, true)
                    if glyphs.len() >= BINARY_SEARCH_THRESHOLD =>
                {
                    let pos = partition_point_branchless(glyphs, |glyph| {
                        origin_x + (glyph.position.x.0 - start_x) <= x_val
                    });
                    if pos > 0 {
                        return glyphs[pos - 1].index;
                    }
                }
                (GlyphPositionOrder::NonDecreasing, true) => {
                    for glyph in glyphs.iter().rev() {
                        if origin_x + (glyph.position.x.0 - start_x) <= x_val {
                            return glyph.index;
                        }
                    }
                }
                (GlyphPositionOrder::NonDecreasing, false) | (GlyphPositionOrder::Unordered, _) => {
                    for glyph in glyphs.iter().rev() {
                        if self.glyph_x(glyph) <= x {
                            return glyph.index;
                        }
                    }
                }
            }
        }
        self.row
            .start
            .map_or(0, |at| self.row.layout.glyph(at).index)
    }

    #[inline]
    fn closest_index_for_x(self, x: Pixels) -> usize {
        if self.row.wrapped_rtl {
            return self
                .rtl_carets()
                .min_by(|(_, a), (_, b)| (*a - x).0.abs().total_cmp(&(*b - x).0.abs()))
                .map_or(0, |(index, _)| index);
        }
        let origin_x = self.origin.x.0;
        let start_x = self.start_x.0;
        let x_val = x.0;
        let fast_float = origin_x.is_finite() && start_x.is_finite() && x_val.is_finite();
        let mut previous: Option<(usize, Pixels)> = None;
        for (glyphs, position_order) in self.row.run_slices() {
            match (position_order, fast_float) {
                (GlyphPositionOrder::NonDecreasing, true) => {
                    let tail = if glyphs.len() >= BINARY_SEARCH_THRESHOLD {
                        let pos = partition_point_branchless(glyphs, |glyph| {
                            origin_x + (glyph.position.x.0 - start_x) < x_val
                        });
                        if pos > 0 {
                            let last_index = glyphs[pos - 1].index;
                            let mut cluster_start = pos - 1;
                            while cluster_start > 0 && glyphs[cluster_start - 1].index == last_index
                            {
                                cluster_start -= 1;
                            }
                            if cluster_start > 0
                                || previous.is_none_or(|(prev_index, _)| prev_index != last_index)
                            {
                                previous = Some((last_index, self.glyph_x(&glyphs[cluster_start])));
                            }
                            if let (Some((prev_index, prev_x)), Some(next)) =
                                (previous, glyphs.get(pos))
                                && next.index != prev_index
                            {
                                let next_x = origin_x + (next.position.x.0 - start_x);
                                return Self::closer_index(
                                    prev_index, prev_x, next.index, next_x, x,
                                );
                            }
                        }
                        &glyphs[pos..]
                    } else {
                        glyphs
                    };
                    for glyph in tail {
                        let next_x = origin_x + (glyph.position.x.0 - start_x);
                        if let Some((index, previous_x)) = previous {
                            if index == glyph.index {
                                continue;
                            }
                            if next_x >= x_val {
                                return Self::closer_index(
                                    index,
                                    previous_x,
                                    glyph.index,
                                    next_x,
                                    x,
                                );
                            }
                        }
                        previous = Some((glyph.index, Pixels(next_x)));
                    }
                }
                (GlyphPositionOrder::NonDecreasing, false) | (GlyphPositionOrder::Unordered, _) => {
                    for glyph in glyphs {
                        let next_x = self.glyph_x(glyph);
                        if let Some((index, previous_x)) = previous {
                            if index == glyph.index {
                                continue;
                            }
                            if next_x >= x {
                                return if next_x - x < x - previous_x {
                                    glyph.index
                                } else {
                                    index
                                };
                            }
                        }
                        previous = Some((glyph.index, next_x));
                    }
                }
            }
        }
        if let Some((index, previous_x)) = previous
            && self.end_x() - x >= x - previous_x
        {
            return index;
        }
        self.row.end_index()
    }

    fn rtl_carets(self) -> impl Iterator<Item = (usize, Pixels)> {
        let mut index = self.row.rtl_left_index();
        self.row
            .runs()
            .flat_map(|(_, glyphs)| glyphs)
            .dedup_by(|a, b| a.index == b.index)
            .map(move |glyph| {
                (
                    std::mem::replace(&mut index, glyph.index),
                    self.glyph_x(glyph),
                )
            })
            .chain(std::iter::once((self.row.rtl_right_index(), self.end_x())))
    }

    fn paint_clusters(self) -> impl Iterator<Item = PaintCluster> + 'a {
        let glyphs = move || self.row.runs().flat_map(|(_, glyphs)| glyphs);
        let mut previous = None;
        let mut order = GlyphIndexOrder::Constant;
        let mut seen = FxHashSet::default();
        let mut starts = glyphs()
            .enumerate()
            .filter_map(move |(offset, glyph)| {
                let index = glyph.index;
                if previous == Some(index) {
                    return None;
                }
                if let Some(last) = previous.replace(index)
                    && order != GlyphIndexOrder::Unordered
                {
                    order = order.combine(GlyphIndexOrder::between(last, index));
                    if order == GlyphIndexOrder::Unordered {
                        seen.reserve(self.row.runs().map(|(_, run)| run.len()).sum());
                        seen.extend(glyphs().take(offset).map(|glyph| glyph.index));
                    }
                }
                if order == GlyphIndexOrder::Unordered && !seen.insert(index) {
                    return None;
                }
                Some((index, self.glyph_x(glyph)))
            })
            .peekable();
        std::iter::from_fn(move || {
            let (index, left) = starts.next()?;
            let right = starts
                .peek()
                .map(|&(_, x)| x)
                .unwrap_or_else(|| self.end_x());
            Some(PaintCluster { index, left, right })
        })
    }
}

impl WrappedLineLayout {
    /// Iterates visual rows, including one row for an empty line.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = VisualRow<'_>> {
        VisualRow::rows(
            &self.unwrapped_layout,
            &self.wrap_boundaries,
            !self.wrap_boundaries.is_empty() && self.unwrapped_layout.is_rtl(),
        )
    }

    /// Returns the number of visual rows.
    pub fn row_count(&self) -> usize {
        self.wrap_boundaries.len() + 1
    }

    /// Returns the advance of the widest visual row, including overflow.
    pub fn content_width(&self) -> Pixels {
        self.rows()
            .map(VisualRow::width)
            .fold(Pixels::ZERO, Pixels::max)
    }

    /// Returns source offsets where adjacent logical clusters occupy different rows.
    ///
    /// A mixed-direction row may contain several disjoint spans of source text.
    pub(crate) fn source_breaks(&self) -> impl Iterator<Item = usize> + '_ {
        if self.wrap_boundaries.is_empty() || self.unwrapped_layout.is_byte_ordered() {
            return itertools::Either::Left(
                self.wrap_boundaries
                    .iter()
                    .map(|&at| self.unwrapped_layout.glyph(at).index),
            );
        }
        let mut clusters = self
            .rows()
            .enumerate()
            .flat_map(|(i, row)| {
                row.runs()
                    .flat_map(|(_, glyphs)| glyphs)
                    .map(move |g| (g.index, i))
            })
            .collect_vec();
        clusters.sort_unstable();
        clusters.dedup_by_key(|(index, _)| *index);
        itertools::Either::Right(
            clusters
                .into_iter()
                .tuple_windows()
                .filter_map(|((_, prev), (index, row))| (row != prev).then_some(index)),
        )
    }

    /// The length of the underlying text, in utf8 bytes.
    pub fn len(&self) -> usize {
        self.unwrapped_layout.len
    }

    /// Returns the constrained layout width. See [`Self::content_width`] for actual advances.
    pub fn width(&self) -> Pixels {
        self.wrap_width
            .unwrap_or(Pixels::MAX)
            .min(self.unwrapped_layout.width)
    }

    /// The size of the whole wrapped text, for the given line_height.
    /// can span multiple lines if there are multiple wrap boundaries.
    pub fn size(&self, line_height: Pixels) -> Size<Pixels> {
        Size {
            width: self.width(),
            height: line_height * self.row_count(),
        }
    }

    /// The ascent of a line in this layout
    pub fn ascent(&self) -> Pixels {
        self.unwrapped_layout.ascent
    }

    /// The descent of a line in this layout
    pub fn descent(&self) -> Pixels {
        self.unwrapped_layout.descent
    }

    /// The wrap boundaries in this layout
    pub fn wrap_boundaries(&self) -> &[WrapBoundary] {
        &self.wrap_boundaries
    }

    /// The font size of this layout
    pub fn font_size(&self) -> Pixels {
        self.unwrapped_layout.font_size
    }

    /// The runs in this layout, sans wrapping
    pub fn runs(&self) -> &[ShapedRun] {
        &self.unwrapped_layout.runs
    }

    /// Places the rows for coordinate queries without reshaping or rewrapping the line.
    pub fn placed(
        &self,
        line_height: Pixels,
        align: TextAlign,
        available_width: Pixels,
    ) -> PlacedLine<'_> {
        PlacedLine::new(
            &self.unwrapped_layout,
            &self.wrap_boundaries,
            line_height,
            align,
            available_width,
        )
    }

    /// The index corresponding to a given position in this layout for the given line height.
    ///
    /// See also [`Self::closest_index_for_position`].
    pub fn index_for_position(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
    ) -> Result<usize, usize> {
        self.placed(line_height, TextAlign::Left, self.width())
            .index_for_position(position)
    }

    /// The closest index to a given position in this layout for the given line height.
    ///
    /// Closest means the character boundary closest to the given position.
    ///
    /// See also [`LineLayout::closest_index_for_x`].
    pub fn closest_index_for_position(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
    ) -> Result<usize, usize> {
        self.placed(line_height, TextAlign::Left, self.width())
            .closest_index_for_position(position)
    }

    /// Returns the pixel position for a byte index, preferring the preceding row at a wrap.
    pub fn position_for_index(&self, index: usize, line_height: Pixels) -> Option<Point<Pixels>> {
        self.placed(line_height, TextAlign::Left, self.width())
            .position_for_index(index, WrapAffinity::Upstream)
    }

    /// Writing direction of the shaped run that paints the cluster at `index`.
    ///
    /// Wrapping does not change run direction; see [`LineLayout::run_direction_for_index`].
    pub fn run_direction_for_index(&self, index: usize) -> Option<WritingDirection> {
        self.unwrapped_layout.run_direction_for_index(index)
    }

    /// Move a caret `count` steps in visual order on this wrapped line.
    ///
    /// При переносе строки из текста справа налево переход через левый край
    /// продолжает движение на следующей строке. В остальных случаях переход
    /// на следующую строку идёт через правый край. `affinity` выбирает сторону
    /// переноса, а результат задаёт смещение в байтах UTF-8.
    pub fn visual_index_from(
        &self,
        index: usize,
        direction: VisualCaretDirection,
        count: usize,
        affinity: WrapAffinity,
    ) -> Option<usize> {
        if self.wrap_boundaries.is_empty() {
            return self
                .unwrapped_layout
                .visual_index_from(index, direction, count);
        }
        if self.unwrapped_layout.is_monotonic_ltr_caret() {
            return self
                .unwrapped_layout
                .step_monotonic_ltr_caret(index, direction, count);
        }
        if self.unwrapped_layout.is_rtl()
            && self
                .unwrapped_layout
                .runs
                .iter()
                .find_map(|run| run.glyphs.first())
                .is_some_and(|first| first.index < self.unwrapped_layout.len)
        {
            return self
                .unwrapped_layout
                .step_descending_caret(index, direction, count);
        }
        let clusters = line_clusters(&self.unwrapped_layout);
        if clusters.paint.is_empty() {
            return (index == 0 && count == 0).then_some(0);
        }
        let indices = logical_cluster_indices(&clusters);
        let mut current = snap_cluster_index(&indices, index, self.len())?;
        if count == 0 {
            return Some(current);
        }
        if clusters.order == GlyphIndexOrder::Descending {
            return visual_index_in_rtl_line(&indices, current, direction, count, self.len());
        }
        let row_count = self.row_count();
        let (mut row_ix, mut stops) =
            self.row_stops_for_caret(current, affinity, &clusters, &indices)?;
        for _ in 0..count {
            if let Some(next) = step_visual_stops(&stops, current, direction) {
                current = next;
                continue;
            }
            current = loop {
                row_ix = match direction {
                    VisualCaretDirection::Left => row_ix.checked_sub(1)?,
                    VisualCaretDirection::Right => {
                        let next = row_ix + 1;
                        (next < row_count).then_some(next)?
                    }
                };
                let candidate = self.visual_stops_for_row(row_ix, &clusters, &indices)?;
                let Some(&entry) = (match direction {
                    VisualCaretDirection::Left => candidate.last(),
                    VisualCaretDirection::Right => candidate.first(),
                }) else {
                    continue;
                };
                let next = if entry == current {
                    step_visual_stops(&candidate, entry, direction)
                } else {
                    Some(entry)
                };
                if let Some(next) = next {
                    stops = candidate;
                    break next;
                }
            };
        }
        Some(current)
    }

    /// Returns the caret rectangle at `index` on this wrapped line.
    pub fn caret_bounds_for_index(
        &self,
        index: usize,
        line_height: Pixels,
        affinity: WrapAffinity,
    ) -> Option<Bounds<Pixels>> {
        self.placed(line_height, TextAlign::Left, self.width())
            .caret_bounds(index, affinity)
    }

    /// Returns selection rectangles for `range` in document order.
    ///
    /// Soft wraps split the selection onto each visual row. The first rectangle
    /// contains the range start and the last contains the range end.
    pub fn selection_bounds_for_range(
        &self,
        range: Range<usize>,
        line_height: Pixels,
    ) -> Vec<Bounds<Pixels>> {
        self.placed(line_height, TextAlign::Left, self.width())
            .selection_bounds(range)
    }

    fn row_stops_for_caret(
        &self,
        index: usize,
        affinity: WrapAffinity,
        line_clusters: &CaretClusters,
        indices: &[usize],
    ) -> Option<(usize, Vec<usize>)> {
        let rows = 0..self.row_count();
        let rows = match affinity {
            WrapAffinity::Upstream => itertools::Either::Left(rows),
            WrapAffinity::Downstream => itertools::Either::Right(rows.rev()),
        };
        let target = if index == self.len() {
            *indices.last()?
        } else {
            index
        };
        for row_ix in rows {
            let row = self.rows().nth(row_ix)?;
            if !row
                .runs()
                .any(|(_, glyphs)| glyphs.iter().any(|glyph| glyph.index == target))
            {
                continue;
            }
            let stops = self.visual_stops_for_row(row_ix, line_clusters, indices)?;
            if stops.contains(&index) {
                return Some((row_ix, stops));
            }
        }
        None
    }

    fn visual_stops_for_row(
        &self,
        row_ix: usize,
        line_clusters: &CaretClusters,
        indices: &[usize],
    ) -> Option<Vec<usize>> {
        let row = self.rows().nth(row_ix)?;
        let paint = clusters_in_paint_order(
            row.runs().map(|(_, glyphs)| glyphs.len()).sum(),
            row.runs()
                .map(|(_, glyphs)| (glyph_slice_order(glyphs), glyphs)),
        );
        Some(visual_caret_stops(
            &paint,
            line_clusters,
            indices,
            self.len(),
            row.start_x() + row.width(),
        ))
    }
}

/// A wrapped line in the local coordinates of its alignment container.
#[derive(Clone, Copy, Debug)]
pub struct PlacedLine<'a> {
    pub(super) layout: &'a LineLayout,
    boundaries: &'a [WrapBoundary],
    wrapped_rtl: bool,
    pub(super) origin: Point<Pixels>,
    pub(super) line_height: Pixels,
    align: TextAlign,
    available_width: Pixels,
}

impl<'a> PlacedLine<'a> {
    pub(super) fn new(
        layout: &'a LineLayout,
        boundaries: &'a [WrapBoundary],
        line_height: Pixels,
        align: TextAlign,
        available_width: Pixels,
    ) -> Self {
        Self {
            layout,
            boundaries,
            wrapped_rtl: !boundaries.is_empty() && layout.is_rtl(),
            origin: Point::default(),
            line_height,
            align,
            available_width,
        }
    }

    pub(crate) fn at(mut self, origin: Point<Pixels>) -> Self {
        self.origin = origin;
        self
    }

    fn row_y(self, ix: usize) -> Pixels {
        self.origin.y + self.line_height * ix
    }

    #[inline]
    fn placed_row(self, ix: usize) -> Option<PlacedRow<'a>> {
        self.rows().nth(ix)
    }

    pub(super) fn rows(self) -> impl ExactSizeIterator<Item = PlacedRow<'a>> {
        VisualRow::rows(self.layout, self.boundaries, self.wrapped_rtl)
            .enumerate()
            .map(move |(ix, row)| {
                let x = match self.align {
                    TextAlign::Left => self.origin.x,
                    TextAlign::Center => self.origin.x + (self.available_width - row.width()) / 2.,
                    TextAlign::Right => self.origin.x + (self.available_width - row.width()),
                };
                PlacedRow {
                    row,
                    origin: point(x, self.row_y(ix)),
                    start_x: row.start_x(),
                }
            })
    }

    /// Returns the byte index under the point, or the row edge outside the text.
    #[inline]
    pub fn index_for_position(self, position: Point<Pixels>) -> Result<usize, usize> {
        self.hit_test(
            position,
            PlacedRow::index_for_x,
            PlacedRow::glyph_index_at_edge,
        )
    }

    /// Returns the closest caret stop, or the row edge outside the text.
    #[inline]
    pub fn closest_index_for_position(self, position: Point<Pixels>) -> Result<usize, usize> {
        self.hit_test(
            position,
            PlacedRow::closest_caret_index_for_x,
            PlacedRow::caret_index_at_edge,
        )
    }

    #[inline]
    fn hit_test(
        self,
        position: Point<Pixels>,
        lookup: impl FnOnce(PlacedRow<'a>, Pixels) -> usize,
        edge: impl FnOnce(PlacedRow<'a>, VisualCaretDirection) -> usize,
    ) -> Result<usize, usize> {
        if position.y < self.origin.y {
            return Err(0);
        }
        if position.y >= self.row_y(self.boundaries.len() + 1) {
            return Err(self.layout.len);
        }
        let placed = if self.boundaries.is_empty() && self.align == TextAlign::Left {
            PlacedRow::unwrapped(self.layout, self.origin)
        } else {
            let mut ix = ((position.y - self.origin.y) / self.line_height) as usize;
            if position.y < self.row_y(ix) {
                ix -= 1;
            } else if position.y >= self.row_y(ix + 1) {
                ix += 1;
            }
            self.placed_row(ix).ok_or(self.layout.len)?
        };
        if placed.row.wrapped_rtl {
            if position.x < placed.origin.x {
                return Err(placed.row.rtl_left_index());
            }
            if position.x >= placed.end_x() {
                return Err(placed.row.rtl_right_index());
            }
            return Ok(lookup(placed, position.x));
        }
        if position.x < placed.origin.x {
            return Err(edge(placed, VisualCaretDirection::Left));
        }
        if position.x >= placed.end_x() {
            return Err(edge(placed, VisualCaretDirection::Right));
        }
        Ok(lookup(placed, position.x))
    }

    /// Returns the caret position, selecting the requested side of a soft wrap.
    #[inline]
    pub fn position_for_index(self, index: usize, affinity: WrapAffinity) -> Option<Point<Pixels>> {
        if index > self.layout.len {
            return None;
        }
        if self.boundaries.is_empty()
            && self.align == TextAlign::Left
            && (index < self.layout.len || self.layout.is_byte_ordered())
        {
            return Some(point(
                self.origin.x + self.layout.x_for_index(index),
                self.origin.y,
            ));
        }
        self.row_position_for_index(index, affinity)
    }

    fn row_position_for_index(self, index: usize, affinity: WrapAffinity) -> Option<Point<Pixels>> {
        if self.wrapped_rtl {
            let Some(at) = self.layout.glyph_for_index(index) else {
                return Some(self.placed_row(self.boundaries.len())?.origin);
            };
            let offset = self.layout.glyph(at).index;
            let row = self.boundaries.len() - self.boundaries.partition_point(|&b| b <= at);
            let placed = self.placed_row(row)?;
            if affinity == WrapAffinity::Upstream
                && row > 0
                && offset == placed.row.rtl_right_index()
            {
                return Some(self.placed_row(row - 1)?.origin);
            }
            return placed
                .rtl_carets()
                .find(|&(i, _)| i == offset)
                .map(|(_, x)| point(x, placed.origin.y));
        }
        if index == self.layout.len {
            return self.row_position_after_last_cluster();
        }
        let at = self.layout.glyph_for_index(index);
        let ix = at.map_or(self.boundaries.len(), |at| {
            self.boundaries.partition_point(|&boundary| match affinity {
                WrapAffinity::Upstream => boundary < at,
                WrapAffinity::Downstream => boundary <= at,
            })
        });
        let placed = self.placed_row(ix)?;
        let x = match at {
            Some(at) if Some(at) != placed.row.end => placed.glyph_x(self.layout.glyph(at)),
            Some(_) | None => placed.end_x(),
        };
        Some(point(x, placed.origin.y))
    }

    fn row_position_after_last_cluster(self) -> Option<Point<Pixels>> {
        if self.layout.is_byte_ordered() {
            let placed = self.placed_row(self.boundaries.len())?;
            return Some(point(placed.end_x(), placed.origin.y));
        }
        let mut last = None;
        for (run_ix, run) in self.layout.runs.iter().enumerate() {
            for (glyph_ix, glyph) in run.glyphs.iter().enumerate() {
                if last.is_none_or(|(index, _)| glyph.index >= index) {
                    last = Some((glyph.index, WrapBoundary { run_ix, glyph_ix }));
                }
            }
        }
        let (last_index, at) = last?;
        let ix = self.boundaries.partition_point(|&boundary| boundary <= at);
        let placed = self.placed_row(ix)?;
        let cluster = placed
            .paint_clusters()
            .find(|cluster| cluster.index == last_index)?;
        let x = match self.layout.run_direction_for_index(last_index) {
            Some(WritingDirection::RightToLeft) => cluster.left.min(cluster.right),
            Some(WritingDirection::LeftToRight) | None => cluster.left.max(cluster.right),
        };
        Some(point(x, placed.origin.y))
    }

    pub(crate) fn caret_bounds(
        self,
        index: usize,
        affinity: WrapAffinity,
    ) -> Option<Bounds<Pixels>> {
        let origin = if self.boundaries.is_empty()
            && index <= self.layout.len
            && let Some(row) = self.placed_row(0)
            && row.row.unwrapped_rtl_caret_edges().is_some()
        {
            point(row.rtl_caret_x(index), row.origin.y)
        } else {
            self.position_for_index(index, affinity)?
        };
        Some(Bounds::new(origin, size(Pixels::ZERO, self.line_height)))
    }

    pub(crate) fn selection_bounds(self, range: Range<usize>) -> Vec<Bounds<Pixels>> {
        if range.start >= range.end || range.start > self.layout.len {
            return Vec::new();
        }
        let range_end = range.end.min(self.layout.len);
        if self.origin.x.0.is_finite() && self.available_width.0.is_finite() {
            if self.layout.is_monotonic_ltr() {
                return self.selection_bounds_ltr(range.start, range_end);
            }
            if self.layout.is_monotonic_rtl() {
                return self.selection_bounds_rtl(range.start, range_end);
            }
        }
        self.selection_bounds_general(range.start, range_end)
    }

    fn selection_bounds_ltr(self, range_start: usize, range_end: usize) -> Vec<Bounds<Pixels>> {
        if self.boundaries.is_empty() {
            let placed = if self.align == TextAlign::Left {
                PlacedRow::unwrapped(self.layout, self.origin)
            } else {
                let Some(placed) = self.placed_row(0) else {
                    return Vec::new();
                };
                placed
            };
            return selection_bounds_ltr_row(placed, self.line_height, range_start, range_end)
                .into_iter()
                .collect();
        }

        let r_start = self
            .boundaries
            .partition_point(|&b| self.layout.glyph(b).index < range_start);
        let r_end = self
            .boundaries
            .partition_point(|&b| self.layout.glyph(b).index < range_end);
        let mut results = Vec::with_capacity(r_end - r_start + 1);
        for row_ix in r_start..=r_end {
            if let Some(placed) = self.placed_row(row_ix)
                && let Some(bounds) =
                    selection_bounds_ltr_row(placed, self.line_height, range_start, range_end)
            {
                results.push(bounds);
            }
        }
        results
    }

    fn selection_bounds_rtl(self, range_start: usize, range_end: usize) -> Vec<Bounds<Pixels>> {
        if self.boundaries.is_empty() {
            let placed = if self.align == TextAlign::Left {
                PlacedRow::unwrapped(self.layout, self.origin)
            } else {
                let Some(placed) = self.placed_row(0) else {
                    return Vec::new();
                };
                placed
            };
            return selection_bounds_rtl_row(placed, self.line_height, range_start, range_end)
                .into_iter()
                .collect();
        }

        let i_min = self
            .boundaries
            .partition_point(|&b| self.layout.glyph(b).index >= range_end);
        let i_max = self
            .boundaries
            .partition_point(|&b| self.layout.glyph(b).index >= range_start);
        let last = self.boundaries.len();
        let r_start = last - i_max;
        let r_end = last - i_min;
        let mut results = Vec::with_capacity(r_end - r_start + 1);
        for row_ix in r_start..=r_end {
            if let Some(placed) = self.placed_row(row_ix)
                && let Some(bounds) =
                    selection_bounds_rtl_row(placed, self.line_height, range_start, range_end)
            {
                results.push(bounds);
            }
        }
        results
    }

    fn selection_bounds_general(self, range_start: usize, range_end: usize) -> Vec<Bounds<Pixels>> {
        let mut fragments = Vec::new();
        for placed in self.rows() {
            let mut prev_index = None;
            let mut order = GlyphIndexOrder::Constant;
            let mut seen: Option<SeenClusterIndices> = None;
            let mut prev_cluster: Option<(usize, Pixels)> = None;
            let mut span: Option<(Pixels, Pixels, usize)> = None;
            let mut seen_glyph_count = 0usize;

            let push_span = |fragments: &mut Vec<(usize, Bounds<Pixels>)>,
                             left: Pixels,
                             right: Pixels,
                             min_index: usize| {
                fragments.push((
                    min_index,
                    Bounds::from_corners(
                        point(left.min(right), placed.origin.y),
                        point(left.max(right), placed.origin.y + self.line_height),
                    ),
                ));
            };

            let visit_cluster = |fragments: &mut Vec<(usize, Bounds<Pixels>)>,
                                 span: &mut Option<(Pixels, Pixels, usize)>,
                                 index: usize,
                                 left: Pixels,
                                 right: Pixels| {
                if index >= range_start && index < range_end {
                    *span = Some(match *span {
                        Some((s_left, s_right, min_index)) => {
                            (s_left.min(left), s_right.max(right), min_index.min(index))
                        }
                        None => (left, right, index),
                    });
                } else if let Some((s_left, s_right, min_index)) = span.take() {
                    push_span(fragments, s_left, s_right, min_index);
                }
            };

            for (_, glyphs) in placed.row.runs() {
                for glyph in glyphs {
                    let index = glyph.index;
                    if prev_index == Some(index) {
                        seen_glyph_count += 1;
                        continue;
                    }
                    if let Some(last) = prev_index.replace(index)
                        && order != GlyphIndexOrder::Unordered
                    {
                        order = order.combine(GlyphIndexOrder::between(last, index));
                        if order == GlyphIndexOrder::Unordered {
                            let mut bits = SeenClusterIndices::new(self.layout.len);
                            let mut remaining = seen_glyph_count;
                            'backfill: for (_, prev_glyphs) in placed.row.runs() {
                                for prev_glyph in prev_glyphs {
                                    if remaining == 0 {
                                        break 'backfill;
                                    }
                                    bits.insert(prev_glyph.index);
                                    remaining -= 1;
                                }
                            }
                            seen = Some(bits);
                        }
                    }
                    seen_glyph_count += 1;
                    if let Some(bits) = &mut seen
                        && !bits.insert(index)
                    {
                        continue;
                    }
                    let x = placed.glyph_x(glyph);
                    if let Some((c_index, c_left)) = prev_cluster.replace((index, x)) {
                        visit_cluster(&mut fragments, &mut span, c_index, c_left, x);
                    }
                }
            }
            if let Some((c_index, c_left)) = prev_cluster {
                visit_cluster(&mut fragments, &mut span, c_index, c_left, placed.end_x());
            }
            if let Some((s_left, s_right, min_index)) = span {
                push_span(&mut fragments, s_left, s_right, min_index);
            }
        }
        if fragments.len() > 1 {
            fragments.sort_by_key(|(min_index, _)| *min_index);
        }
        fragments.into_iter().map(|(_, bounds)| bounds).collect()
    }
}

#[inline]
fn selection_bounds_ltr_row(
    placed: PlacedRow<'_>,
    line_height: Pixels,
    range_start: usize,
    range_end: usize,
) -> Option<Bounds<Pixels>> {
    let first_glyph = placed.row.runs().next()?.1.first()?;
    let last_glyph = placed.row.runs().next_back()?.1.last()?;
    if last_glyph.index < range_start || first_glyph.index >= range_end {
        return None;
    }
    if first_glyph.index >= range_start && last_glyph.index < range_end {
        let left = placed.glyph_x(first_glyph);
        let right = placed.end_x();
        return Some(Bounds::from_corners(
            point(left.min(right), placed.origin.y),
            point(left.max(right), placed.origin.y + line_height),
        ));
    }

    let mut left_glyph = None;
    let mut right_x = None;
    for (_, glyphs) in placed.row.runs() {
        let run_last = glyphs.last().unwrap().index;
        if left_glyph.is_none() && run_last >= range_start {
            let pos = if glyphs.len() >= BINARY_SEARCH_THRESHOLD {
                partition_point_branchless(glyphs, |g| g.index < range_start)
            } else {
                glyphs.partition_point(|g| g.index < range_start)
            };
            let candidate = &glyphs[pos];
            if candidate.index >= range_end {
                return None;
            }
            left_glyph = Some(candidate);
        }
        if left_glyph.is_some() && run_last >= range_end {
            let pos = if glyphs.len() >= BINARY_SEARCH_THRESHOLD {
                partition_point_branchless(glyphs, |g| g.index < range_end)
            } else {
                glyphs.partition_point(|g| g.index < range_end)
            };
            right_x = Some(placed.glyph_x(&glyphs[pos]));
            break;
        }
    }

    let left = placed.glyph_x(left_glyph?);
    let right = right_x.unwrap_or_else(|| placed.end_x());
    Some(Bounds::from_corners(
        point(left.min(right), placed.origin.y),
        point(left.max(right), placed.origin.y + line_height),
    ))
}

#[inline]
fn selection_bounds_rtl_row(
    placed: PlacedRow<'_>,
    line_height: Pixels,
    range_start: usize,
    range_end: usize,
) -> Option<Bounds<Pixels>> {
    let first_glyph = placed.row.runs().next()?.1.first()?;
    let last_glyph = placed.row.runs().next_back()?.1.last()?;
    if first_glyph.index < range_start || last_glyph.index >= range_end {
        return None;
    }
    if first_glyph.index < range_end && last_glyph.index >= range_start {
        let left = placed.glyph_x(first_glyph);
        let right = placed.end_x();
        return Some(Bounds::from_corners(
            point(left.min(right), placed.origin.y),
            point(left.max(right), placed.origin.y + line_height),
        ));
    }

    let mut left_glyph = None;
    let mut right_x = None;
    for (_, glyphs) in placed.row.runs() {
        let run_last = glyphs.last().unwrap().index;
        if left_glyph.is_none() && run_last < range_end {
            let pos = if glyphs.len() >= BINARY_SEARCH_THRESHOLD {
                partition_point_branchless(glyphs, |g| g.index >= range_end)
            } else {
                glyphs.partition_point(|g| g.index >= range_end)
            };
            let candidate = &glyphs[pos];
            if candidate.index < range_start {
                return None;
            }
            left_glyph = Some(candidate);
        }
        if left_glyph.is_some() && run_last < range_start {
            let pos = if glyphs.len() >= BINARY_SEARCH_THRESHOLD {
                partition_point_branchless(glyphs, |g| g.index >= range_start)
            } else {
                glyphs.partition_point(|g| g.index >= range_start)
            };
            right_x = Some(placed.glyph_x(&glyphs[pos]));
            break;
        }
    }

    let left = placed.glyph_x(left_glyph?);
    let right = right_x.unwrap_or_else(|| placed.end_x());
    Some(Bounds::from_corners(
        point(left.min(right), placed.origin.y),
        point(left.max(right), placed.origin.y + line_height),
    ))
}

enum SeenClusterIndices {
    Stack([u64; 128]),
    Heap(Vec<u64>),
}

impl SeenClusterIndices {
    fn new(max_index: usize) -> Self {
        let words = (max_index >> 6) + 1;
        if words <= 128 {
            Self::Stack([0u64; 128])
        } else {
            Self::Heap(vec![0u64; words])
        }
    }

    #[inline]
    fn insert(&mut self, index: usize) -> bool {
        let word_ix = index >> 6;
        let bit = 1u64 << (index & 63);
        let words = match self {
            Self::Stack(buf) if word_ix < buf.len() => buf.as_mut_slice(),
            Self::Stack(buf) => {
                let mut vec = Vec::with_capacity(word_ix + 1);
                vec.extend_from_slice(buf);
                vec.resize(word_ix + 1, 0);
                *self = Self::Heap(vec);
                let Self::Heap(vec) = self else {
                    unreachable!()
                };
                vec.as_mut_slice()
            }
            Self::Heap(vec) => {
                if word_ix >= vec.len() {
                    vec.resize(word_ix + 1, 0);
                }
                vec.as_mut_slice()
            }
        };
        let prev = words[word_ix];
        if prev & bit != 0 {
            return false;
        }
        words[word_ix] = prev | bit;
        true
    }
}

struct PaintCluster {
    index: usize,
    left: Pixels,
    right: Pixels,
}

/// Upper bound on the bytes of shaped text that the layout cache retains.
const CACHE_BYTE_BUDGET: usize = 16 * 1024 * 1024;

/// Wrapped lines are only cached while the cache is below this fraction of its budget.
/// The rest is kept for unwrapped lines, which are much costlier to shape again than
/// to rewrap.
const WRAPPED_LINES_BUDGET_DIVISOR: usize = 4;

/// Lines at least this long keep the shape of their start when their end changes, as in a
/// paragraph that is being typed or streamed.
const MIN_KEPT_TEXT: usize = 128;

/// How much unchanged text is shaped again before the kept glyphs end, and how much of it follows
/// them. Kerning and contextual forms reach across words, but not this far.
const JOIN_CONTEXT: usize = 48;

/// How far a glyph shaped twice may move, to allow for rounding in long lines.
const JOIN_TOLERANCE: Pixels = px(1. / 64.);

/// How many changing lines are tracked at a time.
const MAX_GROWING_LINES: usize = 8;

/// An `Arc` allocation: its two reference counts and the value.
const fn arc_bytes<T>() -> usize {
    2 * size_of::<usize>() + size_of::<T>()
}

impl CacheKey {
    /// Bytes retained by this key and its map entry with a value of type `V`.
    fn entry_bytes<V>(&self) -> usize {
        let runs = if self.runs.spilled() {
            self.runs.capacity() * size_of::<FontRun>()
        } else {
            0
        };
        arc_bytes::<Self>() + size_of::<(Arc<Self>, V)>() + self.text.len() + runs
    }
}

/// Bytes retained by a cached line, including the wrap plan it may build later.
fn line_bytes(key: &CacheKey, layout: &LineLayout) -> usize {
    let mut glyph_count = 0usize;
    let glyphs = layout
        .runs
        .iter()
        .map(|run| {
            glyph_count += run.glyphs.len();
            run.glyphs.glyphs.capacity() * size_of::<ShapedGlyph>()
        })
        .sum::<usize>();
    key.entry_bytes::<CachedLine>()
        + arc_bytes::<LineLayout>()
        + layout.runs.capacity() * size_of::<ShapedRun>()
        + glyphs
        + WrapPlan::max_heap_bytes(glyph_count)
}

/// Bytes retained by a cached wrapped line, not counting its unwrapped line.
fn wrapped_line_bytes(key: &CacheKey, line: &WrappedLineLayout) -> usize {
    let boundaries = if line.wrap_boundaries.spilled() {
        line.wrap_boundaries.capacity() * size_of::<WrapBoundary>()
    } else {
        0
    };
    key.entry_bytes::<Arc<WrappedLineLayout>>() + arc_bytes::<WrappedLineLayout>() + boundaries
}

struct LayoutTable<T> {
    entries: FxHashMap<Arc<CacheKey>, T>,
    previous: Vec<Arc<CacheKey>>,
    /// Records uses, not just insertions: a cached view can replay a range that
    /// doesn't include the first request for a layout.
    current: Vec<Arc<CacheKey>>,
}

impl<T> Default for LayoutTable<T> {
    fn default() -> Self {
        Self {
            entries: FxHashMap::default(),
            previous: Vec::new(),
            current: Vec::new(),
        }
    }
}

impl<T> LayoutTable<T> {
    fn lookup(
        &mut self,
        key: &dyn AsCacheKeyRef,
        recording: bool,
        accepts: impl FnOnce(&T) -> bool,
    ) -> Option<(&CacheKey, &T)> {
        let (key, layout) = self.entries.get_key_value(key)?;
        if !accepts(layout) {
            return None;
        }
        if recording || !key.used.load(Ordering::Relaxed) {
            key.used.store(true, Ordering::Relaxed);
            self.current.push(key.clone());
        }
        Some((key, layout))
    }

    fn insert(&mut self, key: CacheKey, layout: T) -> Arc<CacheKey> {
        let entry = self.entries.entry(Arc::new(key)).insert_entry(layout);
        entry.key().used.store(true, Ordering::Relaxed);
        self.current.push(entry.key().clone());
        entry.key().clone()
    }

    fn reuse(&mut self, range: Range<usize>) {
        for key in &self.previous[range] {
            key.used.store(true, Ordering::Relaxed);
            self.current.push(key.clone());
        }
    }

    fn finish_frame(
        &mut self,
        retained_bytes: &mut usize,
        held: impl Fn(&T) -> bool,
        bytes: impl Fn(&CacheKey, &T) -> usize,
    ) {
        self.entries.retain(|key, layout| {
            if key.used.load(Ordering::Relaxed) {
                key.used.store(false, Ordering::Relaxed);
                return true;
            }
            if held(layout) {
                return true;
            }
            *retained_bytes -= bytes(key, layout);
            false
        });
        let recent = self.previous.len().max(self.current.len());
        std::mem::swap(&mut self.previous, &mut self.current);
        self.current.clear();
        if self.entries.capacity() > 1024.max(self.entries.len().max(recent).saturating_mul(4)) {
            self.entries.shrink_to_fit();
        }
        if self.current.capacity() > 1024.max(recent.saturating_mul(4)) {
            self.current.shrink_to(recent);
        }
    }
}

pub(super) struct LineLayoutCache {
    state: RefCell<LineLayoutCacheState>,
    platform_text_system: Arc<dyn PlatformTextSystem>,
    /// Layouts that would take the cache past this size are returned uncached.
    byte_budget: usize,
    /// Advances when [`TextSystem::add_fonts`] successfully changes the font database.
    font_generation: Arc<AtomicUsize>,
    /// Records the generation represented by the layout cache.
    cached_font_generation: AtomicUsize,
}

#[derive(Default)]
struct LineLayoutCacheState {
    lines: LayoutTable<CachedLine>,
    wrapped_lines: LayoutTable<Arc<WrappedLineLayout>>,
    /// The long lines shaped last, oldest first, whose glyphs their next versions can keep.
    growing_lines: SmallVec<[Weak<CacheKey>; MAX_GROWING_LINES]>,
    has_layout_index: bool,
    retained_bytes: usize,
}

impl LineLayoutCacheState {
    /// Counts `bytes` against `budget`, returning false if they don't fit.
    fn reserve(&mut self, bytes: usize, budget: usize) -> bool {
        let fits = self.retained_bytes + bytes <= budget;
        if fits {
            self.retained_bytes += bytes;
        }
        fits
    }
}

/// Heap-allocated backing storage for a [`WrapPlan`] that exceeds inline capacity.
///
/// When `has_continuation` is true, `words` holds the preferred mask words followed by an
/// equal number of continuation mask words (`words.len() == 2 * word_count`). Otherwise,
/// `words` holds only the preferred mask words.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HeapWrapPlan {
    words: Box<[u64]>,
    has_continuation: bool,
}

/// Stack view over the preferred and optional continuation bitsets of a [`WrapPlan`].
enum WrapBitsets<'a> {
    Inline {
        preferred: u64,
        continuation: u64,
    },
    Borrowed {
        preferred: &'a [u64],
        continuation: Option<&'a [u64]>,
    },
}

impl<'a> WrapBitsets<'a> {
    #[inline(always)]
    fn slices(&self) -> (&[u64], Option<&[u64]>) {
        match self {
            Self::Inline {
                preferred,
                continuation,
            } => (
                std::slice::from_ref(preferred),
                (*continuation != 0).then_some(std::slice::from_ref(continuation)),
            ),
            Self::Borrowed {
                preferred,
                continuation,
            } => (preferred, *continuation),
        }
    }
}

/// Compact width-independent break bitset for glyphs in paint order.
///
/// Lines of up to 64 glyphs without multi-glyph continuations store their preferred mask
/// inline (`InlinePreferred`), and lines of up to 32 glyphs with continuations store both
/// 32-bit masks inline (`InlineWithContinuations`) with zero heap allocation. Lines of
/// 33..=64 glyphs with continuations and lines over 64 glyphs box a [`HeapWrapPlan`],
/// allocating continuation bits only when multi-glyph clusters occur. This keeps both
/// `WrapPlan` and `OnceCell<WrapPlan>` at 16 bytes so `CachedLine` remains 24 bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
enum WrapPlan {
    InlinePreferred(u64),
    InlineWithContinuations { preferred: u32, continuation: u32 },
    Heap(Box<HeapWrapPlan>),
}

impl WrapPlan {
    /// Upper bound on heap bytes retained by a [`WrapPlan`] for `glyph_count` glyphs.
    const fn max_heap_bytes(glyph_count: usize) -> usize {
        if glyph_count <= 32 {
            0
        } else if glyph_count <= 64 {
            size_of::<HeapWrapPlan>() + 16
        } else {
            // `HeapWrapPlan` plus preferred and optional continuation bitsets (`2 * words * 8` bytes worst-case).
            size_of::<HeapWrapPlan>() + 2 * glyph_count.div_ceil(64) * size_of::<u64>()
        }
    }

    #[cfg(test)]
    fn heap_bytes(&self) -> usize {
        match self {
            Self::InlinePreferred(_)
            | Self::InlineWithContinuations {
                preferred: _,
                continuation: _,
            } => 0,
            Self::Heap(heap) => size_of::<HeapWrapPlan>() + heap.words.len() * size_of::<u64>(),
        }
    }

    #[cfg(test)]
    fn heap_ptr(&self) -> Option<*const u64> {
        match self {
            Self::InlinePreferred(_)
            | Self::InlineWithContinuations {
                preferred: _,
                continuation: _,
            } => None,
            Self::Heap(heap) => Some(heap.words.as_ptr()),
        }
    }

    #[inline]
    fn bitsets(&self) -> WrapBitsets<'_> {
        match self {
            Self::InlinePreferred(preferred) => WrapBitsets::Borrowed {
                preferred: std::slice::from_ref(preferred),
                continuation: None,
            },
            Self::InlineWithContinuations {
                preferred,
                continuation,
            } => WrapBitsets::Inline {
                preferred: u64::from(*preferred),
                continuation: u64::from(*continuation),
            },
            Self::Heap(heap) => {
                if heap.has_continuation {
                    let (preferred, continuation) = heap.words.split_at(heap.words.len() / 2);
                    WrapBitsets::Borrowed {
                        preferred,
                        continuation: Some(continuation),
                    }
                } else {
                    WrapBitsets::Borrowed {
                        preferred: &heap.words,
                        continuation: None,
                    }
                }
            }
        }
    }

    #[inline]
    const fn highest_bit(bits: u64) -> usize {
        63 - bits.leading_zeros() as usize
    }

    #[inline]
    fn last_preferred(preferred: &[u64], min_ix: usize, max_ix: usize) -> Option<usize> {
        if min_ix > max_ix || preferred.is_empty() {
            return None;
        }
        let max_ix = max_ix.min(preferred.len() * 64 - 1);
        if min_ix > max_ix {
            return None;
        }
        let lo_word = min_ix / 64;
        let lo_bit = min_ix % 64;
        let hi_word = max_ix / 64;
        let hi_bit = max_ix % 64;
        let hi_mask = u64::MAX >> (63 - hi_bit);
        let lo_mask = u64::MAX << lo_bit;

        if lo_word == hi_word {
            let bits = preferred[hi_word] & hi_mask & lo_mask;
            return (bits != 0).then(|| hi_word * 64 + Self::highest_bit(bits));
        }

        let hi_bits = preferred[hi_word] & hi_mask;
        if hi_bits != 0 {
            return Some(hi_word * 64 + Self::highest_bit(hi_bits));
        }
        for word in (lo_word + 1..hi_word).rev() {
            let bits = preferred[word];
            if bits != 0 {
                return Some(word * 64 + Self::highest_bit(bits));
            }
        }
        let lo_bits = preferred[lo_word] & lo_mask;
        (lo_bits != 0).then(|| lo_word * 64 + Self::highest_bit(lo_bits))
    }

    #[inline]
    fn prev_non_continuation(continuation: &[u64], ix: usize) -> Option<usize> {
        if continuation.is_empty() {
            return None;
        }
        let ix = ix.min(continuation.len() * 64 - 1);
        let mut word = ix / 64;
        let bit = ix % 64;
        let mask = u64::MAX >> (63 - bit);
        let clear = (!continuation[word]) & mask;
        if clear != 0 {
            return Some(word * 64 + Self::highest_bit(clear));
        }
        while word > 0 {
            word -= 1;
            let clear = !continuation[word];
            if clear != 0 {
                return Some(word * 64 + Self::highest_bit(clear));
            }
        }
        None
    }

    #[inline]
    fn next_non_continuation(continuation: &[u64], ix: usize, len: usize) -> usize {
        if ix >= len {
            return len;
        }
        let mut word = ix / 64;
        if word >= continuation.len() {
            return len;
        }
        let bit = ix % 64;
        let clear = (!continuation[word]) & (u64::MAX << bit);
        if clear != 0 {
            return (word * 64 + clear.trailing_zeros() as usize).min(len);
        }
        word += 1;
        while word < continuation.len() {
            let clear = !continuation[word];
            if clear != 0 {
                return (word * 64 + clear.trailing_zeros() as usize).min(len);
            }
            word += 1;
        }
        len
    }
}

struct CachedLine {
    layout: Arc<LineLayout>,
    plan: std::cell::OnceCell<WrapPlan>,
}

const _: () = {
    const {
        assert!(size_of::<WrapPlan>() == 16);
    }
    const {
        assert!(size_of::<std::cell::OnceCell<WrapPlan>>() == 16);
    }
    const {
        assert!(size_of::<CachedLine>() == 24);
    }
};

impl CachedLine {
    fn wrapped_layout(
        &self,
        text: &str,
        wrap_width: Option<Pixels>,
        max_lines: Option<usize>,
    ) -> Arc<WrappedLineLayout> {
        let wrap_boundaries = wrap_width.map_or_else(SmallVec::new, |width| {
            self.wrap_boundaries(text, width, max_lines)
        });
        Arc::new(WrappedLineLayout {
            unwrapped_layout: self.layout.clone(),
            wrap_boundaries,
            wrap_width,
        })
    }

    fn wrap_boundaries(
        &self,
        text: &str,
        width: Pixels,
        max_lines: Option<usize>,
    ) -> SmallVec<[WrapBoundary; 1]> {
        let line = &self.layout;
        if max_lines.is_some_and(|limit| limit <= 1)
            || (line.width <= width && line.runs.iter().all(|run| run.glyphs.positions_fit(width)))
        {
            return SmallVec::new();
        }
        let plan = self.plan.get_or_init(|| line.wrap_plan(text));
        line.wrap(plan, width, max_lines)
    }
}

#[derive(Clone, Default)]
pub(crate) struct LineLayoutIndex {
    font_generation: usize,
    lines_index: usize,
    wrapped_lines_index: usize,
}

impl LineLayoutIndex {
    /// Returns where `range` ended up after [`LineLayoutCache::reuse_layouts`] replayed `from`
    /// as `to`, or `None` if it wasn't part of it.
    pub(crate) fn moved_range(
        range: &Range<Self>,
        from: &Range<Self>,
        to: &Range<Self>,
    ) -> Option<Range<Self>> {
        let was_replayed = [&range.start, &range.end, &from.start, &from.end]
            .iter()
            .all(|index| index.font_generation == to.start.font_generation)
            && from.start.lines_index <= range.start.lines_index
            && range.end.lines_index <= from.end.lines_index
            && from.start.wrapped_lines_index <= range.start.wrapped_lines_index
            && range.end.wrapped_lines_index <= from.end.wrapped_lines_index;
        let moved = |index: &Self| Self {
            font_generation: index.font_generation,
            lines_index: index.lines_index - from.start.lines_index + to.start.lines_index,
            wrapped_lines_index: index.wrapped_lines_index - from.start.wrapped_lines_index
                + to.start.wrapped_lines_index,
        };
        was_replayed.then(|| moved(&range.start)..moved(&range.end))
    }
}

impl LineLayoutCache {
    pub(super) fn new(
        platform_text_system: Arc<dyn PlatformTextSystem>,
        font_generation: Arc<AtomicUsize>,
    ) -> Self {
        let cached_font_generation = font_generation.load(Ordering::Acquire);
        Self {
            state: RefCell::default(),
            platform_text_system,
            byte_budget: CACHE_BYTE_BUDGET,
            font_generation,
            cached_font_generation: AtomicUsize::new(cached_font_generation),
        }
    }

    pub(super) fn layout_index(&self) -> LineLayoutIndex {
        let font_generation = self.clear_if_font_generation_changed();
        let mut state = self.state.borrow_mut();
        state.has_layout_index = true;
        LineLayoutIndex {
            font_generation,
            lines_index: state.lines.current.len(),
            wrapped_lines_index: state.wrapped_lines.current.len(),
        }
    }

    pub(super) fn reuse_layouts(&self, range: Range<LineLayoutIndex>) {
        let font_generation = self.clear_if_font_generation_changed();
        if range.start.font_generation != font_generation
            || range.end.font_generation != font_generation
        {
            return;
        }
        let mut state = self.state.borrow_mut();
        state
            .lines
            .reuse(range.start.lines_index..range.end.lines_index);
        state
            .wrapped_lines
            .reuse(range.start.wrapped_lines_index..range.end.wrapped_lines_index);
    }

    pub(super) fn truncate_layouts(&self, index: LineLayoutIndex) {
        let font_generation = self.clear_if_font_generation_changed();
        if index.font_generation != font_generation {
            return;
        }
        let mut state = self.state.borrow_mut();
        state.lines.current.truncate(index.lines_index);
        state
            .wrapped_lines
            .current
            .truncate(index.wrapped_lines_index);
    }

    pub(super) fn finish_frame(&self) {
        let _font_generation = self.clear_if_font_generation_changed();
        let LineLayoutCacheState {
            lines,
            wrapped_lines,
            growing_lines: _,
            has_layout_index,
            retained_bytes,
        } = &mut *self.state.borrow_mut();
        *has_layout_index = false;
        // Text that kept its measurement isn't shaped again, so the layouts it holds must
        // stay cached. Wrapped lines go first, since they hold their unwrapped lines.
        wrapped_lines.finish_frame(
            retained_bytes,
            |layout| Arc::strong_count(layout) > 1,
            |key, layout| wrapped_line_bytes(key, layout),
        );
        lines.finish_frame(
            retained_bytes,
            |line| Arc::strong_count(&line.layout) > 1,
            |key, line| line_bytes(key, &line.layout),
        );
    }

    #[cfg(test)]
    pub(super) fn last_frame_wrapped_line_count(&self) -> usize {
        self.state.borrow().wrapped_lines.previous.len()
    }

    pub(super) fn layout_wrapped_line<Text>(
        &self,
        text: Text,
        font_size: Pixels,
        runs: &[FontRun],
        wrap_width: Option<Pixels>,
        max_lines: Option<usize>,
    ) -> Arc<WrappedLineLayout>
    where
        Text: AsRef<str>,
        SharedString: From<Text>,
    {
        let _font_generation = self.clear_if_font_generation_changed();
        let lookup = CacheKeyRef {
            text: text.as_ref(),
            font_size,
            runs,
            wrap_width,
            max_lines,
            force_width: None,
        };

        let mut state = self.state.borrow_mut();
        let budget = self.byte_budget / WRAPPED_LINES_BUDGET_DIVISOR;
        let has_room = state.retained_bytes < budget;
        let recording = state.has_layout_index;
        if !has_room && !state.wrapped_lines.entries.is_empty() {
            let unwrapped = CacheKeyRef {
                wrap_width: None,
                max_lines: None,
                ..lookup
            };
            if let Some((key, line)) = state.lines.lookup(&unwrapped, recording, |line| {
                Arc::strong_count(&line.layout) == 1
            }) {
                return line.wrapped_layout(&key.text, wrap_width, max_lines);
            }
        }
        if let Some((_, layout)) = state.wrapped_lines.lookup(&lookup, recording, |_| true) {
            return layout.clone();
        }
        let (layout, key) = self.with_line(
            &mut state,
            text,
            font_size,
            runs,
            None,
            |line, key, line_cached| {
                let layout = line.wrapped_layout(&key.text, wrap_width, max_lines);
                let key = (line_cached && has_room).then(|| CacheKey {
                    text: key.text.clone(),
                    font_size: key.font_size,
                    runs: key.runs.clone(),
                    wrap_width,
                    max_lines,
                    force_width: key.force_width,
                    used: AtomicBool::new(false),
                });
                (layout, key)
            },
        );

        // A wrapped line keeps its unwrapped line alive, so it is only cached
        // while that line is cached and therefore counted.
        if let Some(key) = key
            && state.reserve(wrapped_line_bytes(&key, &layout), budget)
        {
            state.wrapped_lines.insert(key, layout.clone());
        }
        layout
    }

    pub(super) fn layout_line<Text>(
        &self,
        text: Text,
        font_size: Pixels,
        runs: &[FontRun],
        force_width: Option<Pixels>,
    ) -> Arc<LineLayout>
    where
        Text: AsRef<str>,
        SharedString: From<Text>,
    {
        let _font_generation = self.clear_if_font_generation_changed();
        self.with_line(
            &mut self.state.borrow_mut(),
            text,
            font_size,
            runs,
            force_width,
            |line, _, _| line.layout.clone(),
        )
    }

    fn with_line<Text, R>(
        &self,
        state: &mut LineLayoutCacheState,
        text: Text,
        font_size: Pixels,
        runs: &[FontRun],
        force_width: Option<Pixels>,
        f: impl FnOnce(&CachedLine, &CacheKey, bool) -> R,
    ) -> R
    where
        Text: AsRef<str>,
        SharedString: From<Text>,
    {
        let key = &CacheKeyRef {
            text: text.as_ref(),
            font_size,
            runs,
            wrap_width: None,
            max_lines: None,
            force_width,
        } as &dyn AsCacheKeyRef;

        if let Some((key, line)) = state.lines.lookup(key, state.has_layout_index, |_| true) {
            return f(line, key, true);
        }
        let text = SharedString::from(text);
        let can_grow = force_width.is_none() && text.len() >= MIN_KEPT_TEXT && is_simple_ltr(&text);
        let mut layout = can_grow
            .then(|| self.continue_line(state, &text, font_size, runs))
            .flatten()
            .unwrap_or_else(|| {
                self.platform_text_system
                    .layout_line(&text, font_size, runs)
            });

        if let Some(force_width) = force_width {
            apply_force_width_to_layout(&mut layout, force_width);
        }

        let key = CacheKey {
            text,
            font_size,
            runs: SmallVec::from(runs),
            wrap_width: None,
            max_lines: None,
            force_width,
            used: AtomicBool::new(false),
        };
        // Shapers push glyphs one at a time, leaving up to half of a buffer unused.
        for run in &mut layout.runs {
            run.glyphs.glyphs.shrink_to_fit();
        }
        layout.runs.shrink_to_fit();
        let bytes = line_bytes(&key, &layout);
        let line = CachedLine {
            layout: Arc::new(layout),
            plan: Default::default(),
        };
        if !state.reserve(bytes, self.byte_budget) {
            return f(&line, &key, false);
        }
        let result = f(&line, &key, true);
        let key = state.lines.insert(key, line);
        if can_grow {
            if state.growing_lines.len() == MAX_GROWING_LINES {
                state.growing_lines.remove(0);
            }
            state.growing_lines.push(Arc::downgrade(&key));
        }
        result
    }

    /// Lays out a new version of a line that starts like a recent one, shaping only its end.
    fn continue_line(
        &self,
        state: &mut LineLayoutCacheState,
        text: &str,
        font_size: Pixels,
        runs: &[FontRun],
    ) -> Option<LineLayout> {
        let word_start = |end: usize| {
            let space = text.as_bytes()[..end].iter().rposition(|&b| b == b' ')?;
            Some(space + 1)
        };
        let mut found = None;
        state.growing_lines.retain(|key| {
            let Some(key) = key.upgrade() else {
                return false;
            };
            if found.is_some() || key.font_size != font_size {
                return true;
            }
            let join = unchanged_len(&key, text, runs)
                .checked_sub(JOIN_CONTEXT)
                .and_then(word_start);
            let tail_start = join
                .and_then(|join| join.checked_sub(JOIN_CONTEXT))
                .and_then(word_start)
                .filter(|&tail_start| tail_start >= MIN_KEPT_TEXT);
            let (Some(join), Some(tail_start)) = (join, tail_start) else {
                return true;
            };
            found = Some((key, tail_start, join));
            false
        });
        let (key, tail_start, join) = found?;
        let line = &state.lines.entries.get(&*key as &dyn AsCacheKeyRef)?.layout;

        let mut skipped = tail_start;
        let mut starts_at_odd_run = false;
        let mut tail_runs = SmallVec::<[FontRun; 4]>::new();
        for run in runs {
            let start = skipped.min(run.len);
            skipped -= start;
            if start == run.len {
                starts_at_odd_run ^= start > 0;
            } else {
                tail_runs.push(FontRun {
                    len: run.len - start,
                    font_id: run.font_id,
                });
            }
        }
        // Core Text is given a slightly larger font for every other run.
        if starts_at_odd_run {
            return None;
        }
        let tail =
            self.platform_text_system
                .layout_line(&text[tail_start..], font_size, &tail_runs);
        line.continued_by(&tail, tail_start, join)
    }

    fn clear_if_font_generation_changed(&self) -> usize {
        let font_generation = self.font_generation.load(Ordering::Acquire);
        if self.cached_font_generation.load(Ordering::Acquire) == font_generation {
            return font_generation;
        }

        let mut state = self.state.borrow_mut();
        if self.cached_font_generation.load(Ordering::Acquire) == font_generation {
            return font_generation;
        }

        *state = LineLayoutCacheState::default();
        self.cached_font_generation
            .store(font_generation, Ordering::Release);
        font_generation
    }
}

/// Whether `text` has only characters of left-to-right scripts that are shaped word by word, and
/// the punctuation used with them. Reordering and tab stops depend on the whole line.
fn is_simple_ltr(text: &str) -> bool {
    text.chars().all(|c| {
        matches!(c, ' '..='~' | '\u{a0}'..='\u{58f}' | '\u{2010}'..='\u{2015}' | '\u{2018}'..='\u{2026}')
    })
}

/// The length of the start that `text` and `runs` have in common with `key`. Zero if a font of
/// the old line is gone, since the height of the line can depend on it.
fn unchanged_len(key: &CacheKey, text: &str, runs: &[FontRun]) -> usize {
    if !key
        .runs
        .iter()
        .all(|old| runs.iter().any(|run| run.font_id == old.font_id))
    {
        return 0;
    }
    let mut runs_len = 0;
    for (old, new) in key.runs.iter().zip(runs) {
        if old.font_id != new.font_id {
            break;
        }
        runs_len += old.len.min(new.len);
        if old.len != new.len {
            break;
        }
    }
    let same_text = key.text.bytes().zip(text.bytes());
    same_text
        .take(runs_len)
        .take_while(|(old, new)| old == new)
        .count()
}

// Combining marks (e.g. Thai vowel signs, Arabic diacritics) are shaped by
// HarfBuzz at the same x position as their base character. The force-width
// loop must not advance the cell counter for these zero-advance glyphs,
// otherwise they get displaced into the next cell. We detect them by checking
// whether shaped x has advanced by at least half a cell beyond the last base.
fn apply_force_width_to_layout(layout: &mut LineLayout, force_width: Pixels) {
    let mut glyph_pos: usize = 0;
    // NEG_INFINITY ensures the first glyph is always classified as a base.
    let mut last_base_shaped_x = px(f32::NEG_INFINITY);
    let mut last_base_actual_x = px(0.);

    for run in layout.runs.iter_mut() {
        for position in run.glyphs.positions_mut() {
            let shaped_x = position.x;

            if shaped_x > last_base_shaped_x + force_width * 0.5 {
                let forced_x = glyph_pos * force_width;
                if (shaped_x - forced_x).abs() > px(1.) {
                    position.x = forced_x;
                }
                last_base_shaped_x = shaped_x;
                last_base_actual_x = position.x;
                glyph_pos += 1;
            } else {
                position.x = last_base_actual_x + (shaped_x - last_base_shaped_x);
            }
        }
        run.glyphs.refresh_position_order();
    }

    // The line ends after the last cell, or after the last glyph when that is wider.
    if glyph_pos > 0 {
        let last_advance = layout.width - last_base_shaped_x;
        layout.width = last_base_actual_x + last_advance.max(force_width);
    }
}

/// A run of text with a single font.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[expect(missing_docs)]
pub struct FontRun {
    pub len: usize,
    pub font_id: FontId,
}

trait AsCacheKeyRef {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_>;
}

#[derive(Debug)]
struct CacheKey {
    text: SharedString,
    font_size: Pixels,
    runs: SmallVec<[FontRun; 1]>,
    wrap_width: Option<Pixels>,
    max_lines: Option<usize>,
    force_width: Option<Pixels>,
    used: AtomicBool,
}

#[derive(Copy, Clone, PartialEq, Eq, Hash)]
struct CacheKeyRef<'a> {
    text: &'a str,
    font_size: Pixels,
    runs: &'a [FontRun],
    wrap_width: Option<Pixels>,
    max_lines: Option<usize>,
    force_width: Option<Pixels>,
}

impl PartialEq for dyn AsCacheKeyRef + '_ {
    fn eq(&self, other: &dyn AsCacheKeyRef) -> bool {
        self.as_cache_key_ref() == other.as_cache_key_ref()
    }
}

impl Eq for dyn AsCacheKeyRef + '_ {}

impl Hash for dyn AsCacheKeyRef + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_cache_key_ref().hash(state)
    }
}

impl AsCacheKeyRef for CacheKey {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_> {
        let Self {
            text,
            font_size,
            runs,
            wrap_width,
            max_lines,
            force_width,
            used: _,
        } = self;
        CacheKeyRef {
            text,
            font_size: *font_size,
            runs: runs.as_slice(),
            wrap_width: *wrap_width,
            max_lines: *max_lines,
            force_width: *force_width,
        }
    }
}

impl PartialEq for CacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.as_cache_key_ref().eq(&other.as_cache_key_ref())
    }
}

impl Eq for CacheKey {}

impl Hash for CacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_cache_key_ref().hash(state);
    }
}

impl<'a> Borrow<dyn AsCacheKeyRef + 'a> for Arc<CacheKey> {
    fn borrow(&self) -> &(dyn AsCacheKeyRef + 'a) {
        self.as_ref() as &dyn AsCacheKeyRef
    }
}

impl AsCacheKeyRef for CacheKeyRef<'_> {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_> {
        *self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DevicePixels, Font, FontMetrics, GlyphId, NoopTextSystem, RenderGlyphParams,
        TextRenderingMode, TextRun, TextSystem, WindowTextSystem, font,
    };
    use anyhow::Result;
    use proptest::prelude::*;
    use std::borrow::Cow;

    #[test]
    fn repeated_hits_before_the_first_replay_range_keep_bounded_history() {
        let mut cache = cache_with_budget(CACHE_BYTE_BUDGET, Arc::default());
        let runs = [FontRun {
            len: 4,
            font_id: FontId(1),
        }];
        cache.layout_wrapped_line("abcd", px(14.), &runs, Some(px(24.)), None);
        cache.layout_line("efgh", px(14.), &runs, None);
        cache.byte_budget = measured_bytes(&cache);
        let shape = || {
            cache.layout_line("abcd", px(14.), &runs, None);
            cache.layout_wrapped_line("abcd", px(14.), &runs, Some(px(24.)), None);
            cache.layout_wrapped_line("efgh", px(14.), &runs, Some(px(24.)), None);
        };
        for _ in 0..3 {
            for _ in 0..1024 {
                shape();
            }
            let start = cache.layout_index();
            assert_eq!((start.lines_index, start.wrapped_lines_index), (2, 1));
            shape();
            let end = cache.layout_index();
            assert_eq!((end.lines_index, end.wrapped_lines_index), (4, 2));
            cache.finish_frame();
        }
    }

    #[test]
    fn replay_marks_the_stored_key_after_replacement() {
        let key = || CacheKey {
            text: SharedString::new("line"),
            font_size: px(14.),
            runs: SmallVec::new(),
            wrap_width: None,
            max_lines: None,
            force_width: None,
            used: AtomicBool::new(false),
        };
        let mut table = LayoutTable::default();
        table.insert(key(), 1);
        table.insert(key(), 2);
        assert_eq!(table.entries.len(), 1);
        let mut retained = 1;
        table.finish_frame(&mut retained, |_| false, |_, _| 1);
        table.reuse(1..2);
        table.finish_frame(&mut retained, |_| false, |_, _| 1);
        assert_eq!(table.entries.get(&key()), Some(&2));
        table.finish_frame(&mut retained, |_| false, |_, _| 1);
        assert_eq!(retained, 0);
    }

    #[test]
    fn replay_keeps_only_the_requested_wrapped_layouts_and_their_shapes() {
        let cache = cache_with_budget(CACHE_BYTE_BUDGET, Arc::default());
        let runs = [FontRun {
            len: 4,
            font_id: FontId(1),
        }];
        let shape = |width| {
            let layout = cache.layout_wrapped_line("line", px(14.), &runs, Some(px(width)), None);
            Arc::downgrade(&layout)
        };
        let narrow = shape(24.);
        let wide = shape(48.);
        let start = cache.layout_index();
        assert!(wide.ptr_eq(&shape(48.)));
        let end = cache.layout_index();
        assert_eq!(start.lines_index, end.lines_index);
        assert_eq!(start.wrapped_lines_index + 1, end.wrapped_lines_index);
        let held = narrow.upgrade().unwrap();
        cache.finish_frame();
        cache.reuse_layouts(start..end);
        cache.finish_frame();
        let wide = wide.upgrade().unwrap();
        assert!(Arc::ptr_eq(&held.unwrapped_layout, &wide.unwrapped_layout));
        let shared = Arc::downgrade(&wide.unwrapped_layout);
        drop(held);
        let retry = cache.layout_index();
        assert!(Arc::ptr_eq(&wide, &shape(48.).upgrade().unwrap()));
        cache.truncate_layouts(retry);
        let weak = Arc::downgrade(&wide);
        drop(wide);
        cache.finish_frame();
        assert!(narrow.upgrade().is_none());
        assert!(weak.upgrade().is_some());
        assert!(shared.upgrade().is_some());
        cache.finish_frame();
        assert!(weak.upgrade().is_none());
        assert!(shared.upgrade().is_none());
        assert_eq!(cache.state.borrow().retained_bytes, 0);
    }

    /// Shapes with kerning, a ligature and alternates that depend on the characters before them.
    #[derive(Default)]
    struct ContextualTextSystem {
        shaped_bytes: AtomicUsize,
        /// Whether a letter at the start of a line changes every glyph after it.
        unbounded_context: AtomicBool,
    }

    impl PlatformTextSystem for ContextualTextSystem {
        fn add_fonts(&self, _: Vec<Cow<'static, [u8]>>) -> Result<()> {
            Ok(())
        }
        fn all_font_names(&self) -> Vec<String> {
            Vec::new()
        }
        fn font_id(&self, font: &Font) -> Result<FontId> {
            NoopTextSystem::new().font_id(font)
        }
        fn font_metrics(&self, font_id: FontId) -> FontMetrics {
            NoopTextSystem::new().font_metrics(font_id)
        }
        fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
            NoopTextSystem::new().typographic_bounds(font_id, glyph_id)
        }
        fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
            NoopTextSystem::new().advance(font_id, glyph_id)
        }
        fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
            NoopTextSystem::new().glyph_for_char(font_id, ch)
        }
        fn glyph_raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
            NoopTextSystem::new().glyph_raster_bounds(params)
        }
        fn rasterize_glyph(
            &self,
            params: &RenderGlyphParams,
            raster_bounds: Bounds<DevicePixels>,
        ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
            NoopTextSystem::new().rasterize_glyph(params, raster_bounds)
        }
        fn recommended_rendering_mode(&self, _: FontId, _: Pixels) -> TextRenderingMode {
            TextRenderingMode::Grayscale
        }
        fn layout_line(&self, text: &str, font_size: Pixels, runs: &[FontRun]) -> LineLayout {
            self.shaped_bytes.fetch_add(text.len(), Ordering::Relaxed);
            let mut shaped = Vec::<ShapedRun>::new();
            let mut previous = [' '; 4];
            let mut parity = 0;
            let mut x = 0f64;
            let mut ends = runs.iter().enumerate().scan(0, |end, (ix, run)| {
                *end += run.len;
                // Like Core Text, every other run is a bit larger.
                let advance = 0.51 + run.font_id.0 as f64 * 0.03 + (ix % 2) as f64 * 0.01;
                Some((*end, run.font_id, advance))
            });
            let mut run = ends.next();
            for (index, c) in text.char_indices() {
                while let Some((end, ..)) = run
                    && end <= index
                {
                    run = ends.next();
                }
                let (_, font_id, advance) = run.unwrap();
                if self.unbounded_context.load(Ordering::Relaxed) && c == 'e' {
                    parity ^= 1;
                }
                let is_ligature = c == 'i' && previous[3] == 'f';
                if previous[3] == ' ' && c == 'T' {
                    x -= 1.25;
                }
                if !is_ligature {
                    if shaped.last().is_none_or(|run| run.font_id != font_id) {
                        shaped.push(ShapedRun {
                            font_id,
                            glyphs: ShapedGlyphs::default(),
                        });
                    }
                    let alternate = u32::from(previous.contains(&c));
                    shaped.last_mut().unwrap().glyphs.push(ShapedGlyph {
                        id: GlyphId(u32::from(c) * 4 + alternate * 2 + parity),
                        position: point(px(x as f32), px(alternate as f32)),
                        index,
                        is_emoji: false,
                    });
                    x += f64::from(f32::from(font_size)) * advance;
                }
                previous.rotate_left(1);
                previous[3] = c;
            }
            let height = runs.iter().map(|run| run.font_id.0).max().unwrap_or(0);
            LineLayout {
                font_size,
                width: px(x as f32),
                ascent: px(10. + height as f32),
                descent: px(3. + height as f32),
                runs: shaped,
                len: text.len(),
            }
        }
    }

    #[test]
    fn appending_to_a_long_line_shapes_only_its_end() {
        let system = Arc::new(ContextualTextSystem::default());
        let cache = LineLayoutCache::new(system.clone(), Arc::default());
        let mut text = "The office staff moved it. ".repeat(100);
        for step in 0..32 {
            let shaped_before = system.shaped_bytes.load(Ordering::Relaxed);
            let runs = [FontRun {
                len: text.len(),
                font_id: FontId(1),
            }];
            cache.layout_wrapped_line(text.clone(), px(14.), &runs, Some(px(300.)), None);
            cache.finish_frame();
            let shaped = system.shaped_bytes.load(Ordering::Relaxed) - shaped_before;
            assert!(step == 0 || shaped < 256, "{shaped} of {}", text.len());
            text.push_str("and more ");
        }
    }

    #[test]
    fn edited_lines_are_shaped_like_new_ones() {
        const WORDS: [&str; 12] = [
            "The",
            "office",
            "Table",
            "a",
            "file,",
            "—",
            "теперь",
            "“ok”",
            "eleven",
            "Tab\tstop",
            "שלום",
            "🙂",
        ];
        let system = Arc::new(ContextualTextSystem::default());
        let mut seed = 1u32;
        let mut random = |end: usize| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 16) as usize % end
        };
        for round in 0..60 {
            system
                .unbounded_context
                .store(round % 4 == 3, Ordering::Relaxed);
            let cache = LineLayoutCache::new(system.clone(), Arc::default());
            // The last words can't be continued, so most rounds do without them.
            let word_count = if round % 3 == 2 { WORDS.len() } else { 9 };
            let mut words = vec![(FontId(0), "The"); 40];
            for _ in 0..60 {
                let font_id = FontId(if random(8) == 0 { 1 + random(3) } else { 0 });
                let word = (font_id, WORDS[random(word_count)]);
                match random(8) {
                    0 => {
                        let ix = random(words.len());
                        words[ix] = word;
                    }
                    1 => words.truncate(words.len() - random(4)),
                    _ => words.push(word),
                }
                let mut text = String::new();
                let mut runs = Vec::<FontRun>::new();
                for (font_id, word) in &words {
                    let len = word.len() + 1;
                    text.push_str(word);
                    text.push(' ');
                    match runs.last_mut() {
                        Some(run) if run.font_id == *font_id => run.len += len,
                        _ => runs.push(FontRun {
                            len,
                            font_id: *font_id,
                        }),
                    }
                }
                let glyphs = |line: &LineLayout| {
                    let runs = line.runs.iter();
                    runs.flat_map(|run| run.glyphs.iter().map(|glyph| (run.font_id, glyph.clone())))
                        .collect::<Vec<_>>()
                };
                let line = cache.layout_line(text.clone(), px(13.), &runs, None);
                let expected = system.layout_line(&text, px(13.), &runs);
                let is_near = |a: Pixels, b: Pixels| (a - b).abs() < px(0.02);
                assert_eq!(
                    (line.len, line.ascent, line.descent),
                    (expected.len, expected.ascent, expected.descent),
                    "{text:?} {runs:?}"
                );
                assert!(is_near(line.width, expected.width), "{text:?} {runs:?}");
                for pair in glyphs(&line).into_iter().zip_longest(glyphs(&expected)) {
                    let ((font_id, glyph), (expected_font_id, expected)) = pair.both().unwrap();
                    assert_eq!(
                        (font_id, glyph.id, glyph.index),
                        (expected_font_id, expected.id, expected.index),
                        "{text:?} {runs:?}"
                    );
                    assert!(is_near(glyph.position.x, expected.position.x));
                    assert_eq!(glyph.position.y, expected.position.y);
                }
                cache.finish_frame();
            }
        }
    }

    #[test]
    fn held_layout_does_not_pin_peak_map_capacity() {
        let cache = cache_with_budget(CACHE_BYTE_BUDGET, Arc::default());
        let runs = [FontRun {
            len: 4,
            font_id: FontId(1),
        }];
        let shape = |index| cache.layout_line(format!("{index:04}"), px(14.), &runs, None);
        let held = shape(0);
        for index in 1..4096 {
            shape(index);
        }
        assert_eq!(cache.state.borrow().lines.entries.len(), 4096);
        for _ in 0..4 {
            cache.finish_frame();
        }
        let state = cache.state.borrow();
        let lines = &state.lines.entries;
        assert_eq!(lines.len(), 1);
        assert!(Arc::ptr_eq(&lines.values().next().unwrap().layout, &held));
        assert!(lines.capacity() <= 1024, "capacity: {}", lines.capacity());
    }

    #[test]
    fn layout_buffers_shrink_to_recent_demand_after_a_spike() {
        let system =
            WindowTextSystem::new(Arc::new(TextSystem::new(Arc::new(NoopTextSystem::new()))));
        let runs = [TextRun {
            len: 4,
            ..Default::default()
        }];
        for count in [8192, 128, 128, 128] {
            for index in 0..count {
                let text = format!("{index:04}");
                system.layout_line(&text, px(14.), &runs, None);
                system
                    .shape_text(text.into(), px(14.), &runs, Some(px(24.)), None)
                    .unwrap();
            }
            system.finish_frame();
        }
        let state = system.line_layout_cache.state.borrow();
        let capacities = [
            state.lines.entries.capacity(),
            state.wrapped_lines.entries.capacity(),
            state.lines.previous.capacity(),
            state.wrapped_lines.previous.capacity(),
            state.lines.current.capacity(),
            state.wrapped_lines.current.capacity(),
        ];
        assert!(
            capacities
                .iter()
                .all(|capacity| (128..=1024).contains(capacity)),
            "{capacities:?}"
        );
    }

    #[test]
    fn shape_line_shares_its_text_with_the_layout_cache() {
        let text_system =
            WindowTextSystem::new(Arc::new(TextSystem::new(Arc::new(NoopTextSystem::new()))));
        // Long enough to be stored on the heap rather than inline.
        let text = SharedString::from("let value = compute_something(argument_one, argument_two);");
        let runs = [TextRun {
            len: text.len(),
            font: font("Lilex"),
            ..Default::default()
        }];

        text_system.shape_line(text.clone(), px(14.), &runs, None);
        let state = text_system.line_layout_cache.state.borrow();
        let (key, _) = state.lines.entries.iter().next().unwrap();
        assert_eq!(key.text.as_ptr(), text.as_ptr());
    }

    #[test]
    fn replay_keeps_layouts_first_requested_outside_the_range() {
        let system =
            WindowTextSystem::new(Arc::new(TextSystem::new(Arc::new(NoopTextSystem::new()))));
        let runs = [TextRun {
            len: 8,
            ..Default::default()
        }];
        let shape = || {
            let line = system.layout_line("abcdefgh", px(14.), &runs, Some(px(6.)));
            let wrapped = system
                .shape_text("abcdefgh".into(), px(14.), &runs, Some(px(24.)), None)
                .unwrap()
                .remove(0);
            (Arc::downgrade(&line), Arc::downgrade(&wrapped.layout))
        };
        for retry in [false, true] {
            let checkpoint = system.layout_index();
            shape();
            if retry {
                system.truncate_layouts(checkpoint);
            }
            let start = system.layout_index();
            let (line, wrapped) = shape();
            let end = system.layout_index();
            system.finish_frame();
            system.reuse_layouts(start..end);
            system.finish_frame();
            assert!(line.upgrade().is_some());
            assert!(wrapped.upgrade().is_some());
            system.finish_frame();
            assert!(line.upgrade().is_none());
            assert!(wrapped.upgrade().is_none());
        }
    }

    #[test]
    fn layouts_held_outside_the_cache_outlive_frames_that_dont_use_them() {
        let text_system =
            WindowTextSystem::new(Arc::new(TextSystem::new(Arc::new(NoopTextSystem::new()))));
        let shape = |text: &'static str| {
            let runs = [TextRun {
                len: text.len(),
                font: font("Lilex"),
                ..Default::default()
            }];
            text_system
                .shape_text(text.into(), px(14.), &runs, Some(px(100.)), None)
                .unwrap()
                .remove(0)
                .layout
        };

        let held = shape("held");
        let dropped = Arc::downgrade(&shape("dropped").unwrapped_layout);
        for _ in 0..3 {
            text_system.finish_frame();
        }

        assert!(Arc::ptr_eq(&shape("held"), &held));
        assert!(dropped.upgrade().is_none());
    }

    #[derive(Debug, Clone, Copy)]
    enum FrameAction {
        Draw,
        Hold,
        Release,
        Replay,
        AddFonts,
    }

    proptest! {
        #[test]
        fn frame_cache_matches_fresh_layouts(
            frames in prop::collection::vec(prop::collection::vec((
                prop::sample::select(vec![FrameAction::Draw, FrameAction::Hold, FrameAction::Release,
                    FrameAction::Replay, FrameAction::AddFonts]),
                0usize..4,
            ), 1..6), 3..9),
        ) {
            let fonts = Arc::new(TextSystem::new(Arc::new(NoopTextSystem::new())));
            let system = WindowTextSystem::new(fonts.clone());
            let requests = [
                ("abcd efgh", 14., None, None),
                ("abcd efgh", 14., Some(px(26.)), None),
                ("abcd efgh", 14., Some(px(26.)), Some(1)),
                ("🙂 efgh", 18., Some(px(26.)), None),
            ];
            let shape = |system: &WindowTextSystem, slot: usize| {
                let (text, size, width, clamp) = requests[slot];
                let runs = [TextRun { len: text.len(), ..Default::default() }];
                system.shape_text(text.into(), px(size), &runs, width, clamp)
                    .unwrap().remove(0).layout
            };
            let mut held = vec![None; requests.len()];
            let mut identities = Vec::with_capacity(requests.len());
            identities.resize_with(requests.len(), std::sync::Weak::new);
            let mut previous = vec![None; requests.len()];
            for frame in frames {
                let mut current = vec![None; requests.len()];
                for (action, slot) in frame {
                    let start = system.layout_index();
                    match action {
                        FrameAction::Draw | FrameAction::Hold => {
                            let line = shape(&system, slot);
                            let cold = shape(&WindowTextSystem::new(fonts.clone()), slot);
                            prop_assert_eq!(line.wrap_width, cold.wrap_width);
                            prop_assert_eq!(line.wrap_boundaries(), cold.wrap_boundaries());
                            prop_assert_eq!(line.size(px(20.)), cold.size(px(20.)));
                            for (i, _) in requests[slot].0.char_indices() {
                                prop_assert_eq!(line.position_for_index(i, px(20.)), cold.position_for_index(i, px(20.)));
                            }
                            if let Some(existing) = identities[slot].upgrade() {
                                prop_assert!(Arc::ptr_eq(&existing, &line));
                            } else if let Some(stale) = &held[slot] {
                                prop_assert!(!Arc::ptr_eq(stale, &line));
                                prop_assert!(!Arc::ptr_eq(&stale.unwrapped_layout, &line.unwrapped_layout));
                            }
                            let (text, size, _, _) = requests[slot];
                            for (&(other_text, other_size, _, _), weak) in requests.iter().zip(&identities) {
                                if text == other_text && size == other_size && let Some(other) = weak.upgrade() {
                                    prop_assert!(Arc::ptr_eq(&other.unwrapped_layout, &line.unwrapped_layout));
                                }
                            }
                            identities[slot] = Arc::downgrade(&line);
                            if matches!(action, FrameAction::Hold) {
                                held[slot] = Some(line);
                            }
                        }
                        FrameAction::Replay => {
                            let Some(range) = previous[slot].clone() else { continue };
                            system.reuse_layouts(range);
                        }
                        FrameAction::Release => {
                            held[slot] = None;
                            continue;
                        }
                        FrameAction::AddFonts => {
                            fonts.add_fonts(Vec::new()).unwrap();
                            for range in previous.iter().flatten() {
                                system.reuse_layouts(range.clone());
                            }
                            let reset = system.layout_index();
                            prop_assert_eq!((reset.lines_index, reset.wrapped_lines_index), (0, 0));
                            identities.fill(std::sync::Weak::new());
                            previous.fill(None);
                            current.fill(None);
                            continue;
                        }
                    }
                    current[slot] = Some(start..system.layout_index());
                }
                system.finish_frame();
                for (i, weak) in identities.iter().enumerate() {
                    let retained = held[i].as_ref().is_some_and(|line| weak.ptr_eq(&Arc::downgrade(line)));
                    prop_assert_eq!(weak.upgrade().is_some(), current[i].is_some() || retained, "slot {}", i);
                }
                previous = current;
            }
        }
    }

    fn glyph_at(x: f32, index: usize) -> ShapedGlyph {
        ShapedGlyph {
            id: GlyphId(0),
            position: point(px(x), px(0.)),
            index,
            is_emoji: false,
        }
    }

    #[test]
    fn split_preserves_glyph_order_across_run_joins() {
        for indices in [
            [1, 1, 1, 1],
            [0, 0, 2, 3],
            [3, 1, 1, 0],
            [1, 3, 0, 2],
            [0, 2, 1, 0],
        ] {
            let source: Vec<_> = indices
                .iter()
                .enumerate()
                .map(|(x, &index)| glyph_at(x as f32, index))
                .collect();
            for join in 0..=source.len() {
                let mut glyphs = ShapedGlyphs::from_vec(source[..join].to_vec());
                let mut suffix = source[join..].iter().cloned().collect();
                glyphs.append(&mut suffix);
                assert_eq!(glyphs.order, ShapedGlyphs::from_vec(source.clone()).order);
                assert_eq!(suffix.order, GlyphIndexOrder::Constant);
                for split in 0..=4 {
                    let (left, right) = glyphs.split_at_index(split, px(10.));
                    for (half, is_right) in [(left, false), (right, true)] {
                        assert_eq!(half.order, ShapedGlyphs::from_vec(half.to_vec()).order);
                        let actual = half.iter().map(|g| (g.index, g.position.x));
                        let expected = source
                            .iter()
                            .filter(|g| (g.index >= split) == is_right)
                            .map(|g| {
                                if is_right {
                                    (g.index - split, g.position.x - px(10.))
                                } else {
                                    (g.index, g.position.x)
                                }
                            });
                        assert!(
                            actual.eq(expected),
                            "indices={indices:?}, join={join}, split={split}"
                        );
                    }
                }
            }
        }
    }

    fn make_layout(glyphs: Vec<ShapedGlyph>) -> LineLayout {
        LineLayout {
            font_size: px(16.),
            width: px(100.),
            ascent: px(12.),
            descent: px(4.),
            runs: vec![ShapedRun {
                font_id: FontId(0),
                glyphs: ShapedGlyphs::from_vec(glyphs),
            }],
            len: 0,
        }
    }

    /// A shaper can place a trailing zero-advance glyph, such as a zero-width space, a few ulps past
    /// the line's width: cosmic-text sums word widths for the width but accumulates advances for
    /// glyph positions. When that glyph is a wrap boundary, hit testing between the width and the
    /// glyph used to panic (ZED-BW8, ZED-75K, ZED-81Z); it now hits the end of that row.
    #[test]
    fn index_for_position_past_line_width() {
        let width = px(30.);
        let past_width = px(30.).0.next_up();
        let layout = WrappedLineLayout {
            unwrapped_layout: Arc::new(LineLayout {
                width,
                len: "abc\u{200b}".len(),
                ..make_layout(vec![
                    glyph_at(0., 0),
                    glyph_at(10., 1),
                    glyph_at(20., 2),
                    glyph_at(past_width, 3),
                ])
            }),
            wrap_boundaries: SmallVec::from_slice(&[
                WrapBoundary {
                    run_ix: 0,
                    glyph_ix: 2,
                },
                WrapBoundary {
                    run_ix: 0,
                    glyph_ix: 3,
                },
            ]),
            wrap_width: Some(px(10.)),
        };
        let line_height = px(20.);
        let at_width_in_second_row = point(width - px(20.), line_height + px(1.));

        assert_eq!(
            layout.index_for_position(at_width_in_second_row, line_height),
            Err(3)
        );
        for (align, right) in [
            (TextAlign::Left, 10.),
            (TextAlign::Center, 15.),
            (TextAlign::Right, 20.),
        ] {
            let placed = layout.placed(line_height, align, px(20.));
            let edge = point(px(right), line_height);
            assert_eq!(placed.index_for_position(edge), Err(3));
            assert_eq!(
                placed.position_for_index(3, WrapAffinity::Upstream),
                Some(edge)
            );
            let last = placed.position_for_index(3, WrapAffinity::Downstream);
            assert_eq!(
                placed.position_for_index(layout.len(), WrapAffinity::Upstream),
                last
            );
        }
    }

    fn walk_visual(
        mut index: usize,
        direction: VisualCaretDirection,
        step: impl Fn(usize, VisualCaretDirection) -> Option<usize>,
    ) -> Vec<usize> {
        let mut seen = vec![index];
        while let Some(next) = step(index, direction) {
            assert!(
                !seen.contains(&next),
                "visual walk looped: {seen:?} -> {next}"
            );
            seen.push(next);
            index = next;
        }
        seen
    }

    #[test]
    fn ltr_run_direction_and_visual_steps_follow_increasing_indices() {
        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(10., 1), glyph_at(20., 2)]);
        layout.len = 3;
        layout.width = px(30.);
        assert_eq!(
            layout.run_direction_for_index(0),
            Some(WritingDirection::LeftToRight)
        );
        assert_eq!(
            layout.run_direction_for_index(3),
            Some(WritingDirection::LeftToRight)
        );
        assert_eq!(
            layout.visual_index_from(1, VisualCaretDirection::Right, 1),
            Some(2)
        );
        assert_eq!(
            layout.visual_index_from(1, VisualCaretDirection::Left, 1),
            Some(0)
        );
        assert_eq!(
            layout.visual_index_from(0, VisualCaretDirection::Left, 1),
            None
        );
        assert_eq!(
            layout.visual_index_from(3, VisualCaretDirection::Right, 1),
            None
        );
        assert_eq!(
            walk_visual(0, VisualCaretDirection::Right, |index, direction| {
                layout.visual_index_from(index, direction, 1)
            }),
            [0, 1, 2, 3]
        );
    }

    #[test]
    fn rtl_run_direction_and_visual_steps_follow_paint_order() {
        let mut layout = make_layout(vec![glyph_at(0., 4), glyph_at(10., 2), glyph_at(20., 0)]);
        layout.len = 6;
        layout.width = px(30.);
        for index in [0, 2, 4, 6] {
            assert_eq!(
                layout.run_direction_for_index(index),
                Some(WritingDirection::RightToLeft),
                "index {index}"
            );
        }
        // Visual left-to-right caret stops are [6, 4, 2, 0].
        assert_eq!(
            layout.visual_index_from(0, VisualCaretDirection::Left, 1),
            Some(2)
        );
        assert_eq!(
            layout.visual_index_from(0, VisualCaretDirection::Right, 1),
            None
        );
        assert_eq!(
            layout.visual_index_from(6, VisualCaretDirection::Right, 1),
            Some(4)
        );
        assert_eq!(
            walk_visual(6, VisualCaretDirection::Right, |index, direction| {
                layout.visual_index_from(index, direction, 1)
            }),
            [6, 4, 2, 0]
        );
    }

    #[test]
    fn rtl_visual_steps_visit_zero_width_clusters_in_source_order() {
        // "א\u{200f}בג": the right-to-left mark has an advance of zero.
        let mut layout = make_layout(vec![
            glyph_at(0., 7),
            glyph_at(10., 5),
            glyph_at(20., 2),
            glyph_at(20., 0),
        ]);
        layout.len = 9;
        layout.width = px(30.);
        let step = |index, direction| layout.visual_index_from(index, direction, 1);
        assert_eq!(
            walk_visual(0, VisualCaretDirection::Left, step),
            [0, 2, 5, 7, 9]
        );
        assert_eq!(
            walk_visual(9, VisualCaretDirection::Right, step),
            [9, 7, 5, 2, 0]
        );
    }

    #[test]
    fn mixed_runs_keep_a_direction_per_shaped_cluster() {
        // Paint order: Latin "ab", then RTL Hebrew letters at 4 and 2, then "c".
        let mut layout = make_layout(vec![
            glyph_at(0., 0),
            glyph_at(10., 1),
            glyph_at(20., 4),
            glyph_at(30., 2),
            glyph_at(40., 6),
        ]);
        layout.len = 7;
        layout.width = px(50.);
        assert_eq!(
            layout.run_direction_for_index(0),
            Some(WritingDirection::LeftToRight)
        );
        assert_eq!(
            layout.run_direction_for_index(2),
            Some(WritingDirection::RightToLeft)
        );
        assert_eq!(
            layout.run_direction_for_index(4),
            Some(WritingDirection::RightToLeft)
        );
        assert_eq!(
            layout.run_direction_for_index(6),
            Some(WritingDirection::LeftToRight)
        );
        let walk = walk_visual(0, VisualCaretDirection::Right, |index, direction| {
            layout.visual_index_from(index, direction, 1)
        });
        assert_eq!(walk.first().copied(), Some(0));
        assert_eq!(walk.last().copied(), Some(7));
        assert_eq!(walk.len(), 6);
        let mut unique = walk;
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique, [0, 1, 2, 4, 6, 7]);
    }

    #[test]
    fn arabic_digits_keep_ltr_digits_between_rtl_letters() {
        // Paint order of "مرحبا 123" in an RTL paragraph: digits, space, then
        // Arabic letters from the end of the word. Indices are UTF-8 bytes.
        let mut layout = make_layout(vec![
            glyph_at(0., 11),
            glyph_at(10., 12),
            glyph_at(20., 13),
            glyph_at(30., 10),
            glyph_at(40., 8),
            glyph_at(50., 6),
            glyph_at(60., 4),
            glyph_at(70., 2),
            glyph_at(80., 0),
        ]);
        layout.len = 14;
        layout.width = px(90.);
        assert_eq!(
            layout.run_direction_for_index(0),
            Some(WritingDirection::RightToLeft)
        );
        for index in [11, 12, 13] {
            assert_eq!(
                layout.run_direction_for_index(index),
                Some(WritingDirection::LeftToRight),
                "digit index {index}"
            );
        }
        assert_eq!(
            layout.run_direction_for_index(10),
            Some(WritingDirection::RightToLeft)
        );
        assert_eq!(
            walk_visual(11, VisualCaretDirection::Right, |index, direction| {
                layout.visual_index_from(index, direction, 1)
            }),
            [11, 12, 13, 14, 10, 8, 6, 4, 2, 0]
        );
    }

    #[test]
    fn visual_steps_keep_the_first_occurrence_of_each_cluster() {
        let mut glyphs = (0..128)
            .map(|index| glyph_at(index as f32 * 10., index * 2))
            .collect::<Vec<_>>();
        glyphs.push(glyph_at(1280., 10));
        glyphs.push(glyph_at(1290., 180));
        let mut layout = make_layout(glyphs);
        layout.len = 256;
        layout.width = px(1300.);
        assert_eq!(
            layout.visual_index_from(11, VisualCaretDirection::Right, 1),
            Some(12)
        );
        assert_eq!(
            layout.visual_index_from(256, VisualCaretDirection::Left, 128),
            Some(0)
        );
        assert_eq!(
            layout.visual_index_from(0, VisualCaretDirection::Right, 128),
            Some(256)
        );
        assert_eq!(
            layout.visual_index_from(2, VisualCaretDirection::Right, usize::MAX),
            None
        );
        let wrapped = WrappedLineLayout {
            unwrapped_layout: Arc::new(layout),
            wrap_boundaries: SmallVec::from_buf([WrapBoundary {
                run_ix: 0,
                glyph_ix: 128,
            }]),
            wrap_width: Some(px(1280.)),
        };
        for (affinity, expected) in [
            (WrapAffinity::Upstream, 12),
            (WrapAffinity::Downstream, 180),
        ] {
            assert_eq!(
                wrapped.visual_index_from(11, VisualCaretDirection::Right, 1, affinity),
                Some(expected)
            );
        }
    }

    #[test]
    fn emoji_cluster_is_one_visual_step() {
        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(20., 4)]);
        layout.len = 5;
        layout.width = px(30.);
        assert_eq!(
            layout.visual_index_from(0, VisualCaretDirection::Right, 1),
            Some(4)
        );
        assert_eq!(
            layout.visual_index_from(2, VisualCaretDirection::Right, 1),
            Some(4)
        );
        assert_eq!(
            layout.visual_index_from(4, VisualCaretDirection::Right, 1),
            Some(5)
        );
    }

    #[test]
    fn wrapped_line_visual_step_crosses_rows() {
        let layout = wrap_fixture("abcd", &[0, 1, 2, 3], 20., None);
        assert!(layout.row_count() > 1);
        assert_eq!(
            layout.visual_index_from(1, VisualCaretDirection::Right, 1, WrapAffinity::Upstream),
            Some(2)
        );
        assert_eq!(
            layout.visual_index_from(2, VisualCaretDirection::Right, 1, WrapAffinity::Upstream),
            Some(3)
        );
        assert_eq!(
            layout.visual_index_from(2, VisualCaretDirection::Left, 1, WrapAffinity::Downstream),
            Some(1)
        );
        assert_eq!(
            walk_visual(0, VisualCaretDirection::Right, |index, direction| {
                layout.visual_index_from(index, direction, 1, WrapAffinity::Upstream)
            }),
            [0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn empty_aligned_line_position_for_index_matches_alignment() {
        for (len, label) in [(0, "empty"), ("\u{feff}".len(), "glyphless")] {
            let layout = WrappedLineLayout {
                unwrapped_layout: Arc::new(LineLayout {
                    len,
                    width: px(0.),
                    ..LineLayout::default()
                }),
                ..Default::default()
            };
            let origin = point(px(12.), px(7.));
            let line_height = px(20.);
            for (align, expected_x) in [
                (TextAlign::Left, 12.),
                (TextAlign::Center, 62.),
                (TextAlign::Right, 112.),
            ] {
                let placed = layout.placed(line_height, align, px(100.)).at(origin);
                let expected = point(px(expected_x), px(7.));
                for affinity in [WrapAffinity::Upstream, WrapAffinity::Downstream] {
                    assert_eq!(
                        placed.position_for_index(0, affinity),
                        Some(expected),
                        "{label} {align:?} {affinity:?} index=0"
                    );
                    assert_eq!(
                        placed.position_for_index(len, affinity),
                        Some(expected),
                        "{label} {align:?} {affinity:?} index=len"
                    );
                    assert_eq!(
                        placed.caret_bounds(len, affinity),
                        Some(Bounds::new(expected, size(Pixels::ZERO, line_height))),
                        "{label} {align:?} {affinity:?} caret_bounds"
                    );
                    assert_eq!(
                        placed.position_for_index(len + 1, affinity),
                        None,
                        "{label} {align:?} {affinity:?} past end"
                    );
                }
            }
        }
    }

    #[test]
    fn unwrapped_rtl_and_mixed_end_of_line_caret_matches_alignment() {
        let cases: &[(&str, Vec<ShapedGlyph>, usize, f32, f32)] = &[
            (
                "pure rtl",
                vec![glyph_at(0., 4), glyph_at(10., 2), glyph_at(20., 0)],
                6,
                30.,
                0.,
            ),
            (
                "rtl with combining mark on last logical cluster",
                vec![
                    glyph_at(0., 4),
                    glyph_at(2., 4),
                    glyph_at(10., 2),
                    glyph_at(20., 0),
                ],
                8,
                30.,
                0.,
            ),
            (
                "mixed ending in rtl",
                vec![
                    glyph_at(0., 0),
                    glyph_at(10., 1),
                    glyph_at(20., 2),
                    glyph_at(30., 5),
                    glyph_at(40., 3),
                ],
                7,
                50.,
                30.,
            ),
            (
                "rtl paragraph ending in ltr digits",
                vec![
                    glyph_at(0., 11),
                    glyph_at(10., 12),
                    glyph_at(20., 13),
                    glyph_at(30., 10),
                    glyph_at(40., 8),
                    glyph_at(50., 6),
                    glyph_at(60., 4),
                    glyph_at(70., 2),
                    glyph_at(80., 0),
                ],
                14,
                90.,
                30.,
            ),
            (
                "pure ltr",
                vec![glyph_at(0., 0), glyph_at(10., 1), glyph_at(20., 2)],
                3,
                30.,
                30.,
            ),
        ];

        let line_height = px(16.);
        let available_width = px(120.);
        let origin = point(px(10.), px(4.));

        for (label, glyphs, len, width, expected_local_x) in cases {
            let mut line = make_layout(glyphs.clone());
            line.len = *len;
            line.width = px(*width);
            assert_eq!(
                line.caret_bounds_for_index(*len, line_height),
                Some(Bounds::new(
                    point(px(*expected_local_x), Pixels::ZERO),
                    size(Pixels::ZERO, line_height),
                )),
                "{label} LineLayout::caret_bounds_for_index(len)"
            );
            let wrapped = WrappedLineLayout {
                unwrapped_layout: Arc::new(line),
                ..Default::default()
            };
            for (align, fraction) in [
                (TextAlign::Left, 0.),
                (TextAlign::Center, 0.5),
                (TextAlign::Right, 1.),
            ] {
                let row_left = origin.x + (available_width - px(*width)) * fraction;
                let expected = point(row_left + px(*expected_local_x), origin.y);
                let placed = wrapped
                    .placed(line_height, align, available_width)
                    .at(origin);
                for affinity in [WrapAffinity::Upstream, WrapAffinity::Downstream] {
                    assert_eq!(
                        placed.position_for_index(*len, affinity),
                        Some(expected),
                        "{label} {align:?} {affinity:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn wrapped_rtl_visual_step_crosses_rows() {
        let right_expected = [13, 11, 9, 7, 6, 4, 2, 0];
        let left_expected = [0, 2, 4, 6, 7, 9, 11, 13];

        for (wrap_width, expected_rows) in [(40., 2), (20., 4)] {
            let layout = wrap_fixture("אבג דהו", &[11, 9, 7, 6, 4, 2, 0], wrap_width, None);
            assert_eq!(layout.row_count(), expected_rows);

            for affinity in [WrapAffinity::Upstream, WrapAffinity::Downstream] {
                assert_eq!(
                    layout.visual_index_from(13, VisualCaretDirection::Left, 1, affinity),
                    None,
                    "width={wrap_width} {affinity:?} 13 Left"
                );
                assert_eq!(
                    layout.visual_index_from(13, VisualCaretDirection::Right, 1, affinity),
                    Some(11),
                    "width={wrap_width} {affinity:?} 13 Right"
                );
                assert_eq!(
                    layout.visual_index_from(6, VisualCaretDirection::Left, 1, affinity),
                    Some(7),
                    "width={wrap_width} {affinity:?} 6 Left"
                );
                assert_eq!(
                    layout.visual_index_from(6, VisualCaretDirection::Right, 1, affinity),
                    Some(4),
                    "width={wrap_width} {affinity:?} 6 Right"
                );
                assert_eq!(
                    layout.visual_index_from(4, VisualCaretDirection::Left, 1, affinity),
                    Some(6),
                    "width={wrap_width} {affinity:?} 4 Left"
                );
                assert_eq!(
                    layout.visual_index_from(4, VisualCaretDirection::Right, 1, affinity),
                    Some(2),
                    "width={wrap_width} {affinity:?} 4 Right"
                );
                assert_eq!(
                    layout.visual_index_from(0, VisualCaretDirection::Left, 1, affinity),
                    Some(2),
                    "width={wrap_width} {affinity:?} 0 Left"
                );
                assert_eq!(
                    layout.visual_index_from(0, VisualCaretDirection::Right, 1, affinity),
                    None,
                    "width={wrap_width} {affinity:?} 0 Right"
                );
                assert_eq!(
                    layout.visual_index_from(5, VisualCaretDirection::Left, 0, affinity),
                    Some(4)
                );
                assert_eq!(
                    layout.visual_index_from(5, VisualCaretDirection::Left, 1, affinity),
                    Some(6)
                );
                assert_eq!(
                    layout.visual_index_from(14, VisualCaretDirection::Left, 1, affinity),
                    None
                );

                assert_eq!(
                    walk_visual(0, VisualCaretDirection::Left, |index, direction| {
                        layout.visual_index_from(index, direction, 1, affinity)
                    }),
                    left_expected,
                    "width={wrap_width} {affinity:?} left walk"
                );
                assert_eq!(
                    walk_visual(13, VisualCaretDirection::Right, |index, direction| {
                        layout.visual_index_from(index, direction, 1, affinity)
                    }),
                    right_expected,
                    "width={wrap_width} {affinity:?} right walk"
                );

                for count in 1..right_expected.len() {
                    assert_eq!(
                        layout.visual_index_from(13, VisualCaretDirection::Right, count, affinity),
                        Some(right_expected[count]),
                        "width={wrap_width} {affinity:?} right count={count}"
                    );
                    assert_eq!(
                        layout.visual_index_from(0, VisualCaretDirection::Left, count, affinity),
                        Some(left_expected[count]),
                        "width={wrap_width} {affinity:?} left count={count}"
                    );
                }
                assert_eq!(
                    layout.visual_index_from(
                        13,
                        VisualCaretDirection::Right,
                        right_expected.len(),
                        affinity
                    ),
                    None
                );
                assert_eq!(
                    layout.visual_index_from(
                        0,
                        VisualCaretDirection::Left,
                        left_expected.len(),
                        affinity
                    ),
                    None
                );
                assert_eq!(
                    layout.visual_index_from(7, VisualCaretDirection::Right, 2, affinity),
                    Some(4)
                );
                assert_eq!(
                    layout.visual_index_from(2, VisualCaretDirection::Left, 4, affinity),
                    Some(9)
                );
            }
        }

        // Combining mark clusters on a wrapped RTL line act as single visual stops.
        let combining_text = "א\u{5b0}ב ג\u{5b0}ד";
        // Byte offsets: א\u{5b0}=0..4, ב=4..6, ' '=6..7, ג\u{5b0}=7..11, ד=11..13.
        let combining = wrap_fixture(combining_text, &[11, 7, 7, 6, 4, 0, 0], 40., None);
        assert!(combining.row_count() > 1);
        for affinity in [WrapAffinity::Upstream, WrapAffinity::Downstream] {
            assert_eq!(
                walk_visual(
                    combining_text.len(),
                    VisualCaretDirection::Right,
                    |index, direction| combining.visual_index_from(index, direction, 1, affinity)
                ),
                [13, 11, 7, 6, 4, 0]
            );
            assert_eq!(
                walk_visual(0, VisualCaretDirection::Left, |index, direction| {
                    combining.visual_index_from(index, direction, 1, affinity)
                }),
                [0, 4, 6, 7, 11, 13]
            );
        }
    }

    #[test]
    fn wrapped_mixed_bidi_visual_step_crosses_rows() {
        // Multi-run "a אבג b": LTR "a " (0,1), RTL "אבג" (6,4,2), LTR " b" (8,9).
        let mixed_line = Arc::new(LineLayout {
            font_size: px(16.),
            width: px(70.),
            ascent: px(12.),
            descent: px(4.),
            runs: vec![
                ShapedRun {
                    font_id: FontId(0),
                    glyphs: ShapedGlyphs::from_vec(vec![glyph_at(0., 0), glyph_at(10., 1)]),
                },
                ShapedRun {
                    font_id: FontId(1),
                    glyphs: ShapedGlyphs::from_vec(vec![
                        glyph_at(20., 6),
                        glyph_at(30., 4),
                        glyph_at(40., 2),
                    ]),
                },
                ShapedRun {
                    font_id: FontId(0),
                    glyphs: ShapedGlyphs::from_vec(vec![glyph_at(50., 8), glyph_at(60., 9)]),
                },
            ],
            len: "a אבג b".len(),
        });
        let expected_right = [0, 1, 6, 4, 2, 8, 9, 10];
        let expected_left = [10, 9, 8, 2, 4, 6, 1, 0];

        for boundaries in [
            vec![
                WrapBoundary {
                    run_ix: 1,
                    glyph_ix: 0,
                },
                WrapBoundary {
                    run_ix: 2,
                    glyph_ix: 0,
                },
            ],
            vec![WrapBoundary {
                run_ix: 1,
                glyph_ix: 2,
            }],
        ] {
            let wrapped = WrappedLineLayout {
                unwrapped_layout: mixed_line.clone(),
                wrap_boundaries: SmallVec::from_vec(boundaries),
                wrap_width: Some(px(40.)),
            };
            for affinity in [WrapAffinity::Upstream, WrapAffinity::Downstream] {
                assert_eq!(
                    walk_visual(0, VisualCaretDirection::Right, |index, direction| {
                        wrapped.visual_index_from(index, direction, 1, affinity)
                    }),
                    expected_right
                );
                assert_eq!(
                    walk_visual(10, VisualCaretDirection::Left, |index, direction| {
                        wrapped.visual_index_from(index, direction, 1, affinity)
                    }),
                    expected_left
                );
                for count in 1..expected_right.len() {
                    assert_eq!(
                        wrapped.visual_index_from(0, VisualCaretDirection::Right, count, affinity),
                        Some(expected_right[count])
                    );
                    assert_eq!(
                        wrapped.visual_index_from(10, VisualCaretDirection::Left, count, affinity),
                        Some(expected_left[count])
                    );
                }
            }
        }

        // Arabic + LTR digits wrapped between the digits/space and Arabic letters.
        let arabic_digits = wrap_fixture("مرحبا 123", &[11, 12, 13, 10, 8, 6, 4, 2, 0], 40., None);
        assert!(arabic_digits.row_count() > 1);
        for affinity in [WrapAffinity::Upstream, WrapAffinity::Downstream] {
            assert_eq!(
                walk_visual(11, VisualCaretDirection::Right, |index, direction| {
                    arabic_digits.visual_index_from(index, direction, 1, affinity)
                }),
                [11, 12, 13, 14, 10, 8, 6, 4, 2, 0]
            );
            assert_eq!(
                walk_visual(0, VisualCaretDirection::Left, |index, direction| {
                    arabic_digits.visual_index_from(index, direction, 1, affinity)
                }),
                [0, 2, 4, 6, 8, 10, 14, 13, 12, 11]
            );
        }

        // RTL paragraph with leading digits ("12 אב") wrapped between Hebrew and digits.
        let leading_digits = WrappedLineLayout {
            unwrapped_layout: Arc::new(LineLayout {
                font_size: px(16.),
                width: px(50.),
                ascent: px(12.),
                descent: px(4.),
                runs: vec![
                    ShapedRun {
                        font_id: FontId(1),
                        glyphs: ShapedGlyphs::from_vec(vec![
                            glyph_at(0., 5),
                            glyph_at(10., 3),
                            glyph_at(20., 2),
                        ]),
                    },
                    ShapedRun {
                        font_id: FontId(0),
                        glyphs: ShapedGlyphs::from_vec(vec![glyph_at(30., 0), glyph_at(40., 1)]),
                    },
                ],
                len: "12 אב".len(),
            }),
            wrap_boundaries: SmallVec::from_slice(&[WrapBoundary {
                run_ix: 1,
                glyph_ix: 0,
            }]),
            wrap_width: Some(px(30.)),
        };
        for affinity in [WrapAffinity::Upstream, WrapAffinity::Downstream] {
            assert_eq!(
                walk_visual(7, VisualCaretDirection::Right, |index, direction| {
                    leading_digits.visual_index_from(index, direction, 1, affinity)
                }),
                [7, 5, 3, 2, 0, 1]
            );
            assert_eq!(
                walk_visual(1, VisualCaretDirection::Left, |index, direction| {
                    leading_digits.visual_index_from(index, direction, 1, affinity)
                }),
                [1, 0, 2, 3, 5, 7]
            );
        }

        // RTL paragraph ending in LTR span ("אב 12 cd") wrapped between LTR and RTL runs.
        let rtl_then_ltr = WrappedLineLayout {
            unwrapped_layout: Arc::new(LineLayout {
                font_size: px(16.),
                width: px(80.),
                ascent: px(12.),
                descent: px(4.),
                runs: vec![
                    ShapedRun {
                        font_id: FontId(0),
                        glyphs: ShapedGlyphs::from_vec(vec![
                            glyph_at(0., 5),
                            glyph_at(10., 6),
                            glyph_at(20., 7),
                            glyph_at(30., 8),
                            glyph_at(40., 9),
                        ]),
                    },
                    ShapedRun {
                        font_id: FontId(1),
                        glyphs: ShapedGlyphs::from_vec(vec![
                            glyph_at(50., 4),
                            glyph_at(60., 2),
                            glyph_at(70., 0),
                        ]),
                    },
                ],
                len: "אב 12 cd".len(),
            }),
            wrap_boundaries: SmallVec::from_slice(&[WrapBoundary {
                run_ix: 1,
                glyph_ix: 0,
            }]),
            wrap_width: Some(px(50.)),
        };
        for affinity in [WrapAffinity::Upstream, WrapAffinity::Downstream] {
            assert_eq!(
                walk_visual(5, VisualCaretDirection::Right, |index, direction| {
                    rtl_then_ltr.visual_index_from(index, direction, 1, affinity)
                }),
                [5, 6, 7, 8, 9, 10, 4, 2, 0]
            );
            assert_eq!(
                walk_visual(0, VisualCaretDirection::Left, |index, direction| {
                    rtl_then_ltr.visual_index_from(index, direction, 1, affinity)
                }),
                [0, 2, 4, 10, 9, 8, 7, 6, 5]
            );
        }
    }

    #[test]
    fn wrapped_selection_splits_start_and_end_onto_their_rows() {
        let layout = wrap_fixture("abcd", &[0, 1, 2, 3], 20., None);
        assert!(layout.row_count() > 1);
        let line_height = px(16.);
        let fragments = layout.selection_bounds_for_range(1..3, line_height);
        assert_eq!(fragments.len(), 2);
        assert_ne!(fragments[0].origin.y, fragments[1].origin.y);
        assert!(fragments[0].size.width > Pixels::ZERO);
        assert!(fragments[1].size.width > Pixels::ZERO);
        let start = layout
            .caret_bounds_for_index(1, line_height, WrapAffinity::Downstream)
            .unwrap();
        let end = layout
            .caret_bounds_for_index(3, line_height, WrapAffinity::Upstream)
            .unwrap();
        assert_eq!(start.origin.y, fragments[0].origin.y);
        assert_eq!(end.origin.y, fragments[1].origin.y);
        assert!(start.origin.x >= fragments[0].left());
        assert!(start.origin.x <= fragments[0].right());
        assert!(end.origin.x >= fragments[1].left());
        assert!(end.origin.x <= fragments[1].right());
    }

    #[test]
    fn wrapped_selection_keeps_first_cluster_positions_across_runs() {
        let mut layout = make_layout(vec![glyph_at(0., 2), glyph_at(10., 1)]);
        layout.runs.push(ShapedRun {
            font_id: FontId(1),
            glyphs: ShapedGlyphs::from_vec(vec![
                glyph_at(20., 1),
                glyph_at(30., 0),
                glyph_at(40., 3),
                glyph_at(50., 5),
            ]),
        });
        layout.runs.push(ShapedRun {
            font_id: FontId(2),
            glyphs: ShapedGlyphs::from_vec(vec![
                glyph_at(60., 5),
                glyph_at(70., 4),
                glyph_at(80., 3),
                glyph_at(90., 6),
                glyph_at(100., 5),
            ]),
        });
        layout.len = 7;
        layout.width = px(110.);
        let boundaries = [WrapBoundary {
            run_ix: 1,
            glyph_ix: 2,
        }];
        let line = PlacedLine::new(&layout, &boundaries, px(16.), TextAlign::Left, px(70.));
        for (index, left, top, width) in [
            (2, 0., 0., 10.),
            (1, 10., 0., 20.),
            (0, 30., 0., 10.),
            (3, 0., 16., 10.),
            (5, 10., 16., 20.),
            (4, 30., 16., 20.),
            (6, 50., 16., 20.),
        ] {
            let expected = Bounds::new(point(px(left), px(top)), size(px(width), px(16.)));
            assert_eq!(
                line.selection_bounds(index..index + 1),
                [expected],
                "index {index}"
            );
        }
        assert_eq!(
            line.position_for_index(7, WrapAffinity::Upstream),
            Some(point(px(70.), px(16.)))
        );
    }

    #[test]
    fn rtl_selection_bounds_keep_a_positive_width() {
        let mut layout = make_layout(vec![
            glyph_at(0., 3),
            glyph_at(10., 2),
            glyph_at(20., 1),
            glyph_at(30., 0),
        ]);
        layout.len = 4;
        layout.width = px(40.);
        let fragments = layout.selection_bounds_for_range(0..4, px(16.));
        assert_eq!(fragments.len(), 1);
        assert_eq!(fragments[0].origin.x, px(0.));
        assert_eq!(fragments[0].size.width, px(40.));
        let partial = layout.selection_bounds_for_range(1..3, px(16.));
        assert_eq!(partial.len(), 1);
        assert_eq!(partial[0].origin.x, px(10.));
        assert_eq!(partial[0].size.width, px(20.));
        let start = layout.caret_bounds_for_index(1, px(16.)).unwrap();
        assert!(start.origin.x >= partial[0].origin.x);
        assert!(start.origin.x <= partial[0].origin.x + partial[0].size.width);
        assert_eq!(
            layout.run_direction_for_index(1),
            Some(WritingDirection::RightToLeft)
        );
    }

    #[test]
    fn mixed_selection_returns_one_rectangle_per_visual_span() {
        let mut layout = make_layout(vec![
            glyph_at(0., 0),
            glyph_at(10., 1),
            glyph_at(20., 4),
            glyph_at(30., 2),
            glyph_at(40., 6),
        ]);
        layout.len = 7;
        layout.width = px(50.);
        let fragments = layout.selection_bounds_for_range(4..7, px(16.));
        assert_eq!(fragments.len(), 2);
        assert_eq!(fragments[0].origin.x, px(20.));
        assert_eq!(fragments[1].origin.x, px(40.));
        let start = layout.caret_bounds_for_index(4, px(16.)).unwrap();
        let end = layout.caret_bounds_for_index(7, px(16.)).unwrap();
        let first = fragments.first().unwrap();
        let last = fragments.last().unwrap();
        assert!(start.origin.x >= first.origin.x);
        assert!(start.origin.x <= first.origin.x + first.size.width);
        assert!(end.origin.x >= last.origin.x);
        assert!(end.origin.x <= last.origin.x + last.size.width);
    }

    fn wrap_fixture(
        text: &str,
        indices: &[usize],
        width: f32,
        limit: Option<usize>,
    ) -> WrappedLineLayout {
        let mut layout = make_layout(
            indices
                .iter()
                .enumerate()
                .map(|(i, &index)| glyph_at(i as f32 * 10., index))
                .collect(),
        );
        layout.width = px(indices.len() as f32 * 10.);
        layout.len = text.len();
        let wrap_boundaries = layout.compute_wrap_boundaries(text, px(width), limit);
        WrappedLineLayout {
            unwrapped_layout: Arc::new(layout),
            wrap_boundaries,
            wrap_width: Some(px(width)),
        }
    }

    #[test]
    fn closest_index_outside_rtl_row_uses_visual_caret_edges() {
        let layout = wrap_fixture("אבג", &[4, 2, 0], 100., None);
        let line_height = px(16.);
        let available_width = px(100.);
        let origin = point(px(10.), px(4.));
        for (align, fraction) in [
            (TextAlign::Left, 0.),
            (TextAlign::Center, 0.5),
            (TextAlign::Right, 1.),
        ] {
            let placed = layout
                .placed(line_height, align, available_width)
                .at(origin);
            let left = origin.x + (available_width - px(30.)) * fraction;
            let right = left + px(30.);
            let y = origin.y + px(1.);
            assert_eq!(placed.index_for_position(point(left - px(1.), y)), Err(4));
            assert_eq!(placed.index_for_position(point(left + px(1.), y)), Ok(4));
            assert_eq!(placed.index_for_position(point(right - px(1.), y)), Ok(0));
            assert_eq!(placed.index_for_position(point(right, y)), Err(6));
            for (dx, index) in [
                (0., 6),
                (1., 6),
                (6., 4),
                (14., 4),
                (16., 2),
                (24., 2),
                (29., 0),
            ] {
                assert_eq!(
                    placed.closest_index_for_position(point(left + px(dx), y)),
                    Ok(index),
                    "{align:?} at {dx}px"
                );
            }
            assert_eq!(
                placed.closest_index_for_position(point(left, origin.y - px(1.))),
                Err(0)
            );
            assert_eq!(
                placed.closest_index_for_position(point(right, origin.y + line_height)),
                Err(6)
            );
            assert_eq!(
                [
                    placed.closest_index_for_position(point(left - px(1.), y)),
                    placed.closest_index_for_position(point(right, y)),
                    placed.closest_index_for_position(point(right + px(1.), y)),
                ],
                [Err(6), Err(0), Err(0)],
                "{align:?}"
            );
        }
    }

    #[test]
    fn closest_index_for_rtl_caret_skips_other_glyphs_in_the_cluster() {
        let layout = wrap_fixture("אבג\u{05b0}", &[4, 4, 2, 0], 100., None);
        let placed = layout.placed(px(16.), TextAlign::Left, px(100.));
        for (x, index) in [(9., 8), (11., 4), (29., 2), (39., 0)] {
            assert_eq!(
                placed.closest_index_for_position(point(px(x), px(1.))),
                Ok(index),
                "at {x}px"
            );
        }
        for (index, x) in [(8, 0.), (4, 20.), (2, 30.), (0, 40.)] {
            let bounds = placed.caret_bounds(index, WrapAffinity::Upstream).unwrap();
            assert_eq!(bounds.origin.x, px(x));
        }
        assert!(placed.caret_bounds(9, WrapAffinity::Upstream).is_none());
    }

    #[test]
    fn rtl_carets_keep_existing_lookup_for_unordered_positions() {
        for split in [false, true] {
            let mut line = make_layout(vec![glyph_at(0., 4), glyph_at(20., 2), glyph_at(12., 0)]);
            line.len = 6;
            line.width = px(30.);
            if split {
                line.runs[0].glyphs =
                    ShapedGlyphs::from_vec(vec![glyph_at(0., 4), glyph_at(20., 2)]);
                line.runs.push(ShapedRun {
                    font_id: FontId(1),
                    glyphs: ShapedGlyphs::from_vec(vec![glyph_at(12., 0)]),
                });
            }
            let layout = WrappedLineLayout {
                unwrapped_layout: Arc::new(line),
                ..Default::default()
            };
            let placed = layout.placed(px(16.), TextAlign::Left, px(30.));
            let caret = placed
                .caret_bounds(2, WrapAffinity::Upstream)
                .unwrap()
                .origin;
            assert_eq!(caret.x, px(20.));
            assert_eq!(placed.closest_index_for_position(caret), Ok(2));
        }
    }

    #[test]
    fn closest_index_outside_mixed_and_wrapped_rows_keeps_existing_edges() {
        let line_height = px(16.);
        let mixed = wrap_fixture("aאב", &[0, 3, 1], 100., None);
        let placed = mixed.placed(line_height, TextAlign::Left, px(100.));
        assert_eq!(
            placed.closest_index_for_position(point(px(-1.), px(1.))),
            Err(0)
        );
        assert_eq!(
            placed.closest_index_for_position(point(px(30.), px(1.))),
            Err(5)
        );

        let wrapped = wrap_fixture("aaaa", &[0, 1, 2, 3], 20., None);
        assert_eq!(wrapped.row_count(), 2);
        let placed = wrapped.placed(line_height, TextAlign::Left, px(20.));
        let y = line_height + px(1.);
        assert_eq!(placed.closest_index_for_position(point(px(-1.), y)), Err(2));
        assert_eq!(placed.closest_index_for_position(point(px(20.), y)), Err(4));
    }

    #[test]
    fn visual_row_final_caret() {
        for (text, indices, last) in [("é", &[0][..], 0), ("ab", &[0, 1], 1)] {
            let layout = wrap_fixture(text, indices, 100., None);
            for (dx, expected) in [(4., last), (6., text.len())] {
                let x = px(last as f32 * 10. + dx);
                assert_eq!(layout.unwrapped_layout.closest_index_for_x(x), expected);
                assert_eq!(
                    layout.closest_index_for_position(point(x, px(0.)), px(16.)),
                    Ok(expected)
                );
            }
        }
    }

    #[test]
    fn closest_caret_uses_the_first_glyph_of_a_cluster() {
        let line = wrap_fixture("a\u{301}b", &[0, 0, 3], 40., None);
        for (x, expected) in [(10., 0), (11., 3)] {
            assert_eq!(
                line.closest_index_for_position(point(px(x), px(1.)), px(16.)),
                Ok(expected)
            );
        }
    }

    #[test]
    fn visual_row_source_lookup() {
        for (text, indices, caret_x) in [
            ("אבג דהו", [11, 9, 7, 6, 4, 2, 0], 20.),
            ("a אבג b", [0, 1, 6, 4, 2, 8, 9], 10.),
        ] {
            let layout = wrap_fixture(text, &indices, 20., None);
            for (i, index) in indices.into_iter().enumerate() {
                assert_eq!(
                    layout.unwrapped_layout.x_for_index(index),
                    px(i as f32 * 10.)
                );
            }
            for row in 0..layout.wrap_boundaries.len() + 1 {
                let pos = point(px(10.), px(row as f32 * 16.));
                if let Ok(index) = layout.index_for_position(pos, px(16.)) {
                    let placed = layout.placed(px(16.), TextAlign::Left, px(20.));
                    assert_eq!(
                        placed.position_for_index(index, WrapAffinity::Downstream),
                        Some(point(px(caret_x), pos.y))
                    );
                }
            }
        }
    }

    #[test]
    fn visual_row_split_rebases_both_halves() {
        let layout = wrap_fixture("abc", &[2, 1, 0], 100., None);
        let (prefix, suffix) = layout.unwrapped_layout.split_at(1);
        assert_eq!(prefix.width, px(10.));
        assert_eq!(glyph_x_positions(&prefix), [0.]);
        assert_eq!(glyph_x_positions(&suffix), [0., 10.]);
    }

    #[test]
    fn visual_row_vertical_edges() {
        let layout = wrap_fixture("abcd", &[0, 1, 2, 3], 20., None);
        assert_eq!(
            layout.index_for_position(point(px(1.), px(-1.)), px(16.)),
            Err(0)
        );
        assert_eq!(
            layout.index_for_position(point(px(1.), px(32.)), px(16.)),
            Err(4)
        );
    }

    #[test]
    fn visual_row_fragments_and_affinity() {
        let mut layout = wrap_fixture("abcde", &[0, 1, 2, 3, 4], 30., None);
        let line = Arc::get_mut(&mut layout.unwrapped_layout).unwrap();
        let glyphs = ShapedGlyphs::from_vec(line.runs[0].glyphs[2..].to_vec());
        line.runs[0].glyphs = ShapedGlyphs::from_vec(line.runs[0].glyphs[..2].to_vec());
        line.runs.push(ShapedRun {
            font_id: FontId(1),
            glyphs,
        });
        layout.wrap_boundaries = line.compute_wrap_boundaries("abcde", px(30.), None);
        assert_eq!(
            layout
                .rows()
                .map(|row| row
                    .runs()
                    .map(|(font, glyphs)| (font, glyphs.len()))
                    .collect_vec())
                .collect_vec(),
            [vec![(FontId(0), 2), (FontId(1), 1)], vec![(FontId(1), 2)]]
        );
        assert_eq!(
            layout.position_for_index(3, px(16.)),
            Some(point(px(30.), px(0.)))
        );
        assert_eq!(
            layout
                .placed(px(16.), TextAlign::Left, px(30.))
                .position_for_index(3, WrapAffinity::Downstream),
            Some(point(px(0.), px(16.)))
        );
        assert_eq!(
            layout.index_for_position(point(px(0.), px(16.)), px(16.)),
            Ok(3)
        );
    }

    #[test]
    fn visual_row_content_width() {
        for (text, indices, width, limit, content) in [
            ("", &[][..], 20., None, 0.),
            ("a", &[0], 5., None, 10.),
            ("abcd", &[0, 1, 2, 3], 20., Some(1), 40.),
        ] {
            let layout = wrap_fixture(text, indices, width, limit);
            assert_eq!(layout.row_count(), 1);
            assert_eq!(layout.content_width(), px(content));
            assert_eq!(layout.width(), px(width.min(content)));
            assert_eq!(
                layout.position_for_index(0, px(16.)),
                Some(Point::default())
            );
            for x in [px(0.), px(6.), px(12.)] {
                assert_eq!(
                    layout.index_for_position(point(x, px(0.)), px(16.)).ok(),
                    layout.unwrapped_layout.index_for_x(x)
                );
            }
        }
    }

    #[test]
    fn wrapped_word_is_split_again_if_it_still_overflows() {
        let line = LineLayout {
            len: 4,
            width: px(6.),
            ..make_layout(vec![
                glyph_at(0., 0),
                glyph_at(1., 1),
                glyph_at(2., 2),
                glyph_at(3., 3),
            ])
        };
        for (limit, expected) in [(None, &[2, 3][..]), (Some(2), &[2]), (Some(1), &[])] {
            let breaks = line.compute_wrap_boundaries("a aa", px(3.), limit);
            assert_eq!(breaks.iter().map(|at| at.glyph_ix).collect_vec(), expected);
        }
    }

    #[test]
    fn aligned_glyph_edges_are_half_open() {
        for tenths in 70..=90 {
            let advance = px(tenths as f32 / 10.);
            let line = LineLayout {
                len: 2,
                width: advance * 2.,
                ..make_layout(vec![glyph_at(0., 0), glyph_at(advance.0, 1)])
            };
            let layout = WrappedLineLayout {
                unwrapped_layout: Arc::new(line),
                ..Default::default()
            };
            for origin in [px(0.), px(130.25)] {
                for (align, fraction) in [
                    (TextAlign::Left, 0.),
                    (TextAlign::Center, 0.5),
                    (TextAlign::Right, 1.),
                ] {
                    let placed = layout
                        .placed(px(16.), align, px(100.))
                        .at(point(origin, px(0.)));
                    let left = origin + (px(100.) - advance * 2.) * fraction;
                    let hit = |x| placed.index_for_position(point(x, px(1.)));
                    let middle = left + advance;
                    let end = left + advance * 2.;
                    assert_eq!(
                        placed.position_for_index(1, WrapAffinity::Upstream),
                        Some(point(middle, px(0.)))
                    );
                    assert_eq!(hit(px(middle.0.next_down())), Ok(0));
                    assert_eq!(hit(middle), Ok(1), "{advance:?} {align:?}");
                    assert_eq!(hit(px(end.0.next_down())), Ok(1));
                    assert_eq!(hit(end), Err(2), "{advance:?} {align:?}");
                }
            }
        }
    }

    #[test]
    fn fractional_row_edges_are_half_open() {
        let layout = wrap_fixture("aaaaaaaaaaaa", &(0..12).collect_vec(), 10., None);
        for tenths in 100..=200 {
            let height = px(tenths as f32 / 10.);
            for row in 1usize..=12 {
                let edge = height * row;
                let hit = |y| layout.index_for_position(point(px(1.), y), height);
                assert_eq!(
                    hit(px(edge.0.next_down())),
                    Ok(row - 1),
                    "{height:?} row {row}"
                );
                let expected = if row == 12 { Err(12) } else { Ok(row) };
                assert_eq!(hit(edge), expected, "{height:?} row {row}");
                assert_eq!(hit(px(edge.0.next_up())), expected, "{height:?} row {row}");
            }
        }
    }

    proptest! {
        #[test]
        fn wrapping_matches_greedy_word_fit(
            words in prop::collection::vec(prop::collection::vec(1u8..=12, 1..7), 1..7),
            widths in prop::collection::vec((1u16..=48, prop::option::of(1usize..6)), 3..8),
        ) {
            let text = words.iter().map(|word| "a".repeat(word.len())).join(" ");
            let advances = words.join(&1u8);
            let mut x = 0.;
            let mut line = make_layout(advances.iter().enumerate().map(|(index, &advance)| {
                let glyph = glyph_at(x, index);
                x += f32::from(advance);
                glyph
            }).collect());
            line.len = text.len();
            line.width = px(x);
            for (width, limit) in widths {
                let mut expected = Vec::new();
                let mut start = 0;
                while start < text.len() && Some(expected.len() + 1) != limit {
                    let fits = (start + 1..=text.len()).rev().find(|&end| {
                        advances[start..end].iter().copied().map(u16::from).sum::<u16>() <= width
                    }).unwrap_or(start + 1);
                    if fits == text.len() { break; }
                    let end = (start + 1..=fits).rev()
                        .find(|&i| text.as_bytes()[i-1] == b' ').unwrap_or(fits);
                    expected.push(end);
                    start = end;
                }
                let breaks = line.compute_wrap_boundaries(&text, px(f32::from(width)), limit);
                let actual = breaks.iter().map(|at| at.glyph_ix).collect_vec();
                prop_assert_eq!(actual, expected, "text={:?}, width={}, limit={:?}", text, width, limit);
            }
        }

        #[test]
        fn reordered_rows_match_flat_cells(
            cells in prop::collection::vec((any::<u8>(), any::<bool>(), any::<bool>()), 1..25),
            columns in 1usize..10,
        ) {
            let text = cells.iter().map(|&(_, _, wide)| if wide { 'é' } else { 'a' }).collect::<String>();
            let mut order = text.char_indices().map(|(i, _)| i).enumerate().collect_vec();
            order.sort_by_key(|&(i, _)| cells[i].0);
            let mut line = LineLayout { len: text.len(), width: px(8.) * cells.len(), ..Default::default() };
            let mut fonts = Vec::new();
            for (i, &(_, index)) in order.iter().enumerate() {
                if i == 0 || cells[i].1 {
                    line.runs.push(ShapedRun { font_id: FontId(i), glyphs: ShapedGlyphs::default() });
                }
                let run = line.runs.last_mut().unwrap();
                fonts.push(run.font_id);
                run.glyphs.push(glyph_at(i as f32 * 8., index));
            }
            let width = px(8.) * columns;
            let layout = WrappedLineLayout {
                wrap_boundaries: line.compute_wrap_boundaries(&text, width, None),
                unwrapped_layout: Arc::new(line),
                wrap_width: Some(width),
            };
            let mut source_rows = vec![0; cells.len()];
            let rtl = order.len() > columns && order.windows(2).all(|pair| pair[0].0 > pair[1].0);
            for (i, &(logical, index)) in order.iter().enumerate() {
                source_rows[logical] = if rtl { logical } else { i } / columns;
                prop_assert_eq!(layout.unwrapped_layout.font_id_for_index(index), Some(fonts[i]));
                prop_assert_eq!(layout.unwrapped_layout.x_for_index(index), px(8.) * i);
            }
            let breaks = text.char_indices().skip(1).zip(source_rows.windows(2))
                .filter_map(|((index, _), pair)| (pair[0] != pair[1]).then_some(index)).collect_vec();
            prop_assert_eq!(layout.source_breaks().collect_vec(), breaks);
            let unwrapped_rtl = order.len() > 1 && order.len() <= columns
                && order.windows(2).all(|pair| pair[0].0 > pair[1].0);
            for (align, inset) in [(TextAlign::Left, 0.), (TextAlign::Center, 0.5), (TextAlign::Right, 1.)] {
                let placed = layout.placed(px(17.), align, px(100.));
                let chunks = if rtl { itertools::Either::Left(order.rchunks(columns)) } else { itertools::Either::Right(order.chunks(columns)) };
                for (row, chunk) in chunks.enumerate() {
                    let left = (100. - chunk.len() as f32 * 8.) * inset;
                    for (column, &(logical, index)) in chunk.iter().enumerate() {
                        let pos = point(px(left + column as f32 * 8.), px(17.) * row);
                        if rtl {
                            let caret = pos + point(px(8.), Pixels::ZERO);
                            prop_assert_eq!(placed.position_for_index(index, WrapAffinity::Downstream), Some(caret));
                            prop_assert_eq!(placed.index_for_position(pos), Ok(index));
                            let left_index = index + if cells[logical].2 { 2 } else { 1 };
                            for (dx, expected) in [(4., left_index), (5., index)] {
                                prop_assert_eq!(placed.closest_index_for_position(pos + point(px(dx), px(1.))), Ok(expected));
                            }
                            continue;
                        }
                        prop_assert_eq!(placed.position_for_index(index, WrapAffinity::Downstream), Some(pos));
                        prop_assert_eq!(placed.index_for_position(pos), Ok(index));
                        let (before, after) = if unwrapped_rtl {
                            let previous = column.checked_sub(1).map_or(text.len(), |i| chunk[i].1);
                            let caret = placed.caret_bounds(index, WrapAffinity::Downstream).unwrap().origin;
                            prop_assert_eq!(caret, pos + point(px(8.), px(0.)));
                            let hit = placed.closest_index_for_position(caret);
                            prop_assert_eq!(hit, if column + 1 == chunk.len() { Err(index) } else { Ok(index) });
                            (previous, index)
                        } else {
                            let next = order.get(row * columns + column + 1).map_or(text.len(), |&(_, ix)| ix);
                            (index, next)
                        };
                        for (dx, expected) in [(4., before), (5., after)] {
                            prop_assert_eq!(placed.closest_index_for_position(pos + point(px(dx), px(1.))), Ok(expected));
                        }
                    }
                }
                prop_assert_eq!(placed.position_for_index(text.len() + 1, WrapAffinity::Upstream), None);
            }
        }
    }

    #[test]
    fn unicode_wrapping_preserves_overlapping_clusters() {
        let text = "fi\u{301}x";
        for indices in [[0, 2, 4], [4, 2, 0]] {
            let layout = wrap_fixture(text, &indices, 1., None);
            assert_eq!(layout.source_breaks().collect_vec(), [4]);
            assert_eq!(layout.row_count(), 2);
        }
    }

    proptest! {
        #[test]
        fn unicode_carets_match_cluster_starts(
            clusters in prop::collection::vec((
                prop::sample::select(vec!["v\u{304}", "ffi", "👍🏽", "א\u{5b0}"]),
                1u8..=12, -6i8..=6, any::<bool>(),
            ), 1..16),
        ) {
            let mut text = String::new();
            let mut line = LineLayout::default();
            let mut stops = Vec::new();
            let mut x = 0i32;
            for (cluster, advance, offset, split) in clusters {
                let index = text.len();
                text.push_str(cluster);
                stops.push((x, index));
                let mut glyphs = ShapedGlyphs::default();
                glyphs.push(glyph_at(x as f32, index));
                if split {
                    line.runs.push(ShapedRun { font_id: FontId(0), glyphs });
                    glyphs = ShapedGlyphs::default();
                }
                glyphs.push(glyph_at(x as f32 + f32::from(offset), index));
                line.runs.push(ShapedRun { font_id: FontId(1), glyphs });
                x += i32::from(advance);
            }
            line.len = text.len();
            line.width = px(x as f32);
            stops.push((x, text.len()));
            for half_pixel in 0..=2 * x {
                let (_, expected) = stops.iter().min_by_key(|(start, _)| (2 * start - half_pixel).abs()).unwrap();
                let query = px(half_pixel as f32 / 2.);
                prop_assert_eq!(line.closest_index_for_x(query), *expected, "x={:?}", query);
            }
        }

        #[test]
        fn unicode_wrapping_matches_indivisible_spans(
            spans in prop::collection::vec((
                prop::sample::select(vec!["a", "ffi", "é", "v\u{304}", "س\u{64e}", "🇯🇵", "👍🏽", "👩‍💻", "1\u{fe0f}\u{20e3}", "か\u{3099}"]),
                any::<bool>(), any::<bool>(), 1u8..=12,
            ), 1..16),
        ) {
            let mut text = String::new();
            let mut groups = Vec::new();
            for &(span, ligate, reverse, advance) in &spans {
                let mut indices = span.char_indices().map(|(i, _)| text.len() + i).collect_vec();
                if ligate || span == "ffi" {
                    indices.truncate(1);
                }
                if reverse {
                    indices.reverse();
                }
                groups.push((text.len(), indices, f32::from(advance)));
                text.push_str(span);
            }
            let breaks = groups.iter().skip(1).map(|(start, _, _)| *start).collect_vec();
            for reverse in [false, true] {
                if reverse { groups.reverse(); }
                let mut line = LineLayout { len: text.len(), ..Default::default() };
                for (_, indices, advance) in &groups {
                    for (i, &index) in indices.iter().enumerate() {
                        let x = line.width.0 + *advance * i as f32 / indices.len() as f32;
                        line.runs.push(ShapedRun {
                            font_id: FontId(i),
                            glyphs: ShapedGlyphs::from_vec(vec![glyph_at(x, index)]),
                        });
                    }
                    line.width += px(*advance);
                }
                let layout = WrappedLineLayout {
                    wrap_boundaries: line.compute_wrap_boundaries(&text, Pixels::ZERO, None),
                    unwrapped_layout: Arc::new(line),
                    wrap_width: Some(Pixels::ZERO),
                };
                prop_assert_eq!(layout.source_breaks().collect_vec(), &breaks[..]);
                prop_assert_eq!(layout.row_count(), groups.len());
                let descending = groups.iter().flat_map(|(_, indices, _)| indices).is_sorted_by(|a, b| a >= b);
                let expected = if descending { itertools::Either::Left(groups.iter().rev()) } else { itertools::Either::Right(groups.iter()) };
                for (row, (_, indices, advance)) in layout.rows().zip(expected) {
                    let actual = row.runs().flat_map(|(_, glyphs)| glyphs).map(|g| g.index).collect_vec();
                    prop_assert_eq!(actual, &indices[..]);
                    prop_assert_eq!(row.width(), px(*advance));
                }
            }
        }
    }

    fn glyph_x_positions(layout: &LineLayout) -> Vec<f32> {
        layout.runs[0]
            .glyphs
            .iter()
            .map(|g| f32::from(g.position.x))
            .collect()
    }

    #[test]
    fn test_wrap_preserves_shaped_clusters() {
        let mut layout = make_layout(vec![
            glyph_at(0., 0),
            glyph_at(5., 0),
            glyph_at(10., 3),
            glyph_at(15., 3),
        ]);
        layout.width = px(20.);
        layout.len = "你好".len();
        assert_eq!(
            layout
                .compute_wrap_boundaries("你好", px(15.), None)
                .as_slice(),
            &[WrapBoundary {
                run_ix: 0,
                glyph_ix: 2
            }],
        );

        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(10., 0)]);
        layout.width = px(20.);
        layout.len = 1;
        assert!(
            layout
                .compute_wrap_boundaries("a", px(10.), None)
                .is_empty()
        );
    }

    #[test]
    fn wrapped_rtl_puts_the_logical_prefix_in_the_first_row() {
        let line = wrap_fixture("אבגדה", &[8, 6, 4, 2, 0], 30., None);
        let rows = line
            .rows()
            .map(|row| {
                row.runs()
                    .flat_map(|(_, glyphs)| glyphs)
                    .map(|g| g.index)
                    .collect_vec()
            })
            .collect_vec();
        assert_eq!(rows, [vec![4, 2, 0], vec![8, 6]]);
        assert_eq!(line.source_breaks().collect_vec(), [6]);

        let placed = line
            .placed(px(16.), TextAlign::Right, px(40.))
            .at(point(px(3.), px(5.)));
        for (index, affinity, x, y) in [
            (0, WrapAffinity::Downstream, 43., 5.),
            (2, WrapAffinity::Upstream, 33., 5.),
            (6, WrapAffinity::Upstream, 13., 5.),
            (6, WrapAffinity::Downstream, 43., 21.),
            (10, WrapAffinity::Upstream, 23., 21.),
        ] {
            let position = point(px(x), px(y));
            assert_eq!(placed.position_for_index(index, affinity), Some(position));
            let hit = placed.closest_index_for_position(position);
            assert_eq!(hit.unwrap_or_else(|edge| edge), index);
        }
        assert_eq!(placed.index_for_position(point(px(14.), px(6.))), Ok(4));
        assert_eq!(placed.index_for_position(point(px(24.), px(22.))), Ok(8));
        let selection = placed.selection_bounds(4..8);
        assert_eq!(selection.len(), 2);
        assert_eq!(selection[0].origin, point(px(13.), px(5.)));
        assert_eq!(selection[1].origin, point(px(33.), px(21.)));
    }

    #[test]
    fn wrapped_rtl_compares_the_same_fractional_width_that_it_paints() {
        let mut layout = make_layout(vec![
            glyph_at(0., 12),
            glyph_at(7.3, 10),
            glyph_at(14.6, 8),
            glyph_at(21.9, 6),
            glyph_at(29.2, 4),
            glyph_at(36.5, 2),
            glyph_at(43.8, 0),
        ]);
        layout.width = px(51.1);
        layout.len = "אבגדהוז".len();
        let limit = px(14.599_998);
        let line = WrappedLineLayout {
            wrap_boundaries: layout.compute_wrap_boundaries("אבגדהוז", limit, None),
            unwrapped_layout: Arc::new(layout),
            wrap_width: Some(limit),
        };
        assert!(line.rows().all(|row| row.width() <= limit));
    }

    #[test]
    fn wrapped_rtl_steps_past_zero_width_marks_in_source_order() {
        let text = "א\u{200f}בג";
        let mut layout = make_layout(vec![
            glyph_at(0., 7),
            glyph_at(10., 5),
            glyph_at(20., 2),
            glyph_at(20., 0),
        ]);
        layout.len = text.len();
        layout.width = px(30.);
        let line = WrappedLineLayout {
            wrap_boundaries: layout.compute_wrap_boundaries(text, px(10.), None),
            unwrapped_layout: Arc::new(layout),
            wrap_width: Some(px(10.)),
        };
        assert_eq!(line.row_count(), 3);
        for affinity in [WrapAffinity::Upstream, WrapAffinity::Downstream] {
            for (steps, offset) in [0, 2, 5, 7, text.len()].into_iter().enumerate() {
                assert_eq!(
                    line.visual_index_from(0, VisualCaretDirection::Left, steps, affinity),
                    Some(offset)
                );
                assert_eq!(
                    line.visual_index_from(
                        text.len(),
                        VisualCaretDirection::Right,
                        4 - steps,
                        affinity
                    ),
                    Some(offset)
                );
            }
        }
    }

    #[test]
    fn wrapped_rtl_keeps_a_cluster_split_across_fonts_on_one_row() {
        let mut layout = make_layout(vec![glyph_at(0., 6), glyph_at(8., 4)]);
        for glyphs in [
            vec![glyph_at(11., 4)],
            vec![],
            vec![glyph_at(17., 2), glyph_at(27., 0)],
        ] {
            layout.runs.push(ShapedRun {
                font_id: FontId(layout.runs.len()),
                glyphs: ShapedGlyphs::from_vec(glyphs),
            });
        }
        layout.width = px(40.);
        layout.len = "אבגד".len();
        let line = WrappedLineLayout {
            wrap_boundaries: layout.compute_wrap_boundaries("אבגד", px(24.), None),
            unwrapped_layout: Arc::new(layout),
            wrap_width: Some(px(24.)),
        };
        assert_eq!(
            line.rows().map(VisualRow::width).collect_vec(),
            [px(23.), px(17.)]
        );
        assert_eq!(line.source_breaks().collect_vec(), [4]);
        let placed = line.placed(px(16.), TextAlign::Left, px(24.));
        assert_eq!(
            placed.position_for_index(4, WrapAffinity::Upstream),
            Some(point(px(0.), px(0.)))
        );
        assert_eq!(
            placed.position_for_index(4, WrapAffinity::Downstream),
            Some(point(px(17.), px(16.)))
        );
        assert_eq!(
            placed.closest_index_for_position(point(px(10.), px(17.))),
            Ok(6)
        );
    }

    #[test]
    fn wrapped_rtl_prefers_words_and_clamps_the_logical_tail() {
        let line = wrap_fixture("אב גדה", &[9, 7, 5, 4, 2, 0], 40., None);
        assert_eq!(
            line.rows().map(VisualRow::width).collect_vec(),
            [px(30.), px(30.)]
        );
        assert_eq!(line.source_breaks().collect_vec(), [5]);

        let line = wrap_fixture("אבגדה", &[8, 6, 4, 2, 0], 20., Some(2));
        assert_eq!(
            line.rows().map(VisualRow::width).collect_vec(),
            [px(20.), px(30.)]
        );
        assert_eq!(line.source_breaks().collect_vec(), [4]);
    }

    #[test]
    fn test_wrap_right_to_left_text() {
        for (text, indices, expected_boundaries) in [
            ("אבג דהו", vec![11, 9, 7, 6, 4, 2, 0], vec![3]),
            ("a אבג b", vec![0, 1, 6, 4, 2, 8, 9], vec![2, 6]),
        ] {
            let mut layout = make_layout(
                indices
                    .iter()
                    .enumerate()
                    .map(|(position, index)| glyph_at(position as f32 * 10., *index))
                    .collect(),
            );
            layout.width = px(indices.len() as f32 * 10.);
            layout.len = text.len();
            assert_eq!(
                layout.compute_wrap_boundaries(text, px(40.), None),
                expected_boundaries
                    .into_iter()
                    .map(|glyph_ix| WrapBoundary {
                        run_ix: 0,
                        glyph_ix
                    })
                    .collect::<SmallVec<[WrapBoundary; 1]>>(),
                "{text:?}",
            );
        }
    }

    #[test]
    fn test_wrap_ignores_breaks_inside_shaped_clusters() {
        let text = "x a-bcde";
        let mut layout = make_layout(
            [0, 1, 2, 5, 6, 7]
                .into_iter()
                .map(|index| glyph_at(index as f32 * 10., index))
                .collect(),
        );
        layout.width = px(80.);
        layout.len = text.len();
        assert_eq!(
            layout
                .compute_wrap_boundaries(text, px(60.), None)
                .as_slice(),
            &[WrapBoundary {
                run_ix: 0,
                glyph_ix: 2
            }],
        );
    }

    #[test]
    fn test_force_width_latin_unchanged() {
        let cell_width = px(8.);
        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(8., 1), glyph_at(16., 2)]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 8., 16.]);
    }

    #[test]
    fn test_force_width_combining_marks_not_advanced() {
        let cell_width = px(8.);
        // Simulates Thai "กี" — base consonant at x=0, combining vowel also at x=0
        let mut layout = make_layout(vec![
            glyph_at(0., 0), // ก (base)
            glyph_at(0., 3), // ี (combining mark, same x)
        ]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 0.]);
    }

    #[test]
    fn test_force_width_base_after_combining_mark() {
        let cell_width = px(8.);
        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(0., 3), glyph_at(8., 6)]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 0., 8.]);
    }

    #[test]
    fn test_force_width_multiple_combining_marks() {
        let cell_width = px(8.);
        // Simulates "ก้" — base + vowel + tone mark (two combining marks stacked)
        let mut layout = make_layout(vec![
            glyph_at(0., 0), // ก (base)
            glyph_at(0., 3), // vowel (combining)
            glyph_at(0., 6), // tone mark (combining)
            glyph_at(8., 9), // next base
        ]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 0., 0., 8.]);
    }

    #[test]
    fn test_force_width_corrects_drifted_base_positions() {
        let cell_width = px(8.);
        // Font metrics don't perfectly match cell grid — glyphs drift >1px from cell boundary
        let mut layout = make_layout(vec![
            glyph_at(0.5, 0),  // within 1px tolerance, kept as-is
            glyph_at(10.2, 1), // >1px off from 8.0, corrected
            glyph_at(19.8, 2), // >1px off from 16.0, corrected
        ]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0.5, 8., 16.]);
    }

    #[test]
    fn test_force_width_combining_mark_after_within_tolerance_base() {
        let cell_width = px(8.);
        // Base glyph is within 1px of grid so it keeps its shaped position.
        // The combining mark must align to the base's actual position, not the grid slot.
        let mut layout = make_layout(vec![glyph_at(0.5, 0), glyph_at(0.5, 3)]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0.5, 0.5]);
    }

    #[test]
    fn test_force_width_line_ends_after_its_last_cell() {
        let text_system =
            WindowTextSystem::new(Arc::new(TextSystem::new(Arc::new(NoopTextSystem::new()))));
        let shape = |text: &'static str, cell_width: Pixels| {
            let runs = [TextRun {
                len: text.len(),
                font: font("Lilex"),
                ..Default::default()
            }];
            text_system.shape_line(text.into(), px(10.), &runs, Some(cell_width))
        };

        // At 10px this text system advances 6px per character and 12px per emoji.
        // The emoji is wider than its cell and still fits inside the line.
        let widths = [("abc", 10.), ("ab😀", 10.), ("abc", 4.), ("", 10.)]
            .map(|(text, cell_width)| shape(text, px(cell_width)).width());
        assert_eq!(widths, [px(30.), px(32.), px(14.), px(0.)]);
        assert_eq!(shape("abc", px(10.)).x_for_index(3), px(30.));
    }

    #[test]
    fn test_wrap_ignores_the_sign_of_a_zero_wrap_width_in_the_cache() {
        let runs = [FontRun {
            len: 2,
            font_id: FontId(1),
        }];

        let cold_cache = LineLayoutCache::new(Arc::new(NoopTextSystem::new()), Arc::default());
        let cold = cold_cache.layout_wrapped_line("ab", px(0.), &runs, Some(px(0.)), None);

        let warm_cache = LineLayoutCache::new(Arc::new(NoopTextSystem::new()), Arc::default());
        warm_cache.layout_wrapped_line("ab", px(0.), &runs, Some(-px(0.)), None);
        let warm = warm_cache.layout_wrapped_line("ab", px(0.), &runs, Some(px(0.)), None);

        assert_eq!(warm.wrap_boundaries, cold.wrap_boundaries);
    }

    #[test]
    fn ordered_wrap_plans_only_break_at_shaped_graphemes() {
        let mut line = make_layout(vec![glyph_at(0., 0), glyph_at(1., 1), glyph_at(2., 2)]);
        line.runs.push(ShapedRun {
            font_id: FontId(1),
            glyphs: ShapedGlyphs::from_vec(vec![
                glyph_at(2., 2),
                glyph_at(2., 3),
                glyph_at(3., 5),
                glyph_at(4., 6),
                glyph_at(5., 7),
                glyph_at(6., 10),
            ]),
        });
        let text = "a e\u{301}  日月";
        line.len = text.len();
        line.width = px(7.);
        assert_wrap_parity(&line, text, px(3.), None);
        let mut skipped = make_layout(vec![glyph_at(0., 0), glyph_at(1., 1), glyph_at(2., 3)]);
        skipped.len = 4;
        assert_eq!(skipped.wrap_plan("a bc"), WrapPlan::InlinePreferred(0));
        assert_eq!(line.wrap_plan(text), line.indexed_wrap_plan(text));
        assert_eq!(skipped.wrap_plan("a bc"), skipped.indexed_wrap_plan("a bc"));
    }

    #[test]
    fn wrap_plan_is_lazy_and_shared_across_widths_and_frames() {
        let short_text = "one café two three four";
        let long_text = short_text.repeat(4);
        for (text, expect_heap) in [(short_text, false), (long_text.as_str(), true)] {
            let runs = [FontRun {
                len: text.len(),
                font_id: FontId(1),
            }];
            let cache = LineLayoutCache::new(Arc::new(NoopTextSystem::new()), Arc::default());
            let shape =
                |width, clamp| cache.layout_wrapped_line(text, px(14.), &runs, width, clamp);
            let plan = || {
                let state = cache.state.borrow();
                let line = state.lines.entries.values().next().unwrap();
                line.plan.get().cloned()
            };
            let plan_ptr = || {
                let state = cache.state.borrow();
                let line = state.lines.entries.values().next().unwrap();
                line.plan.get().and_then(WrapPlan::heap_ptr)
            };
            let unwrapped = shape(None, None);
            assert!(plan().is_none());
            assert_eq!(shape(Some(px(2000.)), None).row_count(), 1);
            assert!(plan().is_none());
            assert_eq!(shape(Some(px(30.)), Some(1)).row_count(), 1);
            assert!(plan().is_none());
            let narrow = shape(Some(px(30.)), None);
            let first = plan().unwrap();
            assert_eq!(first.heap_bytes() > 0, expect_heap);
            let first_ptr = plan_ptr();
            assert_eq!(first_ptr.is_some(), expect_heap);
            cache.finish_frame();
            let wide = shape(Some(px(70.)), None);
            assert!(wide.row_count() < narrow.row_count());
            assert!(Arc::ptr_eq(
                &unwrapped.unwrapped_layout,
                &wide.unwrapped_layout
            ));
            assert_eq!(plan(), Some(first));
            assert_eq!(plan_ptr(), first_ptr);
        }
    }

    #[test]
    fn test_wrap_cache_distinguishes_max_lines() {
        let text = "one two three four five six";
        let runs = [FontRun {
            len: text.len(),
            font_id: FontId(1),
        }];
        let cache = LineLayoutCache::new(Arc::new(NoopTextSystem::new()), Arc::default());

        let unclamped = cache.layout_wrapped_line(text, px(14.), &runs, Some(px(50.)), None);
        assert!(unclamped.wrap_boundaries.len() > 1);

        let clamped = cache.layout_wrapped_line(text, px(14.), &runs, Some(px(50.)), Some(1));
        assert!(clamped.wrap_boundaries.is_empty());
    }

    fn shape_numbered(cache: &LineLayoutCache, number: usize) -> Arc<WrappedLineLayout> {
        let text = format!("{number} one two three four five six seven");
        let runs = [FontRun {
            len: text.len(),
            font_id: FontId(1),
        }];
        cache.layout_wrapped_line(text, px(14.), &runs, Some(px(50.)), None)
    }

    /// Recomputes the size of the cache from its maps.
    fn measured_bytes(cache: &LineLayoutCache) -> usize {
        let state = cache.state.borrow();
        state
            .lines
            .entries
            .iter()
            .map(|(key, line)| line_bytes(key, &line.layout))
            .chain(
                state
                    .wrapped_lines
                    .entries
                    .iter()
                    .map(|(key, line)| wrapped_line_bytes(key, line)),
            )
            .sum()
    }

    /// Every cached wrapped line must share a line that is cached, or the budget
    /// would miss that line.
    fn assert_wrapped_lines_are_counted(cache: &LineLayoutCache) {
        let state = cache.state.borrow();
        for wrapped in state.wrapped_lines.entries.values() {
            assert!(
                state
                    .lines
                    .entries
                    .values()
                    .any(|line| Arc::ptr_eq(&line.layout, &wrapped.unwrapped_layout))
            );
        }
    }

    fn cache_with_budget(byte_budget: usize, font_generation: Arc<AtomicUsize>) -> LineLayoutCache {
        let mut cache = LineLayoutCache::new(Arc::new(NoopTextSystem::new()), font_generation);
        cache.byte_budget = byte_budget;
        cache
    }

    #[test]
    fn a_full_cache_returns_uncached_layouts() {
        let uncached = cache_with_budget(0, Arc::default());
        assert!(!Arc::ptr_eq(
            &shape_numbered(&uncached, 0),
            &shape_numbered(&uncached, 0)
        ));
        assert_eq!(measured_bytes(&uncached), 0);

        // A wrapped line is smaller than its unwrapped one, so some budgets have
        // room for the first and not for the second.
        let text = "a".repeat(200);
        let runs = [FontRun {
            len: text.len(),
            font_id: FontId(1),
        }];
        for budget in (0..16 * 1024).step_by(64) {
            let cache = cache_with_budget(budget, Arc::default());
            cache.layout_wrapped_line(&text, px(14.), &runs, Some(Pixels::MAX), None);
            assert_wrapped_lines_are_counted(&cache);
        }

        let budget = 16 * 1024;
        let cache = cache_with_budget(budget, Arc::default());
        let unbounded = cache_with_budget(usize::MAX, Arc::default());
        let lines = (0..100)
            .map(|number| shape_numbered(&cache, number))
            .collect::<Vec<_>>();
        for (number, line) in lines.iter().enumerate() {
            let expected = shape_numbered(&unbounded, number);
            assert_eq!(line.wrap_boundaries, expected.wrap_boundaries);
            assert_eq!(line.len(), expected.len());
        }
        let retained = cache.state.borrow().retained_bytes;
        assert_eq!(retained, measured_bytes(&cache));
        assert!(retained <= budget && retained > budget / 2, "{retained}");
        assert_wrapped_lines_are_counted(&cache);
        assert!(Arc::ptr_eq(&shape_numbered(&cache, 0), &lines[0]));
        assert!(!Arc::ptr_eq(&shape_numbered(&cache, 99), &lines[99]));
    }

    #[test]
    fn single_run_matches_split_style_with_soft_wraps() {
        let system =
            WindowTextSystem::new(Arc::new(TextSystem::new(Arc::new(NoopTextSystem::new()))));
        let text = "one café two three four";
        let run = TextRun {
            len: text.len(),
            color: crate::red(),
            background_color: Some(crate::blue()),
            ..Default::default()
        };
        let shape = |runs: &[TextRun]| {
            system
                .shape_text(text.into(), px(14.), runs, Some(px(45.)), Some(2))
                .unwrap()
                .remove(0)
        };
        let split = shape(&[
            TextRun {
                len: 4,
                ..run.clone()
            },
            TextRun {
                len: run.len - 4,
                ..run.clone()
            },
        ]);
        let single = shape(std::slice::from_ref(&run));
        assert_eq!(single.row_count(), 2);
        assert!(Arc::ptr_eq(&single.layout, &split.layout));
        assert_eq!(single.decoration_runs.len(), 1);
        let style = &single.decoration_runs[0];
        assert_eq!(style.len as usize, run.len);
        assert_eq!(style.color, run.color);
        assert_eq!(style.background_color, run.background_color);
    }

    #[test]
    fn wrap_fit_checks_out_of_order_glyphs_past_the_line_width() {
        let line = CachedLine {
            layout: Arc::new(LineLayout {
                len: 4,
                width: px(3.),
                ..make_layout(vec![
                    glyph_at(0., 0),
                    glyph_at(2., 1),
                    glyph_at(4., 2),
                    glyph_at(3., 3),
                ])
            }),
            plan: Default::default(),
        };
        let breaks = line.wrap_boundaries("abcd", px(3.), None);
        assert_eq!(
            breaks.as_slice(),
            &[WrapBoundary {
                run_ix: 0,
                glyph_ix: 1
            }]
        );
    }

    #[test]
    fn rewrapping_above_budget_keeps_the_lookup_text_borrowed() {
        #[derive(Clone, Copy)]
        struct Borrowed(&'static str);

        impl AsRef<str> for Borrowed {
            fn as_ref(&self) -> &str {
                self.0
            }
        }

        impl From<Borrowed> for SharedString {
            fn from(_: Borrowed) -> Self {
                panic!("unexpected allocation for an uncached wrap");
            }
        }

        let text = "one two three four five";
        let runs = [FontRun {
            len: text.len(),
            font_id: FontId(1),
        }];
        let mut cache = cache_with_budget(16 * 1024, Arc::default());
        let original = cache.layout_line(text, px(14.), &runs, None);
        cache.byte_budget = cache.state.borrow().retained_bytes;
        let wrapped =
            cache.layout_wrapped_line(Borrowed(text), px(14.), &runs, Some(px(45.)), None);
        assert!(Arc::ptr_eq(&original, &wrapped.unwrapped_layout));
        assert!(wrapped.row_count() > 1);
        assert_eq!(measured_bytes(&cache), cache.byte_budget);
    }

    #[test]
    fn wrapped_lines_leave_room_for_unwrapped_ones() {
        let budget = 128 * 1024;
        let cache = cache_with_budget(budget, Arc::default());
        let first = shape_numbered(&cache, 0);
        let lines = (1..60)
            .map(|number| shape_numbered(&cache, number))
            .collect::<Vec<_>>();
        assert!(Arc::ptr_eq(&shape_numbered(&cache, 0), &first));
        // Past its share of the budget a line is rewrapped, not reshaped.
        let last = &lines[58];
        let again = shape_numbered(&cache, 59);
        assert!(!Arc::ptr_eq(&again, last));
        assert!(Arc::ptr_eq(&again.unwrapped_layout, &last.unwrapped_layout));
        assert_eq!(again.wrap_boundaries, last.wrap_boundaries);
        assert_eq!(measured_bytes(&cache), cache.state.borrow().retained_bytes);
    }

    #[test]
    fn churn_and_font_replacement_stay_within_the_byte_budget() {
        let budget = 16 * 1024;
        let font_generation = Arc::new(AtomicUsize::new(0));
        let cache = cache_with_budget(budget, font_generation.clone());
        let held = shape_numbered(&cache, 0);
        for frame in 1..40 {
            if frame % 10 == 0 {
                font_generation.fetch_add(1, Ordering::Release);
                cache.layout_index();
                assert_eq!(cache.state.borrow().retained_bytes, 0);
            }
            let start = cache.layout_index();
            // More new lines than fit, so entries are refused and evicted.
            for number in 0..30 {
                shape_numbered(&cache, frame * 100 + number);
                let retained = cache.state.borrow().retained_bytes;
                assert!(retained <= budget, "{retained}");
                assert_eq!(retained, measured_bytes(&cache));
            }
            assert_wrapped_lines_are_counted(&cache);
            let end = cache.layout_index();
            cache.finish_frame();
            cache.reuse_layouts(start..end);
            assert_eq!(cache.state.borrow().retained_bytes, measured_bytes(&cache));
            cache.finish_frame();
        }
        // Once nothing uses them, all entries are evicted and new ones fit again.
        cache.finish_frame();
        cache.finish_frame();
        assert_eq!(cache.state.borrow().retained_bytes, 0);
        let line = shape_numbered(&cache, 1);
        assert!(Arc::ptr_eq(&shape_numbered(&cache, 1), &line));
        assert!(!Arc::ptr_eq(&shape_numbered(&cache, 0), &held));
    }

    #[test]
    fn shaped_glyphs_tracks_position_order_without_growing() {
        assert_eq!(
            size_of::<ShapedGlyphs>(),
            size_of::<(Vec<ShapedGlyph>, u8)>()
        );

        let mut ordered = ShapedGlyphs::default();
        assert_eq!(ordered.position_order, GlyphPositionOrder::NonDecreasing);
        ordered.push(glyph_at(0., 0));
        ordered.push(glyph_at(10., 1));
        ordered.push(glyph_at(10., 1));
        ordered.push(glyph_at(20., 2));
        assert_eq!(ordered.position_order, GlyphPositionOrder::NonDecreasing);

        let mut suffix = ShapedGlyphs::from_vec(vec![glyph_at(15., 3), glyph_at(25., 4)]);
        assert_eq!(suffix.position_order, GlyphPositionOrder::NonDecreasing);
        ordered.append(&mut suffix);
        assert_eq!(ordered.position_order, GlyphPositionOrder::Unordered);
        assert_eq!(suffix.position_order, GlyphPositionOrder::NonDecreasing);

        let (left, right) = ordered.split_at_index(2, px(10.));
        assert_eq!(left.position_order, GlyphPositionOrder::NonDecreasing);
        assert_eq!(right.position_order, GlyphPositionOrder::Unordered);

        let mut translated = ShapedGlyphs::from_vec(vec![glyph_at(0., 0), glyph_at(10., 1)]);
        translated.translate(4, px(5.));
        assert_eq!(translated.position_order, GlyphPositionOrder::NonDecreasing);
        translated.translate(0, px(f32::INFINITY));
        assert_eq!(translated.position_order, GlyphPositionOrder::Unordered);

        let mut mutated = ShapedGlyphs::from_vec(vec![glyph_at(0., 0), glyph_at(10., 1)]);
        let _ = mutated.positions_mut().next();
        assert_eq!(mutated.position_order, GlyphPositionOrder::Unordered);

        let nan_glyph = ShapedGlyphs::from_vec(vec![glyph_at(f32::NAN, 0)]);
        assert_eq!(nan_glyph.position_order, GlyphPositionOrder::Unordered);
    }

    #[test]
    fn binary_search_row_hit_testing_matches_linear_scan() {
        fn linear_index_for_x(row: PlacedRow<'_>, x: Pixels) -> usize {
            for (_, glyphs) in row.row.runs().rev() {
                for glyph in glyphs.iter().rev() {
                    if row.glyph_x(glyph) <= x {
                        return glyph.index;
                    }
                }
            }
            row.row.start.map_or(0, |at| row.row.layout.glyph(at).index)
        }

        fn linear_closest_index_for_x(row: PlacedRow<'_>, x: Pixels) -> usize {
            let mut previous = None;
            for (_, glyphs) in row.row.runs() {
                for glyph in glyphs {
                    let next_x = row.glyph_x(glyph);
                    if let Some((index, previous_x)) = previous {
                        if index == glyph.index {
                            continue;
                        }
                        if next_x >= x {
                            return if next_x - x < x - previous_x {
                                glyph.index
                            } else {
                                index
                            };
                        }
                    }
                    previous = Some((glyph.index, next_x));
                }
            }
            if let Some((index, previous_x)) = previous
                && row.end_x() - x >= x - previous_x
            {
                return index;
            }
            row.row.end_index()
        }

        let mut long_single_run = Vec::new();
        for i in 0..48usize {
            let x = (i * 8) as f32;
            let index = if i % 7 == 0 {
                // Multi-glyph cluster sharing one source byte index across increasing x.
                (i / 7) * 14
            } else if i % 7 == 1 {
                (i / 7) * 14
            } else {
                i * 2
            };
            long_single_run.push(glyph_at(x, index));
            if i % 11 == 5 {
                // Zero-advance combining mark at the same x and index.
                long_single_run.push(glyph_at(x, index));
            } else if i % 13 == 3 {
                // Distinct cluster sharing the exact same x position (zero-width advance).
                long_single_run.push(glyph_at(x, index + 1));
            }
        }
        assert!(long_single_run.len() >= BINARY_SEARCH_THRESHOLD);

        let mut long_rtl_run_a = Vec::new();
        let mut long_rtl_run_b = Vec::new();
        for i in 0..28usize {
            let x = (i * 9) as f32;
            let index = if i >= 26 { 60 } else { (60 - i) * 2 };
            long_rtl_run_a.push(glyph_at(x, index));
        }
        for i in 0..28usize {
            let x = ((28 + i) * 9) as f32;
            // First two glyphs continue the cluster from run A across the run boundary.
            let index = if i < 2 { 60 } else { (32 - i) * 2 };
            long_rtl_run_b.push(glyph_at(x, index));
        }
        assert!(long_rtl_run_a.len() >= BINARY_SEARCH_THRESHOLD);
        assert!(long_rtl_run_b.len() >= BINARY_SEARCH_THRESHOLD);

        let cases: Vec<(LineLayout, Vec<WrapBoundary>, GlyphPositionOrder)> = vec![
            // Short single run (below BINARY_SEARCH_THRESHOLD) with clusters and duplicate x.
            (
                LineLayout {
                    font_size: px(16.),
                    width: px(60.),
                    ascent: px(12.),
                    descent: px(4.),
                    runs: vec![ShapedRun {
                        font_id: FontId(0),
                        glyphs: ShapedGlyphs::from_vec(vec![
                            glyph_at(0., 0),
                            glyph_at(0., 0),
                            glyph_at(10., 0),
                            glyph_at(20., 3),
                            glyph_at(20., 4),
                            glyph_at(35., 5),
                            glyph_at(50., 6),
                        ]),
                    }],
                    len: 8,
                },
                vec![],
                GlyphPositionOrder::NonDecreasing,
            ),
            // Long single run (above BINARY_SEARCH_THRESHOLD) with clusters, combining marks, and wrapping.
            (
                LineLayout {
                    font_size: px(16.),
                    width: px(400.),
                    ascent: px(12.),
                    descent: px(4.),
                    runs: vec![ShapedRun {
                        font_id: FontId(0),
                        glyphs: ShapedGlyphs::from_vec(long_single_run),
                    }],
                    len: 100,
                },
                vec![WrapBoundary {
                    run_ix: 0,
                    glyph_ix: 26,
                }],
                GlyphPositionOrder::NonDecreasing,
            ),
            // Long multi-run RTL row with a cluster spanning across a run boundary.
            (
                LineLayout {
                    font_size: px(16.),
                    width: px(520.),
                    ascent: px(12.),
                    descent: px(4.),
                    runs: vec![
                        ShapedRun {
                            font_id: FontId(0),
                            glyphs: ShapedGlyphs::from_vec(long_rtl_run_a),
                        },
                        ShapedRun {
                            font_id: FontId(1),
                            glyphs: ShapedGlyphs::from_vec(long_rtl_run_b),
                        },
                    ],
                    len: 130,
                },
                vec![],
                GlyphPositionOrder::NonDecreasing,
            ),
            // Non-monotonic glyph x positions must fall back to the linear scan.
            (
                LineLayout {
                    font_size: px(16.),
                    width: px(50.),
                    ascent: px(12.),
                    descent: px(4.),
                    runs: vec![ShapedRun {
                        font_id: FontId(0),
                        glyphs: ShapedGlyphs::from_vec(vec![
                            glyph_at(0., 0),
                            glyph_at(25., 1),
                            glyph_at(15., 2),
                            glyph_at(40., 3),
                        ]),
                    }],
                    len: 4,
                },
                vec![],
                GlyphPositionOrder::Unordered,
            ),
        ];

        for (layout, boundaries, expected_order) in cases {
            let actual_order = if layout
                .runs
                .iter()
                .all(|run| run.glyphs.position_order == GlyphPositionOrder::NonDecreasing)
            {
                GlyphPositionOrder::NonDecreasing
            } else {
                GlyphPositionOrder::Unordered
            };
            assert_eq!(actual_order, expected_order);
            for origin_x in [px(0.), px(17.25)] {
                for align in [TextAlign::Left, TextAlign::Center, TextAlign::Right] {
                    let placed = PlacedLine::new(&layout, &boundaries, px(16.), align, px(120.))
                        .at(point(origin_x, px(0.)));
                    for row in placed.rows() {
                        let mut probes = vec![
                            px(-10.),
                            px(f32::NEG_INFINITY),
                            px(f32::INFINITY),
                            px(f32::NAN),
                            row.origin.x - px(1.),
                            row.origin.x,
                            row.end_x(),
                            row.end_x() + px(1.),
                        ];
                        for (_, glyphs) in row.row.runs() {
                            for glyph in glyphs {
                                let gx = row.glyph_x(glyph);
                                probes.push(px(gx.0.next_down()));
                                probes.push(gx);
                                probes.push(px(gx.0.next_up()));
                                probes.push(gx + px(5.));
                            }
                        }
                        for x in probes {
                            assert_eq!(
                                row.index_for_x(x),
                                linear_index_for_x(row, x),
                                "index_for_x mismatch at x={x:?}, align={align:?}"
                            );
                            assert_eq!(
                                row.closest_index_for_x(x),
                                linear_closest_index_for_x(row, x),
                                "closest_index_for_x mismatch at x={x:?}, align={align:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ReferenceBreak {
        Continuation,
        Emergency,
        Preferred,
    }

    fn reference_wrap_plan(layout: &LineLayout, text: &str) -> Vec<ReferenceBreak> {
        let mut cluster_starts = vec![text.len(); text.len()];
        let mut break_indices = Vec::new();
        for glyph in layout.runs.iter().flat_map(|run| &run.glyphs) {
            cluster_starts[glyph.index] = glyph.index;
        }
        if !text.is_ascii() {
            let mut start = 0;
            for (index, grapheme) in text.grapheme_indices(true) {
                if cluster_starts[index] == index {
                    start = index;
                }
                for (offset, _) in grapheme.char_indices().skip(1) {
                    cluster_starts[index + offset] = start;
                }
            }
        }
        break_indices.extend(
            LineWrapper::break_indices(text).filter(|&i| cluster_starts.get(i) == Some(&i)),
        );
        let mut current_segment: Option<Range<usize>> = None;
        let mut previous = None;
        let mut plan = Vec::new();
        for glyph in layout.runs.iter().flat_map(|run| &run.glyphs) {
            let index = cluster_starts[glyph.index];
            if previous.replace(index) == Some(index) {
                plan.push(ReferenceBreak::Continuation);
                continue;
            }
            let byte = text.as_bytes()[index];
            let mut choice = ReferenceBreak::Emergency;
            if byte != b' '
                && current_segment
                    .as_ref()
                    .is_none_or(|segment| !segment.contains(&index))
            {
                let segment = break_indices.partition_point(|break_index| *break_index <= index);
                if current_segment.is_some() {
                    choice = ReferenceBreak::Preferred;
                }
                let start = segment
                    .checked_sub(1)
                    .and_then(|previous| break_indices.get(previous))
                    .copied()
                    .unwrap_or(0);
                let end = break_indices.get(segment).copied().unwrap_or(text.len());
                current_segment = Some(start..end);
            }
            plan.push(choice);
        }
        plan
    }

    fn reference_wrap_linear(
        layout: &LineLayout,
        text: &str,
        wrap_width: Pixels,
        max_lines: Option<usize>,
    ) -> SmallVec<[WrapBoundary; 1]> {
        use super::super::line_wrapper::WrapState;

        let plan = reference_wrap_plan(layout, text);
        let mut boundaries = SmallVec::new();
        let mut wrapping = WrapState::new(WrapBoundary {
            run_ix: 0,
            glyph_ix: 0,
        });
        let mut glyphs = layout
            .runs
            .iter()
            .enumerate()
            .flat_map(|(run_ix, run)| {
                run.glyphs.iter().enumerate().map(move |(glyph_ix, glyph)| {
                    (WrapBoundary { run_ix, glyph_ix }, glyph.position.x)
                })
            })
            .zip(&plan)
            .filter_map(|((at, x), &choice)| {
                (choice != ReferenceBreak::Continuation).then_some((at, choice, x))
            })
            .peekable();
        while let Some((boundary, choice, x)) = glyphs.next() {
            if choice == ReferenceBreak::Preferred {
                wrapping.prefer((boundary, x));
            }
            let next_x = glyphs.peek().map_or(layout.width, |(_, _, x)| *x);
            while let Some((boundary, _)) = wrapping.next_break((boundary, x), next_x, wrap_width) {
                if let Some(max_lines) = max_lines
                    && boundaries.len() >= max_lines.saturating_sub(1)
                {
                    return boundaries;
                }
                boundaries.push(boundary);
            }
        }
        boundaries
    }

    fn assert_wrap_parity(
        layout: &LineLayout,
        text: &str,
        wrap_width: Pixels,
        max_lines: Option<usize>,
    ) {
        let plan = layout.wrap_plan(text);
        let ref_plan = reference_wrap_plan(layout, text);
        let bitsets = plan.bitsets();
        let (preferred, continuation) = bitsets.slices();
        for (ix, &expected) in ref_plan.iter().enumerate() {
            let word = ix / 64;
            let bit = 1u64 << (ix % 64);
            let is_cont = continuation.is_some_and(|bits| bits[word] & bit != 0);
            let is_pref = preferred[word] & bit != 0;
            let actual = if is_cont {
                ReferenceBreak::Continuation
            } else if is_pref {
                ReferenceBreak::Preferred
            } else {
                ReferenceBreak::Emergency
            };
            assert_eq!(actual, expected, "plan mismatch at glyph {ix}");
        }

        let fast = layout.wrap(&plan, wrap_width, max_lines);
        let linear = layout.wrap_linear(&plan, wrap_width, max_lines);
        let reference = reference_wrap_linear(layout, text, wrap_width, max_lines);
        assert_eq!(
            fast, linear,
            "wrap vs wrap_linear mismatch at width={wrap_width:?}, max_lines={max_lines:?}"
        );
        assert_eq!(
            fast, reference,
            "wrap vs reference mismatch at width={wrap_width:?}, max_lines={max_lines:?}"
        );

        let cached = CachedLine {
            layout: Arc::new(LineLayout {
                font_size: layout.font_size,
                width: layout.width,
                ascent: layout.ascent,
                descent: layout.descent,
                runs: layout.runs.clone(),
                len: layout.len,
            }),
            plan: Default::default(),
        };
        let cached_breaks = cached.wrap_boundaries(text, wrap_width, max_lines);
        assert_eq!(
            cached_breaks, fast,
            "CachedLine::wrap_boundaries mismatch at width={wrap_width:?}, max_lines={max_lines:?}"
        );
    }

    #[test]
    fn wrap_plan_compact_layout_and_heap_accounting() {
        assert_eq!(size_of::<WrapPlan>(), 16);
        assert_eq!(size_of::<std::cell::OnceCell<WrapPlan>>(), 16);
        assert_eq!(size_of::<CachedLine>(), 24);

        for glyph_count in [0usize, 1, 31, 32, 33, 63, 64, 65, 128, 129] {
            for with_continuations in [false, true] {
                if glyph_count < 2 && with_continuations {
                    continue;
                }
                let mut text = String::new();
                let mut glyphs = Vec::with_capacity(glyph_count);
                for i in 0..glyph_count {
                    let start = text.len();
                    if with_continuations && (i == 1 || i == glyph_count - 1) {
                        text.push('\u{301}');
                        let base_index = glyphs.last().map_or(start, |g: &ShapedGlyph| g.index);
                        glyphs.push(glyph_at(i as f32 * 8., base_index));
                    } else {
                        text.push(if i % 5 == 2 { ' ' } else { 'a' });
                        glyphs.push(glyph_at(i as f32 * 8., start));
                    }
                }
                let mut layout = make_layout(glyphs);
                layout.len = text.len();
                layout.width = px(glyph_count as f32 * 8.);
                let plan = layout.wrap_plan(&text);

                if glyph_count <= 32 {
                    assert_eq!(plan.heap_bytes(), 0);
                    assert_eq!(plan.heap_ptr(), None);
                    assert_eq!(WrapPlan::max_heap_bytes(glyph_count), 0);
                } else if glyph_count <= 64 {
                    let max_bytes = size_of::<HeapWrapPlan>() + 16;
                    assert_eq!(WrapPlan::max_heap_bytes(glyph_count), max_bytes);
                    if with_continuations {
                        assert_eq!(plan.heap_bytes(), max_bytes);
                        assert!(plan.heap_ptr().is_some());
                    } else {
                        assert_eq!(plan.heap_bytes(), 0);
                        assert_eq!(plan.heap_ptr(), None);
                    }
                } else {
                    let words = glyph_count.div_ceil(64);
                    let expected_bytes = size_of::<HeapWrapPlan>()
                        + words * size_of::<u64>() * if with_continuations { 2 } else { 1 };
                    assert_eq!(plan.heap_bytes(), expected_bytes);
                    assert!(plan.heap_ptr().is_some());
                    assert_eq!(
                        WrapPlan::max_heap_bytes(glyph_count),
                        size_of::<HeapWrapPlan>() + 2 * words * size_of::<u64>()
                    );
                }
                assert!(plan.heap_bytes() <= WrapPlan::max_heap_bytes(glyph_count));
                assert_wrap_parity(&layout, &text, px(50.), None);
            }
        }
    }

    #[test]
    fn wrap_fast_path_edge_cases_match_linear() {
        // 1. Non-zero and negative initial glyph x with row 0 start_x = 0.0.
        for first_x in [-5.0f32, 0.0, 5.0] {
            let text = "aa bbbb cc";
            let glyphs = text
                .char_indices()
                .enumerate()
                .map(|(i, (byte_ix, _))| glyph_at(first_x + i as f32 * 10., byte_ix))
                .collect();
            let mut layout = make_layout(glyphs);
            layout.len = text.len();
            layout.width = px(first_x + text.len() as f32 * 10.);
            for width in [
                -5.,
                -0.,
                0.,
                5.,
                20.,
                35.,
                100.,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ] {
                for max_lines in [None, Some(0), Some(1), Some(2), Some(3)] {
                    assert_wrap_parity(&layout, text, px(width), max_lines);
                }
            }
        }

        // 2. Oversized word after a preferred break + retry at max_lines, spanning <= 64 and > 64 glyphs.
        {
            // Narrow prefix + preferred break + wide glyph forcing immediate emergency retry
            // (`pref_ix < overflow_ix` and `end(overflow_ix) - x(pref_ix) > wrap_width`).
            let short_retry_text = "a bWWWW";
            let short_retry_advances = [5.0f32, 5.0, 5.0, 25.0, 5.0, 5.0, 5.0];
            let mut rx = 0.0f32;
            let short_retry_glyphs = short_retry_text
                .char_indices()
                .zip(short_retry_advances)
                .map(|((byte_ix, _), adv)| {
                    let g = glyph_at(rx, byte_ix);
                    rx += adv;
                    g
                })
                .collect();
            let mut short_retry_layout = make_layout(short_retry_glyphs);
            short_retry_layout.len = short_retry_text.len();
            short_retry_layout.width = px(rx);
            for width in [15., 20., 25., 30.] {
                for max_lines in [None, Some(1), Some(2), Some(3)] {
                    assert_wrap_parity(&short_retry_layout, short_retry_text, px(width), max_lines);
                }
            }

            // Same emergency-retry condition past the 64-glyph boundary (word 1).
            let mut long_retry_text = "a ".repeat(33);
            long_retry_text.push_str("bWWWW");
            let mut lrx = 0.0f32;
            let long_retry_glyphs = long_retry_text
                .char_indices()
                .map(|(byte_ix, ch)| {
                    let adv = if ch == 'W' { 40.0 } else { 5.0 };
                    let g = glyph_at(lrx, byte_ix);
                    lrx += adv;
                    g
                })
                .collect();
            let mut long_retry_layout = make_layout(long_retry_glyphs);
            long_retry_layout.len = long_retry_text.len();
            long_retry_layout.width = px(lrx);
            for width in [335., 340., 350.] {
                for max_lines in [None, Some(2), Some(3)] {
                    assert_wrap_parity(&long_retry_layout, &long_retry_text, px(width), max_lines);
                }
            }

            let mut text = String::from("a ");
            text.push_str(&"x".repeat(70));
            text.push_str(" bb ");
            text.push_str(&"y".repeat(66));
            let glyphs = text
                .char_indices()
                .enumerate()
                .map(|(i, (byte_ix, _))| glyph_at(i as f32 * 10., byte_ix))
                .collect();
            let mut layout = make_layout(glyphs);
            layout.len = text.len();
            layout.width = px(text.len() as f32 * 10.);
            for width in [5., 10., 25., 50., 640., 650., 1000.] {
                for max_lines in [None, Some(1), Some(2), Some(3), Some(5)] {
                    assert_wrap_parity(&layout, &text, px(width), max_lines);
                }
            }
        }

        // 3. Multi-word continuation cluster (> 64 combining marks) and boundary straddling 64/65.
        {
            let mut text = String::from("ab ");
            let base_ix = text.len();
            text.push('a');
            for _ in 0..70 {
                text.push('\u{301}');
            }
            text.push_str(" cd ef");
            let mut glyphs = Vec::new();
            for (i, (byte_ix, ch)) in text.char_indices().enumerate() {
                let cluster_ix = if ch == '\u{301}' { base_ix } else { byte_ix };
                glyphs.push(glyph_at(i as f32 * 4., cluster_ix));
            }
            let mut layout = make_layout(glyphs);
            layout.len = text.len();
            layout.width = px(text.chars().count() as f32 * 4.);
            for width in [0., 8., 16., 40., 260., 300.] {
                for max_lines in [None, Some(2), Some(4)] {
                    assert_wrap_parity(&layout, &text, px(width), max_lines);
                }
            }
        }

        // 4. Multi-word last_preferred across word 0, 1, and 2 (indices 1, 63, 64, 65, 127, 128, 130).
        {
            let mut text = String::new();
            for i in 0..140 {
                if matches!(i, 1 | 63 | 64 | 65 | 127 | 128 | 130) {
                    text.push(' ');
                } else {
                    text.push('a');
                }
            }
            let glyphs = text
                .char_indices()
                .enumerate()
                .map(|(i, (byte_ix, _))| glyph_at(i as f32 * 10., byte_ix))
                .collect();
            let mut layout = make_layout(glyphs);
            layout.len = text.len();
            layout.width = px(1400.);
            for width in [150., 620., 630., 640., 650., 660., 1290.] {
                assert_wrap_parity(&layout, &text, px(width), None);
            }
        }

        // 5. Fast-path fallbacks: self.width < last_x, non-finite self.width, Unordered, multi-run, empty.
        {
            let text = "abcd efgh";
            let mut layout = make_layout(vec![
                glyph_at(0., 0),
                glyph_at(10., 1),
                glyph_at(20., 2),
                glyph_at(30., 3),
                glyph_at(40., 4),
                glyph_at(50., 5),
                glyph_at(60., 6),
                glyph_at(70., 7),
                glyph_at(80., 8),
            ]);
            layout.len = text.len();

            // self.width < last_x
            layout.width = px(75.);
            assert_wrap_parity(&layout, text, px(75.), None);
            assert_wrap_parity(&layout, text, px(45.), None);

            // self.width == INFINITY
            layout.width = px(f32::INFINITY);
            assert_wrap_parity(&layout, text, px(45.), None);

            // Unordered positions
            let mut unordered = make_layout(vec![
                glyph_at(0., 0),
                glyph_at(30., 1),
                glyph_at(15., 2),
                glyph_at(40., 3),
                glyph_at(50., 4),
                glyph_at(60., 5),
            ]);
            unordered.len = 6;
            unordered.width = px(60.);
            assert_wrap_parity(&unordered, "ab cde", px(25.), None);

            // Multi-run layout
            let mut multi = LineLayout {
                font_size: px(16.),
                width: px(90.),
                ascent: px(12.),
                descent: px(4.),
                runs: vec![
                    ShapedRun {
                        font_id: FontId(0),
                        glyphs: ShapedGlyphs::from_vec(vec![
                            glyph_at(0., 0),
                            glyph_at(10., 1),
                            glyph_at(20., 2),
                            glyph_at(30., 3),
                            glyph_at(40., 4),
                        ]),
                    },
                    ShapedRun {
                        font_id: FontId(1),
                        glyphs: ShapedGlyphs::from_vec(vec![
                            glyph_at(50., 5),
                            glyph_at(60., 6),
                            glyph_at(70., 7),
                            glyph_at(80., 8),
                        ]),
                    },
                ],
                len: text.len(),
            };
            assert_wrap_parity(&multi, text, px(35.), None);
            multi.runs[0].glyphs = ShapedGlyphs::default();
            assert_wrap_parity(&multi, text, px(35.), None);

            // Empty layout
            let empty = LineLayout::default();
            assert_wrap_parity(&empty, "", px(10.), None);

            // Multi-run word-boundary crossings in `wrap_linear` (63, 64, 65, 128, 129 glyphs).
            for count in [63usize, 64, 65, 128, 129] {
                let mut text = String::new();
                let mut run_a = Vec::new();
                let mut run_b = Vec::new();
                for i in 0..count {
                    let start = text.len();
                    let ch = if i % 6 == 3 {
                        ' '
                    } else if i % 7 == 2 {
                        '\u{301}'
                    } else {
                        'a'
                    };
                    text.push(ch);
                    let index = if ch == '\u{301}' {
                        run_a
                            .last()
                            .or_else(|| run_b.last())
                            .map_or(start, |g: &ShapedGlyph| g.index)
                    } else {
                        start
                    };
                    let glyph = glyph_at(i as f32 * 8., index);
                    if i < count / 2 {
                        run_a.push(glyph);
                    } else {
                        run_b.push(glyph);
                    }
                }
                let boundary_multi = LineLayout {
                    font_size: px(14.),
                    width: px(count as f32 * 8.),
                    ascent: px(11.),
                    descent: px(3.),
                    runs: vec![
                        ShapedRun {
                            font_id: FontId(0),
                            glyphs: ShapedGlyphs::from_vec(run_a),
                        },
                        ShapedRun {
                            font_id: FontId(1),
                            glyphs: ShapedGlyphs::from_vec(run_b),
                        },
                    ],
                    len: text.len(),
                };
                for width in [24., 120., 512.] {
                    assert_wrap_parity(&boundary_multi, &text, px(width), None);
                }
            }
        }
    }

    #[test]
    fn cache_budget_accounts_for_long_lines_with_and_without_continuations() {
        let cache = cache_with_budget(128 * 1024, Arc::default());
        for text in [
            "a ".repeat(40),
            "a\u{301} ".repeat(40),
            "a".repeat(200),
            "a\u{301}".repeat(100),
        ] {
            let runs = [FontRun {
                len: text.len(),
                font_id: FontId(1),
            }];
            let unwrapped = cache.layout_line(&text, px(14.), &runs, None);
            assert_eq!(cache.state.borrow().retained_bytes, measured_bytes(&cache));
            let wrapped = cache.layout_wrapped_line(&text, px(14.), &runs, Some(px(50.)), None);
            assert!(Arc::ptr_eq(&unwrapped, &wrapped.unwrapped_layout));
            assert_eq!(cache.state.borrow().retained_bytes, measured_bytes(&cache));
        }
        cache.finish_frame();
        cache.finish_frame();
        assert_eq!(cache.state.borrow().retained_bytes, 0);
        assert_eq!(measured_bytes(&cache), 0);
    }

    proptest! {
        #[test]
        fn wrap_fast_path_matches_linear_wrap_state(
            tokens in prop::collection::vec((
                prop::sample::select(vec![
                    "a", "ab", "abcde", " ", "a\u{301}", "a\u{301}\u{302}", "か\u{3099}", "👍🏽", "א", "你"
                ]),
                prop::collection::vec(0u8..=40, 1..=3),
                any::<bool>(),
            ), 0..=85),
            single_run in any::<bool>(),
            initial_x in -4i8..=8,
            unordered_flip in prop_oneof![3 => Just(None), 1 => (0usize..160).prop_map(Some)],
            width_delta in prop_oneof![3 => 0i8..=10, 1 => -3i8..=-1],
            queries in prop::collection::vec((
                prop_oneof![
                    Just(0.0f32),
                    Just(-0.0f32),
                    Just(-12.0f32),
                    Just(f32::NAN),
                    Just(f32::INFINITY),
                    Just(f32::NEG_INFINITY),
                    (1u16..=80).prop_map(f32::from),
                    (81u16..=400).prop_map(f32::from),
                ],
                prop::option::of(0usize..=5),
            ), 1..=6),
        ) {
            let mut text = String::new();
            let mut runs = vec![ShapedRun { font_id: FontId(0), glyphs: ShapedGlyphs::default() }];
            let mut x = f32::from(initial_x);
            let mut glyph_total = 0usize;
            for (ix, (token, advances, multi_glyph)) in tokens.into_iter().enumerate() {
                let start_ix = text.len();
                text.push_str(token);
                if !single_run && ix % 17 == 16 && !runs.last().unwrap().glyphs.is_empty() {
                    runs.push(ShapedRun {
                        font_id: FontId(runs.len()),
                        glyphs: ShapedGlyphs::default(),
                    });
                }
                let run = runs.last_mut().unwrap();
                if multi_glyph && token.chars().count() > 1 {
                    for (sub_i, (offset, _)) in token.char_indices().enumerate() {
                        run.glyphs.push(glyph_at(x, start_ix + offset));
                        x += f32::from(advances[sub_i % advances.len()]);
                        glyph_total += 1;
                    }
                } else {
                    run.glyphs.push(glyph_at(x, start_ix));
                    x += f32::from(advances[0]);
                    glyph_total += 1;
                }
            }
            if let Some(flip_ix) = unordered_flip && glyph_total > 2 {
                let target = flip_ix % (glyph_total - 1);
                let mut seen = 0usize;
                for run in &mut runs {
                    let len = run.glyphs.len();
                    if target < seen + len {
                        let local = target - seen;
                        let mut vec = std::mem::take(&mut run.glyphs).into_vec();
                        if local + 1 < vec.len() {
                            vec[local].position.x += px(15.);
                        } else if local > 0 {
                            vec[local].position.x -= px(15.);
                        }
                        run.glyphs = ShapedGlyphs::from_vec(vec);
                        break;
                    }
                    seen += len;
                }
            }
            let last_x = runs
                .iter()
                .flat_map(|run| run.glyphs.iter())
                .map(|g| g.position.x.0)
                .reduce(f32::max)
                .unwrap_or(0.0);
            let layout = LineLayout {
                font_size: px(14.),
                width: px((last_x + f32::from(width_delta)).max(0.0)),
                ascent: px(11.),
                descent: px(3.),
                runs,
                len: text.len(),
            };
            let plan = layout.wrap_plan(&text);
            for (width, max_lines) in queries {
                let fast = layout.wrap(&plan, px(width), max_lines);
                let linear = layout.wrap_linear(&plan, px(width), max_lines);
                let reference = reference_wrap_linear(&layout, &text, px(width), max_lines);
                prop_assert_eq!(&fast, &linear);
                prop_assert_eq!(&fast, &reference);
            }
        }
    }

    #[test]
    fn wrap_rtl_compact_plans_match_reference() {
        use super::super::line_wrapper::WrapState;

        fn reference_rtl_boundaries(
            layout: &LineLayout,
            text: &str,
            wrap_width: Pixels,
            max_lines: Option<usize>,
        ) -> SmallVec<[WrapBoundary; 1]> {
            let mut cluster_starts = vec![text.len(); text.len()];
            for glyph in layout.runs.iter().flat_map(|run| &run.glyphs) {
                cluster_starts[glyph.index] = glyph.index;
            }
            if !text.is_ascii() {
                let mut start = 0;
                for (index, grapheme) in text.grapheme_indices(true) {
                    if cluster_starts[index] == index {
                        start = index;
                    }
                    for (offset, _) in grapheme.char_indices().skip(1) {
                        cluster_starts[index + offset] = start;
                    }
                }
            }
            let mut break_indices: Vec<usize> = LineWrapper::break_indices(text)
                .filter(|&i| cluster_starts.get(i) == Some(&i))
                .collect();
            let mut previous = None;
            let mut plan = Vec::new();
            for glyph in layout.runs.iter().flat_map(|run| &run.glyphs) {
                let index = cluster_starts[glyph.index];
                if previous.replace(index) == Some(index) {
                    plan.push(ReferenceBreak::Continuation);
                    continue;
                }
                while break_indices.last().is_some_and(|&offset| offset > index) {
                    break_indices.pop();
                }
                plan.push(if break_indices.last() == Some(&index) {
                    ReferenceBreak::Preferred
                } else {
                    ReferenceBreak::Emergency
                });
            }
            let glyphs = layout.runs.iter().enumerate().flat_map(|(run_ix, run)| {
                run.glyphs.iter().enumerate().map(move |(glyph_ix, glyph)| {
                    (WrapBoundary { run_ix, glyph_ix }, glyph.position.x)
                })
            });
            let mut boundaries = SmallVec::new();
            let mut right = (
                cmp::Reverse(WrapBoundary {
                    run_ix: layout.runs.len(),
                    glyph_ix: 0,
                }),
                -layout.width,
            );
            let mut wrapping = WrapState::at(right);
            'clusters: for ((at, x), &choice) in glyphs.rev().zip(plan.iter().rev()) {
                if choice == ReferenceBreak::Continuation {
                    continue;
                }
                if choice == ReferenceBreak::Preferred {
                    wrapping.prefer(right);
                }
                let end = -x;
                while let Some((cmp::Reverse(boundary), _)) =
                    wrapping.next_break(right, end, wrap_width)
                {
                    if max_lines.is_some_and(|limit| boundaries.len() >= limit.saturating_sub(1)) {
                        break 'clusters;
                    }
                    boundaries.push(boundary);
                }
                right = (cmp::Reverse(at), end);
            }
            boundaries.reverse();
            boundaries
        }

        for glyph_count in [16usize, 32, 33, 64, 65, 130] {
            for with_continuations in [false, true] {
                let mut text = String::new();
                let mut word_indices = Vec::new();
                for i in 0..glyph_count {
                    let start = text.len();
                    if with_continuations && (i == 2 || i == glyph_count - 2) {
                        text.push('\u{064E}');
                    } else if i % 6 == 3 {
                        text.push(' ');
                        word_indices.push(start);
                    } else {
                        text.push('ب');
                        word_indices.push(start);
                    }
                }
                let mut glyphs = Vec::with_capacity(glyph_count);
                let mut chars: Vec<(usize, char)> = text.char_indices().collect();
                chars.reverse();
                let mut x = 0.0f32;
                for (offset, ch) in chars {
                    if ch == '\u{064E}' {
                        let base = word_indices
                            .iter()
                            .copied()
                            .rfind(|&b| b < offset)
                            .unwrap_or(offset);
                        glyphs.push(glyph_at(x, base));
                    } else {
                        glyphs.push(glyph_at(x, offset));
                        x += 8.0;
                    }
                }
                let mut layout = make_layout(glyphs);
                layout.len = text.len();
                layout.width = px(x);
                assert!(
                    layout.is_rtl(),
                    "expected RTL layout for count={glyph_count}"
                );
                let plan = layout.wrap_plan(&text);
                for width in [px(24.), px(48.), px(96.), px(x)] {
                    for max_lines in [None, Some(1), Some(2), Some(3)] {
                        assert_eq!(
                            layout.wrap(&plan, width, max_lines),
                            reference_rtl_boundaries(&layout, &text, width, max_lines),
                            "count={glyph_count}, cont={with_continuations}, width={width:?}, max_lines={max_lines:?}"
                        );
                    }
                }
            }
        }
    }

    fn reference_selection_bounds(
        placed: PlacedLine<'_>,
        range: Range<usize>,
    ) -> Vec<Bounds<Pixels>> {
        if range.start >= range.end || range.start > placed.layout.len {
            return Vec::new();
        }
        let range_end = range.end.min(placed.layout.len);
        let mut fragments = Vec::new();
        for row in placed.rows() {
            let mut span: Option<(Pixels, Pixels, usize)> = None;
            for cluster in row.paint_clusters() {
                if cluster.index >= range.start && cluster.index < range_end {
                    span = Some(match span {
                        Some((left, right, min_index)) => (
                            left.min(cluster.left),
                            right.max(cluster.right),
                            min_index.min(cluster.index),
                        ),
                        None => (cluster.left, cluster.right, cluster.index),
                    });
                } else if let Some((left, right, min_index)) = span.take() {
                    fragments.push((
                        min_index,
                        Bounds::from_corners(
                            point(left.min(right), row.origin.y),
                            point(left.max(right), row.origin.y + placed.line_height),
                        ),
                    ));
                }
            }
            if let Some((left, right, min_index)) = span {
                fragments.push((
                    min_index,
                    Bounds::from_corners(
                        point(left.min(right), row.origin.y),
                        point(left.max(right), row.origin.y + placed.line_height),
                    ),
                ));
            }
        }
        fragments.sort_by_key(|(min_index, _)| *min_index);
        fragments.into_iter().map(|(_, bounds)| bounds).collect()
    }

    fn reference_line_visual_index_from(
        layout: &LineLayout,
        index: usize,
        direction: VisualCaretDirection,
        count: usize,
    ) -> Option<usize> {
        let clusters = line_clusters(layout);
        if clusters.paint.is_empty() {
            return (index == 0 && count == 0).then_some(0);
        }
        let indices = logical_cluster_indices(&clusters);
        let current = snap_cluster_index(&indices, index, layout.len)?;
        if count == 0 {
            return Some(current);
        }
        let stops = visual_caret_stops(&clusters, &clusters, &indices, layout.len, layout.width);
        let current = if stops.contains(&current) {
            current
        } else if current == layout.len {
            *stops.last()?
        } else {
            current
        };
        visual_index_from_stops(&stops, current, direction, count)
    }

    #[test]
    fn selection_bounds_fast_paths_match_reference_across_ltr_rtl_and_mixed() {
        // Multi-run LTR with empty run, multi-glyph cluster, and gaps (ligatures).
        let ltr_layout = LineLayout {
            font_size: px(16.),
            width: px(120.),
            ascent: px(12.),
            descent: px(4.),
            runs: vec![
                ShapedRun {
                    font_id: FontId(0),
                    glyphs: ShapedGlyphs::from_vec(vec![
                        glyph_at(0., 0),
                        glyph_at(8., 0),
                        glyph_at(16., 2),
                        glyph_at(24., 5),
                    ]),
                },
                ShapedRun {
                    font_id: FontId(1),
                    glyphs: ShapedGlyphs::from_vec(vec![]),
                },
                ShapedRun {
                    font_id: FontId(2),
                    glyphs: ShapedGlyphs::from_vec(vec![
                        glyph_at(36., 5),
                        glyph_at(48., 6),
                        glyph_at(60., 7),
                        glyph_at(72., 8),
                        glyph_at(84., 10),
                        glyph_at(96., 11),
                    ]),
                },
            ],
            len: 12,
        };
        let ltr_wraps = vec![
            WrapBoundary {
                run_ix: 0,
                glyph_ix: 3,
            },
            WrapBoundary {
                run_ix: 2,
                glyph_ix: 2,
            },
            WrapBoundary {
                run_ix: 2,
                glyph_ix: 4,
            },
        ];

        // Multi-run RTL (descending byte indices, ascending x).
        let rtl_layout = LineLayout {
            font_size: px(16.),
            width: px(100.),
            ascent: px(12.),
            descent: px(4.),
            runs: vec![
                ShapedRun {
                    font_id: FontId(0),
                    glyphs: ShapedGlyphs::from_vec(vec![
                        glyph_at(0., 10),
                        glyph_at(10., 10),
                        glyph_at(20., 8),
                        glyph_at(30., 6),
                    ]),
                },
                ShapedRun {
                    font_id: FontId(1),
                    glyphs: ShapedGlyphs::from_vec(vec![
                        glyph_at(40., 4),
                        glyph_at(55., 2),
                        glyph_at(70., 0),
                    ]),
                },
            ],
            len: 12,
        };
        let rtl_wraps = vec![
            WrapBoundary {
                run_ix: 0,
                glyph_ix: 2,
            },
            WrapBoundary {
                run_ix: 1,
                glyph_ix: 1,
            },
        ];

        // Mixed bidi with non-consecutive duplicate cluster index to exercise SeenClusterIndices.
        let mixed_layout = LineLayout {
            font_size: px(16.),
            width: px(110.),
            ascent: px(12.),
            descent: px(4.),
            runs: vec![ShapedRun {
                font_id: FontId(0),
                glyphs: ShapedGlyphs::from_vec(vec![
                    glyph_at(0., 0),
                    glyph_at(10., 1),
                    glyph_at(20., 6),
                    glyph_at(30., 4),
                    glyph_at(40., 2),
                    glyph_at(50., 6),
                    glyph_at(60., 8),
                    glyph_at(70., 9),
                ]),
            }],
            len: 10,
        };

        // Large mixed line (> 8192 bytes) to exercise SeenClusterIndices::Heap promotion.
        let large_mixed_layout = LineLayout {
            font_size: px(16.),
            width: px(80.),
            ascent: px(12.),
            descent: px(4.),
            runs: vec![ShapedRun {
                font_id: FontId(0),
                glyphs: ShapedGlyphs::from_vec(vec![
                    glyph_at(0., 0),
                    glyph_at(15., 9000),
                    glyph_at(30., 100),
                    glyph_at(45., 9000),
                    glyph_at(60., 9050),
                ]),
            }],
            len: 9100,
        };

        for (layout, boundaries) in [
            (&ltr_layout, &[][..]),
            (&ltr_layout, &ltr_wraps[..]),
            (&rtl_layout, &[][..]),
            (&rtl_layout, &rtl_wraps[..]),
            (&mixed_layout, &[][..]),
        ] {
            for align in [TextAlign::Left, TextAlign::Center, TextAlign::Right] {
                let placed = PlacedLine::new(layout, boundaries, px(20.), align, px(200.))
                    .at(point(px(12.5), px(4.)));
                for start in 0..=layout.len + 1 {
                    for end in 0..=layout.len + 1 {
                        assert_eq!(
                            placed.selection_bounds(start..end),
                            reference_selection_bounds(placed, start..end),
                            "selection_bounds mismatch for {start}..{end}, align={align:?}"
                        );
                    }
                }
            }
        }

        let large_placed =
            PlacedLine::new(&large_mixed_layout, &[], px(20.), TextAlign::Left, px(200.));
        for range in [0..9100, 50..9010, 9000..9060, 100..9000] {
            assert_eq!(
                large_placed.selection_bounds(range.clone()),
                reference_selection_bounds(large_placed, range),
            );
        }
    }

    #[test]
    fn visual_index_from_and_run_direction_match_reference_on_monotonic_lines() {
        let ltr_layout = Arc::new(LineLayout {
            font_size: px(16.),
            width: px(90.),
            ascent: px(12.),
            descent: px(4.),
            runs: vec![
                ShapedRun {
                    font_id: FontId(0),
                    glyphs: ShapedGlyphs::from_vec(vec![
                        glyph_at(0., 0),
                        glyph_at(0., 0),
                        glyph_at(10., 2),
                        glyph_at(10., 3),
                    ]),
                },
                ShapedRun {
                    font_id: FontId(1),
                    glyphs: ShapedGlyphs::from_vec(vec![]),
                },
                ShapedRun {
                    font_id: FontId(2),
                    glyphs: ShapedGlyphs::from_vec(vec![
                        glyph_at(25., 3),
                        glyph_at(40., 6),
                        glyph_at(65., 8),
                    ]),
                },
            ],
            len: 10,
        });

        let wrapped_ltr = WrappedLineLayout {
            unwrapped_layout: ltr_layout.clone(),
            wrap_boundaries: smallvec::smallvec![
                WrapBoundary {
                    run_ix: 0,
                    glyph_ix: 2,
                },
                WrapBoundary {
                    run_ix: 2,
                    glyph_ix: 1,
                },
            ],
            wrap_width: Some(px(40.)),
        };

        for index in 0..=ltr_layout.len + 1 {
            assert_eq!(
                ltr_layout.run_direction_for_index(index),
                run_direction_from_clusters(&line_clusters(&ltr_layout), index, ltr_layout.len),
            );
            for direction in [VisualCaretDirection::Left, VisualCaretDirection::Right] {
                for count in 0..=7 {
                    let expected =
                        reference_line_visual_index_from(&ltr_layout, index, direction, count);
                    assert_eq!(
                        ltr_layout.visual_index_from(index, direction, count),
                        expected,
                        "unwrapped LTR mismatch at index={index}, dir={direction:?}, count={count}"
                    );
                    for affinity in [WrapAffinity::Upstream, WrapAffinity::Downstream] {
                        assert_eq!(
                            wrapped_ltr.visual_index_from(index, direction, count, affinity),
                            expected,
                            "wrapped LTR mismatch at index={index}, dir={direction:?}, count={count}, affinity={affinity:?}"
                        );
                    }
                }
            }
        }

        // Wrapped RTL line with multi-glyph cluster and empty run.
        let rtl_layout = Arc::new(LineLayout {
            font_size: px(16.),
            width: px(80.),
            ascent: px(12.),
            descent: px(4.),
            runs: vec![
                ShapedRun {
                    font_id: FontId(0),
                    glyphs: ShapedGlyphs::from_vec(vec![
                        glyph_at(0., 8),
                        glyph_at(10., 8),
                        glyph_at(20., 6),
                    ]),
                },
                ShapedRun {
                    font_id: FontId(1),
                    glyphs: ShapedGlyphs::from_vec(vec![]),
                },
                ShapedRun {
                    font_id: FontId(2),
                    glyphs: ShapedGlyphs::from_vec(vec![
                        glyph_at(35., 4),
                        glyph_at(50., 2),
                        glyph_at(65., 0),
                    ]),
                },
            ],
            len: 10,
        });
        let wrapped_rtl = WrappedLineLayout {
            unwrapped_layout: rtl_layout.clone(),
            wrap_boundaries: smallvec::smallvec![WrapBoundary {
                run_ix: 2,
                glyph_ix: 0,
            }],
            wrap_width: Some(px(40.)),
        };
        let rtl_clusters = line_clusters(&rtl_layout);
        let rtl_indices = logical_cluster_indices(&rtl_clusters);
        for index in 0..=rtl_layout.len + 1 {
            assert_eq!(
                rtl_layout.run_direction_for_index(index),
                run_direction_from_clusters(&rtl_clusters, index, rtl_layout.len),
            );
            for direction in [VisualCaretDirection::Left, VisualCaretDirection::Right] {
                for count in 0..=7 {
                    let expected = snap_cluster_index(&rtl_indices, index, rtl_layout.len)
                        .and_then(|current| {
                            if count == 0 {
                                return Some(current);
                            }
                            let start = rtl_indices.partition_point(|&offset| offset < current);
                            let target = match direction {
                                VisualCaretDirection::Left => start.checked_add(count)?,
                                VisualCaretDirection::Right => start.checked_sub(count)?,
                            };
                            if target == rtl_indices.len() {
                                Some(rtl_layout.len)
                            } else {
                                rtl_indices.get(target).copied()
                            }
                        });
                    assert_eq!(
                        wrapped_rtl.visual_index_from(
                            index,
                            direction,
                            count,
                            WrapAffinity::Upstream
                        ),
                        expected,
                        "wrapped RTL mismatch at index={index}, dir={direction:?}, count={count}"
                    );
                }
            }
        }
    }
}
