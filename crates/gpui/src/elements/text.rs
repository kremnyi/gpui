use crate::elements::interactivity::tooltip::{
    ActiveTooltip, register_tooltip_mouse_handlers, set_tooltip_on_window,
};
use crate::{
    AnyView, App, Bounds, DispatchPhase, Element, ElementId, GlobalElementId, HighlightStyle,
    Hitbox, HitboxBehavior, InspectorElementId, IntoElement, LayoutId, MouseButton, MouseDownEvent,
    MouseExitEvent, MouseMoveEvent, MouseUpEvent, Pixels, Point, SharedString, Size, TextAlign,
    TextOverflow, TextRun, TextStyle, TooltipId, TruncateFrom, WhiteSpace, Window, WrapAffinity,
    WrappedLine, WrappedLineLayout, taffy::LeafMeasurement,
};
use anyhow::Context as _;
use gpui_util::ResultExt;
use itertools::Itertools;
use smallvec::SmallVec;
use std::{
    borrow::Cow,
    cell::{Cell, RefCell},
    mem,
    ops::{Deref, DerefMut, Range},
    rc::Rc,
    sync::Arc,
};

/// An [`Element`] that renders text.
///
/// In general, [`Text`] objects should be created via the [`text`] macro:
/// ```rust
/// # use gpui::*;
/// # fn render() -> impl IntoElement {
/// div().child(text!("hello"))
/// # }
/// ```
/// ## IDs and Accessibility
///
/// [`Text`] elements have an ID. This ID is primarily used to produce nodes in
/// the accessibility tree, which allows the text to be visible to screen
/// readers and other assistive technologies.
///
/// This ID is stable across frames. If the same text, with the same ID, is
/// present in two consecutive frames, no updates are reported to the screen
/// reader. If the text changes, but the ID stays the same, then the screen
/// reader will be notified that a text node's content has changed. **However**,
/// if the ID changes, then the screen reader will be notified that a node has
/// been removed, and a new node has been added.
///
/// When using the [`text`] macro, each invocation of the macro will get a
/// unique ID, derived from its position in the source code (filename, line, and
/// column). For example:
/// ```rust
/// # use gpui::*;
/// let x = text!("hello");
/// let y = text!("hello");
/// // not equal, because different `text!` invocations produced them
/// assert_ne!(x.id(), y.id());
///
/// fn make_text(s: &str) -> Text { text!(s) }
/// let x = make_text("hello");
/// let y = make_text("hello");
/// // equal, because the same `text!` invocation produced them
/// assert_eq!(x.id(), y.id());
/// ```
/// When the contents of an invocation of [`text`] do not change, this
/// distinction is less relevant (with the caveat that you still need to take
/// care to ensure that duplicate IDs do not appear).
///
/// However, when a [`text`] invocation's argument *does* change, you should
/// consider whether this change should be reported as a node "updating its
/// contents", or an old node being destroyed and a new node being created.
#[derive(Debug, Clone)]
pub struct Text {
    id: Option<ElementId>,
    text: SharedString,
}

impl Text {
    /// Create a new [`Text`] element with a specific ID.
    ///
    /// If you want a unique ID to be assigned automatically, use the [`text`]
    /// macro. The docs for [`Text`] have more detail about choosing IDs.
    #[inline]
    pub const fn new(id: ElementId, text: SharedString) -> Self {
        Self { id: Some(id), text }
    }

    /// Create a new [`Text`] element that is inaccessible to screen readers.
    ///
    /// In order for text to be accessible to screen readers, it must have an ID
    /// provided. If you want text to be accessible, either use [`text`] to have
    /// an ID automatically assigned, or use [`Text::new`] to manually assign an
    /// ID.
    ///
    /// This function is intended for use inside custom UI components, where
    /// accessible properties may be set on parent containers.
    #[inline]
    pub const fn new_inaccessible(text: SharedString) -> Self {
        Self { id: None, text }
    }

    /// The ID of this [`Text`] element.
    #[inline]
    pub const fn id(&self) -> Option<&ElementId> {
        self.id.as_ref()
    }

    /// Produce a new [`Text`] with the given `id`.
    pub fn with_id(mut self, id: impl Into<ElementId>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// The text that this [`Text`] element will display.
    #[inline]
    pub const fn text(&self) -> &SharedString {
        &self.text
    }
}

impl Deref for Text {
    type Target = SharedString;
    fn deref(&self) -> &Self::Target {
        &self.text
    }
}

impl DerefMut for Text {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.text
    }
}

/// Trivial hash function for the location information produced by the [`text`]
/// macro. Not covered by semver guarantees. Performance is not particularly
/// significant because it's only used on small strings in const contexts.
#[doc(hidden)]
pub const fn __hash_text_macro_location_unstable_do_not_use(s: &'static str) -> u64 {
    const BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;

    let bytes = s.as_bytes();
    let mut hash = BASIS;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(PRIME);
        i += 1;
    }
    hash
}

/// Create a new [`Text`] element.
///
/// ```rust
/// # use gpui::*;
/// let a = text!("hello");
/// let b = text!(id = "farewell-message", "hello");
///
/// ```
///
/// Text created with this macro is *accessible*. The macro generates an ID
/// based on the source location. See the docs for [`Text`] for a more in-depth
/// explanation of the significance of the ID of a [`Text`] element.
#[macro_export]
macro_rules! text {
    (id = $id:expr, $text:expr) => {{ $crate::Text::new($id.into(), $text.into()) }};
    ($text:expr) => {{
        const ID: &'static str = concat!(file!(), "/", line!(), ":", column!());
        const HASH: u64 = $crate::__hash_text_macro_location_unstable_do_not_use(ID);
        $crate::Text::new($crate::ElementId::Integer(HASH), $text.into())
    }};
}

impl Element for Text {
    type RequestLayoutState = TextLayout;
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        self.id.clone()
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        None
    }

    fn a11y_role(&self) -> Option<accesskit::Role> {
        if self.id.is_some() {
            Some(accesskit::Role::Label)
        } else {
            None
        }
    }

    fn write_a11y_info(&self, node: &mut accesskit::Node) {
        node.set_value(self.text.to_string());
    }

    fn request_layout(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        <SharedString as Element>::request_layout(&mut self.text, id, inspector_id, window, cx)
    }

    fn prepaint(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        <SharedString as Element>::prepaint(
            &mut self.text,
            id,
            inspector_id,
            bounds,
            request_layout,
            window,
            cx,
        )
    }

    fn paint(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        request_layout: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        <SharedString as Element>::paint(
            &mut self.text,
            id,
            inspector_id,
            bounds,
            request_layout,
            prepaint,
            window,
            cx,
        );
    }
}

impl Element for &'static str {
    type RequestLayoutState = TextLayout;
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let state = TextLayout::default();
        let layout_id = state.layout(SharedString::new_static(self), None, window, cx);
        (layout_id, state)
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        text_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        _cx: &mut App,
    ) {
        text_layout.prepaint(bounds, self, window)
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        text_layout: &mut TextLayout,
        _: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) {
        text_layout.paint(self, window, cx)
    }
}

impl IntoElement for String {
    type Element = SharedString;

    fn into_element(self) -> Self::Element {
        self.into()
    }
}

impl IntoElement for Cow<'static, str> {
    type Element = SharedString;

    fn into_element(self) -> Self::Element {
        self.into()
    }
}

impl Element for SharedString {
    type RequestLayoutState = TextLayout;
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let state = TextLayout::default();
        let layout_id = state.layout(self.clone(), None, window, cx);
        (layout_id, state)
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        text_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        _cx: &mut App,
    ) {
        text_layout.prepaint(bounds, self.as_ref(), window)
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        text_layout: &mut Self::RequestLayoutState,
        _: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        text_layout.paint(self.as_ref(), window, cx)
    }
}

/// Renders text with runs of different styles.
///
/// Callers are responsible for setting the correct style for each run.
/// For text with a uniform style, you can usually avoid calling this constructor
/// and just pass text directly.
pub struct StyledText {
    text: SharedString,
    runs: Option<Vec<TextRun>>,
    delayed_highlights: Option<Vec<(Range<usize>, HighlightStyle)>>,
    delayed_font_family_overrides: Option<Vec<(Range<usize>, SharedString)>>,
    layout: TextLayout,
}

impl StyledText {
    /// Construct a new styled text element from the given string.
    pub fn new(text: impl Into<SharedString>) -> Self {
        StyledText {
            text: text.into(),
            runs: None,
            delayed_highlights: None,
            delayed_font_family_overrides: None,
            layout: TextLayout::default(),
        }
    }

    /// Get the layout for this element. This can be used to map indices to pixels and vice versa.
    pub fn layout(&self) -> &TextLayout {
        &self.layout
    }

    /// Set the styling attributes for the given text, as well as
    /// as any ranges of text that have had their style customized.
    pub fn with_default_highlights(
        self,
        default_style: &TextStyle,
        highlights: impl IntoIterator<Item = (Range<usize>, HighlightStyle)>,
    ) -> Self {
        debug_assert!(
            self.delayed_highlights.is_none(),
            "Can't use `with_default_highlights` and `with_highlights`"
        );
        let runs = Self::compute_runs(&self.text, default_style, highlights);
        self.with_runs(runs)
    }

    /// Set the styling attributes for the given text, as well as
    /// as any ranges of text that have had their style customized.
    pub fn with_highlights(
        mut self,
        highlights: impl IntoIterator<Item = (Range<usize>, HighlightStyle)>,
    ) -> Self {
        debug_assert!(
            self.runs.is_none(),
            "Can't use `with_highlights` and `with_default_highlights`"
        );
        self.delayed_highlights = Some(
            highlights
                .into_iter()
                .inspect(|(run, _)| {
                    debug_assert!(self.text.is_char_boundary(run.start));
                    debug_assert!(self.text.is_char_boundary(run.end));
                })
                .collect::<Vec<_>>(),
        );
        self
    }

    fn compute_runs(
        text: &str,
        default_style: &TextStyle,
        highlights: impl IntoIterator<Item = (Range<usize>, HighlightStyle)>,
    ) -> Vec<TextRun> {
        let highlights = highlights.into_iter();
        // Each highlight can follow a gap, and the text can go on after the last one.
        let mut runs = Vec::with_capacity(highlights.size_hint().0 * 2 + 1);
        let mut ix = 0;
        for (range, highlight) in highlights {
            if ix < range.start {
                debug_assert!(text.is_char_boundary(range.start));
                runs.push(default_style.to_run(range.start - ix));
            }
            debug_assert!(text.is_char_boundary(range.end));
            runs.push(default_style.to_highlighted_run(highlight, range.len()));
            ix = range.end;
        }
        if ix < text.len() {
            runs.push(default_style.to_run(text.len() - ix));
        }
        runs
    }

    /// Override the font family for specific byte ranges of the text.
    ///
    /// This is resolved lazily at layout time, so the overrides are applied
    /// on top of the inherited text style from the parent element.
    /// Can be combined with [`with_highlights`](Self::with_highlights).
    ///
    /// The overrides must be sorted by range start and non-overlapping.
    /// Each override range must fall on character boundaries.
    pub fn with_font_family_overrides(
        mut self,
        overrides: impl IntoIterator<Item = (Range<usize>, SharedString)>,
    ) -> Self {
        self.delayed_font_family_overrides = Some(
            overrides
                .into_iter()
                .inspect(|(range, _)| {
                    debug_assert!(self.text.is_char_boundary(range.start));
                    debug_assert!(self.text.is_char_boundary(range.end));
                })
                .collect(),
        );
        self
    }

    fn apply_font_family_overrides(
        runs: &mut Vec<TextRun>,
        overrides: &[(Range<usize>, SharedString)],
    ) {
        let mut overrides = overrides.iter().peekable();
        let mut split_runs = Vec::with_capacity(runs.len());
        let mut offset = 0;
        for run in runs.drain(..) {
            let run_end = offset + run.len;
            loop {
                let (piece_end, family) = match overrides.peek() {
                    Some((range, _)) if range.end <= offset => {
                        overrides.next();
                        continue;
                    }
                    Some((range, family)) if range.start <= offset => (range.end, Some(family)),
                    Some((range, _)) => (range.start, None),
                    None => (run_end, None),
                };
                let mut piece = run.clone();
                piece.len = piece_end.min(run_end) - offset;
                if let Some(family) = family {
                    piece.font.family = family.clone();
                }
                offset += piece.len;
                split_runs.push(piece);
                if offset == run_end {
                    break;
                }
            }
        }
        *runs = split_runs;
    }

    /// Set the text runs for this piece of text.
    pub fn with_runs(mut self, runs: Vec<TextRun>) -> Self {
        let mut text = &*self.text;
        for run in &runs {
            text = text.get(run.len..).unwrap_or_else(|| {
                #[cfg(debug_assertions)]
                panic!("invalid text run. Text: '{text}', run: {run:?}");
                #[cfg(not(debug_assertions))]
                panic!("invalid text run");
            });
        }
        assert!(text.is_empty(), "invalid text run");
        self.runs = Some(runs);
        self
    }
}

impl Element for StyledText {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let font_family_overrides = self.delayed_font_family_overrides.take();
        let mut runs = self.runs.take().or_else(|| {
            self.delayed_highlights.take().map(|delayed_highlights| {
                Self::compute_runs(&self.text, &window.text_style(), delayed_highlights)
            })
        });

        if let Some(ref overrides) = font_family_overrides {
            let runs =
                runs.get_or_insert_with(|| vec![window.text_style().to_run(self.text.len())]);
            Self::apply_font_family_overrides(runs, overrides);
        }

        let layout_id = self.layout.layout(self.text.clone(), runs, window, cx);
        (layout_id, ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut Self::RequestLayoutState,
        window: &mut Window,
        _cx: &mut App,
    ) {
        self.layout.prepaint(bounds, &self.text, window)
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _: &mut Self::RequestLayoutState,
        _: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        self.layout.paint(&self.text, window, cx)
    }
}

/// The Layout for TextElement. This can be used to map indices to pixels and vice versa.
#[derive(Default, Clone)]
pub struct TextLayout(Rc<RefCell<Option<TextLayoutInner>>>);

#[derive(Clone, Copy)]
enum TextPaintPass {
    All,
    Background,
    Foreground,
}

struct TextLayoutInner {
    len: usize,
    lines: SmallVec<[WrappedLine; 1]>,
    line_height: Pixels,
    wrap_width: Option<Pixels>,
    truncate_width: Option<Pixels>,
    elisions: SmallVec<[TextElision; 1]>,
    size: Option<Size<Pixels>>,
    placement: Option<TextPlacement>,
}

/// Замена диапазона исходного текста вставкой.
#[derive(Clone)]
struct TextElision {
    /// Диапазон вставки в отображаемом тексте.
    affix: Range<usize>,
    /// The source index the affix stands for, on the same side of the cut as its style.
    affix_source_index: usize,
    /// Where the text after the affix starts in the source.
    resume_index: usize,
}

impl TextElision {
    /// Finds the affix for which `shown` is `source` with a single part replaced.
    fn find(source: &str, shown: &str, affix: &str, truncate_from: TruncateFrom) -> Option<Self> {
        // Unlike `match_indices`, this also finds an affix that overlaps the text before
        // it, as in "a." + "..." + "b".
        let mut starts = (0..=shown.len()).filter(|&start| {
            shown
                .get(start..)
                .is_some_and(|rest| rest.starts_with(affix))
        });
        starts.find_map(|start| {
            let affix = start..start + affix.len();
            let resume_index = source.len().checked_sub(shown.len() - affix.end)?;
            (start <= resume_index
                && source.starts_with(&shown[..start])
                && source.ends_with(&shown[affix.end..]))
            .then(|| Self {
                affix,
                affix_source_index: match truncate_from {
                    TruncateFrom::Start => {
                        source.floor_char_boundary(resume_index.saturating_sub(1))
                    }
                    TruncateFrom::End | TruncateFrom::Middle => start,
                },
                resume_index,
            })
        })
    }

    /// Finds the affixes in text that was truncated as a whole or in each hard line.
    fn find_all(
        source: &str,
        shown: &str,
        affix: &str,
        truncate_from: TruncateFrom,
    ) -> SmallVec<[Self; 1]> {
        if let Some(elision) = Self::find(source, shown, affix, truncate_from) {
            return SmallVec::from_buf([elision]);
        }
        let mut elisions = SmallVec::new();
        let (mut source_start, mut shown_start) = (0, 0);
        for (source, shown) in source.split('\n').zip(shown.split('\n')) {
            if source != shown
                && let Some(elision) = Self::find(source, shown, affix, truncate_from)
            {
                let Self {
                    affix,
                    affix_source_index,
                    resume_index,
                } = elision;
                elisions.push(Self {
                    affix: shown_start + affix.start..shown_start + affix.end,
                    affix_source_index: source_start + affix_source_index,
                    resume_index: source_start + resume_index,
                });
            }
            source_start += source.len() + 1;
            shown_start += shown.len() + 1;
        }
        elisions
    }
}

#[derive(Clone, Copy)]
struct TextPlacement {
    bounds: Bounds<Pixels>,
    align: TextAlign,
}

/// What a text element's size depends on, and where its measurement is stored for
/// painting.
pub(crate) struct TextMeasure {
    text: SharedString,
    runs: Vec<TextRun>,
    text_style: TextStyle,
    font_size: Pixels,
    line_height: Pixels,
    scale_factor: f32,
    font_generation: usize,
    element_state: TextLayout,
}

impl TextMeasure {
    /// Takes over the lines `previous` measured, so a text element that hasn't changed
    /// since the last frame can paint without being measured again.
    fn reuse_measurement(&mut self, previous: &mut TextMeasure) -> bool {
        if self.text != previous.text
            || self.font_size != previous.font_size
            || self.line_height != previous.line_height
            || self.scale_factor != previous.scale_factor
            || self.font_generation != previous.font_generation
            || self.runs != previous.runs
            || self.text_style != previous.text_style
        {
            return false;
        }
        // Whoever holds the previous frame's layout, such as an element reading it in an
        // event handler, keeps it; otherwise it is moved rather than copied.
        let measured = if Rc::strong_count(&previous.element_state.0) == 1 {
            previous.element_state.0.borrow_mut().take()
        } else {
            previous
                .element_state
                .0
                .borrow()
                .as_ref()
                .map(TextLayoutInner::clone_measurement)
        };
        let Some(mut measured) = measured else {
            return false;
        };
        measured.placement = None;
        *self.element_state.0.borrow_mut() = Some(measured);
        true
    }

    /// Measures the text. The size only depends on the measure's inputs and the space
    /// given, never on what was measured before.
    ///
    /// The final measurement's lines (`final_layout`, made after any sizing probes) are
    /// kept for painting, since Taffy may serve that measurement from its cache instead
    /// of measuring again, and a probe's lines would be painted in bounds that weren't
    /// computed from them.
    fn measure(
        &self,
        known_dimensions: Size<Option<Pixels>>,
        available_space: Size<crate::AvailableSpace>,
        final_layout: bool,
        window: &mut Window,
        cx: &mut App,
    ) -> LeafMeasurement {
        let Self {
            text: source,
            runs,
            text_style,
            font_size,
            line_height,
            element_state,
            ..
        } = self;
        let text = source;
        let font_size = *font_size;
        let line_height = *line_height;
        let available_width = match available_space.width {
            crate::AvailableSpace::Definite(width) => Some(width),
            crate::AvailableSpace::MinContent | crate::AvailableSpace::MaxContent => None,
        };
        let width = known_dimensions.width.or(available_width);
        let wrap_width = match text_style.white_space {
            WhiteSpace::Normal => width,
            WhiteSpace::Nowrap => None,
        };

        // With nowrap, only a hard break can hide a row. Detect that cut even
        // during intrinsic measurements, when there is no width constraint.
        let hard_line_end = if text_style.white_space == WhiteSpace::Nowrap
            && matches!(text_style.text_overflow, Some(TextOverflow::Truncate(_)))
            && let Some(max_lines) = text_style.line_clamp
            && max_lines > 0
        {
            text.match_indices('\n')
                .nth(max_lines - 1)
                .map(|(ix, _)| ix)
        } else {
            None
        };

        let (truncate_width, truncation_affix, truncate_from) =
            if let Some(text_overflow) = text_style.text_overflow.clone() {
                let width = match (known_dimensions.width, text_style.line_clamp, hard_line_end) {
                    // The clamp hides hard lines, so start and middle truncation cut the
                    // text as a whole, within the combined width of the visible rows.
                    (None, Some(rows), None) if text.split('\n').nth(rows).is_some() => {
                        available_width.map(|width| width * rows)
                    }
                    _ => width,
                };

                match text_overflow {
                    TextOverflow::Truncate(s) => (width, s, TruncateFrom::End),
                    TextOverflow::TruncateStart(s) => (width, s, TruncateFrom::Start),
                    TextOverflow::TruncateMiddle(s) => (width, s, TruncateFrom::Middle),
                }
            } else {
                (None, "".into(), TruncateFrom::End)
            };

        if let Some(text_layout) = element_state.0.borrow().as_ref()
            && let Some(size) = text_layout.size
            && wrap_width == text_layout.wrap_width
            && truncate_width == text_layout.truncate_width
        {
            return LeafMeasurement {
                size,
                first_baseline: first_baseline(&text_layout.lines, line_height),
            };
        }

        let mut end_elisions = SmallVec::new();
        let (text, runs, end_cut) = if text_style.line_clamp == Some(0) {
            (SharedString::default(), Cow::Borrowed(&[][..]), None)
        } else if let Some(hard_line_end) = hard_line_end {
            let mut line_wrapper = cx.text_system().line_wrapper(text_style.font(), font_size);
            // As with wrapped text, blank lines past the clamp are dropped without an
            // affix, unless the last visible row overflows.
            let fitting = text[hard_line_end..]
                .trim()
                .is_empty()
                .then(|| line_wrapper.truncate_at_hard_break(text, hard_line_end, None, "", runs))
                .filter(|(visible, runs)| {
                    truncate_width.is_none_or(|truncate_width| {
                        window
                            .text_system()
                            .shape_text(visible.clone(), font_size, runs, None, None)
                            .log_err()
                            .and_then(|lines| lines.last().map(|line| line.width()))
                            .is_some_and(|width| width <= truncate_width)
                    })
                });
            if let Some((text, runs)) = fitting {
                (text, Cow::Owned(runs), None)
            } else {
                let (text, runs) = line_wrapper.truncate_at_hard_break(
                    text,
                    hard_line_end,
                    truncate_width,
                    &truncation_affix,
                    runs,
                );
                let end_cut =
                    (!truncation_affix.is_empty()).then(|| text.len() - truncation_affix.len());
                (text, Cow::Owned(runs), end_cut)
            }
        } else if truncate_width.is_some()
            && let Some(max_lines) = text_style.line_clamp
            && let Some(wrap_width) = wrap_width
            && let Some(lines) = window
                .text_system()
                .shape_text(
                    text.clone(),
                    font_size,
                    &runs,
                    Some(wrap_width),
                    Some(match truncate_from {
                        TruncateFrom::Start | TruncateFrom::End => max_lines,
                        // Middle truncation leaves a single row.
                        TruncateFrom::Middle => 1,
                    }),
                )
                .log_err()
            && lines.len() == text.split('\n').count()
            && lines.iter().all(|line| line.content_width() <= wrap_width)
        {
            // The truncation below sums per-character advances, which can cut
            // text that fits once shaped.
            (text.clone(), Cow::Borrowed(runs.as_slice()), None)
        } else if let Some(truncate_width) = truncate_width {
            // Taking a wrapper from the pool locks it twice and moves its
            // character width cache around, so only do it when truncating.
            let mut line_wrapper = cx.text_system().line_wrapper(text_style.font(), font_size);
            if let Some(max_lines) = text_style.line_clamp
                && let Some(wrap_width) = wrap_width
            {
                line_wrapper.truncate_wrapped_line_with_end_cut(
                    text.clone(),
                    wrap_width,
                    max_lines,
                    &truncation_affix,
                    &runs,
                    truncate_from,
                )
            } else if text.contains('\n')
                && text_style
                    .line_clamp
                    .is_none_or(|max_lines| text.split('\n').nth(max_lines).is_none())
                && let Some(lines) = window
                    .text_system()
                    .shape_text(text.clone(), font_size, &runs, None, None)
                    .log_err()
            {
                let (text, runs, end_cuts) = line_wrapper.truncate_hard_lines(
                    text,
                    &lines,
                    truncate_width,
                    &truncation_affix,
                    &runs,
                    truncate_from,
                );
                let mut shown_end = 0;
                let mut source_end = 0;
                for removed in end_cuts.into_iter().rev() {
                    let shown_start = shown_end + (removed.start - source_end);
                    shown_end = shown_start + truncation_affix.len();
                    source_end = removed.end;
                    end_elisions.push(TextElision {
                        affix: shown_start..shown_end,
                        affix_source_index: removed.start,
                        resume_index: source_end,
                    });
                }
                (text, runs, None)
            } else if let Some(unclipped) = window
                .text_system()
                .shape_text(text.clone(), font_size, &runs, None, None)
                .log_err()
                && unclipped
                    .iter()
                    .all(|line| line.size(line_height).width <= truncate_width)
            {
                // The truncation decision below sums per-character advances,
                // which overestimates the shaped width (no kerning), truncating
                // text that fits exactly in its measured width. Skip truncation
                // whenever the honestly-shaped text fits; the shaping result
                // comes from the line layout cache when the same text was
                // already measured untruncated this frame.
                (text.clone(), Cow::Borrowed(runs.as_slice()), None)
            } else {
                line_wrapper.truncate_line_with_end_cut(
                    text.clone(),
                    truncate_width,
                    &truncation_affix,
                    &runs,
                    truncate_from,
                )
            }
        } else {
            (text.clone(), Cow::Borrowed(runs.as_slice()), None)
        };
        let elisions = match truncate_from {
            TruncateFrom::Start | TruncateFrom::Middle if text != *source => {
                TextElision::find_all(source, &text, &truncation_affix, truncate_from)
            }
            TruncateFrom::End => {
                if let Some(cut) = end_cut {
                    end_elisions.push(TextElision {
                        affix: cut..cut + truncation_affix.len(),
                        affix_source_index: cut,
                        resume_index: source.len(),
                    });
                }
                end_elisions
            }
            TruncateFrom::Start | TruncateFrom::Middle => SmallVec::new(),
        };
        // Text that fails to shape is measured as empty.
        let lines = window
            .text_system()
            .shape_text(
                text,
                font_size,
                &runs,
                wrap_width,            // Wrap if we know the width.
                text_style.line_clamp, // Limit the number of lines if line_clamp is set.
            )
            .log_err()
            .unwrap_or_default();

        let mut size: Size<Pixels> = Size::default();
        let mut len = lines.len().saturating_sub(1);
        for line in &lines {
            len += line.len();
            let line_size = line.size(line_height);
            size.height += line_size.height;
            size.width = size.width.max(line_size.width);
        }
        let first_baseline = first_baseline(&lines, line_height);
        if final_layout || element_state.0.borrow().is_none() {
            element_state.0.borrow_mut().replace(TextLayoutInner {
                lines,
                len,
                line_height,
                wrap_width,
                truncate_width,
                elisions,
                size: Some(size),
                placement: None,
            });
        }
        LeafMeasurement {
            size,
            first_baseline,
        }
    }
}

/// The baseline the first of `lines` is painted on, measured from the top of the text.
fn first_baseline(lines: &[WrappedLine], line_height: Pixels) -> Option<Pixels> {
    let line = lines.first()?;
    Some(line.unwrapped_layout.baseline_offset(line_height))
}

impl TextLayoutInner {
    fn clone_measurement(&self) -> Self {
        Self {
            len: self.len,
            lines: self
                .lines
                .iter()
                .map(|line| WrappedLine {
                    layout: line.layout.clone(),
                    text: line.text.clone(),
                    decoration_runs: line.decoration_runs.clone(),
                })
                .collect(),
            line_height: self.line_height,
            wrap_width: self.wrap_width,
            truncate_width: self.truncate_width,
            elisions: self.elisions.clone(),
            size: self.size,
            placement: None,
        }
    }
}

impl TextLayout {
    fn layout(
        &self,
        text: SharedString,
        runs: Option<Vec<TextRun>>,
        window: &mut Window,
        _: &mut App,
    ) -> LayoutId {
        window.request_keyed_measure(
            &crate::Style::default(),
            self.measurement(text, runs, window),
            TextMeasure::reuse_measurement,
            TextMeasure::measure,
        )
    }

    fn measurement(
        &self,
        text: SharedString,
        runs: Option<Vec<TextRun>>,
        window: &Window,
    ) -> TextMeasure {
        let text_style = window.text_style();
        let font_size = text_style.font_size.to_pixels(window.rem_size());
        let line_height = window.pixel_snap(
            text_style
                .line_height
                .to_pixels(font_size.into(), window.rem_size()),
        );

        let runs = if let Some(runs) = runs {
            runs
        } else {
            vec![text_style.to_run(text.len())]
        };
        TextMeasure {
            text,
            runs,
            text_style,
            font_size,
            line_height,
            scale_factor: window.scale_factor(),
            font_generation: window.text_system().font_generation(),
            element_state: self.clone(),
        }
    }

    fn prepaint(&self, bounds: Bounds<Pixels>, text: &str, window: &Window) {
        let mut element_state = self.0.borrow_mut();
        let element_state = element_state
            .as_mut()
            .with_context(|| format!("measurement has not been performed on {text}"))
            .unwrap();
        element_state.placement = Some(TextPlacement {
            bounds,
            align: window.text_style().text_align,
        });
    }

    fn paint(&self, text: &str, window: &mut Window, cx: &mut App) {
        self.paint_lines(TextPaintPass::All, window, cx)
            .with_context(|| format!("failed to paint {text}"))
            .unwrap();
    }

    /// Paints the backgrounds of the text runs without the glyphs, so that callers can paint
    /// content, such as highlights, between the backgrounds and the text. Follow it with
    /// [`Self::paint_foreground`] to paint the glyphs.
    pub fn paint_background(&self, window: &mut Window, cx: &mut App) -> anyhow::Result<()> {
        self.paint_lines(TextPaintPass::Background, window, cx)
    }

    /// Paints the glyphs and decorations of the text without the run backgrounds.
    pub fn paint_foreground(&self, window: &mut Window, cx: &mut App) -> anyhow::Result<()> {
        self.paint_lines(TextPaintPass::Foreground, window, cx)
    }

    fn paint_lines(
        &self,
        pass: TextPaintPass,
        window: &mut Window,
        cx: &mut App,
    ) -> anyhow::Result<()> {
        let element_state = self.0.borrow();
        let element_state = element_state
            .as_ref()
            .context("measurement has not been performed")?;
        let TextPlacement { bounds, align } = element_state
            .placement
            .context("prepaint has not been performed")?;

        let line_height = element_state.line_height;
        let mut line_origin = bounds.origin;
        for line in &element_state.lines {
            if matches!(pass, TextPaintPass::All | TextPaintPass::Background) {
                line.paint_background(line_origin, line_height, align, Some(bounds), window, cx)
                    .log_err();
            }
            if matches!(pass, TextPaintPass::All | TextPaintPass::Foreground) {
                line.paint(line_origin, line_height, align, Some(bounds), window, cx)
                    .log_err();
            }
            line_origin.y += line.size(line_height).height;
        }
        Ok(())
    }

    /// Get the byte index into the input of the pixel position.
    pub fn index_for_position(&self, position: Point<Pixels>) -> Result<usize, usize> {
        let element_state = self.0.borrow();
        let element_state = element_state
            .as_ref()
            .expect("measurement has not been performed");
        let TextPlacement { bounds, align } = element_state
            .placement
            .expect("prepaint has not been performed");

        if position.y < bounds.top() {
            return Err(0);
        }

        let line_height = element_state.line_height;
        let mut line_origin = bounds.origin;
        let mut line_start_ix = 0;
        for line in &element_state.lines {
            let line_bottom = line_origin.y + line.size(line_height).height;
            if position.y < line_bottom {
                return line
                    .placed(line_height, align, bounds.size.width)
                    .at(line_origin)
                    .index_for_position(position)
                    .map(|index| line_start_ix + index)
                    .map_err(|index| line_start_ix + index);
            }
            line_origin.y = line_bottom;
            line_start_ix += line.len() + 1;
        }

        Err(line_start_ix.saturating_sub(1))
    }

    /// Like [`Self::index_for_position`], but returns an index into the text as it was before
    /// truncation, or `None` if there is no text at the position.
    fn source_index_for_position(&self, position: Point<Pixels>) -> Option<usize> {
        let index = self.index_for_position(position).ok()?;
        let element_state = self.0.borrow();
        let elisions = &element_state.as_ref()?.elisions;
        let end = elisions.partition_point(|elision| elision.affix.start <= index);
        let elision = elisions[..end].last();
        Some(match elision {
            Some(elision) if index < elision.affix.end => elision.affix_source_index,
            Some(elision) => elision.resume_index + (index - elision.affix.end),
            None => index,
        })
    }

    /// Get the pixel position for the given byte index.
    pub fn position_for_index(&self, index: usize) -> Option<Point<Pixels>> {
        let element_state = self.0.borrow();
        let element_state = element_state
            .as_ref()
            .expect("measurement has not been performed");
        let TextPlacement { bounds, align } = element_state
            .placement
            .expect("prepaint has not been performed");
        let line_height = element_state.line_height;

        let mut line_origin = bounds.origin;
        let mut line_start_ix = 0;

        for line in &element_state.lines {
            let line_end_ix = line_start_ix + line.len();
            if index < line_start_ix {
                break;
            } else if index > line_end_ix {
                line_origin.y += line.size(line_height).height;
                line_start_ix = line_end_ix + 1;
                continue;
            } else {
                let ix_within_line = index - line_start_ix;
                return line
                    .placed(line_height, align, bounds.size.width)
                    .at(line_origin)
                    .position_for_index(ix_within_line, WrapAffinity::Upstream);
            }
        }

        None
    }

    /// Retrieve the layout for the line containing the given byte index.
    pub fn line_layout_for_index(&self, index: usize) -> Option<Arc<WrappedLineLayout>> {
        let element_state = self.0.borrow();
        let element_state = element_state
            .as_ref()
            .expect("measurement has not been performed");
        let mut line_start_ix = 0;

        for line in &element_state.lines {
            let line_end_ix = line_start_ix + line.len();
            if index < line_start_ix {
                break;
            } else if index > line_end_ix {
                line_start_ix = line_end_ix + 1;
                continue;
            } else {
                return Some(line.layout.clone());
            }
        }

        None
    }

    /// Retrieve all line layouts in source order.
    pub fn line_layouts(&self) -> SmallVec<[Arc<WrappedLineLayout>; 1]> {
        self.0
            .borrow()
            .as_ref()
            .expect("measurement has not been performed")
            .lines
            .iter()
            .map(|line| line.layout.clone())
            .collect()
    }

    /// The bounds of this layout.
    pub fn bounds(&self) -> Bounds<Pixels> {
        self.0.borrow().as_ref().unwrap().placement.unwrap().bounds
    }

    /// The line height for this layout.
    pub fn line_height(&self) -> Pixels {
        self.0.borrow().as_ref().unwrap().line_height
    }

    /// The UTF-8 length of the underlying text.
    pub fn len(&self) -> usize {
        self.0.borrow().as_ref().unwrap().len
    }

    /// The text for this layout.
    pub fn text(&self) -> String {
        self.0
            .borrow()
            .as_ref()
            .unwrap()
            .lines
            .iter()
            .map(|s| &s.text)
            .join("\n")
    }

    /// The text for this layout (with soft-wraps as newlines)
    pub fn wrapped_text(&self) -> String {
        let mut accumulator = String::new();

        for wrapped in self.0.borrow().as_ref().unwrap().lines.iter() {
            let mut seen = 0;
            for index in wrapped.source_breaks() {
                accumulator.push_str(&wrapped.text[seen..index]);
                accumulator.push('\n');
                seen = index;
            }
            accumulator.push_str(&wrapped.text[seen..]);
            accumulator.push('\n');
        }
        // Remove trailing newline
        accumulator.pop();
        accumulator
    }
}

/// A text element that can be interacted with.
pub struct InteractiveText {
    element_id: ElementId,
    text: StyledText,
    click_listener:
        Option<Box<dyn Fn(&[Range<usize>], InteractiveTextClickEvent, &mut Window, &mut App)>>,
    hover_listener: Option<Box<dyn Fn(Option<usize>, MouseMoveEvent, &mut Window, &mut App)>>,
    tooltip_builder: Option<Rc<dyn Fn(usize, &mut Window, &mut App) -> Option<AnyView>>>,
    tooltip_id: Option<TooltipId>,
    clickable_ranges: Vec<Range<usize>>,
}

struct InteractiveTextClickEvent {
    mouse_down_index: usize,
    mouse_up_index: usize,
}

#[doc(hidden)]
#[derive(Default)]
pub struct InteractiveTextState {
    mouse_down_index: Rc<Cell<Option<usize>>>,
    hovered_index: Rc<Cell<Option<usize>>>,
    active_tooltip: Rc<RefCell<Option<ActiveTooltip>>>,
    long_press_tooltip_active: Rc<Cell<bool>>,
    /// The text and its visible bounds from the latest prepaint. A tooltip is checked
    /// and built after the frame that scheduled it, when the text may have moved.
    tooltip_source: Rc<RefCell<Option<(TextLayout, Bounds<Pixels>)>>>,
}

/// InteractiveTest is a wrapper around StyledText that adds mouse interactions.
impl InteractiveText {
    /// Creates a new InteractiveText from the given text.
    pub fn new(id: impl Into<ElementId>, text: StyledText) -> Self {
        Self {
            element_id: id.into(),
            text,
            click_listener: None,
            hover_listener: None,
            tooltip_builder: None,
            tooltip_id: None,
            clickable_ranges: Vec::new(),
        }
    }

    /// on_click is called when the user clicks on one of the given ranges, passing the index of
    /// the clicked range.
    pub fn on_click(
        mut self,
        ranges: Vec<Range<usize>>,
        listener: impl Fn(usize, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.click_listener = Some(Box::new(move |ranges, event, window, cx| {
            for (range_ix, range) in ranges.iter().enumerate() {
                if range.contains(&event.mouse_down_index) && range.contains(&event.mouse_up_index)
                {
                    listener(range_ix, window, cx);
                }
            }
        }));
        self.clickable_ranges = ranges;
        self
    }

    /// on_hover is called when the mouse moves over a character within the text, passing the
    /// index of the hovered character, or None if the mouse leaves the text.
    pub fn on_hover(
        mut self,
        listener: impl Fn(Option<usize>, MouseMoveEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.hover_listener = Some(Box::new(listener));
        self
    }

    /// tooltip lets you specify a tooltip for a given character index in the string.
    pub fn tooltip(
        mut self,
        builder: impl Fn(usize, &mut Window, &mut App) -> Option<AnyView> + 'static,
    ) -> Self {
        self.tooltip_builder = Some(Rc::new(builder));
        self
    }
}

impl Element for InteractiveText {
    type RequestLayoutState = ();
    type PrepaintState = Hitbox;

    fn id(&self) -> Option<ElementId> {
        Some(self.element_id.clone())
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn a11y_role(&self) -> Option<accesskit::Role> {
        Some(accesskit::Role::Label)
    }

    fn write_a11y_info(&self, node: &mut accesskit::Node) {
        node.set_value(self.text.text.to_string());
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        self.text.request_layout(None, inspector_id, window, cx)
    }

    fn prepaint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        state: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Hitbox {
        window.with_optional_state_mut::<InteractiveTextState, _>(
            global_id,
            |mut interactive_state, window| {
                if let Some(interactive_state) = interactive_state.as_deref_mut() {
                    if self.tooltip_builder.is_some() {
                        self.tooltip_id =
                            set_tooltip_on_window(&interactive_state.active_tooltip, window);
                    } else {
                        // If there is no longer a tooltip builder, remove the active tooltip.
                        interactive_state.long_press_tooltip_active.set(false);
                        interactive_state.active_tooltip.take();
                    }
                }

                self.text
                    .prepaint(None, inspector_id, bounds, state, window, cx);
                let hitbox = window.insert_hitbox(bounds, HitboxBehavior::Normal);
                // Window prepaint checks the active tooltip after this.
                if self.tooltip_builder.is_some()
                    && let Some(interactive_state) = interactive_state
                {
                    *interactive_state.tooltip_source.borrow_mut() = Some((
                        self.text.layout().clone(),
                        hitbox.bounds.intersect(&hitbox.content_mask.bounds),
                    ));
                }
                hitbox
            },
        )
    }

    fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut Self::RequestLayoutState,
        hitbox: &mut Hitbox,
        window: &mut Window,
        cx: &mut App,
    ) {
        let current_view = window.current_view();
        let text_layout = self.text.layout().clone();
        window.with_element_state_mut::<InteractiveTextState, _>(
            global_id.unwrap(),
            |interactive_state, window| {
                let interactive_state = interactive_state.get_or_insert_default();
                if let Some(click_listener) = self.click_listener.take() {
                    let mouse_position = window.mouse_position();
                    if let Some(ix) = text_layout.source_index_for_position(mouse_position)
                        && self
                            .clickable_ranges
                            .iter()
                            .any(|range| range.contains(&ix))
                    {
                        window.set_cursor_style(crate::CursorStyle::PointingHand, hitbox)
                    }

                    window.on_mouse_event({
                        let hitbox = hitbox.clone();
                        let text_layout = text_layout.clone();
                        let mouse_down = interactive_state.mouse_down_index.clone();
                        move |event: &MouseDownEvent, phase, window, _| {
                            if phase == DispatchPhase::Bubble
                                && event.button == MouseButton::Left
                                && hitbox.is_hovered(window)
                                && let Some(index) =
                                    text_layout.source_index_for_position(event.position)
                            {
                                mouse_down.set(Some(index));
                                window.refresh();
                            }
                        }
                    });

                    window.on_mouse_event({
                        let hitbox = hitbox.clone();
                        let text_layout = text_layout.clone();
                        let mouse_down = interactive_state.mouse_down_index.clone();
                        let clickable_ranges = mem::take(&mut self.clickable_ranges);
                        let mut captured_mouse_down = None;
                        move |event: &MouseUpEvent, phase, window, cx| {
                            if event.button != MouseButton::Left {
                                return;
                            }
                            match phase {
                                // Clear the press even if another handler stops propagation.
                                DispatchPhase::Capture => {
                                    captured_mouse_down = mouse_down.take();
                                    if captured_mouse_down.is_some() {
                                        window.refresh();
                                    }
                                }
                                DispatchPhase::Bubble => {
                                    if let Some(mouse_down_index) = captured_mouse_down.take()
                                        && hitbox.is_hovered(window)
                                        && let Some(mouse_up_index) =
                                            text_layout.source_index_for_position(event.position)
                                    {
                                        click_listener(
                                            &clickable_ranges,
                                            InteractiveTextClickEvent {
                                                mouse_down_index,
                                                mouse_up_index,
                                            },
                                            window,
                                            cx,
                                        );
                                    }
                                }
                            }
                        }
                    });
                }

                let update_hover = Rc::new({
                    let hover_listener = self.hover_listener.take();
                    let hovered_index = interactive_state.hovered_index.clone();
                    move |updated: Option<usize>,
                          event: MouseMoveEvent,
                          window: &mut Window,
                          cx: &mut App| {
                        if hovered_index.replace(updated) != updated {
                            if let Some(hover_listener) = hover_listener.as_ref() {
                                hover_listener(updated, event, window, cx);
                            }
                            cx.notify(current_view);
                        }
                    }
                });

                window.on_mouse_event({
                    let update_hover = update_hover.clone();
                    let hitbox = hitbox.clone();
                    let text_layout = text_layout.clone();
                    move |event: &MouseMoveEvent, phase, window, cx| {
                        if phase != DispatchPhase::Bubble {
                            return;
                        }
                        let updated = if hitbox.is_hovered(window) {
                            text_layout.source_index_for_position(event.position)
                        } else {
                            None
                        };
                        update_hover(updated, event.clone(), window, cx);
                    }
                });

                // The pointer can leave the window without a final MouseMove.
                window.on_mouse_event(move |event: &MouseExitEvent, phase, window, cx| {
                    if phase == DispatchPhase::Bubble {
                        let MouseExitEvent {
                            position,
                            pressed_button,
                            modifiers,
                        } = event.clone();
                        let event = MouseMoveEvent {
                            position,
                            pressed_button,
                            modifiers,
                        };
                        update_hover(None, event, window, cx);
                    }
                });

                if let Some(tooltip_builder) = self.tooltip_builder.clone() {
                    let active_tooltip = interactive_state.active_tooltip.clone();
                    let build_tooltip = Rc::new({
                        let tooltip_is_hoverable = false;
                        let tooltip_source = interactive_state.tooltip_source.clone();
                        move |window: &mut Window, cx: &mut App| {
                            let text_layout = tooltip_source.borrow().as_ref()?.0.clone();
                            text_layout
                                .source_index_for_position(window.mouse_position())
                                .and_then(|position| tooltip_builder(position, window, cx))
                                .map(|view| (view, tooltip_is_hoverable))
                        }
                    });

                    // Use bounds instead of testing hitbox since this is called during prepaint.
                    let check_is_hovered_during_prepaint = Rc::new({
                        let tooltip_source = interactive_state.tooltip_source.clone();
                        let pending_mouse_down = interactive_state.mouse_down_index.clone();
                        move |window: &Window| {
                            let position = window.mouse_position();
                            tooltip_source.borrow().as_ref().is_some_and(
                                |(text_layout, visible_bounds)| {
                                    text_layout.index_for_position(position).is_ok()
                                        && visible_bounds.contains(&position)
                                },
                            ) && pending_mouse_down.get().is_none()
                        }
                    });

                    let check_is_hovered = Rc::new({
                        let hitbox = hitbox.clone();
                        let text_layout = text_layout.clone();
                        let pending_mouse_down = interactive_state.mouse_down_index.clone();
                        move |window: &Window| {
                            text_layout
                                .index_for_position(window.mouse_position())
                                .is_ok()
                                && hitbox.is_hovered(window)
                                && pending_mouse_down.get().is_none()
                        }
                    });

                    register_tooltip_mouse_handlers(
                        &active_tooltip,
                        self.tooltip_id,
                        build_tooltip,
                        check_is_hovered,
                        check_is_hovered_during_prepaint,
                        interactive_state.long_press_tooltip_active.clone(),
                        None,
                        window,
                    );
                }

                self.text
                    .paint(None, inspector_id, bounds, &mut (), &mut (), window, cx);
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DevicePixels, Font, FontId, FontMetrics, FontRun, GlyphId, InputEvent, LineLayout,
        NoopTextSystem, ParentElement as _, PlatformTextSystem, Render, RenderGlyphParams,
        Styled as _, TestAppContext, TextRenderingMode, div, point, px, size,
    };

    #[test]
    fn highlighted_runs_match_highlighting_the_text_style() {
        let style = TextStyle {
            color: crate::hsla(0.6, 0.5, 0.4, 0.8),
            underline: Some(crate::UnderlineStyle::default()),
            ..TextStyle::default()
        };
        let highlight = HighlightStyle {
            color: Some(crate::hsla(0.1, 0.9, 0.5, 0.5)),
            font_weight: Some(crate::FontWeight::BOLD),
            font_style: Some(crate::FontStyle::Italic),
            background_color: Some(crate::red()),
            underline: None,
            strikethrough: Some(crate::StrikethroughStyle::default()),
            fade_out: Some(0.3),
        };
        let plain = HighlightStyle::default();
        let run = |highlight, len| style.clone().highlight(highlight).to_run(len);

        assert_eq!(
            StyledText::compute_runs("abcdefghij", &style, [(2..4, highlight), (4..7, plain)]),
            [
                run(plain, 2),
                run(highlight, 2),
                run(plain, 3),
                run(plain, 3)
            ]
        );
        assert_eq!(
            StyledText::compute_runs("abc", &style, [(0..3, highlight)]),
            [run(highlight, 3)]
        );
    }

    #[crate::test]
    fn text_layout_hit_tests_aligned_text(cx: &mut crate::TestAppContext) {
        let window = cx.add_empty_window();
        let origin = point(px(13.), px(23.));
        for align in [TextAlign::Center, TextAlign::Right] {
            let text = StyledText::new("AB");
            let layout = text.layout().clone();
            window.draw(origin, size(px(160.), px(100.)), |_, _| {
                div()
                    .flex()
                    .flex_col()
                    .w_full()
                    .text_align(align)
                    .child(text)
            });

            let bounds = layout.bounds();
            let line = &layout.line_layouts()[0];
            let slack = bounds.size.width - line.width();
            assert!(slack > line.width());
            let offset = match align {
                TextAlign::Left => Pixels::ZERO,
                TextAlign::Center => slack / 2.,
                TextAlign::Right => slack,
            };
            let second_glyph_x = line.unwrapped_layout.x_for_index(1);
            assert_eq!(
                layout.position_for_index(1),
                Some(bounds.origin + point(offset + second_glyph_x, Pixels::ZERO)),
                "{align:?}"
            );
            assert_eq!(
                layout.index_for_position(
                    bounds.origin + point(offset + second_glyph_x + px(1.), px(1.))
                ),
                Ok(1),
                "{align:?}"
            );
            assert_eq!(
                layout.index_for_position(bounds.origin + point(px(1.), px(1.))),
                Err(0),
                "{align:?}"
            );
        }
    }

    #[crate::test]
    fn text_layout_excludes_lines_past_the_clamp(cx: &mut crate::TestAppContext) {
        let window = cx.add_empty_window();
        for (ellipsis, expected) in [(false, "α\nβ"), (true, "α\nβ…")] {
            let text = StyledText::new("α\nβ\nγ");
            let layout = text.layout().clone();
            window.draw(point(px(0.), px(0.)), size(px(160.), px(100.)), |_, _| {
                let container = div().w_full().line_clamp(2);
                let container = if ellipsis {
                    container.text_ellipsis()
                } else {
                    container
                };
                container.child(text)
            });
            assert_eq!(layout.text(), expected);
            assert_eq!(layout.len(), expected.len());
            assert_eq!(layout.line_layouts().len(), 2);
            assert!(layout.position_for_index(expected.len() + 1).is_none());
            let bottom = layout.bounds().origin + point(px(1.), layout.line_height() * 2.);
            assert_eq!(layout.index_for_position(bottom), Err(expected.len()));
        }
    }

    #[crate::test]
    fn text_layout_keeps_the_end_of_clamped_text_with_start_ellipsis(cx: &mut TestAppContext) {
        let window = cx.add_empty_window();
        // At 20px a character is 12px wide. Word wrapping and hard breaks leave parts
        // of rows empty, so two rows hold less than twice their width of text.
        let texts =
            [("zzzz aaaa bbbb cccc", 72.), ("abc\ndefgh\nij", 240.)].map(|(source, width)| {
                let text = StyledText::new(source);
                let layout = text.layout().clone();
                window.draw(point(px(0.), px(0.)), size(px(width), px(100.)), |_, _| {
                    div()
                        .w_full()
                        .text_size(px(20.))
                        .line_clamp(2)
                        .text_ellipsis_start()
                        .child(text)
                });
                layout.text()
            });
        assert_eq!(texts, ["…bbbb cccc", "…defgh\nij"]);
    }

    #[crate::test]
    fn text_layout_clamps_nowrap_text_with_end_ellipsis(cx: &mut crate::TestAppContext) {
        let window = cx.add_empty_window();
        for (text, max_lines, width, expected) in [
            ("a\nb", 1, 160., "a…"),
            ("a\r\nb", 1, 160., "a…"),
            ("a\nb", 0, 160., ""),
            ("a\nb", 2, 160., "a\nb"),
            ("a\nb\nc", 2, 160., "a\nb…"),
            ("a\n\nc", 2, 160., "a\n…"),
            ("long first row\nbbbb\nc", 2, 25., "long first row\nb…"),
            ("a\nbbbb\nc", 2, 13., "a\n…"),
            ("a\n", 1, 160., "a"),
            ("a\nb\r\n \n", 2, 160., "a\nb"),
            ("a\nbbbb\n", 2, 25., "a\nb…"),
        ] {
            let text = StyledText::new(text);
            let layout = text.layout().clone();
            window.draw(point(px(0.), px(0.)), size(px(width), px(100.)), |_, _| {
                div()
                    .w_full()
                    .text_size(px(20.))
                    .truncate()
                    .line_clamp(max_lines)
                    .child(text)
            });
            assert_eq!(layout.text(), expected, "clamp {max_lines}, width {width}");
            assert_eq!(layout.len(), expected.len());
            assert_eq!(layout.line_layouts().len(), max_lines);
            assert!(
                layout
                    .line_layouts()
                    .iter()
                    .all(|line| line.wrap_boundaries.is_empty())
            );
        }
    }

    #[crate::test]
    fn text_layout_truncates_fractional_overflow(cx: &mut TestAppContext) {
        let window = cx.add_empty_window();
        for (overflow, truncated, multiline) in [
            (TextOverflow::Truncate("…".into()), "a…", "a…\nd"),
            (TextOverflow::TruncateStart("…".into()), "…c", "…c\nd"),
        ] {
            for (source, width, expected) in [
                ("abc", 31., truncated),
                ("abc\nd", 31., multiline),
                ("abc", 31.5, "abc"),
                ("abc", 32., "abc"),
            ] {
                let text = StyledText::new(source);
                let layout = text.layout().clone();
                window.draw(point(px(0.), px(0.)), size(px(width), px(60.)), |_, _| {
                    div()
                        .w_full()
                        .text_size(px(17.5))
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .text_overflow(overflow.clone())
                        .child(text)
                });
                assert_eq!(layout.text(), expected, "{source:?} at {width}px");
            }
        }
    }

    #[crate::test]
    fn text_layout_truncates_each_hard_line_on_its_own(cx: &mut TestAppContext) {
        let window = cx.add_empty_window();
        for (text, expected) in [
            ("abc\ndefghijkl", "abc\ndefgh…"),
            ("abcdefghijkl\nxy", "abcde…\nxy"),
            ("abcdefghij\nk\nlmnopqrstu", "abcde…\nk\nlmnop…"),
        ] {
            let text = StyledText::new(text);
            let layout = text.layout().clone();
            window.draw(point(px(0.), px(0.)), size(px(80.), px(100.)), |_, _| {
                div().w_full().text_size(px(20.)).truncate().child(text)
            });
            assert_eq!(layout.text(), expected);
            assert_eq!(layout.len(), expected.len());
        }

        let (red, blue) = (crate::red(), crate::blue());
        for (overflow, expected) in [
            (TextOverflow::Truncate("…".into()), "abcde…\nmnopq…"),
            (TextOverflow::TruncateStart("…".into()), "…hijkl\n…tuvwx"),
            (TextOverflow::TruncateMiddle("…".into()), "abc…l\nmno…x"),
        ] {
            let mut first = TextStyle::default().to_run("abcdefghijkl\n".len());
            first.color = red;
            let mut second = TextStyle::default().to_run("mnopqrstuvwx".len());
            second.color = blue;
            let text = StyledText::new("abcdefghijkl\nmnopqrstuvwx").with_runs(vec![first, second]);
            let layout = text.layout().clone();
            window.draw(point(px(0.), px(0.)), size(px(80.), px(100.)), |_, _| {
                div()
                    .w_full()
                    .text_size(px(20.))
                    .overflow_hidden()
                    .whitespace_nowrap()
                    .text_overflow(overflow)
                    .child(text)
            });

            assert_eq!(layout.text(), expected);
            let inner = layout.0.borrow();
            let lines = &inner.as_ref().unwrap().lines;
            for (line, color) in lines.iter().zip([red, blue]) {
                assert!(line.decoration_runs.iter().all(|run| run.color == color));
                let styled: u32 = line.decoration_runs.iter().map(|run| run.len).sum();
                assert_eq!(styled as usize, line.text.len());
            }
        }
    }

    #[crate::test]
    fn text_layout_truncates_nowrap_text_with_line_clamp(cx: &mut crate::TestAppContext) {
        let window = cx.add_empty_window();
        let end = TextOverflow::Truncate("…".into());
        let start = TextOverflow::TruncateStart("…".into());
        let middle = TextOverflow::TruncateMiddle("…".into());
        // At 20px a character is 12px wide.
        for (overflow, clamps, text, expected) in [
            (&end, 1..4, "abcdefghij", "abc…"),
            (&start, 1..4, "abcdefghij", "…hij"),
            (&middle, 1..4, "abcdefghij", "ab…j"),
            (&end, 3..6, "ab\ncdefghij\nk", "ab\ncde…\nk"),
            (&start, 3..6, "ab\ncdefghij\nk", "ab\n…hij\nk"),
            // The clamp hides a hard line.
            (&start, 2..3, "abcdefghijkl\nmnop\nqrst", "…nop\nqrst"),
        ] {
            for max_lines in clamps {
                let text = StyledText::new(text);
                let layout = text.layout().clone();
                window.draw(point(px(0.), px(0.)), size(px(60.), px(100.)), |_, _| {
                    div()
                        .w_full()
                        .text_size(px(20.))
                        .whitespace_nowrap()
                        .text_overflow(overflow.clone())
                        .line_clamp(max_lines)
                        .child(text)
                });
                assert_eq!(layout.text(), expected, "clamp {max_lines}");
            }
        }
    }

    #[crate::test]
    fn text_layout_preserves_run_styles_when_clamping_nowrap_text(cx: &mut crate::TestAppContext) {
        let window = cx.add_empty_window();
        let red = crate::red();
        let blue = crate::blue();
        let mut first = TextStyle::default().to_run("α\nβ".len());
        first.color = red;
        let mut second = TextStyle::default().to_run("\nγ".len());
        second.color = blue;
        let text = StyledText::new("α\nβ\nγ").with_runs(vec![first, second]);
        let layout = text.layout().clone();
        window.draw(point(px(0.), px(0.)), size(px(160.), px(100.)), |_, _| {
            div().w_full().truncate().line_clamp(2).child(text)
        });

        assert_eq!(layout.text(), "α\nβ…");
        let inner = layout.0.borrow();
        let lines = &inner.as_ref().unwrap().lines;
        assert_eq!(lines[0].decoration_runs[0].color, red);
        assert_eq!(lines[1].decoration_runs.len(), 2);
        assert_eq!(lines[1].decoration_runs[0].len as usize, "β".len());
        assert_eq!(lines[1].decoration_runs[0].color, red);
        assert_eq!(lines[1].decoration_runs[1].len as usize, "…".len());
        assert_eq!(lines[1].decoration_runs[1].color, blue);
    }

    /// Gives the "Override" family its own font, records the runs sent to shaping and
    /// moves each glyph closer to the one before it by `kerning`.
    #[derive(Default)]
    struct TestTextSystem {
        shaped_runs: parking_lot::Mutex<Vec<(usize, FontId)>>,
        kerning: Pixels,
    }

    impl PlatformTextSystem for TestTextSystem {
        fn add_fonts(&self, _: Vec<Cow<'static, [u8]>>) -> anyhow::Result<()> {
            Ok(())
        }

        fn all_font_names(&self) -> Vec<String> {
            Vec::new()
        }

        fn font_id(&self, font: &Font) -> anyhow::Result<FontId> {
            Ok(FontId(if font.family == "Override" { 2 } else { 1 }))
        }

        fn font_metrics(&self, font_id: FontId) -> FontMetrics {
            NoopTextSystem.font_metrics(font_id)
        }

        fn typographic_bounds(
            &self,
            font_id: FontId,
            glyph_id: GlyphId,
        ) -> anyhow::Result<Bounds<f32>> {
            NoopTextSystem.typographic_bounds(font_id, glyph_id)
        }

        fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> anyhow::Result<Size<f32>> {
            NoopTextSystem.advance(font_id, glyph_id)
        }

        fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
            NoopTextSystem.glyph_for_char(font_id, ch)
        }

        fn glyph_raster_bounds(
            &self,
            params: &RenderGlyphParams,
        ) -> anyhow::Result<Bounds<DevicePixels>> {
            NoopTextSystem.glyph_raster_bounds(params)
        }

        fn rasterize_glyph(
            &self,
            params: &RenderGlyphParams,
            raster_bounds: Bounds<DevicePixels>,
        ) -> anyhow::Result<(Size<DevicePixels>, Vec<u8>)> {
            NoopTextSystem.rasterize_glyph(params, raster_bounds)
        }

        fn layout_line(&self, text: &str, font_size: Pixels, runs: &[FontRun]) -> LineLayout {
            self.shaped_runs
                .lock()
                .extend(runs.iter().map(|run| (run.len, run.font_id)));
            let mut layout = NoopTextSystem.layout_line(text, font_size, runs);
            for run in &mut layout.runs {
                layout.width -= self.kerning * run.glyphs.len().saturating_sub(1);
                run.glyphs = mem::take(&mut run.glyphs)
                    .into_iter()
                    .enumerate()
                    .map(|(ix, mut glyph)| {
                        glyph.position.x -= self.kerning * ix;
                        glyph
                    })
                    .collect();
            }
            layout
        }

        fn recommended_rendering_mode(
            &self,
            font_id: FontId,
            font_size: Pixels,
        ) -> TextRenderingMode {
            NoopTextSystem.recommended_rendering_mode(font_id, font_size)
        }
    }

    #[crate::test]
    fn font_family_overrides_apply_to_parts_of_runs(cx: &mut TestAppContext) {
        let text_system = Arc::new(TestTextSystem::default());
        let mut cx = TestAppContext::build_with_text_system(
            cx.dispatcher.clone(),
            None,
            text_system.clone(),
        );
        let window = cx.add_empty_window();
        let mut shaped_runs = |text: StyledText| {
            window.draw(point(px(0.), px(0.)), size(px(800.), px(100.)), |_, _| text);
            mem::take(&mut *text_system.shaped_runs.lock())
        };
        let family = SharedString::from("Override");
        let (base, overridden) = (FontId(1), FontId(2));

        let inside_one_run =
            StyledText::new("abcdefghijklm").with_font_family_overrides([(4..9, family.clone())]);
        assert_eq!(
            shaped_runs(inside_one_run),
            [(4, base), (5, overridden), (4, base)]
        );

        let twice_in_one_run = StyledText::new("abcdefghijklm")
            .with_font_family_overrides([(0..2, family.clone()), (4..9, family.clone())]);
        assert_eq!(
            shaped_runs(twice_in_one_run),
            [(2, overridden), (2, base), (5, overridden), (4, base)]
        );

        let across_highlights = StyledText::new("abcdefghijklm")
            .with_highlights([(0..6, HighlightStyle::color(crate::red()))])
            .with_font_family_overrides([(4..9, family)]);
        assert_eq!(
            shaped_runs(across_highlights),
            [(4, base), (2, overridden), (3, overridden), (4, base)]
        );

        cx.quit();
    }

    #[crate::test]
    fn text_layout_keeps_clamped_text_that_fits_once_shaped(cx: &mut TestAppContext) {
        // At 20px a character measured alone is 12px wide, and each one that follows
        // another in shaped text adds 10px.
        let text_system = Arc::new(TestTextSystem {
            kerning: px(2.),
            ..Default::default()
        });
        let mut cx =
            TestAppContext::build_with_text_system(cx.dispatcher.clone(), None, text_system);
        let window = cx.add_empty_window();
        let end = TextOverflow::Truncate("…".into());
        let start = TextOverflow::TruncateStart("…".into());
        let middle = TextOverflow::TruncateMiddle("…".into());
        for (overflow, source, width, expected) in [
            (end.clone(), "abcd efgh", 52., "abcd efgh"),
            (end.clone(), "abcde\nfghij", 52., "abcde\nfghij"),
            (start, "abcd efgh", 52., "abcd efgh"),
            (middle.clone(), "abcd", 44., "abcd"),
            (end, "abcd efgh ijkl", 52., "abcd ef…"),
            (middle, "abcd efgh", 52., "ab…h"),
        ] {
            let text = StyledText::new(source);
            let layout = text.layout().clone();
            window.draw(point(px(0.), px(0.)), size(px(width), px(100.)), |_, _| {
                div()
                    .w_full()
                    .text_size(px(20.))
                    .line_clamp(2)
                    .text_overflow(overflow)
                    .child(text)
            });
            assert_eq!(layout.text(), expected, "{source:?} in {width}px");
        }
        cx.quit();
    }

    #[crate::test]
    fn text_layout_maps_byte_offsets_across_hard_lines(cx: &mut TestAppContext) {
        let window = cx.add_empty_window();
        let origin = point(px(13.), px(23.));
        for source in ["AB\nWXYZ", "é\n\n β \n"] {
            let text = StyledText::new(source);
            let layout = text.layout().clone();
            window.draw(origin, size(px(160.), px(120.)), |_, _| text);

            let mut left = origin;
            let mut start = 0;
            for line in source.split('\n') {
                assert_eq!(layout.position_for_index(start), Some(left));
                assert_eq!(
                    layout.index_for_position(left - point(px(1.), px(0.))),
                    Err(start)
                );
                assert_eq!(
                    layout.index_for_position(left + point(px(150.), px(1.))),
                    Err(start + line.len())
                );
                for (offset, _) in line.char_indices() {
                    let index = start + offset;
                    let position = layout.position_for_index(index).unwrap();
                    assert_eq!(
                        layout.index_for_position(position + point(px(1.), px(1.))),
                        Ok(index)
                    );
                }
                let first = if line.is_empty() {
                    Err(start)
                } else {
                    Ok(start)
                };
                for y in [px(0.), layout.line_height() - px(1.)] {
                    assert_eq!(layout.index_for_position(left + point(px(1.), y)), first);
                }
                left.y += layout.line_height();
                start += line.len() + 1;
            }
            assert_eq!(
                layout.index_for_position(left + point(px(1.), px(0.))),
                Err(source.len())
            );
            assert_eq!(layout.position_for_index(source.len() + 1), None);
        }
    }

    #[test]
    fn wrapped_text_preserves_rtl_source_order() {
        use crate::{
            FontId, GlyphId, LineLayout, ShapedGlyph, ShapedGlyphs, ShapedRun, WrapBoundary,
        };
        use smallvec::smallvec;

        let text = "אבגדהו";
        let len = text.len();
        let glyphs = text
            .char_indices()
            .rev()
            .enumerate()
            .map(|(column, (index, _))| ShapedGlyph {
                id: GlyphId(1),
                position: point(px(column as f32 * 10.), Pixels::ZERO),
                index,
                is_emoji: false,
            })
            .collect();
        let line = WrappedLine {
            layout: Arc::new(WrappedLineLayout {
                unwrapped_layout: Arc::new(LineLayout {
                    width: px(60.),
                    runs: vec![ShapedRun {
                        font_id: FontId(0),
                        glyphs: ShapedGlyphs::from_vec(glyphs),
                    }],
                    len,
                    ..LineLayout::default()
                }),
                wrap_boundaries: smallvec![
                    WrapBoundary {
                        run_ix: 0,
                        glyph_ix: 2
                    },
                    WrapBoundary {
                        run_ix: 0,
                        glyph_ix: 4
                    },
                ],
                wrap_width: Some(px(20.)),
            }),
            text: text.into(),
            decoration_runs: SmallVec::new(),
        };
        let layout = TextLayout::default();
        layout.0.replace(Some(TextLayoutInner {
            len,
            lines: smallvec![line],
            line_height: px(20.),
            wrap_width: Some(px(20.)),
            truncate_width: None,
            elisions: SmallVec::new(),
            size: None,
            placement: None,
        }));

        assert_eq!(layout.wrapped_text(), "אב\nגד\nהו");
    }

    #[derive(Clone, Default)]
    struct LinkView {
        source: &'static str,
        ranges: Vec<Range<usize>>,
        overflow: Option<TextOverflow>,
        line_clamp: Option<usize>,
        wrap: bool,
        layout: TextLayout,
        clicks: Rc<RefCell<Vec<usize>>>,
        hovers: Rc<RefCell<Vec<Option<usize>>>>,
    }

    impl Render for LinkView {
        fn render(&mut self, _: &mut Window, _: &mut crate::Context<Self>) -> impl IntoElement {
            let text = StyledText::new(self.source);
            self.layout = text.layout().clone();
            let clicks = self.clicks.clone();
            let hovers = self.hovers.clone();
            let container = match self.overflow.clone() {
                Some(overflow) if self.wrap => div().text_overflow(overflow),
                Some(overflow) => div().whitespace_nowrap().text_overflow(overflow),
                None => div(),
            };
            let container = if let Some(line_clamp) = self.line_clamp {
                container.line_clamp(line_clamp)
            } else {
                container
            };
            container.child(
                InteractiveText::new("links", text)
                    .on_hover(move |index, _, _, _| hovers.borrow_mut().push(index))
                    .on_click(self.ranges.clone(), move |index, _, _| {
                        clicks.borrow_mut().push(index)
                    }),
            )
        }
    }

    // Keep the sequence in one update so only explicit draws can repaint the links.
    fn with_links(cx: &mut TestAppContext, test: impl FnOnce(LinkView, &mut Window, &mut App)) {
        let (view, cx) = cx.add_window_view(|_, _| LinkView {
            source: "first and second",
            ranges: vec![0..5, 10..16],
            ..Default::default()
        });
        cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            test(view.read(cx).clone(), window, cx);
        });
    }

    impl LinkView {
        fn at(&self, index: usize) -> Point<Pixels> {
            self.layout.position_for_index(index).unwrap() + point(px(1.), px(1.))
        }
    }

    fn down(window: &mut Window, cx: &mut App, position: Point<Pixels>, button: MouseButton) {
        window.dispatch_event(
            MouseDownEvent {
                position,
                button,
                click_count: 1,
                ..Default::default()
            }
            .to_platform_input(),
            cx,
        );
    }

    fn up(window: &mut Window, cx: &mut App, position: Point<Pixels>, button: MouseButton) {
        window.dispatch_event(
            MouseUpEvent {
                position,
                button,
                click_count: 1,
                ..Default::default()
            }
            .to_platform_input(),
            cx,
        );
    }

    #[crate::test]
    fn interactive_text_tooltip_does_not_stay_where_the_text_was(cx: &mut TestAppContext) {
        use crate::{AppContext as _, InteractiveElement as _};
        use std::time::Duration;

        struct Tooltip;

        impl Render for Tooltip {
            fn render(&mut self, _: &mut Window, _: &mut crate::Context<Self>) -> impl IntoElement {
                div().size(px(20.)).debug_selector(|| "tooltip".into())
            }
        }

        #[derive(Default)]
        struct View {
            top: Pixels,
            layout: TextLayout,
        }

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut crate::Context<Self>) -> impl IntoElement {
                let text = StyledText::new("some text");
                self.layout = text.layout().clone();
                div().pt(self.top).child(
                    InteractiveText::new("text", text)
                        .tooltip(|_, _, cx| Some(cx.new(|_| Tooltip).into())),
                )
            }
        }

        let (view, cx) = cx.add_window_view(|_, _| View::default());
        let position = view.read_with(cx, |view, _| {
            view.layout.position_for_index(1).unwrap() + point(px(1.), px(1.))
        });
        let move_text = |view: &crate::Entity<View>, cx: &mut crate::VisualTestContext, top| {
            view.update(cx, |view, cx| {
                view.top = top;
                cx.notify();
            });
            cx.run_until_parked();
        };
        let wait = |cx: &mut crate::VisualTestContext| {
            cx.executor().advance_clock(Duration::from_millis(500));
            cx.run_until_parked();
        };

        // The text moves before the tooltip is due.
        cx.simulate_mouse_move(position, None, Default::default());
        move_text(&view, cx, px(200.));
        wait(cx);
        assert!(cx.debug_bounds("tooltip").is_none());

        // The text moves while the tooltip is visible.
        move_text(&view, cx, px(0.));
        cx.simulate_mouse_move(position, None, Default::default());
        wait(cx);
        assert!(cx.debug_bounds("tooltip").is_some());
        move_text(&view, cx, px(200.));
        assert!(cx.debug_bounds("tooltip").is_none());
    }

    #[crate::test]
    fn interactive_text_click_spans_wrapped_and_hard_lines(cx: &mut TestAppContext) {
        let source = "é start middle\nβend";
        let start = "é ".len();
        let (view, cx) = cx.add_window_view(|_, _| LinkView {
            source,
            ranges: vec![0.."é".len(), start..source.len()],
            ..Default::default()
        });
        let before = view.read_with(cx, |links, _| links.clone());
        let middle = source.find("dd").unwrap();
        assert_eq!(before.at(start).y, before.at(middle).y);
        cx.simulate_mouse_down(before.at(start), MouseButton::Left, Default::default());
        cx.simulate_resize(size(px(80.), px(200.)));
        cx.run_until_parked();
        let after = view.read_with(cx, |links, _| links.clone());
        let end = source.find("end").unwrap();
        assert!(after.at(start).y < after.at(middle).y);
        assert!(after.at(middle).y < after.at(end).y);
        cx.simulate_mouse_up(after.at(middle), MouseButton::Left, Default::default());
        assert_eq!(*after.clicks.borrow(), [1]);
        cx.simulate_mouse_down(after.at(middle), MouseButton::Left, Default::default());
        cx.simulate_mouse_up(after.at(end), MouseButton::Left, Default::default());
        assert_eq!(*after.clicks.borrow(), [1, 1]);
    }

    #[crate::test]
    fn interactive_text_maps_truncated_text_to_its_source(cx: &mut TestAppContext) {
        let source = "first and some more words before second";
        let second = source.find("second").unwrap();
        for (overflow, first_visible) in [
            (TextOverflow::TruncateStart("…".into()), false),
            (TextOverflow::TruncateMiddle("…".into()), true),
        ] {
            let (view, cx) = cx.add_window_view(|_, _| LinkView {
                source,
                ranges: vec![0..5, second..source.len()],
                overflow: Some(overflow),
                ..Default::default()
            });
            cx.simulate_resize(size(px(200.), px(100.)));
            cx.run_until_parked();
            let links = view.read_with(cx, |links, _| links.clone());
            let shown = links.layout.text();
            assert!(shown.contains('…') && shown.ends_with("second"), "{shown}");

            let link = links.at(shown.find("second").unwrap() + 1);
            cx.simulate_mouse_move(link, None, Default::default());
            assert_eq!(*links.hovers.borrow(), [Some(second + 1)], "{shown}");
            cx.simulate_click(link, Default::default());
            assert_eq!(*links.clicks.borrow(), [1], "{shown}");

            cx.simulate_click(links.at(0), Default::default());
            let expected: &[_] = if first_visible { &[1, 0] } else { &[1] };
            assert_eq!(*links.clicks.borrow(), expected, "{shown}");
        }
    }

    #[crate::test]
    fn interactive_text_maps_text_around_an_affix_that_repeats_it(cx: &mut TestAppContext) {
        let source = "first. and some more words before second";
        let second = source.find("second").unwrap();
        let (view, cx) = cx.add_window_view(|_, _| LinkView {
            source,
            ranges: vec![0..5, second..source.len()],
            overflow: Some(TextOverflow::TruncateMiddle("...".into())),
            ..Default::default()
        });
        cx.simulate_resize(size(px(120.), px(100.)));
        cx.run_until_parked();
        let links = view.read_with(cx, |links, _| links.clone());
        assert_eq!(links.layout.text(), "first....ond");

        let link = links.at("first....o".len());
        cx.simulate_mouse_move(link, None, Default::default());
        cx.simulate_click(link, Default::default());
        assert_eq!(*links.hovers.borrow(), [Some(source.len() - 2)]);
        assert_eq!(*links.clicks.borrow(), [1]);
    }

    #[crate::test]
    fn interactive_text_maps_each_truncated_line_to_its_source(cx: &mut TestAppContext) {
        let source = "first and some more words\nplain\nαβγ words before second";
        let second = source.find("second").unwrap();
        for overflow in [
            TextOverflow::TruncateStart("…".into()),
            TextOverflow::TruncateMiddle("…".into()),
        ] {
            let (view, cx) = cx.add_window_view(|_, _| LinkView {
                source,
                ranges: vec![0..5, second..source.len()],
                overflow: Some(overflow),
                ..Default::default()
            });
            cx.simulate_resize(size(px(150.), px(100.)));
            cx.run_until_parked();
            let links = view.read_with(cx, |links, _| links.clone());
            let shown = links.layout.text();
            assert_eq!(shown.matches('…').count(), 2, "{shown}");

            for word in ["ds\n", "plain", "nd"] {
                let position = links.at(shown.rfind(word).unwrap());
                cx.simulate_mouse_move(position, None, Default::default());
                let expected = source.rfind(word);
                assert_eq!(links.hovers.borrow().last(), Some(&expected), "{shown}");
            }
            cx.simulate_click(links.at(shown.len() - 1), Default::default());
            assert_eq!(*links.clicks.borrow(), [1], "{shown}");
        }
    }

    #[crate::test]
    fn interactive_text_maps_links_after_end_truncation(cx: &mut TestAppContext) {
        let source = "first... αβγ and some extra words\nésecond... 中間 and a lot of text\nthird";
        let second = source.find("ésecond").unwrap();
        let third = source.find("third").unwrap();
        for affix in ["...", "", "...\n"] {
            let (view, cx) = cx.add_window_view(|_, _| LinkView {
                source,
                ranges: vec![0..second - 1, second..third - 1, third..source.len()],
                overflow: Some(TextOverflow::Truncate(affix.into())),
                ..Default::default()
            });
            cx.simulate_resize(size(px(160.), px(150.)));
            cx.run_until_parked();
            let links = view.read_with(cx, |links, _| links.clone());
            let shown = links.layout.text();
            let shown_lines: Vec<_> = shown.split('\n').filter(|line| !line.is_empty()).collect();
            let visible_affix = affix.trim_end_matches('\n');
            assert_eq!(shown_lines.len(), 3, "{shown}");
            assert!(shown_lines[0].starts_with("first...") && shown_lines[0].len() < second - 1);
            assert!(
                shown_lines[1].starts_with("ésecond...")
                    && shown_lines[1].len() < third - second - 1
            );
            assert!(
                shown_lines[0].ends_with(visible_affix) && shown_lines[1].ends_with(visible_affix)
            );
            assert_eq!(shown_lines[2], "third");

            for (range_index, word) in ["first", "second", "third"].into_iter().enumerate() {
                let position = links.at(shown.find(word).unwrap() + 1);
                cx.simulate_click(position, Default::default());
                assert_eq!(links.clicks.borrow().last(), Some(&range_index), "{shown}");
                cx.simulate_mouse_move(position, None, Default::default());
                let source_index = source.find(word).unwrap() + 1;
                assert_eq!(
                    links.hovers.borrow().last(),
                    Some(&Some(source_index)),
                    "{shown}"
                );
            }

            if !visible_affix.is_empty() {
                let offset = shown_lines[1].len() - visible_affix.len();
                let affix_start = shown.find("ésecond").unwrap() + offset;
                for dot in 0..visible_affix.len() {
                    cx.simulate_mouse_move(links.at(affix_start + dot), None, Default::default());
                    assert_eq!(
                        links.hovers.borrow().last(),
                        Some(&Some(second + offset)),
                        "{shown}, точка {dot}"
                    );
                }
            }
        }
    }

    #[crate::test]
    fn interactive_text_maps_every_end_affix_character_to_the_cut(cx: &mut TestAppContext) {
        for (source, wrap, line_clamp, width, affix, shown, cut) in [
            ("abcdefghi", false, None, 60., "...", "abc...", Some(3)),
            (
                "abcdefghi jkl",
                true,
                Some(1),
                60.,
                "...",
                "abc...",
                Some(3),
            ),
            ("abc\nβ", false, Some(1), 100., "...", "abc...", Some(3)),
            ("abc...\n \n", false, Some(1), 100., "...", "abc...", None),
            ("abc...\n \n", true, Some(1), 100., "...", "abc...", None),
            ("abc...", false, None, 100., "...", "abc...", None),
            (
                "abc\nxyzβwvu",
                false,
                None,
                60.,
                "...",
                "abc\nxyz...",
                Some(7),
            ),
            ("x\nabcdef", false, None, 50., "é.", "x\nabcé.", Some(5)),
        ] {
            let (view, cx) = cx.add_window_view(|_, _| LinkView {
                source,
                ranges: (0..source.len()).map(|index| index..index + 1).collect(),
                overflow: Some(TextOverflow::Truncate(affix.into())),
                line_clamp,
                wrap,
                ..Default::default()
            });
            cx.simulate_resize(size(px(width), px(100.)));
            cx.run_until_parked();
            let links = view.read_with(cx, |links, _| links.clone());
            assert_eq!(
                links.layout.text(),
                shown,
                "{source:?}, {wrap}, {line_clamp:?}"
            );
            for (offset, _) in affix.char_indices() {
                let index = shown.len() - affix.len() + offset;
                let position = links.at(index);
                let expected = cut.unwrap_or(index);
                cx.simulate_mouse_move(position, None, Default::default());
                assert_eq!(
                    links.hovers.borrow().last(),
                    Some(&Some(expected)),
                    "{source:?}, {index}"
                );
                cx.simulate_click(position, Default::default());
                assert_eq!(
                    links.clicks.borrow_mut().pop(),
                    Some(expected),
                    "{source:?}, {index}"
                );
            }
        }
    }

    #[crate::test]
    fn interactive_text_reports_hover_exit_and_reentry(cx: &mut TestAppContext) {
        with_links(cx, |links, window, cx| {
            let inside = links.at(3);
            let outside = point(inside.x, links.layout.bounds().bottom() + px(1.));
            window.dispatch_mouse_move(links.at(1), cx);
            window.dispatch_mouse_move(inside, cx);
            window.draw(cx).clear(cx);
            window.dispatch_mouse_move(inside + point(px(0.), px(1.)), cx);
            window.dispatch_mouse_move(outside, cx);
            window.dispatch_mouse_move(outside, cx);
            window.dispatch_mouse_move(inside, cx);
            assert_eq!(*links.hovers.borrow(), [Some(1), Some(3), None, Some(3)]);
        });
    }

    #[crate::test]
    fn interactive_text_reports_hover_exit_when_pointer_leaves_window(cx: &mut TestAppContext) {
        with_links(cx, |links, window, cx| {
            let inside = links.at(3);
            let exit = MouseExitEvent {
                position: point(px(-1.), inside.y),
                ..Default::default()
            };
            window.dispatch_mouse_move(inside, cx);
            window.dispatch_event(exit.clone().to_platform_input(), cx);
            window.draw(cx).clear(cx);
            window.dispatch_event(exit.to_platform_input(), cx);
            assert_eq!(*links.hovers.borrow(), [Some(3), None]);

            window.dispatch_mouse_move(inside, cx);
            assert_eq!(*links.hovers.borrow(), [Some(3), None, Some(3)]);
        });
    }

    #[crate::test]
    fn interactive_text_clicks_with_and_without_repaint(cx: &mut TestAppContext) {
        with_links(cx, |links, window, cx| {
            down(window, cx, links.at(1), MouseButton::Left);
            up(window, cx, links.at(3), MouseButton::Left);
            assert_eq!(*links.clicks.borrow(), [0]);

            down(window, cx, links.at(11), MouseButton::Left);
            up(window, cx, links.at(11), MouseButton::Left);
            assert_eq!(*links.clicks.borrow(), [0, 1]);

            down(window, cx, links.at(1), MouseButton::Left);
            window.draw(cx).clear(cx);
            up(window, cx, links.at(1), MouseButton::Left);
            assert_eq!(*links.clicks.borrow(), [0, 1, 0]);
        });
    }

    #[crate::test]
    fn interactive_text_release_away_from_link_cancels_press(cx: &mut TestAppContext) {
        with_links(cx, |links, window, cx| {
            let first = links.at(1);
            for release in [links.at(7), links.at(11), point(px(5.), px(200.))] {
                down(window, cx, first, MouseButton::Left);
                window.draw(cx).clear(cx);
                up(window, cx, release, MouseButton::Left);
                up(window, cx, first, MouseButton::Left);
                assert!(links.clicks.borrow().is_empty());
            }
            down(window, cx, first, MouseButton::Left);
            up(window, cx, first, MouseButton::Left);
            assert_eq!(*links.clicks.borrow(), [0]);
        });
    }

    #[crate::test]
    fn interactive_text_ignores_secondary_button(cx: &mut TestAppContext) {
        with_links(cx, |links, window, cx| {
            let first = links.at(1);
            down(window, cx, first, MouseButton::Right);
            window.draw(cx).clear(cx);
            up(window, cx, first, MouseButton::Right);
            up(window, cx, first, MouseButton::Left);
            assert!(links.clicks.borrow().is_empty());

            down(window, cx, first, MouseButton::Left);
            down(window, cx, links.at(11), MouseButton::Right);
            up(window, cx, first, MouseButton::Right);
            assert!(links.clicks.borrow().is_empty());
            up(window, cx, first, MouseButton::Left);
            assert_eq!(*links.clicks.borrow(), [0]);
        });
    }

    #[crate::test]
    fn text_measurement_depends_only_on_its_inputs(cx: &mut crate::TestAppContext) {
        let cx = cx.add_empty_window();
        cx.update(|window, cx| {
            let text = SharedString::from("Several words that wrap in a narrow parent");
            let narrow = Size {
                width: crate::AvailableSpace::Definite(crate::px(60.)),
                height: crate::AvailableSpace::MaxContent,
            };
            let wide = Size {
                width: crate::AvailableSpace::Definite(crate::px(2000.)),
                ..narrow
            };
            let unconstrained = Size {
                width: crate::AvailableSpace::MaxContent,
                ..narrow
            };
            // The height of the lines a layout would paint.
            let painted_height = |layout: &TextLayout| {
                layout.0.borrow().as_ref().map(|measured| {
                    measured
                        .lines
                        .iter()
                        .map(|line| line.size(measured.line_height).height)
                        .sum::<Pixels>()
                })
            };
            let fresh_size =
                |space: Size<crate::AvailableSpace>, window: &mut Window, cx: &mut App| {
                    TextLayout::default()
                        .measurement(text.clone(), None, window)
                        .measure(Size::default(), space, false, window, cx)
                };

            let layout = TextLayout::default();
            let mut measure = layout.measurement(text.clone(), None, window);
            let narrow_size = measure.measure(Size::default(), narrow, true, window, cx);
            // An unconstrained probe measures the unwrapped text, rather than answering
            // with the size of whatever was measured before it.
            let unconstrained_size =
                measure.measure(Size::default(), unconstrained, false, window, cx);
            assert_eq!(unconstrained_size, fresh_size(unconstrained, window, cx));
            assert!(unconstrained_size.size.width > narrow_size.size.width);
            assert!(unconstrained_size.size.height < narrow_size.size.height);

            // Probes don't replace the lines kept for painting; the final measurement does.
            assert_eq!(painted_height(&layout), Some(narrow_size.size.height));
            let wide_size = measure.measure(Size::default(), wide, false, window, cx);
            assert!(wide_size.size.height < narrow_size.size.height);
            assert_eq!(painted_height(&layout), Some(narrow_size.size.height));
            measure.measure(Size::default(), wide, true, window, cx);
            assert_eq!(painted_height(&layout), Some(wide_size.size.height));

            // A measure with the same inputs takes over the lines, and measures the same
            // as one measuring from scratch.
            let next_layout = TextLayout::default();
            let mut next = next_layout.measurement(text.clone(), None, window);
            assert!(next.reuse_measurement(&mut measure));
            assert_eq!(painted_height(&next_layout), Some(wide_size.size.height));
            for space in [narrow, wide, unconstrained] {
                assert_eq!(
                    next.measure(Size::default(), space, false, window, cx),
                    fresh_size(space, window, cx)
                );
            }

            let mut changed = TextLayout::default().measurement("Other text".into(), None, window);
            assert!(!changed.reuse_measurement(&mut next));
        });
    }

    #[test]
    fn test_into_element_for() {
        use crate::{ParentElement as _, SharedString, div};
        use std::borrow::Cow;

        let _ = div().child("static str");
        let _ = div().child("String".to_string());
        let _ = div().child(Cow::Borrowed("Cow"));
        let _ = div().child(SharedString::from("SharedString"));
    }

    #[test]
    fn text_macro_id() {
        // one call to `text!` = one id
        fn make_text_stable_id(happy: bool) -> Text {
            text!(if happy { "happy" } else { "sad" })
        }

        // two calls to `text!` = two ids
        fn make_text_unstable_id(happy: bool) -> Text {
            if happy { text!("happy") } else { text!("sad") }
        }

        assert_eq!(make_text_stable_id(false).id, make_text_stable_id(true).id);
        assert_ne!(
            make_text_unstable_id(false).id,
            make_text_unstable_id(true).id
        );
    }
}
