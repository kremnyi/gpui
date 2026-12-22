use unicode_bidi::BidiInfo;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BaseDirection {
    LeftToRight,
    RightToLeft,
    Natural,
}

/// Returns the UAX #9 base writing direction of the paragraph containing
/// `offset_utf16` inside `text` (bounded by Unicode paragraph separators).
pub(crate) fn paragraph_base_direction(text: &str, offset_utf16: usize) -> BaseDirection {
    let (paragraph, _) = paragraph_slice_and_byte(text, offset_utf16);
    if paragraph.is_empty() {
        return BaseDirection::Natural;
    }
    let bidi = BidiInfo::new(paragraph, None);
    let Some(para) = bidi.paragraphs.first() else {
        return BaseDirection::Natural;
    };
    if para.level.is_rtl() {
        BaseDirection::RightToLeft
    } else if unicode_bidi::get_base_direction(paragraph) == unicode_bidi::Direction::Ltr {
        BaseDirection::LeftToRight
    } else {
        BaseDirection::Natural
    }
}

/// Returns the UAX #9 resolved run direction at `offset_utf16` within its
/// Unicode paragraph. Falls back to `BaseDirection::Natural` for
/// empty or neutral-only paragraphs.
pub(crate) fn run_direction(text: &str, offset_utf16: usize) -> BaseDirection {
    let (paragraph, local_byte) = paragraph_slice_and_byte(text, offset_utf16);
    if paragraph.is_empty()
        || unicode_bidi::get_base_direction(paragraph) == unicode_bidi::Direction::Mixed
    {
        return BaseDirection::Natural;
    }
    let bidi = BidiInfo::new(paragraph, None);
    if bidi.levels.is_empty() {
        return BaseDirection::Natural;
    }
    let idx = local_byte.min(paragraph.len().saturating_sub(1));
    if bidi.levels[idx].is_rtl() {
        BaseDirection::RightToLeft
    } else {
        BaseDirection::LeftToRight
    }
}

/// Steps visually left (`is_left = true`) or right (`is_left = false`) by
/// `count` Unicode scalar values inside `text`, using UAX #9 visual run order
/// within each paragraph and crossing Unicode paragraph boundaries.
/// Each logical boundary appears at most once per paragraph so offset-only
/// navigation cannot loop at bidi run boundaries.
/// Returns `None` only when stepping past the ends of `text`.
pub(crate) fn visual_step_utf16(
    text: &str,
    offset_utf16: usize,
    is_left: bool,
    count: usize,
) -> Option<usize> {
    let mut current = offset_utf16;
    for _ in 0..count {
        current = visual_step_once(text, current, is_left)?;
    }
    Some(current)
}

fn visual_step_once(text: &str, offset_utf16: usize, is_left: bool) -> Option<usize> {
    let total_utf16 = text.encode_utf16().count();
    let (paragraph, para_start_utf16, para_end_utf16) =
        paragraph_bounds_utf16(text, offset_utf16.min(total_utf16));

    if paragraph.is_empty() {
        return step_across_paragraph(
            text,
            para_start_utf16,
            para_end_utf16,
            total_utf16,
            !is_left,
        );
    }

    let bidi = BidiInfo::new(paragraph, None);
    let para = bidi.paragraphs.first()?;
    let para_is_rtl = para.level.is_rtl();
    let boundaries = unique_visual_boundaries(paragraph, para_start_utf16, para_end_utf16, &bidi);
    if boundaries.is_empty() {
        return step_across_paragraph(
            text,
            para_start_utf16,
            para_end_utf16,
            total_utf16,
            !is_left,
        );
    }

    let pos = boundaries
        .iter()
        .position(|&b| b == offset_utf16)
        .unwrap_or_else(|| if para_is_rtl { boundaries.len() - 1 } else { 0 });

    if is_left {
        if let Some(prev) = pos.checked_sub(1) {
            return Some(boundaries[prev]);
        }
        let go_next = para_is_rtl;
        step_across_paragraph(text, para_start_utf16, para_end_utf16, total_utf16, go_next)
    } else if pos + 1 < boundaries.len() {
        Some(boundaries[pos + 1])
    } else {
        let go_next = !para_is_rtl;
        step_across_paragraph(text, para_start_utf16, para_end_utf16, total_utf16, go_next)
    }
}

fn step_across_paragraph(
    text: &str,
    para_start_utf16: usize,
    para_end_utf16: usize,
    total_utf16: usize,
    go_next: bool,
) -> Option<usize> {
    if go_next {
        let next_start = next_paragraph_start_utf16(text, para_end_utf16)?;
        if next_start <= total_utf16 {
            Some(next_start)
        } else {
            None
        }
    } else {
        let prev_end = prev_paragraph_end_utf16(text, para_start_utf16)?;
        Some(prev_end)
    }
}

fn is_paragraph_separator(ch: char) -> bool {
    unicode_bidi::bidi_class(ch) == unicode_bidi::BidiClass::B
}

fn next_paragraph_start_utf16(text: &str, para_end_utf16: usize) -> Option<usize> {
    let byte = utf16_to_byte(text, para_end_utf16);
    let rest = &text[byte..];
    if let Some(after) = rest.strip_prefix("\r\n") {
        let _ = after;
        Some(para_end_utf16 + 2)
    } else if rest.starts_with(is_paragraph_separator) {
        Some(para_end_utf16 + 1)
    } else {
        None
    }
}

fn prev_paragraph_end_utf16(text: &str, para_start_utf16: usize) -> Option<usize> {
    if para_start_utf16 == 0 {
        return None;
    }
    let byte = utf16_to_byte(text, para_start_utf16);
    let before = &text[..byte];
    if before.ends_with("\r\n") {
        Some(para_start_utf16 - 2)
    } else if before.ends_with(is_paragraph_separator) {
        Some(para_start_utf16 - 1)
    } else {
        None
    }
}

fn utf16_to_byte(text: &str, offset_utf16: usize) -> usize {
    let mut utf16 = 0usize;
    for (byte_idx, ch) in text.char_indices() {
        if utf16 >= offset_utf16 {
            return byte_idx;
        }
        utf16 += ch.len_utf16();
    }
    text.len()
}

fn unique_visual_boundaries(
    paragraph: &str,
    para_start_utf16: usize,
    para_end_utf16: usize,
    bidi: &BidiInfo<'_>,
) -> Vec<usize> {
    let Some(para) = bidi.paragraphs.first() else {
        return Vec::new();
    };
    let (_, runs) = bidi.visual_runs(para, 0..paragraph.len());

    let mut char_spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut cur_utf16 = para_start_utf16;
    for (byte_idx, ch) in paragraph.char_indices() {
        let len = ch.len_utf16();
        char_spans.push((byte_idx, cur_utf16, cur_utf16 + len));
        cur_utf16 += len;
    }

    let mut visual: Vec<(usize, usize, bool)> = Vec::with_capacity(char_spans.len());
    for run in runs {
        let is_rtl = bidi.levels[run.start].is_rtl();
        let iter = char_spans
            .iter()
            .filter(|&&(b, _, _)| run.contains(&b))
            .map(|&(_, s, e)| (s, e, is_rtl));
        if is_rtl {
            let start = visual.len();
            visual.extend(iter);
            visual[start..].reverse();
        } else {
            visual.extend(iter);
        }
    }

    let mut boundaries: Vec<usize> = Vec::with_capacity(visual.len() + 1);
    let mut push_unique = |offset: usize| {
        if !boundaries.contains(&offset) {
            boundaries.push(offset);
        }
    };
    for &(s, e, is_rtl) in &visual {
        let (left_edge, right_edge) = if is_rtl { (e, s) } else { (s, e) };
        push_unique(left_edge);
        push_unique(right_edge);
    }
    // Guarantee both paragraph endpoints are present so cross-paragraph stepping
    // always has a valid entry and exit offset.
    push_unique(para_start_utf16);
    push_unique(para_end_utf16);
    // Keep visual endpoints aligned with paragraph base direction:
    // LTR starts at para_start_utf16 (left) and ends at para_end_utf16 (right);
    // RTL starts at para_start_utf16 (right) and ends at para_end_utf16 (left).
    if para.level.is_rtl() {
        if let Some(pos) = boundaries.iter().position(|&b| b == para_end_utf16) {
            let val = boundaries.remove(pos);
            boundaries.insert(0, val);
        }
        if let Some(pos) = boundaries.iter().position(|&b| b == para_start_utf16) {
            let val = boundaries.remove(pos);
            boundaries.push(val);
        }
    } else {
        if let Some(pos) = boundaries.iter().position(|&b| b == para_start_utf16) {
            let val = boundaries.remove(pos);
            boundaries.insert(0, val);
        }
        if let Some(pos) = boundaries.iter().position(|&b| b == para_end_utf16) {
            let val = boundaries.remove(pos);
            boundaries.push(val);
        }
    }
    boundaries
}

fn paragraph_bounds_utf16(text: &str, offset_utf16: usize) -> (&str, usize, usize) {
    let byte_at_offset = utf16_to_byte(text, offset_utf16);
    let start = text[..byte_at_offset]
        .rfind(is_paragraph_separator)
        .map_or(0, |idx| {
            idx + text[idx..].chars().next().map_or(1, char::len_utf8)
        });
    let end = text[byte_at_offset..]
        .find(is_paragraph_separator)
        .map_or(text.len(), |rel| byte_at_offset + rel);
    let para_start_utf16 = text[..start].encode_utf16().count();
    let para_end_utf16 = para_start_utf16 + text[start..end].encode_utf16().count();
    (&text[start..end], para_start_utf16, para_end_utf16)
}

/// Extracts the Unicode paragraph surrounding `offset_utf16`,
/// along with its starting UTF-16 offset in `text` and the byte offset of
/// `offset_utf16` inside that slice.
fn paragraph_slice_and_start_utf16(text: &str, offset_utf16: usize) -> (&str, usize, usize) {
    let mut byte_at_offset = text.len();
    let mut utf16 = 0usize;
    for (byte_idx, ch) in text.char_indices() {
        if utf16 >= offset_utf16 {
            byte_at_offset = byte_idx;
            break;
        }
        utf16 += ch.len_utf16();
    }

    let start = text[..byte_at_offset]
        .rfind(is_paragraph_separator)
        .map_or(0, |idx| {
            idx + text[idx..].chars().next().map_or(1, char::len_utf8)
        });
    let end = text[byte_at_offset..]
        .find(is_paragraph_separator)
        .map_or(text.len(), |rel| byte_at_offset + rel);
    let para_start_utf16 = text[..start].encode_utf16().count();
    (&text[start..end], para_start_utf16, byte_at_offset - start)
}

/// Extracts the Unicode paragraph surrounding `offset_utf16`
/// without scanning beyond the paragraph boundaries, along with the byte
/// offset of `offset_utf16` inside that slice.
fn paragraph_slice_and_byte(text: &str, offset_utf16: usize) -> (&str, usize) {
    let (para, _, local_byte) = paragraph_slice_and_start_utf16(text, offset_utf16);
    (para, local_byte)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arabic_with_digits_has_rtl_paragraph_base() {
        let text = "مرحبا 123";
        assert_eq!(
            paragraph_base_direction(text, 0),
            BaseDirection::RightToLeft
        );
        assert_eq!(
            paragraph_base_direction(text, 6),
            BaseDirection::RightToLeft
        );
    }

    #[test]
    fn emoji_prefix_before_arabic_has_rtl_paragraph_base() {
        let text = "👍 مرحبا";
        assert_eq!(
            paragraph_base_direction(text, 0),
            BaseDirection::RightToLeft
        );
    }

    #[test]
    fn arabic_with_korean_has_rtl_base_and_ltr_korean_run() {
        let text = "مرحبا 안녕";
        assert_eq!(
            paragraph_base_direction(text, 6),
            BaseDirection::RightToLeft
        );
        let bidi = BidiInfo::new(text, None);
        let korean_byte = text.find("안녕").unwrap();
        assert!(bidi.levels[korean_byte].is_ltr());
    }

    #[test]
    fn multi_paragraph_uses_surrounding_paragraph_only() {
        let text = "Hello\nمرحبا 123\nWorld";
        assert_eq!(
            paragraph_base_direction(text, 2),
            BaseDirection::LeftToRight
        );
        assert_eq!(
            paragraph_base_direction(text, 12),
            BaseDirection::RightToLeft
        );
        assert_eq!(
            paragraph_base_direction(text, 18),
            BaseDirection::LeftToRight
        );
    }

    #[test]
    fn unicode_paragraph_separators_reset_direction() {
        for separator in ['\u{2029}', '\u{85}'] {
            let text = format!("A{separator}אב");
            assert_eq!(
                paragraph_base_direction(&text, 2),
                BaseDirection::RightToLeft
            );
            assert_eq!(visual_step_utf16(&text, 1, false, 1), Some(2));
            assert_eq!(visual_step_utf16(&text, 2, true, 1), Some(3));
        }
    }

    #[test]
    fn empty_or_neutral_paragraph_is_natural() {
        assert_eq!(paragraph_base_direction("", 0), BaseDirection::Natural);
        assert_eq!(paragraph_base_direction("...", 1), BaseDirection::Natural);
    }

    #[test]
    fn mixed_paragraph_run_directions() {
        let text = "Hello مرحبا world";
        let arabic_utf16 = text[..text.find("مرحبا").unwrap()].encode_utf16().count();
        let world_utf16 = text[..text.find("world").unwrap()].encode_utf16().count();
        assert_eq!(run_direction(text, 0), BaseDirection::LeftToRight);
        assert_eq!(
            run_direction(text, arabic_utf16),
            BaseDirection::RightToLeft
        );
        assert_eq!(run_direction(text, world_utf16), BaseDirection::LeftToRight);
    }

    #[test]
    fn arabic_with_digits_run_directions() {
        let text = "مرحبا 123";
        let digits_utf16 = text[..text.find("123").unwrap()].encode_utf16().count();
        assert_eq!(run_direction(text, 0), BaseDirection::RightToLeft);
        assert_eq!(
            run_direction(text, digits_utf16),
            BaseDirection::LeftToRight
        );
    }

    #[test]
    fn arabic_with_korean_run_directions() {
        let text = "مرحبا 안녕";
        let korean_utf16 = text[..text.find("안녕").unwrap()].encode_utf16().count();
        assert_eq!(run_direction(text, 0), BaseDirection::RightToLeft);
        assert_eq!(
            run_direction(text, korean_utf16),
            BaseDirection::LeftToRight
        );
    }

    #[test]
    fn empty_or_neutral_run_direction_is_natural() {
        assert_eq!(run_direction("", 0), BaseDirection::Natural);
        assert_eq!(run_direction("...", 1), BaseDirection::Natural);
    }

    #[test]
    fn visual_step_ltr_moves_normally() {
        let text = "Hello";
        assert_eq!(visual_step_utf16(text, 1, false, 1), Some(2));
        assert_eq!(visual_step_utf16(text, 3, true, 2), Some(1));
        assert_eq!(visual_step_utf16(text, 0, true, 1), None);
        assert_eq!(visual_step_utf16(text, 5, false, 1), None);
    }

    #[test]
    fn visual_step_arabic_reverses_left_and_right() {
        let text = "مرحبا";
        // Visual order left-to-right boundaries: [5, 4, 3, 2, 1, 0].
        assert_eq!(visual_step_utf16(text, 0, true, 1), Some(1));
        assert_eq!(visual_step_utf16(text, 1, true, 1), Some(2));
        assert_eq!(visual_step_utf16(text, 0, false, 1), None);
        assert_eq!(visual_step_utf16(text, 5, true, 1), None);
        assert_eq!(visual_step_utf16(text, 5, false, 1), Some(4));
        assert_eq!(visual_step_utf16(text, 1, false, 1), Some(0));
    }

    #[test]
    fn visual_step_emoji_never_splits_surrogate_pair() {
        let text = "👍 مرحبا";
        // RTL paragraph: '👍' (0..2) sits on the visual right edge.
        // Stepping left from 0 crosses the full surrogate pair to 2.
        assert_eq!(visual_step_utf16(text, 0, true, 1), Some(2));
        assert_eq!(visual_step_utf16(text, 0, false, 1), None);
    }

    #[test]
    fn visual_walk_terminates_without_repeats_on_mixed_and_multiline() {
        let walk_all = |text: &str, start: usize, is_left: bool| -> Vec<usize> {
            let mut seen = Vec::new();
            let mut cur = start;
            seen.push(cur);
            while let Some(next) = visual_step_utf16(text, cur, is_left, 1) {
                assert!(
                    !seen.contains(&next),
                    "loop in {text:?} (is_left={is_left}): {seen:?} -> {next}"
                );
                seen.push(next);
                cur = next;
            }
            seen
        };
        let cases = [
            ("Hello", false),
            ("abc שלום def", false),
            ("https://t.me/test שלום", false),
            ("مرحبا 123", true),
            ("مرحبا", true),
            ("👍 مرحبا", true),
            ("Hi\nOk", false),
            ("Hi\n\nOk", false),
        ];
        for (text, rtl_base) in cases {
            let len = text.encode_utf16().count();
            let forward_left = rtl_base;
            let forward = walk_all(text, 0, forward_left);
            assert_eq!(
                forward.last().copied(),
                Some(len),
                "forward walk of {text:?} ended early: {forward:?}"
            );
            let backward = walk_all(text, len, !forward_left);
            assert_eq!(
                backward.last().copied(),
                Some(0),
                "backward walk of {text:?} ended early: {backward:?}"
            );
            let expected_count = text.chars().count() + 1;
            assert_eq!(
                forward.len(),
                expected_count,
                "forward walk of {text:?} skipped offsets: {forward:?}"
            );
            assert_eq!(
                backward.len(),
                expected_count,
                "backward walk of {text:?} skipped offsets: {backward:?}"
            );
        }
    }

    #[test]
    fn visual_step_empty_line_moves_both_ways() {
        let text = "Hi\n\nOk";
        assert_eq!(visual_step_utf16(text, 3, false, 1), Some(4));
        assert_eq!(visual_step_utf16(text, 3, true, 1), Some(2));
    }

    #[test]
    fn visual_step_multi_paragraph_crosses_newlines() {
        let text = "Hi\nمرحبا\nOk";
        assert_eq!(visual_step_utf16(text, 2, false, 1), Some(3));
        assert_eq!(visual_step_utf16(text, 9, true, 1), Some(8));
    }

    #[test]
    fn visual_step_arabic_with_digits_crosses_runs() {
        let text = "مرحبا 123";
        // "123" is an LTR run on the visual left of RTL "مرحبا ".
        assert_eq!(visual_step_utf16(text, 0, true, 1), Some(1));
        assert_eq!(visual_step_utf16(text, 0, false, 1), None);
    }

    #[test]
    fn visual_step_hebrew_link_crosses_runs() {
        let text = "https://t.me/test שלום";
        assert_eq!(visual_step_utf16(text, 0, false, 1), Some(1));
        assert_eq!(visual_step_utf16(text, 0, true, 1), None);
    }
}
