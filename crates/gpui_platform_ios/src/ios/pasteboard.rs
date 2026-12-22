use gpui::{ClipboardEntry, ClipboardItem, ClipboardString, Image, ImageFormat};
use objc2::{rc::Retained, runtime::AnyObject};
use objc2_foundation::{NSArray, NSData, NSDictionary, NSString};
use objc2_ui_kit::UIPasteboard;

const TEXT_TYPE: &str = "public.utf8-plain-text";
const TEXT_HASH_TYPE: &str = "dev.gpui.text-hash";
const METADATA_TYPE: &str = "dev.gpui.metadata";

/// The image types GPUI exchanges, in the order it prefers to read them.
const IMAGE_TYPES: [(ImageFormat, &str); 9] = [
    (ImageFormat::PNG, "public.png"),
    (ImageFormat::JPEG, "public.jpeg"),
    (ImageFormat::WEBP, "org.webmproject.webp"),
    (ImageFormat::GIF, "com.compuserve.gif"),
    (ImageFormat::SVG, "public.svg-image"),
    (ImageFormat::BMP, "com.microsoft.bmp"),
    (ImageFormat::TIFF, "public.tiff"),
    (ImageFormat::ICO, "com.microsoft.ico"),
    (ImageFormat::PNM, "public.pbm"),
];

pub(super) fn write(pasteboard: &UIPasteboard, item: &ClipboardItem) {
    if let Some(text) = item.text() {
        let mut representations = vec![(TEXT_TYPE, NSData::with_bytes(text.as_bytes()))];
        if let Some(metadata) = item.metadata() {
            let hash = ClipboardString::text_hash(&text).to_be_bytes();
            representations.push((TEXT_HASH_TYPE, NSData::with_bytes(&hash)));
            representations.push((METADATA_TYPE, NSData::with_bytes(metadata.as_bytes())));
        }
        set_item(pasteboard, &representations);
        return;
    }

    // Images are only supported as standalone clipboard items.
    let [ClipboardEntry::Image(image)] = item.entries() else {
        return;
    };
    let Some((_, kind)) = IMAGE_TYPES
        .into_iter()
        .find(|(format, _)| *format == image.format)
    else {
        log::warn!(
            "cannot copy an image of type {} on iOS",
            image.format.mime_type()
        );
        return;
    };
    set_item(pasteboard, &[(kind, NSData::with_bytes(&image.bytes))]);
}

/// Replaces the pasteboard's contents with one item in several representations.
fn set_item(pasteboard: &UIPasteboard, representations: &[(&str, Retained<NSData>)]) {
    let kinds: Vec<_> = representations
        .iter()
        .map(|(kind, _)| NSString::from_str(kind))
        .collect();
    let kinds: Vec<&NSString> = kinds.iter().map(|kind| &**kind).collect();
    let values: Vec<&AnyObject> = representations
        .iter()
        .map(|(_, data)| data.as_ref())
        .collect();
    let item = NSDictionary::from_slices(&kinds, &values);
    // SAFETY: The item maps type identifiers to `NSData`, which UIKit accepts
    // for any type.
    unsafe { pasteboard.setItems(&NSArray::from_retained_slice(&[item])) };
}

pub(super) fn read(pasteboard: &UIPasteboard) -> Option<ClipboardItem> {
    // SAFETY: Reading the general pasteboard's text has no preconditions.
    if let Some(text) = unsafe { pasteboard.string() } {
        let text = text.to_string();
        let metadata = read_metadata(pasteboard, &text);
        return Some(ClipboardEntry::String(ClipboardString { text, metadata }).into());
    }
    IMAGE_TYPES.into_iter().find_map(|(format, kind)| {
        let bytes = data(pasteboard, kind).filter(|bytes| !bytes.is_empty())?;
        Some(ClipboardEntry::Image(Image::from_bytes(format, bytes)).into())
    })
}

fn read_metadata(pasteboard: &UIPasteboard, text: &str) -> Option<String> {
    let hash = data(pasteboard, TEXT_HASH_TYPE)?.try_into().ok()?;
    if u64::from_be_bytes(hash) != ClipboardString::text_hash(text) {
        return None;
    }
    String::from_utf8(data(pasteboard, METADATA_TYPE)?).ok()
}

fn data(pasteboard: &UIPasteboard, kind: &str) -> Option<Vec<u8>> {
    pasteboard
        .dataForPasteboardType(&NSString::from_str(kind))
        .map(|data| data.to_vec())
}
