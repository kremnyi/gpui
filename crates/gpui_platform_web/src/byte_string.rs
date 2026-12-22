//! Conversions between HTTP header bytes and JavaScript's `ByteString`, where each character
//! stands for one byte.

pub(crate) fn from_bytes(bytes: &[u8]) -> String {
    bytes.iter().copied().map(char::from).collect()
}

/// Returns `None` when the text has a character above `U+00FF`, which no `ByteString` has.
pub(crate) fn to_bytes(text: &str) -> Option<Vec<u8>> {
    text.chars()
        .map(|character| u8::try_from(character).ok())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_bytes_survive_the_browser() {
        let utf8 = "filename=\"Übersicht.pdf\"".as_bytes();
        let text = from_bytes(utf8);
        assert_eq!(text, "filename=\"Ã\u{9c}bersicht.pdf\"");
        assert_eq!(to_bytes(&text).as_deref(), Some(utf8));
        assert_eq!(to_bytes("é").as_deref(), Some(&[0xe9][..]));
        assert_eq!(to_bytes("ф"), None);
    }
}
