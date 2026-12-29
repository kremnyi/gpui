/// Document text as a `<textarea>` can hold it, with every offset kept.
///
/// The element turns `\r\n` and a lone `\r` into `\n`. That would shift the offsets after it
/// and make the element's value differ from the text that was written, so a space stands in for
/// each `\r`.
pub(crate) fn mirrored_text(document_text: String) -> String {
    if document_text.contains('\r') {
        document_text.replace('\r', " ")
    } else {
        document_text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a `<textarea>` returns as its value.
    fn element_value(written: &str) -> String {
        written.replace("\r\n", "\n").replace('\r', "\n")
    }

    #[test]
    fn mirrored_carriage_returns_keep_the_offsets_of_the_document() {
        let document = "one\r\ntwo\rthree";
        let mirrored = mirrored_text(document.to_string());
        let value = element_value(&mirrored);

        assert_eq!(value, mirrored);
        assert_eq!(value.find("three"), document.find("three"));
        assert_eq!(value.len(), document.len());
    }
}
