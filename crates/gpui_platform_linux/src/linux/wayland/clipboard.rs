use std::{
    fs::File,
    io::{ErrorKind, Write},
    os::fd::{AsRawFd, BorrowedFd, OwnedFd},
};

use calloop::{LoopHandle, PostAction};
use filedescriptor::{FileDescriptor, Pipe};
use uuid::Uuid;
use wayland_client::{Connection, protocol::wl_data_offer::WlDataOffer};
use wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1;

use crate::linux::platform::{PIPE_READ_TIMEOUT, clipboard_image, read_fd_with_timeout};
use gpui::{ClipboardImagePreferences, ClipboardItem, Image, ImageFormat};
use gpui_util::ResultExt as _;

/// Text mime types that we'll offer to other programs.
pub(crate) const TEXT_MIME_TYPES: [&str; 3] =
    ["text/plain;charset=utf-8", "UTF8_STRING", "text/plain"];
pub(crate) const FILE_LIST_MIME_TYPE: &str = "text/uri-list";

/// Text mime types that we'll accept from other programs.
pub(crate) const ALLOWED_TEXT_MIME_TYPES: [&str; 2] = ["text/plain;charset=utf-8", "UTF8_STRING"];

const MAX_IMAGE_READ_ATTEMPTS: usize = 9;

pub(crate) struct Clipboard {
    connection: Connection,
    loop_handle: LoopHandle<'static, ()>,
    self_mime: String,

    // Internal clipboard
    contents: Option<ClipboardItem>,
    primary_contents: Option<ClipboardItem>,
    /// Whether `contents` is newer than `current_offer`: the compositor has not yet
    /// announced a selection since it was written.
    contents_unannounced: bool,
    primary_contents_unannounced: bool,

    // External clipboard
    cached_read: Option<ClipboardItem>,
    current_offer: Option<DataOffer<WlDataOffer>>,
    cached_primary_read: Option<ClipboardItem>,
    current_primary_offer: Option<DataOffer<ZwpPrimarySelectionOfferV1>>,
}

pub(crate) trait ReceiveData {
    fn receive_data(&self, mime_type: String, fd: BorrowedFd<'_>);
}

impl ReceiveData for WlDataOffer {
    fn receive_data(&self, mime_type: String, fd: BorrowedFd<'_>) {
        self.receive(mime_type, fd);
    }
}

impl ReceiveData for ZwpPrimarySelectionOfferV1 {
    fn receive_data(&self, mime_type: String, fd: BorrowedFd<'_>) {
        self.receive(mime_type, fd);
    }
}

#[derive(Clone, Debug)]
/// Wrapper for `WlDataOffer` and `ZwpPrimarySelectionOfferV1`, used to help track mime types.
pub(crate) struct DataOffer<T: ReceiveData> {
    pub(super) inner: T,
    mime_types: Vec<String>,
}

impl<T: ReceiveData> DataOffer<T> {
    pub(super) fn new(offer: T) -> Self {
        Self {
            inner: offer,
            mime_types: Vec::new(),
        }
    }

    pub(super) fn add_mime_type(&mut self, mime_type: String) {
        self.mime_types.push(mime_type)
    }

    fn has_mime_type(&self, mime_type: &str) -> bool {
        self.mime_types.iter().any(|t| t == mime_type)
    }

    fn read_bytes(&self, connection: &Connection, mime_type: &str) -> Option<Vec<u8>> {
        let pipe = Pipe::new().ok()?;
        self.inner.receive_data(mime_type.to_string(), unsafe {
            // SAFETY: The write end stays open through the receive request.
            BorrowedFd::borrow_raw(pipe.write.as_raw_fd())
        });
        let fd = pipe.read;
        drop(pipe.write);

        connection.flush().ok()?;

        match read_fd_with_timeout(fd, PIPE_READ_TIMEOUT) {
            Ok(bytes) => Some(bytes),
            Err(err) => {
                log::error!("error reading clipboard pipe: {err:?}");
                None
            }
        }
    }

    fn read_text(&self, connection: &Connection) -> Option<ClipboardItem> {
        let mime_type = self.mime_types.iter().find(|&mime_type| {
            ALLOWED_TEXT_MIME_TYPES
                .iter()
                .any(|&allowed| allowed == mime_type)
        })?;
        let bytes = self.read_bytes(connection, mime_type)?;
        let text_content = match String::from_utf8(bytes) {
            Ok(content) => content,
            Err(e) => {
                log::error!("Failed to convert clipboard content to UTF-8: {}", e);
                return None;
            }
        };

        // Normalize the text to unix line endings, otherwise
        // copying from eg: firefox inserts a lot of blank
        // lines, and that is super annoying.
        let result = text_content.replace("\r\n", "\n");
        Some(ClipboardItem::new_string(result))
    }

    fn read_image(
        &self,
        connection: &Connection,
        preferences: &ClipboardImagePreferences,
    ) -> Option<ClipboardItem> {
        let mut candidates = self
            .mime_types
            .iter()
            .filter_map(|mime| Some((ImageFormat::from_mime_type(mime)?, mime)))
            .collect::<Vec<_>>();
        candidates.sort_by_key(|(format, _)| preferences.rank(format));
        candidates
            .into_iter()
            .take(MAX_IMAGE_READ_ATTEMPTS)
            .find_map(|(format, mime)| {
                let bytes = self
                    .read_bytes(connection, mime)
                    .filter(|bytes| !bytes.is_empty())?;
                Some(Image::from_bytes(format, bytes).into())
            })
    }
}

/// Tracks a newly announced offer. Returns the oldest one when there are more than two,
/// for the caller to destroy.
pub(super) fn push_offer<T: ReceiveData>(offers: &mut Vec<DataOffer<T>>, offer: T) -> Option<T> {
    offers.push(DataOffer::new(offer));
    (offers.len() > 2).then(|| offers.remove(0).inner)
}

/// Stops tracking an offer that belongs to a drag, so that it cannot push out the clipboard's.
pub(super) fn remove_offer<T: ReceiveData + PartialEq>(offers: &mut Vec<DataOffer<T>>, offer: &T) {
    offers.retain(|tracked| tracked.inner != *offer);
}

impl Clipboard {
    pub(super) fn new(connection: Connection, loop_handle: LoopHandle<'static, ()>) -> Self {
        Self {
            connection,
            loop_handle,
            // Not the process ID, which two sandboxed apps can share.
            self_mime: format!("application/x-gpui-clipboard-{}", Uuid::new_v4()),

            contents: None,
            primary_contents: None,
            contents_unannounced: false,
            primary_contents_unannounced: false,

            cached_read: None,
            current_offer: None,
            cached_primary_read: None,
            current_primary_offer: None,
        }
    }

    pub(super) fn set(&mut self, item: ClipboardItem) {
        self.contents = Some(item);
        self.contents_unannounced = true;
    }

    pub(super) fn set_primary(&mut self, item: ClipboardItem) {
        self.primary_contents = Some(item);
        self.primary_contents_unannounced = true;
    }

    pub(super) fn set_offer(&mut self, data_offer: Option<DataOffer<WlDataOffer>>) {
        self.cached_read = None;
        self.contents_unannounced = false;
        self.current_offer = data_offer;
    }

    pub(super) fn set_primary_offer(
        &mut self,
        data_offer: Option<DataOffer<ZwpPrimarySelectionOfferV1>>,
    ) {
        self.cached_primary_read = None;
        self.primary_contents_unannounced = false;
        self.current_primary_offer = data_offer;
    }

    pub(super) fn self_mime(&self) -> String {
        self.self_mime.clone()
    }

    /// The mime types to offer for `item`: its image's, then text.
    pub(super) fn mime_types(item: &ClipboardItem) -> Vec<String> {
        let mut types = Vec::new();
        if let Some(image) = clipboard_image(item) {
            types.push(image.format.mime_type().to_string());
        }
        if item.text().is_some() {
            types.extend(TEXT_MIME_TYPES.map(str::to_owned));
        }
        types
    }

    pub(super) fn send(&self, mime_type: String, fd: OwnedFd) {
        let Some(contents) = self.contents.as_ref() else {
            return;
        };
        if let Some(image) = clipboard_image(contents)
            && image.format.mime_type() == mime_type
        {
            self.send_bytes(fd, image.bytes.clone());
        } else if TEXT_MIME_TYPES.contains(&mime_type.as_str())
            && let Some(text) = contents.text()
        {
            self.send_bytes(fd, text.into_bytes());
        }
    }

    pub(super) fn send_primary(&self, _mime_type: String, fd: OwnedFd) {
        if let Some(text) = self
            .primary_contents
            .as_ref()
            .and_then(|contents| contents.text())
        {
            self.send_bytes(fd, text.as_bytes().to_owned());
        }
    }

    pub(super) fn invalidate_reads(&mut self) {
        self.cached_read = None;
        self.cached_primary_read = None;
    }

    pub(super) fn read(
        &mut self,
        preferences: &ClipboardImagePreferences,
    ) -> Option<ClipboardItem> {
        if self.contents_unannounced {
            return self.contents.clone();
        }
        let offer = self.current_offer.as_ref()?;
        if let Some(cached) = self.cached_read.clone() {
            return Some(cached);
        }

        if offer.has_mime_type(&self.self_mime) {
            return self.contents.clone();
        }

        let item = offer
            .read_text(&self.connection)
            .or_else(|| offer.read_image(&self.connection, preferences))?;

        self.cached_read = Some(item.clone());
        Some(item)
    }

    pub(super) fn read_primary(
        &mut self,
        preferences: &ClipboardImagePreferences,
    ) -> Option<ClipboardItem> {
        if self.primary_contents_unannounced {
            return self.primary_contents.clone();
        }
        let offer = self.current_primary_offer.as_ref()?;
        if let Some(cached) = self.cached_primary_read.clone() {
            return Some(cached);
        }

        if offer.has_mime_type(&self.self_mime) {
            return self.primary_contents.clone();
        }

        let item = offer
            .read_text(&self.connection)
            .or_else(|| offer.read_image(&self.connection, preferences))?;

        self.cached_primary_read = Some(item.clone());
        Some(item)
    }

    pub(super) fn send_bytes(&self, fd: OwnedFd, bytes: Vec<u8>) {
        // The receiver made the pipe, usually in blocking mode. The duplicate shares its mode.
        if FileDescriptor::dup(&fd)
            .and_then(|mut fd| fd.set_non_blocking(true))
            .log_err()
            .is_none()
        {
            return;
        }
        let mut written = 0;
        self.loop_handle
            .insert_source(
                calloop::generic::Generic::new(
                    File::from(fd),
                    calloop::Interest::WRITE,
                    calloop::Mode::Level,
                ),
                move |_, file, _| {
                    let file = unsafe { file.get_mut() };
                    loop {
                        match file.write(&bytes[written..]) {
                            Ok(n) if written + n == bytes.len() => {
                                written += n;
                                break Ok(PostAction::Remove);
                            }
                            Ok(n) => written += n,
                            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                                break Ok(PostAction::Continue);
                            }
                            Err(_) => break Ok(PostAction::Remove),
                        }
                    }
                },
            )
            .unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use calloop::EventLoop;
    use std::{io::Read as _, os::unix::net::UnixStream, sync::mpsc, time::Duration};

    #[test]
    fn written_items_can_be_read_before_the_compositor_answers() {
        let (client, _server) = UnixStream::pair().unwrap();
        let connection = Connection::from_socket(client).unwrap();
        let event_loop = calloop::EventLoop::try_new().unwrap();
        let mut clipboard = Clipboard::new(connection, event_loop.handle());
        let preferences = ClipboardImagePreferences::new(&[]);
        let item = ClipboardItem::new_string("new".into());

        clipboard.set(item.clone());
        assert_eq!(clipboard.read(&preferences), Some(item.clone()));
        clipboard.set_primary(item.clone());
        assert_eq!(clipboard.read_primary(&preferences), Some(item));

        // Another program took the selections, then cleared them.
        clipboard.set_offer(None);
        assert_eq!(clipboard.read(&preferences), None);
        clipboard.set_primary_offer(None);
        assert_eq!(clipboard.read_primary(&preferences), None);
    }

    #[test]
    fn an_image_is_offered_in_its_own_format_and_text_as_text() {
        let png = Image::from_bytes(ImageFormat::PNG, vec![1, 2, 3]);
        let image = ClipboardItem::new_image(&png);
        assert_eq!(Clipboard::mime_types(&image), [png.format.mime_type()]);
        let text = ClipboardItem::new_string("hello".into());
        assert_eq!(Clipboard::mime_types(&text), TEXT_MIME_TYPES);
    }

    #[test]
    fn clipboards_with_the_same_process_id_do_not_claim_each_others_offers() {
        let clipboard = || {
            let (client, _server) = UnixStream::pair().unwrap();
            let connection = Connection::from_socket(client).unwrap();
            let event_loop = calloop::EventLoop::try_new().unwrap();
            Clipboard::new(connection, event_loop.handle())
        };
        // Sandboxed apps have their own process IDs, so two of them can have the same one.
        assert_ne!(clipboard().self_mime(), clipboard().self_mime());
    }

    #[test]
    fn drags_do_not_push_out_the_clipboard_offer() {
        #[derive(Debug, PartialEq)]
        struct Offer(u32);

        impl ReceiveData for Offer {
            fn receive_data(&self, _mime_type: String, _fd: BorrowedFd<'_>) {}
        }

        let mut offers = Vec::new();
        assert_eq!(push_offer(&mut offers, Offer(1)), None);
        for drag in [2, 3, 4] {
            assert_eq!(push_offer(&mut offers, Offer(drag)), None);
            remove_offer(&mut offers, &Offer(drag));
        }
        assert_eq!(push_offer(&mut offers, Offer(5)), None);
        assert_eq!(push_offer(&mut offers, Offer(6)), Some(Offer(1)));
    }

    #[test]
    fn a_slow_paste_does_not_block_the_event_loop() {
        let (client, _server) = UnixStream::pair().unwrap();
        let connection = Connection::from_socket(client).unwrap();
        let mut event_loop = EventLoop::try_new().unwrap();
        let clipboard = Clipboard::new(connection, event_loop.handle());

        // More than a pipe holds, so the transfer has to wait for the reader.
        let bytes = vec![7; 1 << 20];
        let (mut pipe, writer) = std::io::pipe().unwrap();
        let (returned, event_loop_returned) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            // Start to read only when the event loop is free again.
            let was_free = event_loop_returned
                .recv_timeout(Duration::from_secs(10))
                .is_ok();
            let mut received = Vec::new();
            pipe.read_to_end(&mut received).unwrap();
            (was_free, received)
        });

        clipboard.send_bytes(writer.into(), bytes.clone());
        event_loop.dispatch(Some(Duration::ZERO), &mut ()).unwrap();
        // Fails when the reader gave up waiting, which `was_free` reports.
        let _ = returned.send(());
        while !reader.is_finished() {
            event_loop
                .dispatch(Some(Duration::from_millis(10)), &mut ())
                .unwrap();
        }

        let (was_free, received) = reader.join().unwrap();
        assert!(was_free, "the event loop waited for the reader");
        assert!(received == bytes);
    }

    #[test]
    fn empty_image_transfer_falls_back_to_next_offer() {
        struct Source;

        impl ReceiveData for Source {
            fn receive_data(&self, mime_type: String, fd: BorrowedFd<'_>) {
                if mime_type == "image/png" {
                    File::from(fd.try_clone_to_owned().unwrap())
                        .write_all(b"png")
                        .unwrap();
                }
            }
        }

        let (client, _server) = UnixStream::pair().unwrap();
        let connection = Connection::from_socket(client).unwrap();
        let mut offer = DataOffer::new(Source);
        offer.add_mime_type("image/png".into());
        offer.add_mime_type("image/jxl".into());
        let jxl = ImageFormat::from_mime_type("image/jxl").unwrap();
        let preferences = ClipboardImagePreferences::new(&[jxl]);
        assert_eq!(
            offer.read_image(&connection, &preferences),
            Some(Image::from_bytes(ImageFormat::PNG, b"png".to_vec()).into())
        );
    }
}
