use std::{default::Default, ops::Range};

use x11rb::protocol::{Event, xproto};
use xim::{AHashMap, AttributeName, Client, ClientError, ClientHandler, InputStyle};

pub(crate) enum XimCallbackEvent {
    XimXEvent(x11rb::protocol::Event),
    XimPreeditEvent(xproto::Window, String, Option<Range<usize>>),
    XimCommitEvent(xproto::Window, String),
}

pub(crate) struct XimHandler {
    pub(super) im_id: u16,
    pub(super) ic_id: u16,
    pub(super) connected: bool,
    pub(super) window: xproto::Window,
    pub(super) last_callback_event: Option<XimCallbackEvent>,
}

impl XimHandler {
    pub(crate) fn new() -> Self {
        Self {
            im_id: Default::default(),
            ic_id: Default::default(),
            connected: false,
            window: Default::default(),
            last_callback_event: None,
        }
    }

    /// Switches to a new input context and returns the one the server can destroy.
    fn replace_input_context(&mut self, input_context_id: u16) -> Option<u16> {
        let had_context = std::mem::replace(&mut self.connected, true);
        let previous = std::mem::replace(&mut self.ic_id, input_context_id);
        had_context.then_some(previous)
    }
}

impl<C: Client<XEvent = xproto::KeyPressEvent>> ClientHandler<C> for XimHandler {
    fn handle_connect(&mut self, client: &mut C) -> Result<(), ClientError> {
        client.open("C")
    }

    fn handle_open(&mut self, client: &mut C, input_method_id: u16) -> Result<(), ClientError> {
        self.im_id = input_method_id;

        client.get_im_values(input_method_id, &[AttributeName::QueryInputStyle])
    }

    fn handle_get_im_values(
        &mut self,
        client: &mut C,
        input_method_id: u16,
        _attributes: AHashMap<AttributeName, Vec<u8>>,
    ) -> Result<(), ClientError> {
        let ic_attributes = client
            .build_ic_attributes()
            .push(AttributeName::InputStyle, InputStyle::PREEDIT_CALLBACKS)
            .push(AttributeName::ClientWindow, self.window)
            .push(AttributeName::FocusWindow, self.window)
            .build();
        client.create_ic(input_method_id, ic_attributes)
    }

    fn handle_create_ic(
        &mut self,
        client: &mut C,
        input_method_id: u16,
        input_context_id: u16,
    ) -> Result<(), ClientError> {
        if let Some(previous) = self.replace_input_context(input_context_id) {
            client.destroy_ic(input_method_id, previous)?;
        }
        Ok(())
    }

    fn handle_commit(
        &mut self,
        _client: &mut C,
        _input_method_id: u16,
        _input_context_id: u16,
        text: &str,
    ) -> Result<(), ClientError> {
        self.last_callback_event = Some(XimCallbackEvent::XimCommitEvent(
            self.window,
            String::from(text),
        ));
        Ok(())
    }

    fn handle_forward_event(
        &mut self,
        _client: &mut C,
        _input_method_id: u16,
        _input_context_id: u16,
        _flag: xim::ForwardEventFlag,
        xev: C::XEvent,
    ) -> Result<(), ClientError> {
        match xev.response_type {
            x11rb::protocol::xproto::KEY_PRESS_EVENT => {
                self.last_callback_event = Some(XimCallbackEvent::XimXEvent(Event::KeyPress(xev)));
            }
            x11rb::protocol::xproto::KEY_RELEASE_EVENT => {
                self.last_callback_event =
                    Some(XimCallbackEvent::XimXEvent(Event::KeyRelease(xev)));
            }
            _ => {}
        }
        Ok(())
    }

    fn handle_close(&mut self, client: &mut C, _input_method_id: u16) -> Result<(), ClientError> {
        client.disconnect()
    }

    fn handle_preedit_draw(
        &mut self,
        _client: &mut C,
        _input_method_id: u16,
        _input_context_id: u16,
        caret: i32,
        _chg_first: i32,
        _chg_len: i32,
        _status: xim::PreeditDrawStatus,
        preedit_string: &str,
        _feedbacks: Vec<xim::Feedback>,
    ) -> Result<(), ClientError> {
        // XIMReverse: 1, XIMPrimary: 8, XIMTertiary: 32: selected text
        // XIMUnderline: 2, XIMSecondary: 16: underlined text
        // XIMHighlight: 4: normal text
        // XIMVisibleToForward: 64, XIMVisibleToBackward: 128, XIMVisibleCenter: 256: text align position
        // XIMPrimary, XIMHighlight, XIMSecondary, XIMTertiary are not specified,
        // but interchangeable as above
        // Currently there's no way to support these.
        self.last_callback_event = Some(XimCallbackEvent::XimPreeditEvent(
            self.window,
            String::from(preedit_string),
            preedit_caret(preedit_string, caret),
        ));
        Ok(())
    }
}

/// XIM counts the caret in characters, input handlers count in UTF-16 code units.
fn preedit_caret(text: &str, caret: i32) -> Option<Range<usize>> {
    let caret = usize::try_from(caret).ok()?;
    let offset = text.chars().take(caret).map(char::len_utf16).sum();
    Some(offset..offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_input_context_releases_the_previous_one() {
        let mut handler = XimHandler::new();
        assert_eq!(handler.replace_input_context(1), None);
        assert_eq!(handler.replace_input_context(2), Some(1));
        assert_eq!(handler.replace_input_context(3), Some(2));
        assert_eq!(handler.ic_id, 3);
    }

    #[test]
    fn preedit_caret_is_converted_from_characters_to_utf16() {
        assert_eq!(preedit_caret("にほん", 1), Some(1..1));
        assert_eq!(preedit_caret("𠮷野", 1), Some(2..2));
        assert_eq!(preedit_caret("ni", 5), Some(2..2));
        assert_eq!(preedit_caret("ni", -1), None);
    }
}
