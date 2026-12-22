use std::{
    cell::{Ref, RefCell},
    io::{self, Read as _, Write as _},
    os::unix::net::UnixStream,
    rc::Rc,
};

use calloop::EventLoop;
use gpui::GraphicalEnvironment;
use wayland_client::{Connection, Dispatch, Proxy};

use super::{WaylandClientState, WaylandClientStatePtr, WaylandConnection};
use crate::linux::LinuxCommon;

/// A client of a compositor that announces its globals and then stays silent.
/// The test plays the compositor's events, without a display server or a GPU.
pub(super) struct TestClient {
    pub(super) wayland: WaylandConnection,
    _event_loop: EventLoop<'static, ()>,
}

impl TestClient {
    pub(super) fn connect() -> Self {
        let event_loop = EventLoop::try_new().expect("event loop");
        let (common, _, _) = LinuxCommon::new(event_loop.get_signal());
        let (client, server) = UnixStream::pair().expect("socket pair");
        std::thread::spawn(move || announce_globals(server));
        let wayland = WaylandConnection::attach(
            event_loop.handle(),
            Rc::new(RefCell::new(common)),
            &GraphicalEnvironment::default(),
            Some(client),
            None,
        )
        .expect("connection");
        Self {
            wayland,
            _event_loop: event_loop,
        }
    }

    pub(super) fn state(&self) -> Ref<'_, WaylandClientState> {
        self.wayland.0.borrow()
    }

    pub(super) fn connection(&self) -> Connection {
        let backend = self.state().wl_seat.backend().upgrade();
        Connection::from_backend(backend.expect("backend"))
    }

    pub(super) fn send<P>(&self, proxy: &P, event: P::Event)
    where
        P: Proxy + 'static,
        WaylandClientStatePtr: Dispatch<P, ()>,
    {
        let queue = self.state().globals.qh.clone();
        let mut client = WaylandClientStatePtr(Rc::downgrade(&self.wayland.0));
        <WaylandClientStatePtr as Dispatch<P, ()>>::event(
            &mut client,
            proxy,
            event,
            &(),
            &self.connection(),
            &queue,
        );
    }
}

/// Answers `wl_display.get_registry` and `wl_display.sync` until the client disconnects.
fn announce_globals(mut socket: UnixStream) -> io::Result<()> {
    const DISPLAY: u32 = 1;
    const SYNC: u32 = 0;
    const GET_REGISTRY: u32 = 1;

    loop {
        let object = read_word(&mut socket)?;
        let size_and_opcode = read_word(&mut socket)?;
        let mut arguments = vec![0; (size_and_opcode >> 16) as usize - 8];
        socket.read_exact(&mut arguments)?;
        if object != DISPLAY {
            continue;
        }
        let new_object =
            u32::from_ne_bytes([arguments[0], arguments[1], arguments[2], arguments[3]]);
        match size_and_opcode & 0xffff {
            SYNC => send_first_event(&mut socket, new_object, &0u32.to_ne_bytes())?,
            GET_REGISTRY => {
                for (name, (interface, version)) in (1u32..).zip([
                    ("wl_compositor", 6u32),
                    ("wl_shm", 1),
                    ("wl_seat", 7),
                    ("wl_output", 4),
                    ("xdg_wm_base", 6),
                ]) {
                    let mut global = name.to_ne_bytes().to_vec();
                    global.extend((interface.len() as u32 + 1).to_ne_bytes());
                    global.extend(interface.as_bytes());
                    // The terminating NUL, then padding to a whole word.
                    global.push(0);
                    global.resize(global.len().next_multiple_of(4), 0);
                    global.extend(version.to_ne_bytes());
                    send_first_event(&mut socket, new_object, &global)?;
                }
            }
            _ => {}
        }
    }
}

fn read_word(socket: &mut UnixStream) -> io::Result<u32> {
    let mut word = [0; 4];
    socket.read_exact(&mut word)?;
    Ok(u32::from_ne_bytes(word))
}

/// Sends the event with opcode 0: `wl_callback.done` or `wl_registry.global`.
fn send_first_event(socket: &mut UnixStream, object: u32, arguments: &[u8]) -> io::Result<()> {
    let mut message = object.to_ne_bytes().to_vec();
    message.extend(((arguments.len() as u32 + 8) << 16).to_ne_bytes());
    message.extend(arguments);
    socket.write_all(&message)
}
