// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use std::{
    collections::BTreeMap,
    fs, io,
    net::Shutdown,
    os::{
        fd::{AsRawFd, RawFd},
        unix::{
            fs::FileTypeExt,
            net::{UnixListener, UnixStream},
        },
    },
    path::PathBuf,
    sync::{Arc, Condvar, Mutex},
    thread::{self, Scope},
};

pub(super) struct Endpoint {
    listener: UnixListener,
    pub path: PathBuf,
}

impl Endpoint {
    pub fn bind(path: PathBuf) -> io::Result<Self> {
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.file_type().is_socket() => match UnixStream::connect(&path) {
                Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => {
                    fs::remove_file(&path)?;
                }
                Err(err) => return Err(err),
                Ok(_) => return Err(io::ErrorKind::AddrInUse.into()),
            },
            Ok(_) => return Err(io::ErrorKind::AlreadyExists.into()),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
        let listener = UnixListener::bind(&path)?;
        let endpoint = Self { listener, path };
        endpoint.listener.set_nonblocking(true)?;
        Ok(endpoint)
    }
}

impl Drop for Endpoint {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_file(&self.path) {
            eprintln!("remove control endpoint: {error}");
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum State {
    Starting,
    Running,
    Stopping,
}

struct Startup {
    state: Mutex<State>,
    changed: Condvar,
}

impl Startup {
    fn set(&self, state: State) {
        *self.state.lock().unwrap() = state;
        self.changed.notify_all();
    }

    fn started(&self) -> bool {
        let state = self
            .changed
            .wait_while(self.state.lock().unwrap(), |state| {
                *state == State::Starting
            })
            .unwrap();
        *state == State::Running
    }
}

pub(super) struct Listeners {
    startup: Arc<Startup>,
    wake: UnixStream,
    stopped: UnixStream,
}

impl Listeners {
    pub fn new() -> io::Result<Self> {
        let (wake, stopped) = UnixStream::pair()?;
        Ok(Self {
            startup: Arc::new(Startup {
                state: Mutex::new(State::Starting),
                changed: Condvar::new(),
            }),
            wake,
            stopped,
        })
    }

    pub fn start(&self) {
        self.startup.set(State::Running);
    }

    pub fn stop(&self) {
        self.startup.set(State::Stopping);
        let _ = self.wake.shutdown(Shutdown::Write);
    }

    pub fn accept<'scope>(
        &self,
        scope: &'scope Scope<'scope, '_>,
        endpoint: &Endpoint,
        max_connections: usize,
        run: impl Fn(UnixStream) -> io::Result<()> + Send + Sync + 'static,
    ) -> io::Result<()> {
        let listener = endpoint.listener.try_clone()?;
        let stopped = self.stopped.try_clone()?;
        let startup = Arc::clone(&self.startup);
        thread::Builder::new().spawn_scoped(scope, move || {
            if !startup.started() {
                return;
            }
            let sessions = Mutex::new(BTreeMap::new());
            thread::scope(|sessions_scope| {
                if let Err(error) = accept(
                    &listener,
                    &stopped,
                    sessions_scope,
                    &sessions,
                    max_connections,
                    &run,
                ) {
                    eprintln!("control endpoint accept: {error}");
                }
                for peer in sessions.lock().unwrap().values() {
                    let _ = peer.shutdown(Shutdown::Both);
                }
            });
        })?;
        Ok(())
    }
}

impl Drop for Listeners {
    fn drop(&mut self) {
        self.stop();
    }
}

fn accept<'scope>(
    listener: &UnixListener,
    stopped: &UnixStream,
    scope: &'scope Scope<'scope, '_>,
    sessions: &'scope Mutex<BTreeMap<RawFd, UnixStream>>,
    max_connections: usize,
    run: &'scope (impl Fn(UnixStream) -> io::Result<()> + Sync),
) -> io::Result<()> {
    let mut descriptors = [listener.as_raw_fd(), stopped.as_raw_fd()].map(|fd| libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    });
    loop {
        // SAFETY: Both descriptors remain open and poll borrows the array only for this call.
        if unsafe {
            libc::poll(
                descriptors.as_mut_ptr(),
                descriptors.len() as libc::nfds_t,
                -1,
            )
        } < 0
        {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(error);
        }
        if descriptors[1].revents != 0 {
            return Ok(());
        }
        let peer = match listener.accept() {
            Ok((peer, _)) => peer,
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::Interrupted
                        | io::ErrorKind::ConnectionAborted
                ) =>
            {
                continue;
            }
            Err(error) => {
                eprintln!("control endpoint accept failed: {error}");
                thread::sleep(std::time::Duration::from_millis(10));
                continue;
            }
        };
        let connection = {
            let mut live = sessions.lock().unwrap_or_else(|e| e.into_inner());
            if live.len() >= max_connections {
                continue;
            }
            let wake = match peer.try_clone() {
                Ok(wake) => wake,
                Err(error) => {
                    eprintln!("control endpoint clone failed: {error}");
                    continue;
                }
            };
            let fd = wake.as_raw_fd();
            live.insert(fd, wake);
            Connection { sessions, fd }
        };
        if let Err(error) = thread::Builder::new().spawn_scoped(scope, move || {
            let _connection = connection;
            if let Err(error) = run(peer) {
                eprintln!("control endpoint: {error}");
            }
        }) {
            eprintln!("control endpoint worker spawn failed: {error}");
            thread::sleep(std::time::Duration::from_millis(10));
        }
    }
}

struct Connection<'a> {
    sessions: &'a Mutex<BTreeMap<RawFd, UnixStream>>,
    fd: RawFd,
}

impl Drop for Connection<'_> {
    fn drop(&mut self) {
        self.sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.fd);
    }
}
