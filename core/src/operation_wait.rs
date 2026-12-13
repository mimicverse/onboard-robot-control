// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use std::{
    io,
    mem::MaybeUninit,
    ops::{Deref, DerefMut},
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd, RawFd},
        unix::net::UnixStream,
    },
    sync::{
        Arc, LockResult, Mutex, MutexGuard, PoisonError, TryLockError, TryLockResult, Weak,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

/// A wake hint for existing Skill connections. Operation state stays in Record and Gate.
pub(super) struct Waiters {
    sessions: QueryLock<Vec<Weak<Event>>>,
    stopped: Event,
}

impl Waiters {
    pub(super) fn new() -> io::Result<Self> {
        Ok(Self {
            sessions: QueryLock::new(Vec::new())?,
            stopped: Event::new()?,
        })
    }

    pub(super) fn stop(&self) {
        self.stopped.notify();
    }

    pub(super) fn changed(&self) {
        self.sessions.lock().unwrap().retain(|entry| {
            let Some(wake) = entry.upgrade() else {
                return false;
            };
            wake.notify();
            true
        });
    }
}

pub(super) struct Event(OwnedFd);

impl AsRawFd for Event {
    fn as_raw_fd(&self) -> RawFd {
        self.0.as_raw_fd()
    }
}

impl Event {
    pub(super) fn new() -> io::Result<Self> {
        Self::with_counter(0)
    }

    pub(super) fn with_counter(counter: u32) -> io::Result<Self> {
        // SAFETY: eventfd returns a new descriptor owned by this call.
        let fd = unsafe { libc::eventfd(counter, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fd is a successful, exclusively owned eventfd result.
        Ok(Self(unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    pub(super) fn notify(&self) {
        // SAFETY: The descriptor is nonblocking. Saturation already signals readiness.
        while unsafe { libc::eventfd_write(self.0.as_raw_fd(), 1) } < 0
            && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted
        {}
    }

    fn clear(&self) -> io::Result<()> {
        self.try_take().map(|_| ())
    }

    pub(super) fn try_take(&self) -> io::Result<bool> {
        let mut counter = MaybeUninit::<u64>::uninit();
        loop {
            // SAFETY: The descriptor is live, and the counter storage is writable.
            if unsafe { libc::eventfd_read(self.0.as_raw_fd(), counter.as_mut_ptr()) } == 0 {
                return Ok(true);
            }
            let error = io::Error::last_os_error();
            match error.kind() {
                io::ErrorKind::WouldBlock => return Ok(false),
                io::ErrorKind::Interrupted => {}
                _ => return Err(error),
            }
        }
    }
}

pub(super) struct Readback<'a> {
    socket: &'a UnixStream,
    stopped: &'a Event,
    changed: Arc<Event>,
    end: Instant,
}

impl<'a> Readback<'a> {
    pub(super) fn register(
        socket: &'a UnixStream,
        waiters: &'a Waiters,
        end: Instant,
    ) -> io::Result<Self> {
        let readback = Self {
            socket,
            stopped: &waiters.stopped,
            changed: Arc::new(Event::new()?),
            end,
        };
        let mut sessions = waiters.sessions.read(Some(&readback))?;
        sessions.retain(|entry| entry.strong_count() != 0);
        sessions.push(Arc::downgrade(&readback.changed));
        Ok(readback)
    }

    pub(super) fn check_active(&self) -> io::Result<()> {
        self.remaining()?;
        let mut descriptors = self.cancel_descriptors();
        loop {
            // SAFETY: The two descriptors are live and poll does not wait.
            let result = unsafe { libc::poll(descriptors.as_mut_ptr(), 2, 0) };
            if result >= 0 {
                return Self::check_cancelled(&descriptors);
            }
            let error = io::Error::last_os_error();
            if error.kind() != io::ErrorKind::Interrupted {
                return Err(error);
            }
            self.remaining()?;
        }
    }

    pub(super) fn wait_for_change(&self) -> io::Result<()> {
        self.poll(&self.changed.0)?;
        self.changed.clear()
    }

    fn cancel_descriptors(&self) -> [libc::pollfd; 2] {
        [
            libc::pollfd {
                fd: self.socket.as_raw_fd(),
                events: libc::POLLIN | libc::POLLRDHUP,
                revents: 0,
            },
            libc::pollfd {
                fd: self.stopped.0.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ]
    }

    fn check_cancelled(descriptors: &[libc::pollfd]) -> io::Result<()> {
        if descriptors.iter().any(|fd| fd.revents != 0) {
            return Err(io::ErrorKind::ConnectionAborted.into());
        }
        Ok(())
    }

    fn poll(&self, wake: &OwnedFd) -> io::Result<()> {
        let [socket, stopped] = self.cancel_descriptors();
        let mut descriptors = [
            socket,
            stopped,
            libc::pollfd {
                fd: wake.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        let ready = poll_until(&mut descriptors, self.end)?;
        Self::check_cancelled(&descriptors[..2])?;
        if !ready {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.remaining().map(|_| ())
    }

    fn remaining(&self) -> io::Result<Duration> {
        self.end
            .checked_duration_since(Instant::now())
            .filter(|remaining| !remaining.is_zero())
            .ok_or_else(|| io::ErrorKind::TimedOut.into())
    }
}

pub(super) fn poll_until(descriptors: &mut [libc::pollfd], end: Instant) -> io::Result<bool> {
    loop {
        let remaining = end.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Ok(false);
        }
        let timeout = libc::timespec {
            tv_sec: remaining.as_secs().try_into().unwrap_or(libc::time_t::MAX),
            tv_nsec: remaining.subsec_nanos().into(),
        };
        // SAFETY: The poll descriptors and timeout are valid for the call.
        let status = unsafe {
            libc::ppoll(
                descriptors.as_mut_ptr(),
                descriptors.len() as libc::nfds_t,
                &timeout,
                std::ptr::null(),
            )
        };
        if status >= 0 {
            return Ok(status > 0);
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

/// Keep the original mutex as the authority. Readbacks subscribe to unlocks
/// only on contention. They wait on independent edge registrations, so one
/// readback cannot consume another's notification.
pub(super) struct QueryLock<T> {
    state: Mutex<T>,
    unlocked: Event,
    readers: AtomicUsize,
}

impl<T> QueryLock<T> {
    pub(super) fn new(value: T) -> io::Result<Self> {
        Ok(Self {
            state: Mutex::new(value),
            unlocked: Event::new()?,
            readers: 0.into(),
        })
    }

    fn guard<'a>(&'a self, guard: MutexGuard<'a, T>) -> QueryGuard<'a, T> {
        QueryGuard {
            guard: Some(guard),
            lock: self,
        }
    }

    pub(super) fn lock(&self) -> LockResult<QueryGuard<'_, T>> {
        self.state
            .lock()
            .map(|guard| self.guard(guard))
            .map_err(|error| PoisonError::new(self.guard(error.into_inner())))
    }

    fn try_lock(&self) -> TryLockResult<QueryGuard<'_, T>> {
        match self.state.try_lock() {
            Ok(guard) => Ok(self.guard(guard)),
            Err(TryLockError::WouldBlock) => Err(TryLockError::WouldBlock),
            Err(TryLockError::Poisoned(error)) => Err(TryLockError::Poisoned(PoisonError::new(
                self.guard(error.into_inner()),
            ))),
        }
    }

    pub(super) fn read(&self, readback: Option<&Readback<'_>>) -> io::Result<QueryGuard<'_, T>> {
        let Some(readback) = readback else {
            return self
                .lock()
                .map_err(|_| io::Error::other("query lock poisoned"));
        };
        let attempt = || match self.try_lock() {
            Ok(guard) => Ok(Some(guard)),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Poisoned(_)) => Err(io::Error::other("query lock poisoned")),
        };
        readback.remaining()?;
        if let Some(guard) = attempt()? {
            return Ok(guard);
        }

        // SAFETY: A successful call returns a newly owned epoll descriptor.
        let raw = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if raw < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: raw is a successful, exclusively owned epoll result.
        let edge = unsafe { OwnedFd::from_raw_fd(raw) };
        let mut event = libc::epoll_event {
            events: (libc::EPOLLIN | libc::EPOLLET) as u32,
            u64: 0,
        };
        // SAFETY: Both descriptors are live and epoll_ctl copies event.
        if unsafe {
            libc::epoll_ctl(
                edge.as_raw_fd(),
                libc::EPOLL_CTL_ADD,
                self.unlocked.0.as_raw_fd(),
                &mut event,
            )
        } < 0
        {
            return Err(io::Error::last_os_error());
        }
        self.readers.fetch_add(1, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        let _reader = ContendedReader(&self.readers);

        loop {
            readback.remaining()?;
            if let Some(guard) = attempt()? {
                // Clear only while holding the mutex. A reader that missed
                // this readiness still gets the new holder's unlock signal.
                self.unlocked.clear()?;
                return Ok(guard);
            }
            readback.poll(&edge)?;
            // SAFETY: This readback owns edge and event is writable storage.
            // This consumes only its own edge, leaving the eventfd readable
            // for other registered readers until one acquires the mutex.
            let ready = unsafe { libc::epoll_wait(edge.as_raw_fd(), &mut event, 1, 0) };
            if ready < 0 {
                let error = io::Error::last_os_error();
                if error.kind() != io::ErrorKind::Interrupted {
                    return Err(error);
                }
            }
        }
    }
}

struct ContendedReader<'a>(&'a AtomicUsize);

impl Drop for ContendedReader<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

pub(super) struct QueryGuard<'a, T> {
    guard: Option<MutexGuard<'a, T>>,
    lock: &'a QueryLock<T>,
}

impl<T> Deref for QueryGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.guard.as_deref().unwrap()
    }
}

impl<T> DerefMut for QueryGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.guard.as_deref_mut().unwrap()
    }
}

impl<T> Drop for QueryGuard<'_, T> {
    fn drop(&mut self) {
        drop(self.guard.take());
        // SeqCst fence establishes a total order between releasing the mutex and
        // checking registered readers (Dekker pairing with QueryLock::read on ARM64).
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.lock.readers.load(Ordering::SeqCst) != 0 {
            self.lock.unlocked.notify();
        }
    }
}

/// Nonblocking response. A short or stalled peer releases its connection.
impl io::Write for Readback<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.remaining()?;
        self.socket.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_unlock_releases_two_registered_readbacks() -> io::Result<()> {
        let waiters = Waiters::new()?;
        let lock = QueryLock::new(41)?;
        let mut held = lock.lock().unwrap();
        // This leaves an old readable edge while a new holder owns the
        // mutex, which must not suppress the subsequent unlock notification.
        lock.unlocked.notify();
        let end = Instant::now() + Duration::from_secs(2);
        std::thread::scope(|scope| {
            let read = || -> io::Result<i32> {
                let (server, _peer) = UnixStream::pair()?;
                let readback = Readback::register(&server, &waiters, end)?;
                Ok(*lock.read(Some(&readback))?)
            };
            let first = scope.spawn(read);
            let second = scope.spawn(read);
            while lock.readers.load(Ordering::Acquire) != 2 {
                assert!(Instant::now() < end, "both readers must contend");
                std::thread::yield_now();
            }
            *held += 1;
            drop(held);
            assert_eq!(first.join().unwrap()?, 42);
            assert_eq!(second.join().unwrap()?, 42);
            Ok(())
        })
    }

    #[test]
    fn contended_readback_honors_deadline_peer_and_drain() -> io::Result<()> {
        let waiters = Waiters::new()?;
        let lock = QueryLock::new(())?;
        let _held = lock.lock().unwrap();

        let (server, _peer) = UnixStream::pair()?;
        let end = Instant::now() + Duration::from_millis(20);
        let readback = Readback::register(&server, &waiters, end)?;
        let result = lock.read(Some(&readback)).err().unwrap();
        assert_eq!(result.kind(), io::ErrorKind::TimedOut);
        assert!(Instant::now() >= end);

        let (server, peer) = UnixStream::pair()?;
        let end = Instant::now() + Duration::from_secs(1);
        let readback = Readback::register(&server, &waiters, end)?;
        drop(peer);
        let result = lock.read(Some(&readback)).err().unwrap();
        assert_eq!(result.kind(), io::ErrorKind::ConnectionAborted);

        let (server, _peer) = UnixStream::pair()?;
        let readback = Readback::register(&server, &waiters, end)?;
        waiters.stop();
        let result = lock.read(Some(&readback)).err().unwrap();
        assert_eq!(result.kind(), io::ErrorKind::ConnectionAborted);
        Ok(())
    }
}
