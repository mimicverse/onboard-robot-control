// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! UID-enforced persistent UNIX control server (`SO_PEERCRED`) for `control.sock`.
//!
//! `robot-app` (`app_uid`) is the sole peer authorized on `control.sock`.

mod pool;

pub use pool::ControlServerPool;

use onboard_hardware_sdk::transport::is_forbidden_unix_socket_path;
use onboard_robot_control_sdk::PeerIdentity;
use std::{
    fs, io,
    os::unix::{
        fs::{FileTypeExt, MetadataExt},
        net::UnixListener,
    },
    path::Path,
    time::Duration,
};

/// Maximum concurrent persistent `control.sock` client connections maintained by `robot-core`.
pub const MAX_CONTROL_CLIENTS: usize = 16;

/// Default absolute deadline for completing any in-progress request/response frame.
pub const DEFAULT_CONTROL_FRAME_DEADLINE: Duration = Duration::from_millis(300);

/// Default idle connection timeout after which quiet persistent clients are closed and reclaimed.
pub const DEFAULT_CONTROL_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

pub(super) const STEADY_BUF_CAPACITY: usize = 4096;
const MAX_RETAINED_BUF_CAPACITY: usize = 64 * 1024;

pub(super) fn trim_scratch_buf(buf: &mut Vec<u8>) {
    buf.clear();
    if buf.capacity() > MAX_RETAINED_BUF_CAPACITY {
        buf.shrink_to(STEADY_BUF_CAPACITY);
    }
}

/// Authorizes kernel-verified `SO_PEERCRED` peer UIDs on `control.sock`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ControlPeerPolicy {
    pub app_uid: u32,
}

impl ControlPeerPolicy {
    /// Returns `true` iff the kernel-verified [`PeerIdentity`] matches `app_uid` (rejecting `u32::MAX`).
    pub const fn is_authorized(&self, peer: PeerIdentity) -> bool {
        peer.uid != u32::MAX && peer.uid == self.app_uid
    }
}

/// Non-blocking liveness probe for an existing Unix domain stream socket.
///
/// Uses `SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC` so a hung listener with a full accept
/// backlog returns `Ok(true)` (`EAGAIN` / `EINPROGRESS`) immediately instead of blocking startup.
fn probe_unix_stream_listener_nonblocking(path: &Path) -> io::Result<bool> {
    use rustix::net::{
        AddressFamily, SocketAddrUnix, SocketFlags, SocketType, connect, socket_with,
    };

    let addr = SocketAddrUnix::new(path).map_err(io::Error::from)?;
    let fd = socket_with(
        AddressFamily::UNIX,
        SocketType::STREAM,
        SocketFlags::NONBLOCK | SocketFlags::CLOEXEC,
        None,
    )
    .map_err(io::Error::from)?;
    match connect(&fd, &addr) {
        Ok(()) => Ok(true),
        Err(err) => {
            let io_err = io::Error::from(err);
            match io_err.raw_os_error() {
                Some(libc::EINPROGRESS | libc::EAGAIN) => Ok(true),
                Some(libc::ECONNREFUSED | libc::ENOENT) => Ok(false),
                _ => Err(io_err),
            }
        }
    }
}

/// Binds a `control.sock` Unix listener safely, rejecting `/dev/*` paths, regular files,
/// directories, symlinks, and already-active listeners. Only stale dead Unix domain sockets are
/// unlinked before re-binding.
pub fn bind_control_socket(path: &Path) -> io::Result<UnixListener> {
    if is_forbidden_unix_socket_path(&path.to_string_lossy()) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "robot-core forbids /dev/* paths",
        ));
    }
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            let ft = meta.file_type();
            if ft.is_symlink() || !ft.is_socket() {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "control_socket path exists and is not a Unix domain socket",
                ));
            }
            if probe_unix_stream_listener_nonblocking(path)? {
                return Err(io::Error::new(
                    io::ErrorKind::AddrInUse,
                    "control_socket already has an active listener",
                ));
            }
            let recheck = fs::symlink_metadata(path)?;
            if recheck.file_type().is_symlink()
                || !recheck.file_type().is_socket()
                || (recheck.dev(), recheck.ino()) != (meta.dev(), meta.ino())
            {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "control_socket changed before stale cleanup",
                ));
            }
            fs::remove_file(path)?;
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }
    UnixListener::bind(path)
}

/// Unlinks `path` on daemon exit ONLY if it is still a non-symlink Unix domain socket matching
/// this process's bound `(dev, ino)` identity.
pub fn unlink_control_socket_if_owned(
    path: &Path,
    expected_dev_ino: (u64, u64),
) -> io::Result<bool> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(err),
    };
    if meta.file_type().is_symlink()
        || !meta.file_type().is_socket()
        || (meta.dev(), meta.ino()) != expected_dev_ino
    {
        return Ok(false);
    }
    fs::remove_file(path)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn bind_control_socket_refuses_files_dirs_symlinks_active_listeners_and_cleans_stale_only() {
        let dir = std::env::temp_dir().join(format!("rc-safe-sock-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. Regular file is NEVER unlinked (keep live on disk for distinct-inode check in step 5).
        let regular = dir.join("important.dat");
        fs::write(&regular, b"do-not-delete").unwrap();
        let regular_meta = fs::symlink_metadata(&regular).unwrap();
        let regular_id = (regular_meta.dev(), regular_meta.ino());
        assert_eq!(
            bind_control_socket(&regular).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(&regular).unwrap(), b"do-not-delete");

        // 2. Directory is NEVER unlinked.
        let sub_dir = dir.join("subdir");
        fs::create_dir(&sub_dir).unwrap();
        assert_eq!(
            bind_control_socket(&sub_dir).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert!(sub_dir.is_dir());

        // 3. Symlink is NEVER unlinked (even pointing to a dead socket path).
        let link = dir.join("control-link.sock");
        symlink(dir.join("target.sock"), &link).unwrap();
        assert_eq!(
            bind_control_socket(&link).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert!(
            fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );

        // 4. Active listener rejects with AddrInUse non-blockingly; stale dead socket is replaced.
        let sock = dir.join("control.sock");
        let active = bind_control_socket(&sock).unwrap();
        assert_eq!(
            bind_control_socket(&sock).unwrap_err().kind(),
            io::ErrorKind::AddrInUse
        );
        // Drop active listener without unlinking -> stale dead socket remains on disk.
        drop(active);
        let rebound = bind_control_socket(&sock).unwrap();
        rebound.set_nonblocking(true).unwrap();
        let _probe_conn = std::os::unix::net::UnixStream::connect(&sock)
            .expect("rebound listener must accept a live UnixStream connection");
        let _accepted = rebound.accept().expect("rebound listener accepts client");
        let rebound_meta = fs::symlink_metadata(&sock).unwrap();
        let rebound_id = (rebound_meta.dev(), rebound_meta.ino());
        assert_ne!(regular_id, rebound_id);

        // 5. Exit cleanup refuses mismatched live (dev, ino) and removes only owned socket inode.
        assert!(!unlink_control_socket_if_owned(&sock, regular_id).unwrap());
        assert!(sock.exists());
        drop(rebound);
        assert!(unlink_control_socket_if_owned(&sock, rebound_id).unwrap());
        assert!(!sock.exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
