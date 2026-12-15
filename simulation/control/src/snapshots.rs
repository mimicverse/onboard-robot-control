// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use arc_swap::ArcSwap;
use onboard_robot_control_runtime::SimulationObservations;
use rustix::{
    event::{PollFd, PollFlags, Timespec, poll},
    io::Errno,
    net::{
        AddressFamily, RecvFlags, SendFlags, SocketAddrUnix, SocketFlags, SocketType, accept_with,
        bind, listen, recv, send, socket_with,
        sockopt::{Timeout, set_socket_timeout, socket_peercred},
    },
    thread::CpuSet,
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    os::fd::OwnedFd,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::Duration,
};

use crate::observer;

const PEER_TIMEOUT: Duration = Duration::from_millis(100);

pub struct Frame {
    pub sampled_at_ns: u64,
    pub root_position_m: [f64; 3],
    pub root_orientation_wxyz: [f64; 4],
    pub angular_velocity_rad_s: [f64; 3],
    pub projected_gravity: [f64; 3],
    pub joint_positions_rad: Vec<f64>,
    pub ground_contacts_m: Option<Vec<[f64; 3]>>,
}

pub struct RobotReader {
    pub uid: u32,
    pub extra_uids: BTreeSet<u32>,
    pub binding: String,
    pub joints: Vec<String>,
}

#[derive(Serialize)]
struct RobotPose<'a> {
    binding: &'a str,
    sampled_at_ns: u64,
    root_position_m: [f64; 3],
    root_orientation_wxyz: [f64; 4],
    angular_velocity_rad_s: [f64; 3],
    projected_gravity: [f64; 3],
    joint_positions_rad: BTreeMap<&'a str, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ground_contacts_m: Option<&'a [[f64; 3]]>,
}

struct Feed {
    latest: ArcSwap<Frame>,
    robot: RobotReader,
    stopping: AtomicBool,
    observations: SimulationObservations,
}

pub struct SnapshotSource {
    path: std::path::PathBuf,
    feed: Arc<Feed>,
    worker: Option<JoinHandle<()>>,
}

impl SnapshotSource {
    pub fn start(
        path: &Path,
        initial: Frame,
        cpus: Option<CpuSet>,
        robot: RobotReader,
    ) -> io::Result<Self> {
        let listener = socket_with(
            AddressFamily::UNIX,
            SocketType::SEQPACKET,
            SocketFlags::NONBLOCK | SocketFlags::CLOEXEC,
            None,
        )?;
        match std::fs::remove_file(path) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        bind(&listener, &SocketAddrUnix::new(path)?)?;
        listen(&listener, 8)?;
        let feed = Arc::new(Feed {
            latest: ArcSwap::from_pointee(initial),
            robot,
            stopping: AtomicBool::new(false),
            observations: Arc::default(),
        });
        let source = Arc::clone(&feed);
        let worker = observer::spawn("robot-pose", cpus, move || source.serve(listener))?;
        Ok(Self {
            path: path.to_path_buf(),
            feed,
            worker: Some(worker),
        })
    }

    pub fn publish(&self, state: Frame) {
        self.feed.latest.store(Arc::new(state));
    }

    pub fn observations(&self) -> SimulationObservations {
        Arc::clone(&self.feed.observations)
    }
}

impl Drop for SnapshotSource {
    fn drop(&mut self) {
        self.feed.stopping.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take()
            && worker.thread().id() != std::thread::current().id()
        {
            let _ = worker.join();
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

impl Feed {
    fn serve(&self, listener: OwnedFd) {
        let mut ready = [PollFd::new(&listener, PollFlags::IN)];
        let poll_timeout = Timespec::try_from(PEER_TIMEOUT).expect("Snapshot timeout is bounded");
        while !self.stopping.load(Ordering::Acquire) {
            match accept_with(&listener, SocketFlags::CLOEXEC) {
                Ok(peer) => {
                    let _ = self.serve_peer(peer);
                }
                Err(Errno::AGAIN) => {
                    if let Err(error) = poll(&mut ready, Some(&poll_timeout))
                        && error != Errno::INTR
                    {
                        eprintln!("Wait for robot pose reader: {error}");
                        break;
                    }
                }
                Err(Errno::INTR) => {}
                Err(error) => {
                    eprintln!("Accept robot pose reader: {error}");
                    break;
                }
            }
        }
    }

    fn serve_peer(&self, peer: OwnedFd) -> io::Result<()> {
        let peer_uid = socket_peercred(&peer)?.uid.as_raw();
        let is_primary = peer_uid == self.robot.uid;
        if !is_primary && !self.robot.extra_uids.contains(&peer_uid) {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        set_socket_timeout(&peer, Timeout::Recv, Some(PEER_TIMEOUT))?;
        set_socket_timeout(&peer, Timeout::Send, Some(PEER_TIMEOUT))?;
        let mut request = [0; 2];
        while !self.stopping.load(Ordering::Acquire) {
            match recv(&peer, request.as_mut_slice(), RecvFlags::empty()) {
                Ok((_, 1)) if request[0] == 2 => return self.robot_pose(&peer),
                Ok((_, 1)) if request[0] == 3 && is_primary => {
                    let report = {
                        let status = self.observations.read().unwrap();
                        let read = status.as_ref().ok_or(io::ErrorKind::WouldBlock)?;
                        (read.status)()?
                    };
                    return Self::send_json(&peer, &report);
                }
                Ok(_) | Err(Errno::AGAIN) => break,
                Err(Errno::INTR) => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    }

    fn robot_pose(&self, peer: &OwnedFd) -> io::Result<()> {
        let reader = &self.robot;
        let state = self.latest.load_full();
        let pose = RobotPose {
            binding: &reader.binding,
            sampled_at_ns: state.sampled_at_ns,
            root_position_m: state.root_position_m,
            root_orientation_wxyz: state.root_orientation_wxyz,
            angular_velocity_rad_s: state.angular_velocity_rad_s,
            projected_gravity: state.projected_gravity,
            ground_contacts_m: state.ground_contacts_m.as_deref(),
            joint_positions_rad: reader
                .joints
                .iter()
                .map(String::as_str)
                .zip(state.joint_positions_rad.iter().copied())
                .collect(),
        };
        Self::send_json(peer, &pose)
    }

    fn send_json(peer: &OwnedFd, reply: &impl Serialize) -> io::Result<()> {
        let frame = serde_json::to_vec(reply)?;
        if send(peer, &frame, SendFlags::NOSIGNAL)? != frame.len() {
            return Err(io::ErrorKind::WriteZero.into());
        }
        Ok(())
    }
}
