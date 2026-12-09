// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use rustix::thread::{CpuSet, sched_getaffinity, sched_setaffinity};
use std::{
    io,
    sync::mpsc,
    thread::{Builder, JoinHandle},
};

pub fn cpu_set(cpus: &[usize]) -> io::Result<CpuSet> {
    let mut mask = CpuSet::new();
    for &cpu in cpus {
        if cpu >= CpuSet::MAX_CPU || mask.is_set(cpu) {
            return Err(invalid_affinity());
        }
        mask.set(cpu);
    }
    if cpus.is_empty() {
        return Err(invalid_affinity());
    }
    Ok(mask)
}

pub fn spawn(
    name: &str,
    cpus: Option<CpuSet>,
    run: impl FnOnce() + Send + 'static,
) -> io::Result<JoinHandle<()>> {
    let builder = Builder::new().name(name.into());
    let Some(mask) = cpus else {
        return builder.spawn(run);
    };
    let (started, ready) = mpsc::sync_channel(1);
    let worker = builder.spawn(move || {
        let result = (|| {
            sched_setaffinity(None, &mask)?;
            if sched_getaffinity(None)? != mask {
                return Err(invalid_affinity());
            }
            Ok(())
        })();
        let placed = result.is_ok();
        if started.send(result).is_ok() && placed {
            run();
        }
    })?;
    let placement = ready
        .recv()
        .map_err(|_| io::Error::other("Observer exited before setting CPU affinity"))?;
    placement?;
    Ok(worker)
}

fn invalid_affinity() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, "Invalid observer CPU affinity")
}
