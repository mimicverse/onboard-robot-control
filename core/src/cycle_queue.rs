// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use std::{
    num::NonZeroUsize,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::{self, Thread},
};

/// The control cycle posts to one worker and never waits for that worker.
/// Each ring slot is read only after publication and reused after collection.
struct Queue<T> {
    slots: Box<[Mutex<Option<T>>]>,
    terminal: Mutex<Option<T>>,
    read: AtomicUsize,
    written: AtomicUsize,
    sender_done: AtomicBool,
    receiver_done: AtomicBool,
}

pub(super) struct Sender<T> {
    queue: Arc<Queue<T>>,
    receiver: Thread,
}
pub(super) struct Receiver<T>(Arc<Queue<T>>);

pub(super) fn bounded<T>(
    capacity: NonZeroUsize,
) -> (impl FnOnce(Thread) -> Sender<T>, Receiver<T>) {
    let queue = Arc::new(Queue {
        slots: (0..capacity.get()).map(|_| Mutex::new(None)).collect(),
        terminal: Mutex::new(None),
        read: AtomicUsize::new(0),
        written: AtomicUsize::new(0),
        sender_done: AtomicBool::new(false),
        receiver_done: AtomicBool::new(false),
    });
    let writer_queue = Arc::clone(&queue);
    (
        move |receiver| Sender {
            queue: writer_queue,
            receiver,
        },
        Receiver(queue),
    )
}

impl<T> Sender<T> {
    /// Publish the terminal fact even when ordinary slots are full. Only the
    /// sender touches it until Drop publishes sender_done and wakes the reader.
    pub fn finish(self, terminal: Option<T>) {
        if let Some(value) = terminal {
            *self.queue.terminal.lock().unwrap() = Some(value);
        }
    }

    pub fn try_send(&mut self, value: T) -> Result<(), T> {
        let queue = &self.queue;
        let written = queue.written.load(Ordering::Relaxed);
        let capacity = queue.slots.len();
        // Positions are never incremented beyond this activation’s bounded input.
        if queue.receiver_done.load(Ordering::Acquire)
            || written - queue.read.load(Ordering::Acquire) == capacity
        {
            return Err(value);
        }
        let Ok(mut slot) = queue.slots[written % capacity].try_lock() else {
            return Err(value);
        };
        *slot = Some(value);
        drop(slot);
        queue.written.store(written + 1, Ordering::Release);
        self.receiver.unpark();
        Ok(())
    }
}

impl<T> Drop for Sender<T> {
    fn drop(&mut self) {
        self.queue.sender_done.store(true, Ordering::Release);
        self.receiver.unpark();
    }
}

impl<T> Receiver<T> {
    pub fn recv(&mut self) -> Option<T> {
        let queue = &self.0;
        let read = queue.read.load(Ordering::Relaxed);
        loop {
            let done = queue.sender_done.load(Ordering::Acquire);
            if read < queue.written.load(Ordering::Acquire) {
                let value = queue.slots[read % queue.slots.len()].lock().unwrap().take();
                queue.read.store(read + 1, Ordering::Release);
                return value;
            }
            if done {
                return queue.terminal.lock().unwrap().take();
            }
            thread::park();
        }
    }
}

impl<T> Drop for Receiver<T> {
    fn drop(&mut self) {
        self.0.receiver_done.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_slot_reuses_capacity_and_close_drains_the_last_value() {
        let (attach, mut receiver) = bounded(NonZeroUsize::MIN);
        let mut sender = attach(thread::current());
        assert_eq!(sender.try_send(1), Ok(()));
        assert_eq!(sender.try_send(2), Err(2));
        assert_eq!(receiver.recv(), Some(1));
        assert_eq!(sender.try_send(3), Ok(()));
        sender.finish(Some(4));
        assert_eq!(receiver.recv(), Some(3));
        assert_eq!(receiver.recv(), Some(4));
        assert_eq!(receiver.recv(), None);
    }

    #[test]
    fn first_post_reaches_the_registered_worker() {
        let (attach, mut receiver) = bounded(NonZeroUsize::MIN);
        let (result, observed) = std::sync::mpsc::channel();
        let worker = thread::spawn(move || result.send(receiver.recv()).unwrap());
        let mut sender = attach(worker.thread().clone());
        assert_eq!(sender.try_send(42), Ok(()));
        assert_eq!(
            observed.recv_timeout(std::time::Duration::from_secs(1)),
            Ok(Some(42))
        );
        worker.join().unwrap();
    }
}
