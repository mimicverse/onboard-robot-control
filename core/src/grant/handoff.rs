// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use super::*;

impl<B: Device> Core<B> {
    pub(crate) fn abandon_powered_handoff(
        &self,
        predecessor: &Owner,
        successor: u64,
    ) -> io::Result<()> {
        {
            let mut gate = self.gate.lock().unwrap();
            gate.powered_handoff = None;
            if let Gate::Closing {
                owner,
                successor: next,
                ..
            } = &mut gate.phase
                && owner.grant == predecessor.grant
                && next.as_ref().is_some_and(|next| next.grant == successor)
            {
                *next = None;
            }
        }
        let protection = self.protect(predecessor, false, Instant::now(), false);
        self.settle_protection(predecessor, protection, None)?;
        Ok(())
    }

    pub(crate) fn retry_release_commit(
        self: &Arc<Self>,
        source: &str,
        request: &Request,
        mut commit: impl FnMut(&Self, (&str, &Request)) -> io::Result<()> + Send + 'static,
    ) {
        let Request::Release { number, .. } = request else {
            unreachable!()
        };
        let key = (source.to_owned(), *number);
        let request = request.clone();
        self.retry_ledger_write(move |core| {
            commit(core, (&key.0, &request))?;
            core.releasing.lock().unwrap().remove(&key);
            Ok(())
        });
    }

    pub(crate) fn retry_ledger_write(
        self: &Arc<Self>,
        mut commit: impl FnMut(&Self) -> io::Result<()> + Send + 'static,
    ) {
        let core = Arc::clone(self);
        self.gate.lock().unwrap().operations += 1;
        self.spawn_worker(move || {
            let _operation = OperationInFlight(&core.gate);
            while commit(&core).is_err() {
                std::thread::sleep(Duration::from_millis(20));
            }
        });
    }
}
