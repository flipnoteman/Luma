//! A segment's lineage in the pager: what a write to an input does to it, and what the eviction needs to know before it
//! recomputes a segment instead of reading it back (see [`crate::jit::lineage`] for the lineage itself).

use crate::jit::lineage::{Recompute, Verdict};

use super::*;

impl Segment {
    /// A write is announced to a segment that a lineage reads: the flag goes down before the count moves, so a lineage made from here on
    /// starts at the new count and one made before it is out of date for good; then the dependents are settled.
    #[cold]
    pub(super) fn announce_write_to_lineages(self: &Arc<Self>) -> Result<()> {
        if self.read_by_lineage.swap(false, Ordering::AcqRel) {
            self.epoch.fetch_add(1, Ordering::SeqCst);
            if let Err(error) = self.release_dependents() {
                self.read_by_lineage.store(true, Ordering::Release);
                return Err(error);
            }
        }
        Ok(())
    }

    /// Before a write to this segment: recomputes the dependents that are evicted by lineage,
    /// then drops the lineage of **every** dependent and forgets them. (A lineage made over this
    /// segment that is not among them is out of date by the count of writes, and is dropped when
    /// the eviction next looks at it.)
    pub(super) fn release_dependents(self: &Arc<Self>) -> Result<()> {
        let dependents = std::mem::take(&mut lock(&self.dependents).list);
        for (k, weak) in dependents.iter().enumerate() {
            let Some(dependent) = weak.upgrade() else { continue };
            if let Err(error) = dependent.give_up_lineage() {
                // The write does not happen: the dependents not dealt with stay registered.
                lock(&self.dependents).list.extend(dependents[k..].iter().cloned());
                return Err(error);
            }
        }
        Ok(())
    }

    /// Recomputes the segment if it is evicted by lineage, then drops its lineage.
    fn give_up_lineage(self: &Arc<Self>) -> Result<()> {
        loop {
            // Pinned, the recomputed segment cannot be evicted by lineage again before its lineage is gone.
            let _pin = if matches!(&*lock(&self.state), State::Lineage) { Some(self.pin_device(false, false)?) } else { None };
            if self.drop_lineage() {
                return Ok(());
            }
        }
    }

    /// Drops the lineage, unless the segment is evicted by lineage (its data exists as that
    /// only); whether it was dropped.
    fn drop_lineage(&self) -> bool {
        let state = lock(&self.state);
        if matches!(&*state, State::Lineage) {
            return false;
        }
        self.clear_lineage();
        true
    }

    /// Drops the lineage. The segment must not be evicted by lineage: the caller holds its
    /// `state` or a pin on it.
    #[inline]
    pub(super) fn clear_lineage(&self) {
        if self.has_lineage.load(Ordering::Acquire) {
            self.take_lineage();
        }
    }

    #[cold]
    #[inline(never)]
    fn take_lineage(&self) {
        let old = {
            let mut lineage = lock(&self.lineage);
            self.has_lineage.store(false, Ordering::Release);
            lineage.take()
        };
        drop(old);
    }

    /// Records that the data of this segment is what `lineage` computes. The inputs are not told
    /// until the eviction considers it (see [`Segment::lineage_candidate`]).
    pub(crate) fn set_lineage(&self, lineage: Box<Lineage>) {
        *lock(&self.lineage) = Some(lineage);
        self.has_lineage.store(true, Ordering::Release);
    }

    /// Notes that a lineage is made over this segment; the count of writes it is made at.
    pub(crate) fn lineage_read_epoch(&self) -> u64 {
        if !self.read_by_lineage.load(Ordering::Acquire) {
            self.read_by_lineage.store(true, Ordering::Release);
        }
        self.epoch()
    }

    fn add_dependent(&self, dependent: &Arc<Segment>) {
        let mut dependents = lock(&self.dependents);
        dependents.list.push(Arc::downgrade(dependent));
        if dependents.list.len() > dependents.prune_at.max(PRUNE_MIN) {
            dependents.list.retain(|weak| weak.strong_count() > 0);
            dependents.prune_at = dependents.list.len().saturating_mul(2);
        }
    }

    /// The inputs, strongly, if evicting this segment by lineage is allowed and cheaper than
    /// a readback and an upload (see [`crate::jit::lineage::Snapshot::evictable_inputs`]). Besides that, no
    /// segment that reads this one may be evicted by lineage itself, and (checked there) neither
    /// may an input: with both, a recomputation never reaches through more than one level.
    /// A lineage that is out of date is dropped.
    ///
    /// The first time, the segment becomes a dependent of its inputs, and is checked again after: a write
    /// to an input either comes after the registration (and finds it) or before (and is seen by the check).
    ///
    /// Takes the state locks of other segments, one at a time: the caller holds none.
    pub(super) fn lineage_candidate(self: &Arc<Self>) -> Option<Box<[Arc<Storage>]>> {
        if !self.has_lineage.load(Ordering::Acquire) {
            return None;
        }
        let snapshot = lock(&self.lineage).as_ref()?.snapshot();
        let dependents: Vec<Arc<Segment>> = lock(&self.dependents).list.iter().filter_map(Weak::upgrade).collect();
        if dependents.iter().any(|dependent| matches!(&*lock(&dependent.state), State::Lineage)) {
            return None;
        }
        let inputs = match snapshot.evictable_inputs(&self.ctx, self.bytes) {
            Verdict::Evict(inputs) => inputs,
            Verdict::Later => return None,
            Verdict::Stale => {
                self.drop_lineage();
                return None;
            }
        };
        if !snapshot.registered() {
            inputs.iter().for_each(|input| input.only_segment().add_dependent(self));
            // Pairs with the count of `announce_write_to_lineages`: a write that this check does not see lists the dependents after the push.
            std::sync::atomic::fence(Ordering::SeqCst);
            if !snapshot.unchanged(&inputs) {
                return None;
            }
            lock(&self.lineage).as_mut()?.register();
        }
        Some(inputs)
    }

    /// Makes `inputs` the strong inputs of the lineage (the caller evicts the segment by
    /// lineage, holding its `state`); the bytes they keep alive. `None` if the lineage is gone.
    pub(super) fn hold_lineage_inputs(&self, inputs: Box<[Arc<Storage>]>) -> Option<u64> {
        Some(lock(&self.lineage).as_mut()?.hold(inputs))
    }

    /// Lets go of the strong inputs of the lineage: the segment is resident again.
    pub(super) fn release_lineage_inputs(&self) {
        let freed = lock(&self.lineage).as_mut().map(|lineage| lineage.release());
        if let Some((bytes, inputs)) = freed {
            self.ctx.pager().lineage_pinned_bytes.fetch_sub(bytes, Ordering::Relaxed);
            drop(inputs);
        }
    }

    /// What recomputes the segment; `None` if it is no longer evicted by lineage.
    pub(super) fn recompute_plan(&self) -> Result<Option<Recompute>> {
        let plan = lock(&self.lineage).as_ref().and_then(|lineage| lineage.recompute());
        if plan.is_none() && matches!(&*lock(&self.state), State::Lineage) {
            return Err(LumaError::Gpu("a segment evicted by recompute lost its lineage".into()));
        }
        Ok(plan)
    }
}
