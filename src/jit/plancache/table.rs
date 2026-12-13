//! The plans of a context by key (see [`super`]): a table that keeps the most recently used ones.

use std::sync::Arc;

use crate::gpu::hash::FxMap;

use super::Plan;

/// Plans kept per context (the least recently used goes first).
const MAX_ENTRIES: usize = 128;

/// Times an evaluation that found a kernel still being built is recorded again before what it made is kept.
const MAX_RETRIES: u8 = 16;

/// The plans of a context by key.
#[derive(Default)]
pub(in crate::jit) struct Table {
    map: FxMap<[u64; 2], Entry>,
    clock: u64,
    /// Evaluations in a row that found no plan (a new structure every time cannot be cached: the
    /// walk and the recording are then pure overhead).
    pub(super) misses: u32,
    /// Evaluations of a structure that were not recorded because a kernel was still being built (see [`super::Recorder::retry`]), by key.
    retries: FxMap<[u64; 2], u8>,
    /// Times each structure with structured values was met before it was walked to its end (see [`super::STRUCTURED_SIGHTINGS`]), by the
    /// hash of the graph down to its first structured value.
    sightings: FxMap<u64, u8>,
}

impl std::fmt::Debug for Table {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Table({} plans)", self.map.len())
    }
}

struct Entry {
    /// `None`: this structure cannot be replayed (why: see [`super::Recorder::tainted`]).
    plan: Option<Arc<Plan>>,
    used: u64,
}

impl Plan {
    /// Whether the plan is replayed now (or followed as a tape): it counts the replay for each program whose search was put off, and says
    /// whether the search of one is due (see [`Plan::waits`]).
    pub(in crate::jit) fn search_due(&self) -> bool {
        self.waits.iter().fold(false, |due, wait| wait.tick() | due)
    }
}

impl Table {
    /// The entry of `key`: a plan, or `Some(None)` for a structure that cannot be replayed. A plan that holds a program whose search is due is
    /// dropped (and `None` found), so that the evaluation plans it again with the search.
    pub(super) fn find(&mut self, key: [u64; 2]) -> Option<Option<Arc<Plan>>> {
        self.clock += 1;
        let clock = self.clock;
        let entry = self.map.get_mut(&key)?;
        if entry.plan.as_ref().is_some_and(|plan| plan.search_due()) {
            self.map.remove(&key);
            return None;
        }
        entry.used = clock;
        Some(entry.plan.clone())
    }

    pub(super) fn insert(&mut self, key: [u64; 2], plan: Option<Arc<Plan>>) {
        if self.map.len() >= MAX_ENTRIES
            && let Some(oldest) = self.map.iter().min_by_key(|(_, entry)| entry.used).map(|(&key, _)| key)
        {
            self.map.remove(&oldest);
        }
        self.clock += 1;
        self.map.insert(key, Entry { plan, used: self.clock });
    }

    /// Notes that the evaluation of `key` was not recorded because a kernel was still being built: whether it may be recorded again
    /// ([`MAX_RETRIES`] at most; a kernel that stays unbuilt does not keep the structure from being remembered).
    pub(super) fn retry(&mut self, key: [u64; 2]) -> bool {
        if self.retries.len() >= MAX_ENTRIES {
            self.retries.clear();
        }
        let tries = self.retries.entry(key).or_insert(0);
        *tries = tries.saturating_add(1);
        *tries <= MAX_RETRIES
    }

    /// Notes that a graph with structured values, which starts as `hint` says, was met; whether it was met often enough to be walked and
    /// recorded (see [`super::STRUCTURED_SIGHTINGS`]).
    pub(super) fn sighted(&mut self, hint: u64) -> bool {
        if self.sightings.len() >= MAX_ENTRIES {
            self.sightings.clear();
        }
        // The unit tests record a structure the first time it is met (what a plan replays is what they test).
        let needed = if cfg!(test) { 0 } else { super::STRUCTURED_SIGHTINGS };
        let seen = self.sightings.entry(hint).or_insert(0);
        if *seen >= needed {
            return true;
        }
        *seen += 1;
        false
    }

    /// Drops the plan of `key`.
    pub(super) fn remove(&mut self, key: [u64; 2]) {
        self.map.remove(&key);
    }

    /// Drops every plan.
    pub(in crate::jit) fn clear(&mut self) {
        self.map.clear();
        self.retries.clear();
        self.sightings.clear();
        self.misses = 0;
    }

    #[cfg(test)]
    pub(in crate::jit) fn len(&self) -> usize {
        self.map.len()
    }

    /// The most launches one plan makes (tests).
    #[cfg(test)]
    pub(in crate::jit) fn longest(&self) -> usize {
        self.map.values().filter_map(|entry| entry.plan.as_ref()).map(|plan| plan.steps.len()).max().unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::judgement::SearchWait;

    fn plan(waits: Vec<Arc<SearchWait>>) -> Arc<Plan> {
        Arc::new(Plan { nodes: 0, leaves: 0, classes: 0, steps: Vec::new(), structured: false, waits })
    }

    #[test]
    fn a_plan_that_holds_a_program_whose_search_is_due_is_dropped_at_the_call_that_finds_it_due() {
        let (key, other) = ([1, 2], [3, 4]);
        let wait = Arc::new(SearchWait::new());
        wait.retry_at(4);
        let mut table = Table::default();
        table.insert(key, Some(plan(vec![Arc::clone(&wait)])));
        table.insert(other, Some(plan(Vec::new())));
        // The program was judged at its call 1: the replays are calls 2 and 3, and call 4 finds the search due.
        assert!(table.find(key).is_some_and(|found| found.is_some()));
        assert!(table.find(key).is_some_and(|found| found.is_some()));
        assert!(table.find(key).is_none(), "the plan is made again by the evaluation");
        assert!(table.find(key).is_none());
        assert!(table.find(other).is_some_and(|found| found.is_some()), "a plan without a search to wait for stays");
    }

    #[test]
    fn a_plan_counts_the_calls_of_every_program_it_holds_when_one_is_due() {
        let (soon, late) = (Arc::new(SearchWait::new()), Arc::new(SearchWait::new()));
        soon.retry_at(3);
        late.retry_at(100);
        let held = plan(vec![Arc::clone(&soon), Arc::clone(&late)]);
        assert!(!held.search_due());
        assert!(held.search_due());
        // The second program was counted at the two calls too (it has had three), and the call after them is its fourth.
        late.retry_at(4);
        assert!(late.tick(), "{late:?}");
    }
}
