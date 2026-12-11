use std::collections::VecDeque;

use crate::gpu::hash::FxMap;

use luma_core::{Buffer, BufferUsage};

type Key = (u64, BufferUsage);

/// Free lists of idle buffers keyed by (size class, usage flags), each sorted by decreasing
/// buffer id (the lowest id last), with the stamp of each buffer's return.
#[derive(Debug)]
pub(crate) struct BufferPool {
    free: FxMap<Key, VecDeque<(u64, Buffer)>>,
    pooled_bytes: u64,
    /// Stamps buffers in the order they were returned.
    clock: u64,
    /// Upper bound on the bytes kept alive in idle buffers. Past it the least recently returned
    /// buffers are released, so the pool keeps what a loop is reusing right now. Scales with the
    /// context's memory budget, so idle buffers cannot crowd out array data.
    cap: u64,
}

impl BufferPool {
    /// An empty pool that keeps at most `cap` bytes of idle buffers.
    pub(crate) fn new(cap: u64) -> Self {
        BufferPool { free: FxMap::default(), pooled_bytes: 0, clock: 0, cap }
    }

    /// Takes the idle buffer with the lowest id with exactly `usage` of `class` bytes or, if
    /// there is none, of the nearest larger class within the same octave (up to the next power of
    /// two, the size a power-of-two rule would have given the request), if one exists. A request
    /// then reuses everything the old rule would have, at most as wasteful, so finer classes
    /// cannot leave more idle buffers behind.
    ///
    /// The lowest id, not the most recently returned buffer: which buffer a request gets then
    /// depends only on which buffers are idle, not on the order they came back in. A loop whose
    /// calls take and return the same buffers gets every operation the same buffer as in the
    /// previous call even where the drops of a call come in another order than its takes (the
    /// operands of a forced lazy expression, a value kept until the next step): wgpu then binds
    /// the same bind groups instead of making new ones for the permuted buffers (`particles/leapfrog`
    /// 4096: 12 new bind groups a call with the most recent buffer).
    #[inline]
    pub(crate) fn take(&mut self, class: u64, usage: BufferUsage) -> Option<Buffer> {
        let octave = class.next_power_of_two();
        let mut at = class;
        loop {
            if let Some((_, buffer)) = self.free.get_mut(&(at, usage)).and_then(VecDeque::pop_back) {
                self.pooled_bytes -= at;
                return Some(buffer);
            }
            at = luma_core::hal::size_class(at + 1, u64::MAX).filter(|&next| next <= octave)?;
        }
    }

    /// Returns a buffer to the pool and releases the least recently returned ones while the
    /// pool holds more than its cap; those are returned. A buffer larger than the
    /// limit is still kept as long as nothing else is pooled. The buffer must not be mapped.
    /// Its contents are left as they are: whoever takes it next must overwrite what it reads.
    #[inline]
    pub(crate) fn put(&mut self, buffer: Buffer) -> Vec<Buffer> {
        let class = buffer.size();
        let id = buffer.id();
        self.clock += 1;
        self.pooled_bytes += class;
        let list = self.free.entry((class, buffer.usage())).or_default();
        // A loop returns the ids it took in the order it took them (the lowest first, so the newest is the highest of the list) or in the
        // reverse (the lowest): both ends are known without a search.
        let entry = (self.clock, buffer);
        if list.back().is_none_or(|(_, idle)| idle.id() > id) {
            list.push_back(entry);
        } else if list.front().is_some_and(|(_, idle)| idle.id() < id) {
            list.push_front(entry);
        } else {
            let at = list.partition_point(|(_, idle)| idle.id() > id);
            list.insert(at, entry);
        }
        let mut released = Vec::new();
        while self.pooled_bytes > self.cap {
            // The least recently returned buffer (only past the cap, so the scan does not cost the loops that stay below it).
            let oldest = self
                .free
                .iter()
                .flat_map(|(key, list)| list.iter().enumerate().map(move |(at, (stamp, _))| (*stamp, *key, at)))
                .min_by_key(|(stamp, _, _)| *stamp);
            let Some((stamp, key, at)) = oldest else { break };
            if stamp == self.clock {
                // Only the buffer just returned is left.
                break;
            }
            if let Some((_, old)) = self.free.get_mut(&key).and_then(|list| list.remove(at)) {
                self.pooled_bytes -= key.0;
                released.push(old);
            }
        }
        released
    }

    /// Empties the pool, returning every idle buffer.
    pub(crate) fn drain(&mut self) -> Vec<Buffer> {
        self.pooled_bytes = 0;
        self.free.drain().flat_map(|(_, list)| list.into_iter().map(|(_, b)| b)).collect()
    }

    /// Bytes of the idle buffers held.
    pub(crate) fn pooled_bytes(&self) -> u64 {
        self.pooled_bytes
    }
}

#[cfg(test)]
mod tests {
    use luma_core::hal::size_class;
    use luma_core::{Buffer, BufferUsage};

    use super::BufferPool;

    #[derive(Debug)]
    struct Fake;
    impl luma_core::hal::NativeBuffer for Fake {}

    #[test]
    fn take_depends_on_the_idle_buffers_not_on_the_order_they_came_back() {
        let usage = BufferUsage::STORAGE;
        let made: Vec<Buffer> = (0..4).map(|_| Buffer::new(4096, usage, Fake)).collect();
        let ids: Vec<u64> = made.iter().map(Buffer::id).collect();
        for order in [[0, 1, 2, 3], [3, 1, 0, 2], [2, 3, 1, 0]] {
            let mut pool = BufferPool::new(1 << 30);
            for &i in &order {
                assert!(pool.put(made[i].clone()).is_empty());
            }
            let taken: Vec<u64> = (0..4).map(|_| pool.take(4096, usage).unwrap().id()).collect();
            assert_eq!(taken, ids, "returned in the order {order:?}");
            assert!(pool.take(4096, usage).is_none());
        }
    }

    const MAX: u64 = 1 << 32;

    #[test]
    fn past_the_cap_the_least_recently_returned_buffers_go() {
        let usage = BufferUsage::STORAGE;
        let made: Vec<Buffer> = (0..4).map(|_| Buffer::new(4096, usage, Fake)).collect();
        let mut pool = BufferPool::new(2 * 4096);
        assert!(pool.put(made[2].clone()).is_empty());
        assert!(pool.put(made[0].clone()).is_empty());
        let released: Vec<u64> = pool.put(made[3].clone()).iter().map(Buffer::id).collect();
        assert_eq!(released, [made[2].id()]);
        let released: Vec<u64> = pool.put(made[1].clone()).iter().map(Buffer::id).collect();
        assert_eq!(released, [made[0].id()]);
        assert_eq!(pool.pooled_bytes(), 2 * 4096);
        assert_eq!(pool.take(4096, usage).map(|b| b.id()), Some(made[1].id()));
        assert_eq!(pool.take(4096, usage).map(|b| b.id()), Some(made[3].id()));
        assert_eq!(pool.pooled_bytes(), 0);
    }

    #[test]
    fn matches_a_model_of_lowest_id_takes_and_oldest_return_releases() {
        let usage = BufferUsage::STORAGE;
        let classes = [4096u64, 8192, 16384];
        let made: Vec<Buffer> = (0..48).map(|i| Buffer::new(classes[i % 3], usage, Fake)).collect();
        let mut pool = BufferPool::new(10 * 8192);
        // The model: the idle buffers with their return stamps.
        let mut idle: Vec<(u64, Buffer)> = Vec::new();
        let mut live: Vec<Buffer> = made.clone();
        let (mut clock, mut state) = (0u64, 0x2545_F491_4F6C_DD1Du64);
        for _ in 0..20_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if state % 2 == 0 && !live.is_empty() {
                let buffer = live.swap_remove((state >> 8) as usize % live.len());
                clock += 1;
                idle.push((clock, buffer.clone()));
                let mut want = Vec::new();
                let total = |idle: &[(u64, Buffer)]| idle.iter().map(|(_, b)| b.size()).sum::<u64>();
                while total(&idle) > 10 * 8192 {
                    let oldest = idle.iter().enumerate().min_by_key(|(_, (stamp, _))| *stamp).map(|(i, _)| i).unwrap();
                    if idle[oldest].0 == clock {
                        break;
                    }
                    want.push(idle.remove(oldest).1.id());
                }
                let got: Vec<u64> = pool.put(buffer).iter().map(Buffer::id).collect();
                assert_eq!(got, want);
            } else {
                let class = classes[(state >> 8) as usize % 3];
                let want = idle.iter().enumerate().filter(|(_, (_, b))| b.size() == class).min_by_key(|(_, (_, b))| b.id()).map(|(i, _)| i);
                let want = want.map(|i| idle.remove(i).1);
                let got = pool.take(class, usage);
                assert_eq!(got.as_ref().map(Buffer::id), want.as_ref().map(Buffer::id));
                // Released buffers are gone for good; a taken one is live again.
                if let Some(buffer) = got {
                    live.push(buffer);
                }
            }
            assert_eq!(pool.pooled_bytes(), idle.iter().map(|(_, b)| b.size()).sum::<u64>());
        }
    }

    #[test]
    fn small_sizes_round_up_to_power_of_two_with_minimum() {
        assert_eq!(size_class(1, MAX), Some(16));
        assert_eq!(size_class(16, MAX), Some(16));
        assert_eq!(size_class(17, MAX), Some(32));
        assert_eq!(size_class(2400, MAX), Some(4096));
        assert_eq!(size_class(4096, MAX), Some(4096));
    }

    #[test]
    fn large_sizes_round_to_eighth_octaves() {
        assert_eq!(size_class(4097, MAX), Some(4608));
        assert_eq!(size_class(5000, MAX), Some(5120));
        assert_eq!(size_class(5100, MAX), Some(5120));
        assert_eq!(size_class(6200, MAX), Some(6656));
        assert_eq!(size_class(8192, MAX), Some(8192));
        assert_eq!(size_class(12_000_012, MAX), Some(12_582_912));
        assert_eq!(size_class(1 << 20, MAX), Some(1 << 20));
    }

    #[test]
    fn classes_bound_the_waste_and_are_monotone() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut sizes: Vec<u64> = (0..20_000)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                // Log-uniform between 4 KiB and 1 GiB.
                let octave = (state >> 59) % 18; // 0..17
                let base = 4096u64 << octave;
                base + (state >> 8) % base
            })
            .collect();
        sizes.extend([4097, 4608, 4609, 1 << 30]);
        sizes.sort_unstable();
        let mut previous = 0;
        for bytes in sizes {
            let class = size_class(bytes, u64::MAX).unwrap();
            assert!(class >= bytes, "{bytes} -> {class}");
            assert!(class as f64 <= 1.125 * bytes as f64, "{bytes} -> {class}");
            assert_eq!(class % 512, 0, "{bytes} -> {class}");
            assert!(class >= previous, "{bytes} -> {class} after {previous}");
            previous = class;
        }
    }

    #[test]
    fn clamps_to_device_limit() {
        let max = (3 << 30) + 2; // not a power of two, not 4-aligned
        assert_eq!(size_class(1 << 30, max), Some(1 << 30));
        assert_eq!(size_class((1 << 30) + 4, max), Some((1 << 30) + (1 << 27)));
        assert_eq!(size_class((2 << 30) + 4, max), Some((2 << 30) + (1 << 28)));
        assert_eq!(size_class(3 << 30, max), Some(3 << 30));
        assert_eq!(size_class((3 << 30) + 4, max), None);
        assert_eq!(size_class((3 << 30) - 4, max), Some(3 << 30));
    }
}
