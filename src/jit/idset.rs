//! Sets of node ids.

use super::*;


/// A set of node ids as a bit set over the words of 64 ids the nodes it holds fall in: what
/// the nodes of a group of arrays below the node limit are counted in, and merged into, once per
/// candidate (a candidate's own set has the same shape, see [`Node::for_each_below_word`]).
#[derive(Default)]
pub(super) struct IdSet {
    /// The index (id / 64) of `words[0]`.
    base: u64,
    words: Vec<u64>,
    len: usize,
}

impl IdSet {
    /// The set of the nodes below `node`, and `node` itself if `with_self`.
    pub(super) fn of(node: &Node, with_self: bool) -> IdSet {
        let mut set = IdSet::default();
        set.add(node, with_self);
        set
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    fn word(&self, index: u64) -> u64 {
        index.checked_sub(self.base).and_then(|offset| self.words.get(usize::try_from(offset).ok()?)).copied().unwrap_or(0)
    }

    pub(super) fn contains(&self, id: u64) -> bool {
        self.word(id >> 6) >> (id & 63) & 1 == 1
    }

    /// How many of the nodes below `node` are in the set, and how many are not.
    pub(super) fn overlap(&self, node: &Node) -> (usize, usize) {
        let (mut shared, mut total) = (0usize, 0usize);
        node.for_each_below_word(|index, bits| {
            shared += (bits & self.word(index)).count_ones() as usize;
            total += bits.count_ones() as usize;
        });
        (shared, total - shared)
    }

    /// Adds the nodes below `node`, and `node` itself if `with_self`.
    pub(super) fn add(&mut self, node: &Node, with_self: bool) {
        let span = node.below_span().map(|(first, last)| (first >> 6, last >> 6)).into_iter().chain(with_self.then_some((node.id >> 6, node.id >> 6)));
        let (mut lo, mut hi) = (u64::MAX, 0);
        for (first, last) in span {
            lo = lo.min(first);
            hi = hi.max(last);
        }
        if lo > hi {
            return;
        }
        if self.words.is_empty() {
            self.base = lo;
        } else if lo < self.base {
            let front = (self.base - lo) as usize;
            self.words.splice(0..0, std::iter::repeat_n(0, front));
            self.base = lo;
        }
        let needed = (hi - self.base + 1) as usize;
        if needed > self.words.len() {
            self.words.resize(needed, 0);
        }
        let (base, mut added) = (self.base, 0usize);
        let words = &mut self.words;
        node.for_each_below_word(|index, bits| {
            let slot = &mut words[(index - base) as usize];
            added += (bits & !*slot).count_ones() as usize;
            *slot |= bits;
        });
        if with_self && !self.contains(node.id) {
            self.words[((node.id >> 6) - base) as usize] |= 1 << (node.id & 63);
            added += 1;
        }
        self.len += added;
    }
}

/// How many elements of the sorted set `a` are in the sorted set `b`, and how many are not.
pub(super) fn overlap(a: &[u64], b: &[u64]) -> (usize, usize) {
    let found = if a.len().saturating_mul(16) < b.len() {
        a.iter().filter(|id| b.binary_search(id).is_ok()).count()
    } else {
        // Two sorted lists of sizes alike: one pass over both.
        let (mut found, mut j) = (0, 0);
        for &id in a {
            while b.get(j).is_some_and(|&other| other < id) {
                j += 1;
            }
            match b.get(j) {
                Some(&other) if other == id => found += 1,
                Some(_) => {}
                None => break,
            }
        }
        found
    };
    (found, a.len() - found)
}

/// Sets the bit of `id` in `set`, whose bit 0 stands for id `base`.
pub(super) fn mark(set: &mut [u64], base: u64, id: u64) {
    let offset = id - base;
    if let Some(word) = set.get_mut((offset >> 6) as usize) {
        *word |= 1 << (offset & 63);
    }
}

/// Adds `id` to a set of ids kept as sorted `(word, bits)` pairs: bit `id & 63` of the entry for
/// word `id >> 6`.
pub(super) fn add_id(set: &mut Vec<u64>, id: u64) {
    let (word, bit) = (id >> 6, 1u64 << (id & 63));
    // Ids are made in ascending order: the newest usually goes last.
    match set.len().checked_sub(2).and_then(|last| Some((last, *set.get(last)?))) {
        None => return set.extend([word, bit]),
        Some((_, top)) if top < word => return set.extend([word, bit]),
        Some((last, top)) if top == word => {
            if let Some(bits) = set.get_mut(last + 1) {
                *bits |= bit;
            }
            return;
        }
        Some(_) => {}
    }
    let at = set.as_chunks::<2>().0.partition_point(|&[w, _]| w < word);
    match set.get_mut(2 * at..2 * at + 2) {
        Some([w, bits]) if *w == word => *bits |= bit,
        _ => {
            set.splice(2 * at..2 * at, [word, bit]);
        }
    }
}

/// Merges the set `other` into `set` (both sorted `(word, bits)` pairs), through `tmp`.
pub(super) fn merge_sets(set: &mut Vec<u64>, tmp: &mut Vec<u64>, other: &[u64]) {
    let (Some(&first), Some(&last)) = (other.first(), other.get(other.len().wrapping_sub(2))) else { return };
    // Operands are mostly nested or disjoint: nothing to interleave.
    match set.get(set.len().wrapping_sub(2)) {
        None => return set.extend_from_slice(other),
        Some(&top) if top < first => return set.extend_from_slice(other),
        Some(_) => {}
    }
    if set.first().is_some_and(|&bottom| bottom > last) {
        tmp.clear();
        tmp.extend_from_slice(other);
        tmp.extend_from_slice(set);
        std::mem::swap(set, tmp);
        return;
    }
    tmp.clear();
    tmp.reserve(set.len() + other.len());
    let (mut a, mut b) = (set.as_chunks::<2>().0, other.as_chunks::<2>().0);
    while let (Some(&[wx, bx]), Some(&[wy, by])) = (a.first(), b.first()) {
        match wx.cmp(&wy) {
            std::cmp::Ordering::Less => {
                tmp.extend([wx, bx]);
                a = a.get(1..).unwrap_or(&[]);
            }
            std::cmp::Ordering::Greater => {
                tmp.extend([wy, by]);
                b = b.get(1..).unwrap_or(&[]);
            }
            std::cmp::Ordering::Equal => {
                tmp.extend([wx, bx | by]);
                a = a.get(1..).unwrap_or(&[]);
                b = b.get(1..).unwrap_or(&[]);
            }
        }
    }
    tmp.extend(a.iter().flatten());
    tmp.extend(b.iter().flatten());
    std::mem::swap(set, tmp);
}
