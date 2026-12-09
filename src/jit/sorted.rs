//! Operations on sorted lists of ids (the buffers an expression reads, the nodes below a node).

pub(super) fn insert_sorted(ids: &mut Vec<u64>, id: u64) {
    if let Err(at) = ids.binary_search(&id) {
        ids.insert(at, id);
    }
}

/// Merges the sorted `other` into the sorted `ids` (a set union), through `tmp`.
pub(super) fn union_into(ids: &mut Vec<u64>, tmp: &mut Vec<u64>, other: &[u64]) {
    let (Some(&first), Some(&last)) = (other.first(), other.last()) else { return };
    // Operands are mostly nested or disjoint: nothing to interleave.
    if ids.last().is_none_or(|&top| top < first) {
        ids.extend_from_slice(other);
        return;
    }
    // Operands of one expression mostly read the same buffers, or a few more.
    if ids.as_slice() == other {
        return;
    }
    if let [id] = other {
        insert_sorted(ids, *id);
        return;
    }
    if ids.first().is_some_and(|&bottom| bottom > last) {
        tmp.clear();
        tmp.extend_from_slice(other);
        tmp.extend_from_slice(ids);
        std::mem::swap(ids, tmp);
        return;
    }
    tmp.clear();
    tmp.reserve(ids.len() + other.len());
    let (mut a, mut b) = (ids.as_slice(), other);
    while let (Some(&x), Some(&y)) = (a.first(), b.first()) {
        match x.cmp(&y) {
            std::cmp::Ordering::Less => {
                tmp.push(x);
                a = a.get(1..).unwrap_or(&[]);
            }
            std::cmp::Ordering::Greater => {
                tmp.push(y);
                b = b.get(1..).unwrap_or(&[]);
            }
            std::cmp::Ordering::Equal => {
                tmp.push(x);
                a = a.get(1..).unwrap_or(&[]);
                b = b.get(1..).unwrap_or(&[]);
            }
        }
    }
    tmp.extend_from_slice(a);
    tmp.extend_from_slice(b);
    std::mem::swap(ids, tmp);
}

/// The number of ids in the union of the sorted lists `a` and `b`.
pub(super) fn union_len(a: &[u64], b: &[u64]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while let (Some(&x), Some(&y)) = (a.get(i), b.get(j)) {
        i += usize::from(x <= y);
        j += usize::from(y <= x);
        n += 1;
    }
    n + (a.len() - i) + (b.len() - j)
}

/// Writes the union of the sorted lists `a` and `b` to `out` (which holds exactly [`union_len`] ids).
pub(super) fn union_write(a: &[u64], b: &[u64], out: &mut [u64]) {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while let (Some(&x), Some(&y)) = (a.get(i), b.get(j)) {
        if let Some(slot) = out.get_mut(n) {
            *slot = x.min(y);
        }
        i += usize::from(x <= y);
        j += usize::from(y <= x);
        n += 1;
    }
    for (slot, &id) in out.iter_mut().skip(n).zip(a.get(i..).unwrap_or(&[]).iter().chain(b.get(j..).unwrap_or(&[]))) {
        *slot = id;
    }
}
