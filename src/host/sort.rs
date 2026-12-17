//! Host evaluation of sort, argsort, factorize and put.

use std::sync::Arc;

use crate::array::{Array, Storage};
use crate::gpu_type::{ElemLayout, ScalarType};
use crate::jit::{ElemTy, Scalar};
use crate::ops::Rhs;
use crate::shape::Shape;
use crate::sort::{KeyTransform, SortKey};

use super::{host_ok, max_sort_elems, store_words};
use super::eval::Opnd;
use super::reduce::{array_words, with_words};
use super::scalar::f;

/// The word that orders like the key, as the radix sort transforms it.
fn key_in(transform: KeyTransform, b: u32) -> u32 {
    match transform {
        KeyTransform::Identity => b,
        KeyTransform::Signed => b ^ 0x8000_0000,
        KeyTransform::Float => {
            let c = if (b & 0x7fff_ffff) > 0x7f80_0000 { 0x7fc0_0000 } else { b };
            if c & 0x8000_0000 != 0 { !c } else { c | 0x8000_0000 }
        }
    }
}

/// The inverse of [`key_in`] (a NaN comes back as the positive quiet NaN).
fn key_out(transform: KeyTransform, k: u32) -> u32 {
    match transform {
        KeyTransform::Identity => k,
        KeyTransform::Signed => k ^ 0x8000_0000,
        KeyTransform::Float => if k & 0x8000_0000 != 0 { k & 0x7fff_ffff } else { !k },
    }
}

/// Below this many keys a comparison sort beats the radix passes' histograms.
const RADIX_MIN: usize = 2048;

/// Sorts the packed `(key << 32) | index` words by key. The words are in index order, so a stable sort by the key alone leaves equal
/// keys in index order: the order of the whole words, which is also what a comparison sort of them gives.
fn radix_sort(v: &mut Vec<u64>) {
    if v.len() < RADIX_MIN {
        v.sort_unstable();
        return;
    }
    let digit = |p: u64, pass: usize| ((p >> (32 + 11 * pass)) & 2047) as usize;
    let mut hist = [[0u32; 2048]; 3];
    for &p in v.iter() {
        for (pass, h) in hist.iter_mut().enumerate() {
            h[digit(p, pass)] += 1;
        }
    }
    let mut spare = vec![0u64; v.len()];
    for (pass, h) in hist.iter().enumerate() {
        // Every key has this digit: the pass would move nothing.
        if h.iter().any(|&c| c as usize == v.len()) {
            continue;
        }
        let mut at = [0u32; 2048];
        let mut sum = 0;
        for (slot, &c) in at.iter_mut().zip(h) {
            (*slot, sum) = (sum, sum + c);
        }
        for &p in v.iter() {
            let slot = &mut at[digit(p, pass)];
            spare[*slot as usize] = p;
            *slot += 1;
        }
        std::mem::swap(v, &mut spare);
    }
}

/// The stable sort of `words`, as packed `(key << 32) | index` (the key of a descending sort inverted).
fn sorted_keys<T: SortKey>(words: &[u32], descending: bool) -> Vec<u64> {
    let mut packed: Vec<u64> = words
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            let key = key_in(T::TRANSFORM, w);
            (u64::from(if descending { !key } else { key }) << 32) | i as u64
        })
        .collect();
    radix_sort(&mut packed);
    packed
}

/// The key (as [`key_in`] gave it) and the index of a packed word of [`sorted_keys`].
fn unpack(packed: u64, descending: bool) -> (u32, u32) {
    let key = (packed >> 32) as u32;
    (if descending { !key } else { key }, packed as u32)
}

/// The stable sort of the elements of `array`.
fn sorted<T: SortKey>(array: &Array<T>, descending: bool) -> Option<(Vec<u64>, ElemTy)> {
    with_words(array, max_sort_elems(array.context()), |words, ty| (ty != ElemTy::Bool).then(|| (sorted_keys::<T>(words, descending), ty)))
}

pub(crate) fn try_sort<T: SortKey>(array: &Array<T>, descending: bool) -> Option<Array<T>> {
    let (packed, ty) = sorted(array, descending)?;
    let ctx = array.context();
    let out: Vec<u32> = packed.iter().map(|&p| key_out(T::TRANSFORM, unpack(p, descending).0)).collect();
    Some(Array::from_storage(ctx, array.shape(), store_words(ctx, out.len(), ty, &out)?))
}

pub(crate) fn try_argsort<T: SortKey>(array: &Array<T>, descending: bool) -> Option<Arc<Storage>> {
    let (packed, _) = sorted(array, descending)?;
    let out: Vec<u32> = packed.iter().map(|&p| unpack(p, descending).1).collect();
    store_words(array.context(), out.len(), ElemTy::U32, &out)
}

pub(crate) fn try_sort_with_indices<T: SortKey>(array: &Array<T>) -> Option<(Array<T>, Array<u32>)> {
    let (packed, ty) = sorted(array, false)?;
    let ctx = array.context();
    let keys: Vec<u32> = packed.iter().map(|&p| key_out(T::TRANSFORM, unpack(p, false).0)).collect();
    let perm: Vec<u32> = packed.iter().map(|&p| unpack(p, false).1).collect();
    let keys = Array::from_storage(ctx, array.shape(), store_words(ctx, keys.len(), ty, &keys)?);
    let perm = Array::from_storage(ctx, array.shape(), store_words(ctx, perm.len(), ElemTy::U32, &perm)?);
    Some((keys, perm))
}

/// The distinct values of `words` in sorted order and the index into them of every element.
fn factorized<T: SortKey>(words: &[u32], ty: ElemTy) -> (Vec<u32>, Vec<u32>) {
    let n = words.len();
    if ty != ElemTy::F32 && n > 0 {
        let mut min_k = u32::MAX;
        let mut max_k = 0u32;
        for &w in words {
            let k = key_in(T::TRANSFORM, w);
            min_k = min_k.min(k);
            max_k = max_k.max(k);
        }
        let span = (max_k - min_k) as usize;
        if span < 4096 {
            let mut bits = [0u64; 64];
            for &w in words {
                let d = (key_in(T::TRANSFORM, w) - min_k) as usize;
                bits[d >> 6] |= 1u64 << (d & 63);
            }
            let mut uniques = Vec::new();
            let mut rank = vec![0u32; span + 1];
            for (wi, &word) in bits.iter().enumerate() {
                let mut b = word;
                while b != 0 {
                    let bit = b.trailing_zeros() as usize;
                    let d = wi * 64 + bit;
                    rank[d] = uniques.len() as u32;
                    uniques.push(key_out(T::TRANSFORM, min_k + d as u32));
                    b &= b - 1;
                }
            }
            let codes = words.iter().map(|&w| rank[(key_in(T::TRANSFORM, w) - min_k) as usize]).collect();
            return (uniques, codes);
        }
    }
    let same = |a: u32, b: u32| if ty == ElemTy::F32 { (f(a).is_nan() && f(b).is_nan()) || f(a) == f(b) } else { a == b };
    let mut uniques: Vec<u32> = Vec::new();
    let mut codes = vec![0u32; n];
    for packed in sorted_keys::<T>(words, false) {
        let (key, at) = unpack(packed, false);
        let word = key_out(T::TRANSFORM, key);
        if uniques.last().is_none_or(|&last| !same(last, word)) {
            uniques.push(word);
        }
        codes[at as usize] = uniques.len() as u32 - 1;
    }
    (uniques, codes)
}

/// The sorted distinct values of `array` and the index into them of every element. Floats treat
/// all NaNs as one value and `-0.0` and `+0.0` as one (the first in sorted order, `-0.0`).
pub(crate) fn try_factorize<T: SortKey>(array: &Array<T>) -> Option<(Array<T>, Array<u32>)> {
    let (ty, uniques, codes) = with_words(array, max_sort_elems(array.context()), |words, ty| {
        (ty != ElemTy::Bool).then(|| {
            let (uniques, codes) = factorized::<T>(words, ty);
            (ty, uniques, codes)
        })
    })?;
    let ctx = array.context();
    let count = uniques.len();
    let uniques = Array::from_storage(ctx, Shape::from(count), store_words(ctx, count, ty, &uniques)?);
    let codes = Array::from_storage(ctx, array.shape(), store_words(ctx, codes.len(), ElemTy::U32, &codes)?);
    Some((uniques, codes))
}

/// `target[indices[i]] = values[i]` in place on a host-resident target; `false` (nothing written)
/// if any part is not on the host.
pub(crate) fn try_put<T: ScalarType>(target: &Array<T>, indices: &Array<u32>, values: &Rhs<'_, T>) -> bool {
    put(target, indices, values).is_some()
}

fn put<T: ScalarType>(target: &Array<T>, indices: &Array<u32>, values: &Rhs<'_, T>) -> Option<()> {
    let ctx = target.context();
    let ty = ElemTy::try_of::<T>()?;
    if !host_ok(ctx) || !matches!(ty, ElemTy::F32 | ElemTy::U32 | ElemTy::I32) || !ctx.same_as(indices.context()) {
        return None;
    }
    let storage = target.storage_if_valid()?;
    if storage.segments() != 1 || storage.is_alias() || storage.layout() != ElemLayout::plain(4) || storage.with_host_bytes(|_| ()).is_none() {
        return None;
    }
    let (index_words, _) = array_words(indices, max_sort_elems(ctx))?;
    let value = match values {
        Rhs::Scalar(v) => Opnd::Scalar(Scalar::of(*v).ok()?.bits as u32),
        Rhs::Array(other) => {
            if !ctx.same_as(other.context()) || other.shape() != indices.shape() {
                return None;
            }
            Opnd::Arr(array_words(other, max_sort_elems(ctx))?.0)
        }
    };
    // What was recorded against the old contents runs before the write.
    storage.readers.flush();
    ctx.jit().note_write();
    let len = storage.len();
    storage.with_host_bytes_mut(|bytes| {
        for (i, &at) in index_words.iter().enumerate() {
            let at = at as usize;
            if at < len {
                bytes[4 * at..4 * at + 4].copy_from_slice(&value.at(i).to_ne_bytes());
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The radix passes leave equal keys in index order, whatever digits the keys share: the order of a stable sort by key.
    #[test]
    fn radix_sort_is_the_stable_sort_by_key() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for (n, spread) in [(5000usize, u32::MAX), (5000, 40), (20_000, 1 << 11), (20_000, 1 << 22), (RADIX_MIN, 3), (4096, 1)] {
            let keys: Vec<u32> = (0..n).map(|_| next() % spread.max(1)).map(|k| if spread == u32::MAX { k.rotate_left(7) ^ 0x8000_0001 } else { k }).collect();
            let mut want: Vec<(u32, u32)> = keys.iter().enumerate().map(|(i, &k)| (k, i as u32)).collect();
            want.sort_by_key(|p| p.0);
            let mut packed: Vec<u64> = keys.iter().enumerate().map(|(i, &k)| (u64::from(k) << 32) | i as u64).collect();
            radix_sort(&mut packed);
            assert_eq!(packed.iter().map(|&p| unpack(p, false)).collect::<Vec<_>>(), want, "n {n}, spread {spread}");
        }
    }
}
