//! Host evaluation of sort, argsort, factorize and put.

use std::sync::Arc;

use crate::array::{Array, Storage};
use crate::gpu_type::{ElemLayout, ScalarType};
use crate::jit::{ElemTy, Scalar};
use crate::ops::Rhs;
use crate::shape::Shape;
use crate::sort::{KeyTransform, SortKey};

use super::{host_ok, MAX_SORT_ELEMS, store_words};
use super::eval::Opnd;
use super::reduce::array_words;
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

/// The stable sort of the elements of `array`: (key, flat index) in order.
fn sorted_keys<T: SortKey>(array: &Array<T>, descending: bool) -> Option<(Vec<(u32, u32)>, ElemTy)> {
    let (words, ty) = array_words(array, MAX_SORT_ELEMS)?;
    if ty == ElemTy::Bool {
        return None;
    }
    let mut pairs: Vec<(u32, u32)> = words.iter().enumerate().map(|(i, &w)| (key_in(T::TRANSFORM, w), i as u32)).collect();
    if descending {
        pairs.sort_by_key(|a| std::cmp::Reverse(a.0));
    } else {
        pairs.sort_by_key(|p| p.0);
    }
    Some((pairs, ty))
}

pub(crate) fn try_sort<T: SortKey>(array: &Array<T>, descending: bool) -> Option<Array<T>> {
    let (pairs, ty) = sorted_keys(array, descending)?;
    let ctx = array.context();
    let out: Vec<u32> = pairs.iter().map(|p| key_out(T::TRANSFORM, p.0)).collect();
    Some(Array::from_storage(ctx, array.shape(), store_words(ctx, out.len(), ty, &out)?))
}

pub(crate) fn try_argsort<T: SortKey>(array: &Array<T>, descending: bool) -> Option<Arc<Storage>> {
    let (pairs, _) = sorted_keys(array, descending)?;
    let out: Vec<u32> = pairs.iter().map(|p| p.1).collect();
    store_words(array.context(), out.len(), ElemTy::U32, &out)
}

pub(crate) fn try_sort_with_indices<T: SortKey>(array: &Array<T>) -> Option<(Array<T>, Array<u32>)> {
    let (pairs, ty) = sorted_keys(array, false)?;
    let ctx = array.context();
    let keys: Vec<u32> = pairs.iter().map(|p| key_out(T::TRANSFORM, p.0)).collect();
    let perm: Vec<u32> = pairs.iter().map(|p| p.1).collect();
    let keys = Array::from_storage(ctx, array.shape(), store_words(ctx, keys.len(), ty, &keys)?);
    let perm = Array::from_storage(ctx, array.shape(), store_words(ctx, perm.len(), ElemTy::U32, &perm)?);
    Some((keys, perm))
}

/// The sorted distinct values of `array` and the index into them of every element. Floats treat
/// all NaNs as one value and `-0.0` and `+0.0` as one (the first in sorted order, `-0.0`).
pub(crate) fn try_factorize<T: SortKey>(array: &Array<T>) -> Option<(Array<T>, Array<u32>)> {
    let (words, ty) = array_words(array, MAX_SORT_ELEMS)?;
    if ty == ElemTy::Bool {
        return None;
    }
    let ctx = array.context();
    let n = words.len();
    if ty != ElemTy::F32 && n > 0 {
        let mut min_k = u32::MAX;
        let mut max_k = 0u32;
        for &w in words.iter() {
            let k = key_in(T::TRANSFORM, w);
            min_k = min_k.min(k);
            max_k = max_k.max(k);
        }
        let span = (max_k - min_k) as usize;
        if span < 4096 {
            let mut bits = [0u64; 64];
            for &w in words.iter() {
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
            let codes: Vec<u32> = words.iter().map(|&w| rank[(key_in(T::TRANSFORM, w) - min_k) as usize]).collect();
            let count = uniques.len();
            let uniques = Array::from_storage(ctx, Shape::from(count), store_words(ctx, count, ty, &uniques)?);
            let codes = Array::from_storage(ctx, array.shape(), store_words(ctx, n, ElemTy::U32, &codes)?);
            return Some((uniques, codes));
        }
    }
    let (pairs, _) = sorted_keys(array, false)?;
    let same = |a: u32, b: u32| if ty == ElemTy::F32 { (f(a).is_nan() && f(b).is_nan()) || f(a) == f(b) } else { a == b };
    let mut uniques: Vec<u32> = Vec::new();
    let mut codes = vec![0u32; n];
    for &(key, at) in &pairs {
        let word = key_out(T::TRANSFORM, key);
        if uniques.last().is_none_or(|&last| !same(last, word)) {
            uniques.push(word);
        }
        codes[at as usize] = uniques.len() as u32 - 1;
    }
    let count = uniques.len();
    let uniques = Array::from_storage(ctx, Shape::from(count), store_words(ctx, count, ty, &uniques)?);
    let codes = Array::from_storage(ctx, array.shape(), store_words(ctx, n, ElemTy::U32, &codes)?);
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
    let (index_words, _) = array_words(indices, MAX_SORT_ELEMS)?;
    let value = match values {
        Rhs::Scalar(v) => Opnd::Scalar(Scalar::of(*v).ok()?.bits as u32),
        Rhs::Array(other) => {
            if !ctx.same_as(other.context()) || other.shape() != indices.shape() {
                return None;
            }
            Opnd::Arr(array_words(other, MAX_SORT_ELEMS)?.0)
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
