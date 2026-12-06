use std::any::TypeId;

use egraph_core::{Layout2d, Scalar};

use super::space::{TsNetAffinityBacking, TsNetCore, TsNetSpaceKind, TsNetWorkspace};

#[inline]
pub(super) fn permute_slice_by_inv<T: Copy>(
    buf: &mut [T],
    scratch: &mut [T],
    inv_perm: &[u32],
    n: usize,
) {
    // SAFETY: Caller verified `buf.len() >= n`, `scratch.len() >= n`, `inv_perm.len() >= n`,
    // and `inv_perm` values `< n`.
    unsafe {
        let src = buf.as_ptr();
        let dst = scratch.as_mut_ptr();
        let inv = inv_perm.as_ptr();
        for p in 0..n {
            *dst.add(p) = *src.add(*inv.add(p) as usize);
        }
        std::ptr::copy_nonoverlapping(dst, buf.as_mut_ptr(), n);
    }
}

#[inline]
fn unpermute_slice_by_perm<T: Copy>(buf: &mut [T], scratch: &mut [T], perm: &[u32], n: usize) {
    // SAFETY: Caller verified `buf.len() >= n`, `scratch.len() >= n`, `perm.len() >= n`,
    // and `perm` values `< n`.
    unsafe {
        let src = buf.as_ptr();
        let dst = scratch.as_mut_ptr();
        let prm = perm.as_ptr();
        for orig in 0..n {
            *dst.add(orig) = *src.add(*prm.add(orig) as usize);
        }
        std::ptr::copy_nonoverlapping(dst, buf.as_mut_ptr(), n);
    }
}

pub(super) fn enter_permuted_2d<S: Scalar>(
    layout: &mut Layout2d<S>,
    core: &mut TsNetCore,
    ws: &mut TsNetWorkspace,
) -> bool {
    let n = core.num_nodes;
    let is_f64 = TypeId::of::<S>() == TypeId::of::<f64>();
    let is_f32 = TypeId::of::<S>() == TypeId::of::<f32>();
    if n < 4096
        || (!is_f64 && !is_f32)
        || !matches!(core.affinity, TsNetAffinityBacking::Factorized12Hop(_))
        || core.edge_tether.is_some()
        || core.metric_anchor.is_some()
    {
        return false;
    }
    let TsNetSpaceKind::Euclidean2d(w2d) = &mut ws.0 else {
        return false;
    };
    let Some(cache) = w2d.factorized_cache.as_mut() else {
        return false;
    };
    if cache.permuted_order {
        return false;
    }
    let use_jacobi = core.config.jacobi_precondition;
    let use_gains = core.config.adaptive_gains;
    if layout.len() < n
        || cache.perm.len() < n
        || cache.inv_perm.len() < n
        || w2d.attr_x.len() < n
        || w2d.attr_y.len() < n
        || w2d.vel_x.len() < n
        || w2d.vel_y.len() < n
        || (use_gains && (w2d.gains_x.len() < n || w2d.gains_y.len() < n))
        || (use_jacobi && core.inv_jacobi.len() < n)
    {
        return false;
    }
    let inv_perm = &cache.inv_perm;
    let (xs_mut, ys_mut) = layout.xy_mut();
    if is_f64 {
        // SAFETY: `is_f64` guarantees `[S]` has identical layout to `[f64]`.
        let xs64 = unsafe { &mut *(xs_mut as *mut [S] as *mut [f64]) };
        let ys64 = unsafe { &mut *(ys_mut as *mut [S] as *mut [f64]) };
        permute_slice_by_inv(xs64, &mut w2d.attr_x, inv_perm, n);
        permute_slice_by_inv(ys64, &mut w2d.attr_y, inv_perm, n);
    } else {
        let mut scratch32 = vec![0.0_f32; n];
        // SAFETY: `is_f32` guarantees `[S]` has identical layout to `[f32]`.
        let xs32 = unsafe { &mut *(xs_mut as *mut [S] as *mut [f32]) };
        let ys32 = unsafe { &mut *(ys_mut as *mut [S] as *mut [f32]) };
        permute_slice_by_inv(xs32, &mut scratch32, inv_perm, n);
        permute_slice_by_inv(ys32, &mut scratch32, inv_perm, n);
    }
    permute_slice_by_inv(&mut w2d.vel_x, &mut w2d.attr_x, inv_perm, n);
    permute_slice_by_inv(&mut w2d.vel_y, &mut w2d.attr_y, inv_perm, n);
    if use_gains {
        permute_slice_by_inv(&mut w2d.gains_x, &mut w2d.attr_x, inv_perm, n);
        permute_slice_by_inv(&mut w2d.gains_y, &mut w2d.attr_y, inv_perm, n);
    }
    if use_jacobi {
        permute_slice_by_inv(&mut core.inv_jacobi, &mut w2d.attr_x, inv_perm, n);
    }
    cache.permuted_order = true;
    true
}

pub(super) fn exit_permuted_2d<S: Scalar>(
    layout: &mut Layout2d<S>,
    core: &mut TsNetCore,
    ws: &mut TsNetWorkspace,
) {
    let n = core.num_nodes;
    let is_f64 = TypeId::of::<S>() == TypeId::of::<f64>();
    let is_f32 = TypeId::of::<S>() == TypeId::of::<f32>();
    if !is_f64 && !is_f32 {
        return;
    }
    let TsNetSpaceKind::Euclidean2d(w2d) = &mut ws.0 else {
        return;
    };
    let Some(cache) = w2d.factorized_cache.as_mut() else {
        return;
    };
    if !cache.permuted_order {
        return;
    }
    let perm = &cache.perm;
    let (xs_mut, ys_mut) = layout.xy_mut();
    if is_f64 {
        // SAFETY: `is_f64` guarantees `[S]` has identical layout to `[f64]`.
        let xs64 = unsafe { &mut *(xs_mut as *mut [S] as *mut [f64]) };
        let ys64 = unsafe { &mut *(ys_mut as *mut [S] as *mut [f64]) };
        unpermute_slice_by_perm(xs64, &mut w2d.attr_x, perm, n);
        unpermute_slice_by_perm(ys64, &mut w2d.attr_y, perm, n);
    } else {
        let mut scratch32 = vec![0.0_f32; n];
        // SAFETY: `is_f32` guarantees `[S]` has identical layout to `[f32]`.
        let xs32 = unsafe { &mut *(xs_mut as *mut [S] as *mut [f32]) };
        let ys32 = unsafe { &mut *(ys_mut as *mut [S] as *mut [f32]) };
        unpermute_slice_by_perm(xs32, &mut scratch32, perm, n);
        unpermute_slice_by_perm(ys32, &mut scratch32, perm, n);
    }
    unpermute_slice_by_perm(&mut w2d.vel_x, &mut w2d.attr_x, perm, n);
    unpermute_slice_by_perm(&mut w2d.vel_y, &mut w2d.attr_y, perm, n);
    if core.config.adaptive_gains {
        unpermute_slice_by_perm(&mut w2d.gains_x, &mut w2d.attr_x, perm, n);
        unpermute_slice_by_perm(&mut w2d.gains_y, &mut w2d.attr_y, perm, n);
    }
    if core.config.jacobi_precondition {
        unpermute_slice_by_perm(&mut core.inv_jacobi, &mut w2d.attr_x, perm, n);
    }
    cache.permuted_order = false;
}
