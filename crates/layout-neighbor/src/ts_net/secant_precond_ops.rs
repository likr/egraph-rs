//! 2-RHS secant-Laplacian matrix-vector multiply, bounded-spectrum Chebyshev
//! preconditioner, and Jacobi-PCG solver.

use egraph_neighborhood::SparseProbabilities;

use super::arn_state::LaplacianMajorizerScratch;
use super::edge_shard::TwoHopShardOrdering;
use super::secant_precond::{bounded_chebyshev_norm_factor, det_sum_indexed_f64_seq};
use super::secant_precond_assemble::spmv_backing_2rhs;
use super::secant_vtile::SecantVTileCache;
use super::space::TsNetAffinityBacking;

/// Fused 2-RHS sparse matrix-vector multiply for $A = L_A^+ + \operatorname{diag}(\mu)$
/// over CSR `probs` where `diag_tot[i] = diag_lap[i] + damp_diag[i]`.
#[allow(clippy::too_many_arguments)]
pub fn spmv_secant_laplacian_2rhs(
    probs: &SparseProbabilities,
    edge_w_lap: &[f64],
    diag_tot: &[f64],
    vx: &[f64],
    vy: &[f64],
    out_x: &mut [f64],
    out_y: &mut [f64],
) {
    let n = probs.num_nodes();
    let indptr = probs.indptr();
    let indices = probs.indices();
    for i in 0..n {
        let mut ax = diag_tot[i] * vx[i];
        let mut ay = diag_tot[i] * vy[i];
        let start = indptr[i] as usize;
        let end = indptr[i + 1] as usize;
        for pos in start..end {
            let j = indices[pos] as usize;
            let w = edge_w_lap[pos];
            ax -= w * vx[j];
            ay -= w * vy[j];
        }
        out_x[i] = ax;
        out_y[i] = ay;
    }
}

/// Applies the zero-reduction, strictly SPD, bounded-spectrum 3-term Chebyshev preconditioner
/// $u = P_k^{\mathrm{norm}}(A) b$ to 2 right-hand sides $(b_x, b_y)$ in place inside `scratch`.
///
/// Because $D^{-1/2}(L_A^+ + D_\mu)D^{-1/2}$ has spectrum strictly inside $(0, 2]$ for every
/// undirected graph, no Gershgorin bound or inner-product reduction is required.
#[allow(clippy::too_many_arguments)]
pub fn apply_bounded_chebyshev_2rhs<'a>(
    probs: &SparseProbabilities,
    edge_w_lap: &[f64],
    diag_lap: &[f64],
    damp_diag: &[f64],
    bx: &[f64],
    by: &[f64],
    k_cheb: usize,
    lambda0: f64,
    scratch: &'a mut LaplacianMajorizerScratch,
) -> (&'a [f64], &'a [f64]) {
    let n = probs.num_nodes();
    scratch.ensure_len(n, edge_w_lap.len());
    apply_bounded_chebyshev_with_spmv(
        n,
        diag_lap,
        damp_diag,
        bx,
        by,
        k_cheb,
        lambda0,
        scratch,
        |vtile_cache, diag_tot, vx, vy, out_x, out_y| {
            let _ = vtile_cache;
            spmv_secant_laplacian_2rhs(probs, edge_w_lap, diag_tot, vx, vy, out_x, out_y);
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_bounded_chebyshev_backing_2rhs<'a>(
    n: usize,
    backing: &TsNetAffinityBacking,
    active_w2: f64,
    active_use_coarse: bool,
    twohop_shard: Option<(usize, TwoHopShardOrdering, usize)>,
    edge_w_lap_1hop: &[f64],
    edge_w_lap_2hop: &[f64],
    edge_w_lap_bridge: &[f64],
    diag_lap: &[f64],
    damp_diag: &[f64],
    bx: &[f64],
    by: &[f64],
    k_cheb: usize,
    lambda0: f64,
    scratch: &'a mut LaplacianMajorizerScratch,
) -> (&'a [f64], &'a [f64]) {
    scratch.ensure_len_spmv_work(n);
    apply_bounded_chebyshev_with_spmv(
        n,
        diag_lap,
        damp_diag,
        bx,
        by,
        k_cheb,
        lambda0,
        scratch,
        |vtile_cache, diag_tot, vx, vy, out_x, out_y| {
            spmv_backing_2rhs(
                n,
                backing,
                active_w2,
                active_use_coarse,
                twohop_shard,
                vtile_cache,
                edge_w_lap_1hop,
                edge_w_lap_2hop,
                edge_w_lap_bridge,
                diag_tot,
                vx,
                vy,
                out_x,
                out_y,
            );
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_bounded_chebyshev_with_spmv<'a, F>(
    n: usize,
    diag_lap: &[f64],
    damp_diag: &[f64],
    bx: &[f64],
    by: &[f64],
    k_cheb: usize,
    lambda0: f64,
    scratch: &'a mut LaplacianMajorizerScratch,
    mut spmv: F,
) -> (&'a [f64], &'a [f64])
where
    F: FnMut(&mut Option<SecantVTileCache>, &[f64], &[f64], &[f64], &mut [f64], &mut [f64]),
{
    for i in 0..n {
        let dt = diag_lap[i] + damp_diag[i];
        scratch.diag_tot[i] = dt;
        scratch.inv_d[i] = 1.0 / dt.max(1e-30);
        scratch.ux[i] = 0.0;
        scratch.uy[i] = 0.0;
        scratch.rx[i] = bx[i];
        scratch.ry[i] = by[i];
        scratch.px[i] = 0.0;
        scratch.py[i] = 0.0;
    }
    if n == 0 || k_cheb == 0 {
        return (&scratch.ux[..n], &scratch.uy[..n]);
    }

    let l_lo = lambda0.clamp(1e-3, 0.5);
    let d_c = 0.5 * (2.0 + l_lo);
    let c_c = 0.5 * (2.0 - l_lo);
    let sigma = d_c / c_c;
    let norm_factor = bounded_chebyshev_norm_factor(k_cheb, lambda0);

    let mut vtile_cache = scratch.vtile_cache.take();
    let mut rho_prev = 0.0_f64;
    for it in 0..k_cheb {
        if it == 0 {
            let rho = 1.0 / sigma;
            let inv_dc = 1.0 / d_c;
            for i in 0..n {
                let pxi = inv_dc * (scratch.rx[i] * scratch.inv_d[i]);
                let pyi = inv_dc * (scratch.ry[i] * scratch.inv_d[i]);
                scratch.px[i] = pxi;
                scratch.py[i] = pyi;
                scratch.ux[i] += pxi;
                scratch.uy[i] += pyi;
            }
            rho_prev = rho;
        } else {
            let rho = if it == 1 {
                1.0 / (2.0 * sigma - 1.0 / sigma)
            } else {
                1.0 / (2.0 * sigma - rho_prev)
            };
            let beta = rho * rho_prev;
            let alpha = 2.0 * rho / c_c;
            for i in 0..n {
                let pxi = alpha * (scratch.rx[i] * scratch.inv_d[i]) + beta * scratch.px[i];
                let pyi = alpha * (scratch.ry[i] * scratch.inv_d[i]) + beta * scratch.py[i];
                scratch.px[i] = pxi;
                scratch.py[i] = pyi;
                scratch.ux[i] += pxi;
                scratch.uy[i] += pyi;
            }
            rho_prev = rho;
        }
        if it + 1 < k_cheb {
            spmv(
                &mut vtile_cache,
                &scratch.diag_tot,
                &scratch.ux,
                &scratch.uy,
                &mut scratch.apx,
                &mut scratch.apy,
            );
            for i in 0..n {
                scratch.rx[i] = bx[i] - scratch.apx[i];
                scratch.ry[i] = by[i] - scratch.apy[i];
            }
        }
    }
    scratch.vtile_cache = vtile_cache;

    for i in 0..n {
        scratch.ux[i] *= norm_factor;
        scratch.uy[i] *= norm_factor;
    }
    (&scratch.ux[..n], &scratch.uy[..n])
}

/// Fused 2-RHS Jacobi-Preconditioned Conjugate Gradient solving
/// $(L_A^+ + \operatorname{diag}(\mu)) u = b$ from $u^{(0)} = 0$ for `k_cg` iterations.
#[allow(clippy::too_many_arguments)]
pub fn solve_lap_pcg_2rhs<'a>(
    probs: &SparseProbabilities,
    edge_w_lap: &[f64],
    diag_lap: &[f64],
    damp_diag: &[f64],
    bx: &[f64],
    by: &[f64],
    k_cg: usize,
    scratch: &'a mut LaplacianMajorizerScratch,
) -> (&'a [f64], &'a [f64]) {
    let n = probs.num_nodes();
    scratch.ensure_len(n, edge_w_lap.len());
    solve_lap_pcg_with_spmv(
        n,
        diag_lap,
        damp_diag,
        bx,
        by,
        k_cg,
        scratch,
        |vtile_cache, diag_tot, vx, vy, out_x, out_y| {
            let _ = vtile_cache;
            spmv_secant_laplacian_2rhs(probs, edge_w_lap, diag_tot, vx, vy, out_x, out_y);
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_lap_pcg_backing_2rhs<'a>(
    n: usize,
    backing: &TsNetAffinityBacking,
    active_w2: f64,
    active_use_coarse: bool,
    twohop_shard: Option<(usize, TwoHopShardOrdering, usize)>,
    edge_w_lap_1hop: &[f64],
    edge_w_lap_2hop: &[f64],
    edge_w_lap_bridge: &[f64],
    diag_lap: &[f64],
    damp_diag: &[f64],
    bx: &[f64],
    by: &[f64],
    k_cg: usize,
    scratch: &'a mut LaplacianMajorizerScratch,
) -> (&'a [f64], &'a [f64]) {
    scratch.ensure_len_spmv_work(n);
    solve_lap_pcg_with_spmv(
        n,
        diag_lap,
        damp_diag,
        bx,
        by,
        k_cg,
        scratch,
        |vtile_cache, diag_tot, vx, vy, out_x, out_y| {
            spmv_backing_2rhs(
                n,
                backing,
                active_w2,
                active_use_coarse,
                twohop_shard,
                vtile_cache,
                edge_w_lap_1hop,
                edge_w_lap_2hop,
                edge_w_lap_bridge,
                diag_tot,
                vx,
                vy,
                out_x,
                out_y,
            );
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_lap_pcg_with_spmv<'a, F>(
    n: usize,
    diag_lap: &[f64],
    damp_diag: &[f64],
    bx: &[f64],
    by: &[f64],
    k_cg: usize,
    scratch: &'a mut LaplacianMajorizerScratch,
    mut spmv: F,
) -> (&'a [f64], &'a [f64])
where
    F: FnMut(&mut Option<SecantVTileCache>, &[f64], &[f64], &[f64], &mut [f64], &mut [f64]),
{
    for i in 0..n {
        let dt = diag_lap[i] + damp_diag[i];
        let inv_d = 1.0 / dt.max(1e-30);
        scratch.diag_tot[i] = dt;
        scratch.inv_d[i] = inv_d;
        scratch.ux[i] = 0.0;
        scratch.uy[i] = 0.0;
        scratch.rx[i] = bx[i];
        scratch.ry[i] = by[i];
        let zxi = bx[i] * inv_d;
        let zyi = by[i] * inv_d;
        scratch.zx[i] = zxi;
        scratch.zy[i] = zyi;
        scratch.px[i] = zxi;
        scratch.py[i] = zyi;
    }
    if n == 0 || k_cg == 0 {
        return (&scratch.ux[..n], &scratch.uy[..n]);
    }

    let mut vtile_cache = scratch.vtile_cache.take();
    let mut rz_x = det_sum_indexed_f64_seq(n, |i| scratch.rx[i] * scratch.zx[i]);
    let mut rz_y = det_sum_indexed_f64_seq(n, |i| scratch.ry[i] * scratch.zy[i]);

    for it in 0..k_cg {
        spmv(
            &mut vtile_cache,
            &scratch.diag_tot,
            &scratch.px,
            &scratch.py,
            &mut scratch.apx,
            &mut scratch.apy,
        );
        let pap_x = det_sum_indexed_f64_seq(n, |i| scratch.px[i] * scratch.apx[i]);
        let pap_y = det_sum_indexed_f64_seq(n, |i| scratch.py[i] * scratch.apy[i]);
        if pap_x > 1e-30 && rz_x > 1e-30 {
            let al_x = rz_x / pap_x;
            for i in 0..n {
                scratch.ux[i] += al_x * scratch.px[i];
                scratch.rx[i] -= al_x * scratch.apx[i];
            }
        }
        if pap_y > 1e-30 && rz_y > 1e-30 {
            let al_y = rz_y / pap_y;
            for i in 0..n {
                scratch.uy[i] += al_y * scratch.py[i];
                scratch.ry[i] -= al_y * scratch.apy[i];
            }
        }
        if it + 1 >= k_cg {
            break;
        }
        for i in 0..n {
            scratch.zx[i] = scratch.rx[i] * scratch.inv_d[i];
            scratch.zy[i] = scratch.ry[i] * scratch.inv_d[i];
        }
        let rz_x_new = det_sum_indexed_f64_seq(n, |i| scratch.rx[i] * scratch.zx[i]);
        let rz_y_new = det_sum_indexed_f64_seq(n, |i| scratch.ry[i] * scratch.zy[i]);
        if rz_x > 1e-30 {
            let beta_x = rz_x_new / rz_x;
            for i in 0..n {
                scratch.px[i] = scratch.zx[i] + beta_x * scratch.px[i];
            }
            rz_x = rz_x_new;
        } else {
            scratch.px[..n].fill(0.0);
            rz_x = 0.0;
        }
        if rz_y > 1e-30 {
            let beta_y = rz_y_new / rz_y;
            for i in 0..n {
                scratch.py[i] = scratch.zy[i] + beta_y * scratch.py[i];
            }
            rz_y = rz_y_new;
        } else {
            scratch.py[..n].fill(0.0);
            rz_y = 0.0;
        }
    }
    scratch.vtile_cache = vtile_cache;
    (&scratch.ux[..n], &scratch.uy[..n])
}
