//! Asymmetric full-cluster $k$-NN-preserving radius polytope solved via monotone coordinate
//! ascent (`MCA`) with an augmented bounding-box/upper-bound 2D KD-tree.

mod nash;
#[cfg(test)]
mod tests;

use std::f64::consts::{PI, TAU};

use egraph_core::CoreResult;

use super::adaptive::GOLDEN_ANGLE;
use super::aug_kdtree::AugmentedKdTree2d;
use super::clearance::ClearanceIndex;
use super::config::ClusterPlacementPolicy;
use nash::solve_nash_polytope;

const EXACT_VOGEL_CACHE_MAX: usize = 256;

/// Computes the exact minimum unit-circle chord distance `eta_actual = 2 * sin(min_gap / 2)`
/// across angles in `[0, TAU)`. Returns `0.0` if fewer than 2 finite angles exist or if any two
/// angles coincide.
pub(super) fn actual_ring_min_chord(angles: &[f64]) -> f64 {
    let m = angles.len();
    if m < 2 || angles.iter().any(|a| !a.is_finite()) {
        return 0.0;
    }
    let mut sorted: Vec<f64> = angles.iter().map(|a| a.rem_euclid(TAU)).collect();
    sorted.sort_unstable_by(f64::total_cmp);
    let mut min_gap = (sorted[0] + TAU) - sorted[m - 1];
    for pair in sorted.windows(2) {
        min_gap = min_gap.min(pair[1] - pair[0]);
    }
    if min_gap <= 0.0 {
        0.0
    } else if min_gap <= PI {
        2.0 * (0.5 * min_gap).sin()
    } else {
        2.0
    }
}

#[derive(Clone, Copy)]
struct GeomConst {
    eta: f64,
    beta: f64,
    kappa_full: f64,
}

fn compute_vogel_geom(m: usize, cached: &mut [Option<GeomConst>]) -> GeomConst {
    if m <= EXACT_VOGEL_CACHE_MAX {
        if let Some(gc) = cached[m] {
            return gc;
        }
        let inv_m = 1.0 / (m as f64);
        let mut px = Vec::with_capacity(m);
        let mut py = Vec::with_capacity(m);
        let mut beta = 0.0_f64;
        for s in 0..m {
            let th = (s as f64) * GOLDEN_ANGLE;
            let r = (((s as f64) + 0.5) * inv_m).sqrt();
            if r > beta {
                beta = r;
            }
            px.push(r * th.cos());
            py.push(r * th.sin());
        }
        let mut eta = f64::INFINITY;
        let mut alpha = 0.0_f64;
        for i in 0..m {
            for j in (i + 1)..m {
                let d = (px[i] - px[j]).hypot(py[i] - py[j]);
                if d < eta {
                    eta = d;
                }
                if d > alpha {
                    alpha = d;
                }
            }
        }
        let gc = GeomConst {
            eta,
            beta,
            kappa_full: alpha + beta,
        };
        cached[m] = Some(gc);
        gc
    } else {
        let beta = (1.0 - 0.5 / (m as f64)).sqrt();
        GeomConst {
            eta: 1.546 / (m as f64).sqrt(),
            beta,
            // Safe rotation-invariant upper bound: diameter <= 2 * beta, so kappa <= 3 * beta.
            kappa_full: 3.0 * beta,
        }
    }
}

fn geom_for_cluster(
    placement: ClusterPlacementPolicy,
    m: usize,
    geometry_tight: bool,
    vogel_cache: &mut [Option<GeomConst>],
) -> GeomConst {
    match placement {
        ClusterPlacementPolicy::RingExternalAngleSorted => {
            let eta = 2.0 * (PI / (m as f64)).sin();
            if geometry_tight {
                let alpha = 2.0 * (PI * ((m / 2) as f64) / (m as f64)).sin();
                GeomConst {
                    eta,
                    beta: 1.0,
                    kappa_full: alpha + 1.0,
                }
            } else {
                GeomConst {
                    eta,
                    beta: 1.0,
                    kappa_full: 3.0,
                }
            }
        }
        ClusterPlacementPolicy::RingDirectExternalAngle => {
            // Non-uniform external angles lie anywhere on the unit circle; keep `(1.0, 3.0)`.
            let eta = 2.0 * (PI / (m as f64)).sin();
            GeomConst {
                eta,
                beta: 1.0,
                kappa_full: 3.0,
            }
        }
        ClusterPlacementPolicy::HybridRingVogelExternalAngle { ring_max_size } => {
            let sub = if m <= ring_max_size {
                ClusterPlacementPolicy::RingExternalAngleSorted
            } else {
                ClusterPlacementPolicy::VogelExternalAngleSorted
            };
            geom_for_cluster(sub, m, geometry_tight, vogel_cache)
        }
        ClusterPlacementPolicy::VogelVertexOrder
        | ClusterPlacementPolicy::VogelExternalAngleSorted => {
            let gc = compute_vogel_geom(m, vogel_cache);
            if geometry_tight {
                gc
            } else {
                GeomConst {
                    eta: gc.eta,
                    beta: 1.0,
                    kappa_full: 3.0,
                }
            }
        }
    }
}

/// Computes asymmetric full-cluster $k$-NN-preserving radii via the strictly convex
/// Nash-product logarithmic barrier $\max_{\rho \in \mathcal{P}} \sum_i \ln \rho_i$,
/// guaranteeing uniqueness, permutation stability, and `kNN_intrusion == 0`.
#[allow(clippy::too_many_arguments, dead_code)]
pub(super) fn compute_asymmetric_polytope_radii(
    n_clusters: usize,
    offsets: &[usize],
    clearance: &mut ClearanceIndex,
    diag: f64,
    r_cap_rel: f64,
    min_pair_rel: f64,
    safety_eps: f64,
    geometry_tight: bool,
    placement_policy: ClusterPlacementPolicy,
) -> CoreResult<(Vec<f64>, usize)> {
    compute_asymmetric_polytope_radii_with_etas(
        n_clusters,
        offsets,
        clearance,
        diag,
        r_cap_rel,
        min_pair_rel,
        safety_eps,
        geometry_tight,
        placement_policy,
        None,
    )
}

/// Computes asymmetric $k$-NN-preserving radii with optional per-cluster minimum-chord `eta`
/// overrides (used by [`ClusterPlacementPolicy::RingDirectExternalAngle`] to track exact
/// non-uniform external-neighbor chords).
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_asymmetric_polytope_radii_with_etas(
    n_clusters: usize,
    offsets: &[usize],
    clearance: &mut ClearanceIndex,
    diag: f64,
    r_cap_rel: f64,
    min_pair_rel: f64,
    safety_eps: f64,
    geometry_tight: bool,
    placement_policy: ClusterPlacementPolicy,
    eta_overrides: Option<&[f64]>,
) -> CoreResult<(Vec<f64>, usize)> {
    let mut multi_ids = Vec::new();
    let mut multi_cx = Vec::new();
    let mut multi_cy = Vec::new();
    let mut kappas = Vec::new();
    let mut betas = Vec::new();
    let mut r_need = Vec::new();
    let mut vogel_cache = vec![None; EXACT_VOGEL_CACHE_MAX + 1];
    let tau = min_pair_rel * diag;

    for c in 0..n_clusters {
        let m = offsets[c + 1] - offsets[c];
        if m >= 2 {
            let gc = geom_for_cluster(placement_policy, m, geometry_tight, &mut vogel_cache);
            let eta = eta_overrides.map_or(gc.eta, |etas| etas[c]);
            multi_ids.push(c);
            multi_cx.push(clearance.cent_x_at(c));
            multi_cy.push(clearance.cent_y_at(c));
            kappas.push(gc.kappa_full);
            betas.push(gc.beta);
            r_need.push(if eta > 0.0 {
                tau / eta
            } else if tau > 0.0 {
                f64::INFINITY
            } else {
                0.0
            });
        }
    }

    let mc = multi_ids.len();
    let mut radii = vec![0.0_f64; n_clusters];
    if mc == 0 {
        return Ok((radii, 0));
    }

    let r_cap = r_cap_rel * diag;
    let factor = 1.0 - safety_eps;
    let mut max_ka = 0.0_f64;
    let mut max_bt = 0.0_f64;
    for i in 0..mc {
        max_ka = max_ka.max(kappas[i]);
        max_bt = max_bt.max(betas[i]);
    }
    let sym_denom = max_ka + max_bt;

    let mut tree = if mc >= 2 {
        Some(AugmentedKdTree2d::build(&multi_cx, &multi_cy))
    } else {
        None
    };
    let mut stack = Vec::new();
    let mut rho_bar = vec![0.0_f64; mc];
    let mut rho = vec![0.0_f64; mc];
    let mut bk = vec![0.0_f64; mc];
    let mut kp = vec![0.0_f64; mc];
    let mut locked = vec![false; mc];

    for i in 0..mc {
        let d_1 = clearance.nearest_clearance(multi_ids[i])?;
        let ub_1 = factor * d_1 / kappas[i];
        let rb = r_cap.min(ub_1).max(0.0);
        rho_bar[i] = rb;
        bk[i] = betas[i] * rb;
        kp[i] = kappas[i] * rb;
        let d_cl = if let Some(ref t) = tree {
            t.nearest_excluding_self(i as u32, [multi_cx[i], multi_cy[i]], &mut stack)
                .unwrap_or(f64::INFINITY)
        } else {
            f64::INFINITY
        };
        let rho_sym = factor * (d_1 / kappas[i]).min(d_cl / sym_denom).min(r_cap);
        let init = rho_sym.min(rb).max(0.0);
        rho[i] = init;
        locked[i] = init >= rb;
    }

    if let Some(ref mut t) = tree {
        t.update_subtree_bounds(&bk, &kp);
        let mut edges: Vec<(u32, u32, f64)> = Vec::new();
        for i in 0..mc {
            t.collect_active_edges(
                i,
                [multi_cx[i], multi_cy[i]],
                kp[i],
                bk[i],
                locked[i],
                factor,
                &bk,
                &kp,
                &locked,
                &mut stack,
                &mut edges,
            );
        }

        if !edges.is_empty() {
            solve_nash_polytope(&mut rho_bar, &kappas, &betas, &edges, r_cap, &mut rho);
        } else {
            // No pair can violate the polytope anywhere on `[0, rho_bar]`, so every cluster
            // attains its exact box upper bound without violating k-NN invariance.
            rho.copy_from_slice(&rho_bar);
        }
    }

    let mut conflicts = 0usize;
    for (i, &c) in multi_ids.iter().enumerate() {
        if rho[i] < r_need[i] {
            conflicts += 1;
        }
        radii[c] = rho[i];
    }
    Ok((radii, conflicts))
}
