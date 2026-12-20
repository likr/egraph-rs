//! Asymmetric full-cluster $k$-NN-preserving radius polytope solved via monotone coordinate
//! ascent (`MCA`) with an augmented bounding-box/upper-bound 2D KD-tree.

use std::f64::consts::PI;

use egraph_core::CoreResult;

use super::adaptive::GOLDEN_ANGLE;
use super::aug_kdtree::AugmentedKdTree2d;
use super::clearance::ClearanceIndex;
use super::config::ClusterPlacementPolicy;

const EXACT_VOGEL_CACHE_MAX: usize = 256;
const MCA_MAX_SWEEPS: usize = 64;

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

/// Computes asymmetric full-cluster $k$-NN-preserving radii via monotone coordinate ascent
/// seeded from the heterogeneous symmetric safe floor, guaranteeing `kNN_intrusion == 0`.
#[allow(clippy::too_many_arguments)]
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
            multi_ids.push(c);
            multi_cx.push(clearance.cent_x_at(c));
            multi_cy.push(clearance.cent_y_at(c));
            kappas.push(gc.kappa_full);
            betas.push(gc.beta);
            r_need.push(tau / gc.eta);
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
        let rb = r_need[i].min(r_cap).min(ub_1).max(0.0);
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
            let mut deg = vec![0usize; mc];
            for &(u, v, _) in &edges {
                deg[u as usize] += 1;
                deg[v as usize] += 1;
            }
            let mut ptr = vec![0usize; mc + 1];
            for i in 0..mc {
                ptr[i + 1] = ptr[i] + deg[i];
            }
            let total = ptr[mc];
            let mut cur = ptr[..mc].to_vec();
            let mut adj_nbr = vec![0u32; total];
            let mut adj_dt = vec![0.0_f64; total];
            for &(u, v, dt) in &edges {
                let ui = u as usize;
                let vi = v as usize;
                let pu = cur[ui];
                adj_nbr[pu] = v;
                adj_dt[pu] = dt;
                cur[ui] = pu + 1;
                let pv = cur[vi];
                adj_nbr[pv] = u;
                adj_dt[pv] = dt;
                cur[vi] = pv + 1;
            }

            let mut order: Vec<usize> = (0..mc).filter(|&i| !locked[i]).collect();
            order
                .sort_unstable_by(|&a, &b| (rho_bar[b] - rho[b]).total_cmp(&(rho_bar[a] - rho[a])));

            let tol = 1e-14 * r_cap.max(1e-12);
            for _ in 0..MCA_MAX_SWEEPS {
                let mut max_delta = 0.0_f64;
                for &i in &order {
                    let mut ub = rho_bar[i];
                    let ki = kappas[i];
                    let bi = betas[i];
                    for p in ptr[i]..ptr[i + 1] {
                        let j = adj_nbr[p] as usize;
                        let dt = adj_dt[p];
                        let u1 = (dt - betas[j] * rho[j]) / ki;
                        let u2 = (dt - kappas[j] * rho[j]) / bi;
                        ub = ub.min(u1).min(u2);
                    }
                    if ub > rho[i] {
                        let delta = ub - rho[i];
                        rho[i] = ub;
                        if delta > max_delta {
                            max_delta = delta;
                        }
                    }
                }
                if max_delta <= tol {
                    break;
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_direct_keeps_general_unit_circle_kappa_and_beta() {
        let mut cache = vec![None; EXACT_VOGEL_CACHE_MAX + 1];
        let gc = geom_for_cluster(
            ClusterPlacementPolicy::RingDirectExternalAngle,
            3,
            true,
            &mut cache,
        );
        assert_eq!(gc.beta, 1.0);
        assert_eq!(gc.kappa_full, 3.0);
        let ring = geom_for_cluster(
            ClusterPlacementPolicy::RingExternalAngleSorted,
            3,
            true,
            &mut cache,
        );
        assert!((ring.kappa_full - (1.0 + 3.0_f64.sqrt())).abs() < 1e-12);
        let vogel2 = geom_for_cluster(
            ClusterPlacementPolicy::VogelExternalAngleSorted,
            2,
            true,
            &mut cache,
        );
        assert!((vogel2.beta - (0.75_f64).sqrt()).abs() < 1e-12);
        assert!((vogel2.kappa_full - 2.146_096).abs() < 1e-5);
    }

    #[test]
    fn augmented_kdtree_matches_brute_force_active_edges() {
        let m = 120usize;
        let mut cx = Vec::with_capacity(m);
        let mut cy = Vec::with_capacity(m);
        let mut bk = Vec::with_capacity(m);
        let mut kp = Vec::with_capacity(m);
        let mut locked = Vec::with_capacity(m);
        let mut s = 0x1234_5678_9abc_def0_u64;
        let mut next = || {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) as f64) / (u64::MAX as f64)
        };
        for i in 0..m {
            cx.push(next() * 2.0);
            cy.push(next() * 2.0);
            let rb = if i % 5 == 0 {
                0.35 * next()
            } else {
                0.04 * next()
            };
            let b = 0.85 + 0.15 * next();
            let k = 2.1 + 0.9 * next();
            bk.push(b * rb);
            kp.push(k * rb);
            locked.push(i % 3 == 0);
        }
        let factor = 0.999_f64;
        let mut tree = AugmentedKdTree2d::build(&cx, &cy);
        tree.update_subtree_bounds(&bk, &kp);
        let mut stack = Vec::new();
        let mut kd_edges = Vec::new();
        for i in 0..m {
            tree.collect_active_edges(
                i,
                [cx[i], cy[i]],
                kp[i],
                bk[i],
                locked[i],
                factor,
                &bk,
                &kp,
                &locked,
                &mut stack,
                &mut kd_edges,
            );
        }
        let mut bf_edges = Vec::new();
        for i in 0..m {
            for j in (i + 1)..m {
                if locked[i] && locked[j] {
                    continue;
                }
                let d_tilde = factor * (cx[i] - cx[j]).hypot(cy[i] - cy[j]);
                if (kp[i] + bk[j]).max(bk[i] + kp[j]) > d_tilde {
                    bf_edges.push((i as u32, j as u32, d_tilde));
                }
            }
        }
        kd_edges.sort_unstable_by_key(|&(u, v, _)| (u, v));
        bf_edges.sort_unstable_by_key(|&(u, v, _)| (u, v));
        assert_eq!(kd_edges.len(), bf_edges.len());
        for (a, b) in kd_edges.iter().zip(bf_edges.iter()) {
            assert_eq!((a.0, a.1), (b.0, b.1));
            assert!((a.2 - b.2).abs() < 1e-15);
        }
    }
}
