use std::f64::consts::PI;

use super::super::aug_kdtree::AugmentedKdTree2d;
use super::super::config::ClusterPlacementPolicy;
use super::{
    EXACT_VOGEL_CACHE_MAX, actual_ring_min_chord, compute_vogel_geom, geom_for_cluster,
    solve_nash_polytope,
};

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

#[test]
fn vogel_constant_matches_exact_minimum_chord() {
    let mut cache = vec![None; EXACT_VOGEL_CACHE_MAX + 1];
    let gc = compute_vogel_geom(EXACT_VOGEL_CACHE_MAX, &mut cache);
    let c_vogel = gc.eta * (EXACT_VOGEL_CACHE_MAX as f64).sqrt();
    assert!(
        c_vogel > 1.546 && c_vogel < 1.5465,
        "unexpected Vogel constant {c_vogel}"
    );
}

#[test]
fn actual_ring_min_chord_detects_nonuniform_narrow_gap() {
    let eta_uniform = 2.0 * (PI / 4.0).sin();
    let eta_actual = actual_ring_min_chord(&[0.0, 0.02, 1.6, 3.8]);
    assert!(eta_actual < 0.021 && eta_actual < 0.02 * eta_uniform);
    assert_eq!(actual_ring_min_chord(&[1.0, 1.0]), 0.0);
}

#[test]
fn nash_polytope_is_order_independent_and_prevents_chain_starvation() {
    // 3-cluster chain: cluster 1 bridges clusters 0 and 2 so greedy MCA starves either 1 or {0,2}.
    let rho_bar = [1.0, 1.0, 1.0];
    let kappas = [1.0, 1.0, 1.0];
    let betas = [1.0, 1.0, 1.0];
    let edges = [(0u32, 1u32, 1.0_f64), (1u32, 2u32, 1.0_f64)];
    let mut rho_fwd = [0.0; 3];
    solve_nash_polytope(
        &mut rho_bar.clone(),
        &kappas,
        &betas,
        &edges,
        1.0,
        &mut rho_fwd,
    );

    // Permuted edge list must yield the exact same optimal Nash point: (2/3, 1/3, 2/3).
    let edges_rev = [(1u32, 2u32, 1.0_f64), (0u32, 1u32, 1.0_f64)];
    let mut rho_rev = [0.0; 3];
    solve_nash_polytope(
        &mut rho_bar.clone(),
        &kappas,
        &betas,
        &edges_rev,
        1.0,
        &mut rho_rev,
    );

    assert!((rho_fwd[0] - 2.0 / 3.0).abs() < 1e-10);
    assert!((rho_fwd[1] - 1.0 / 3.0).abs() < 1e-10);
    assert!((rho_fwd[2] - 2.0 / 3.0).abs() < 1e-10);
    for i in 0..3 {
        assert!((rho_fwd[i] - rho_rev[i]).abs() < 1e-12);
    }
}
