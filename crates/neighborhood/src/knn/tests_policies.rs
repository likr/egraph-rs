use std::collections::BTreeSet;

use egraph_core::{CoreError, Graph};

use super::capped_2hop_policies::{ExactFirstProbePolicy, TwoHopEarlyStopPolicy};
use super::capped_2hop_ra::extract_uncapped_1hop_2hop_pairs_ra;
use super::capped_2hop_rw::{
    extract_sparse_1hop_2hop_pairs_random_walk,
    extract_sparse_1hop_2hop_pairs_random_walk_weighted_with_policies,
    extract_sparse_1hop_2hop_pairs_random_walk_with_policies,
};
use super::{
    TwoHopSamplingMode, extract_sparse_1hop_2hop_pairs, extract_sparse_1hop_2hop_pairs_with_mode,
    extract_sparse_1hop_2hop_pairs_with_policies,
};

fn build_clique_probe_counterexample(m: usize, c: usize) -> Graph<()> {
    // Vertex 0 connects to clique W={1..=m}.
    // Vertices V_c={m+1..=m+c} connect to W except v_1 omits w_m.
    // Vertex v_{c+1}=m+c+1 connects only to w_m.
    // Thus deg(u)=m, max_deg(w)=m+c (pigeonhole does not trigger), |H2(u)|=c+1.
    let n = 1 + m + c + 1;
    let mut edges = Vec::new();
    for w in 1..=m {
        edges.push((0u32, w as u32));
    }
    for i in 1..=m {
        for j in (i + 1)..=m {
            edges.push((i as u32, j as u32));
        }
    }
    for w in 1..=m {
        for k in 0..c {
            if w == m && k == 0 {
                continue;
            }
            edges.push((w as u32, (m + 1 + k) as u32));
        }
    }
    edges.push((m as u32, (m + c + 1) as u32));
    Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap()
}

fn build_subdivided_star(arms: usize) -> Graph<()> {
    // Root 0 connects to bridge nodes 1..=arms, each leading to a unique leaf arms+1..=2*arms.
    // For root 0: pot = arms, |U_0| = arms, actual CSR scan count = pot + |U_0| = 2 * arms.
    let n = 1 + 2 * arms;
    let mut edges = Vec::with_capacity(2 * arms);
    for a in 1..=arms {
        edges.push((0u32, a as u32));
        edges.push((a as u32, (arms + a) as u32));
    }
    Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap()
}

#[test]
fn policy_validation_and_mode_compatibility_fail_fast() {
    assert!(matches!(
        ExactFirstProbePolicy::PotentialGated { kappa: 0 }.validate(),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(
        ExactFirstProbePolicy::PotentialGated { kappa: 1 }
            .validate()
            .is_ok()
    );

    assert!(matches!(
        TwoHopEarlyStopPolicy::ConsecutiveRepeatMiss {
            epsilon: 0.0,
            delta: 0.05
        }
        .validate(),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        TwoHopEarlyStopPolicy::ConsecutiveRepeatMiss {
            epsilon: 0.05,
            delta: 1.0
        }
        .validate(),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        TwoHopEarlyStopPolicy::ConsecutiveRepeatMiss {
            epsilon: f64::NAN,
            delta: 0.05
        }
        .validate(),
        Err(CoreError::NonFiniteValue { .. })
    ));

    let stop = TwoHopEarlyStopPolicy::ConsecutiveRepeatMiss {
        epsilon: 0.05,
        delta: 0.05,
    };
    assert_eq!(stop.repeat_miss_limit(256), Some(167));
    assert_eq!(TwoHopEarlyStopPolicy::None.repeat_miss_limit(256), None);

    let g = build_subdivided_star(6);
    assert!(matches!(
        extract_sparse_1hop_2hop_pairs_with_policies(
            &g,
            4,
            TwoHopSamplingMode::DegreeOrderedHubSuppressed,
            None,
            ExactFirstProbePolicy::PotentialGated { kappa: 4 },
            TwoHopEarlyStopPolicy::None,
            42,
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        extract_sparse_1hop_2hop_pairs_with_policies(
            &g,
            4,
            TwoHopSamplingMode::DegreeOrderedHubSuppressed,
            None,
            ExactFirstProbePolicy::Unbounded,
            stop,
            42,
        ),
        Err(CoreError::InvalidInput(_))
    ));
}

#[test]
fn default_policies_match_legacy_entrypoints_bit_for_bit() {
    let g = build_clique_probe_counterexample(10, 6);
    let legacy = extract_sparse_1hop_2hop_pairs(&g, 6, 99).unwrap();
    let with_mode = extract_sparse_1hop_2hop_pairs_with_mode(
        &g,
        6,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        99,
    )
    .unwrap();
    let with_pol = extract_sparse_1hop_2hop_pairs_with_policies(
        &g,
        6,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        ExactFirstProbePolicy::Unbounded,
        TwoHopEarlyStopPolicy::None,
        99,
    )
    .unwrap();
    assert_eq!(legacy, with_mode);
    assert_eq!(legacy, with_pol);
}

#[test]
fn subdivision_star_gate_counts_back_edges_accurately() {
    let cap = 8usize;
    let g = build_subdivided_star(cap);
    // For root 0: pot = 8, |U_0| = 8, pot + |U_0| = 16 = 2 * cap.
    let (p_only, t_only) = extract_sparse_1hop_2hop_pairs_random_walk_with_policies(
        &g,
        cap,
        None,
        ExactFirstProbePolicy::PotentialOnly,
        TwoHopEarlyStopPolicy::None,
        7,
    )
    .unwrap();
    assert_eq!(t_only, 0, "PotentialOnly must keep pot <= cap exact");

    let (p_k1, t_k1) = extract_sparse_1hop_2hop_pairs_random_walk_with_policies(
        &g,
        cap,
        None,
        ExactFirstProbePolicy::PotentialGated { kappa: 1 },
        TwoHopEarlyStopPolicy::None,
        7,
    )
    .unwrap();
    assert!(
        t_k1 >= 1,
        "PotentialGated{{kappa:1}} must trigger RW when pot + |U_0| = 2*cap > cap"
    );

    let (p_k2, t_k2) = extract_sparse_1hop_2hop_pairs_random_walk_with_policies(
        &g,
        cap,
        None,
        ExactFirstProbePolicy::PotentialGated { kappa: 2 },
        TwoHopEarlyStopPolicy::None,
        7,
    )
    .unwrap();
    assert_eq!(
        t_k2, 0,
        "PotentialGated{{kappa:2}} must keep root 0 exact at pot + |U_0| == 2*cap"
    );
    assert_eq!(p_only, p_k2);
    // Sampled row cannot exceed exact pair count.
    assert!(p_k1.num_2hop() <= p_k2.num_2hop());
}

#[test]
fn clique_probe_counterexample_gated_vs_unbounded_stays_bounded_and_deterministic() {
    let g = build_clique_probe_counterexample(20, 8);
    let (p_unb, t_unb) = extract_sparse_1hop_2hop_pairs_random_walk(&g, 8, None, 13).unwrap();
    let (p_g4_a, t_g4) = extract_sparse_1hop_2hop_pairs_random_walk_with_policies(
        &g,
        8,
        None,
        ExactFirstProbePolicy::PotentialGated { kappa: 4 },
        TwoHopEarlyStopPolicy::None,
        13,
    )
    .unwrap();
    let (p_g4_b, _) = extract_sparse_1hop_2hop_pairs_random_walk_with_policies(
        &g,
        8,
        None,
        ExactFirstProbePolicy::PotentialGated { kappa: 4 },
        TwoHopEarlyStopPolicy::None,
        13,
    )
    .unwrap();
    assert!(t_unb >= 1 && t_g4 >= 1);
    assert_eq!(p_g4_a, p_g4_b);
    // No duplicate or self-loop pairs, and 1-hop / 2-hop remain disjoint.
    let s1: BTreeSet<(u32, u32)> = p_g4_a
        .u1()
        .iter()
        .copied()
        .zip(p_g4_a.v1().iter().copied())
        .collect();
    let s2: BTreeSet<(u32, u32)> = p_g4_a
        .u2()
        .iter()
        .copied()
        .zip(p_g4_a.v2().iter().copied())
        .collect();
    assert!(s1.is_disjoint(&s2));
    assert_eq!(p_unb.num_1hop(), p_g4_a.num_1hop());
}

#[test]
fn weighted_single_scan_high_potential_matches_uncapped_ra() {
    // Vertex 0 connects to a 16-clique (pot = 16*15 = 240 > 24*4 = 96), and every clique vertex
    // also connects to the same 2 external vertices {17, 18}. Thus |H2(0)| = 2 <= cap = 4 while
    // pot > 24 * cap, exercising the single-scan weighted exact-first path.
    let mut edges = Vec::new();
    for w in 1..=16u32 {
        edges.push((0, w));
        edges.push((w, 17));
        edges.push((w, 18));
    }
    for i in 1..=16u32 {
        for j in (i + 1)..=16u32 {
            edges.push((i, j));
        }
    }
    let g = Graph::<()>::from_unweighted_edges(19, &edges, false, false).unwrap();
    let (ra_pairs, ra_w) = extract_uncapped_1hop_2hop_pairs_ra(&g, None).unwrap();
    let (rw_pairs, rw_w, trunc) =
        extract_sparse_1hop_2hop_pairs_random_walk_weighted_with_policies(
            &g,
            4,
            None,
            ExactFirstProbePolicy::Unbounded,
            TwoHopEarlyStopPolicy::None,
            42,
        )
        .unwrap();
    assert_eq!(trunc, 0);
    assert_eq!(ra_pairs, rw_pairs);
    assert_eq!(ra_w.len(), rw_w.len());
    for (a, b) in ra_w.iter().zip(&rw_w) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn consecutive_repeat_miss_is_deterministic_and_triangle_invariant() {
    // Node 0 connects to a 6-clique W={1..=6} (dense triangles), and external vertices {7, 8}
    // connect to all of W (so p_Delta = 5/7, p_hit = 2/7, |H2(0)| = 2 <= cap = 16).
    // Even with tight epsilon/delta, non-triangle repeat counting stops only after repeated
    // valid 2-hop hits rather than on triangles.
    let mut edges = Vec::new();
    for w in 1..=6u32 {
        edges.push((0, w));
        edges.push((w, 7));
        edges.push((w, 8));
    }
    for i in 1..=6u32 {
        for j in (i + 1)..=6u32 {
            edges.push((i, j));
        }
    }
    let g = Graph::<()>::from_unweighted_edges(9, &edges, false, false).unwrap();
    let stop = TwoHopEarlyStopPolicy::ConsecutiveRepeatMiss {
        epsilon: 0.25,
        delta: 0.05,
    };
    let a = extract_sparse_1hop_2hop_pairs_with_policies(
        &g,
        16,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        ExactFirstProbePolicy::PotentialOnly,
        stop,
        5,
    )
    .unwrap();
    let b = extract_sparse_1hop_2hop_pairs_with_policies(
        &g,
        16,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        ExactFirstProbePolicy::PotentialOnly,
        stop,
        5,
    )
    .unwrap();
    assert_eq!(a, b);
    let pairs: BTreeSet<(u32, u32)> = a.u2().iter().copied().zip(a.v2().iter().copied()).collect();
    assert!(pairs.contains(&(0, 7)) && pairs.contains(&(0, 8)));
}
