use egraph_core::Graph;

use super::*;

#[test]
fn test_two_step_random_walk_exact_when_pot_leq_cap_and_leaf_filter() {
    // Star+branch hub: vertex 0 connects to 20 dead-end leaves (1..=20) and 1 branch 21-22-23.
    // With leaf filter deg(w) > 1, non_leaf(0) = {21}, pot(0) = deg(21) - 1 = 1 <= cap = 4.
    // Even with 1000 leaves, TwoStepRandomWalk MUST deterministically extract (0, 22) without
    // wasting draws on dead-end leaves.
    let mut edges: Vec<(u32, u32)> = (1..=20u32).map(|v| (0, v)).collect();
    edges.extend([(0, 21), (21, 22), (22, 23)]);
    let g = Graph::<f64>::from_edges(24, &edges, None, false, false).unwrap();

    let p_rw = extract_sparse_1hop_2hop_pairs_with_mode(
        &g,
        4,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        42,
    )
    .unwrap();
    let pairs_2: Vec<(u32, u32)> = p_rw
        .u2()
        .iter()
        .copied()
        .zip(p_rw.v2().iter().copied())
        .collect();
    assert!(
        pairs_2.contains(&(0, 22)),
        "leaf-filtered pot<=cap must extract (0, 22), got {pairs_2:?}"
    );
    assert!(
        pairs_2.contains(&(21, 23)),
        "exact pot<=cap must extract (21, 23), got {pairs_2:?}"
    );
    // Hub 0 has pot(0)=1, leaf i has pot(i)=20 > cap=4 so leaves sample up to 4 other leaves/21.
    for &(a, b) in &pairs_2 {
        assert!(a < b);
        assert!(!g.has_edge(a as usize, b as usize));
    }

    // With cap = 25 (> max pot = 20), TwoStepRandomWalk enumerates ALL 2-hop pairs deterministically
    // and matches exact extract_1hop_2hop_csr regardless of seed.
    let p_exact_1 = extract_sparse_1hop_2hop_pairs_with_mode(
        &g,
        25,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        1,
    )
    .unwrap();
    let p_exact_2 = extract_sparse_1hop_2hop_pairs_with_mode(
        &g,
        25,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        999,
    )
    .unwrap();
    assert_eq!(p_exact_1, p_exact_2);
    let (_, adj2) = extract_1hop_2hop_csr(&g).unwrap();
    assert_eq!(p_exact_1.num_2hop(), adj2.num_edges());
}

#[test]
fn test_two_step_random_walk_pot_gt_cap_and_max_bridge_degree() {
    // Hub 0 (deg = 30) connects to 1..=30; bridge 30 connects to 31..=34 (deg(30) = 5).
    // Local ring 31-32-33-34-31 ensures deg >= 2.
    let n = 35usize;
    let mut edges: Vec<(u32, u32)> = (1..=30u32).map(|v| (0, v)).collect();
    edges.extend([(30, 31), (30, 32), (30, 33), (30, 34)]);
    edges.extend([(31, 32), (32, 33), (33, 34), (34, 31)]);
    let g = Graph::<f64>::from_edges(n, &edges, None, false, false).unwrap();

    // Without max_bridge_degree: vertex 31 can traverse bridge 30 (deg=5) or ring neighbors.
    let p_rw1 = extract_sparse_1hop_2hop_pairs_with_mode(
        &g,
        4,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        42,
    )
    .unwrap();
    let p_rw2 = extract_sparse_1hop_2hop_pairs_with_mode(
        &g,
        4,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        42,
    )
    .unwrap();
    assert_eq!(p_rw1, p_rw2);
    assert!(!p_rw1.u2().is_empty());

    // With max_bridge_degree = Some(4): hub 0 (deg=30) and bridge 30 (deg=5) are excluded as
    // intermediates! So leaves 1..=29 get zero 2-hop pairs through hub 0, and 31..=34 cannot
    // reach 0 via bridge 30 (they only reach each other via degree-3 ring vertices).
    let p_capped = extract_sparse_1hop_2hop_pairs_with_mode(
        &g,
        8,
        TwoHopSamplingMode::TwoStepRandomWalk,
        Some(4),
        42,
    )
    .unwrap();
    for (&a, &b) in p_capped.u2().iter().zip(p_capped.v2().iter()) {
        assert!(
            !(1..=29).contains(&a) && !(1..=29).contains(&b),
            "leaf leaked through bridge with deg=30 > max_bridge_degree=4: ({a}, {b})"
        );
        assert!(
            a != 0 && b != 0,
            "node 0 leaked through bridge 30 (deg=5 > 4): ({a}, {b})"
        );
    }

    // DegreeOrderedHubSuppressed with max_bridge_degree = Some(4) also blocks bridge 30 (deg=5).
    let p_deg_capped = extract_sparse_1hop_2hop_pairs_with_mode(
        &g,
        8,
        TwoHopSamplingMode::DegreeOrderedHubSuppressed,
        Some(4),
        42,
    )
    .unwrap();
    for (&a, &b) in p_deg_capped.u2().iter().zip(p_deg_capped.v2().iter()) {
        assert!(a != 0 && b != 0);
        assert!(!(1..=29).contains(&a) && !(1..=29).contains(&b));
    }

    // TwoStepRandomWalk (default) with None matches extract_sparse_1hop_2hop_pairs identically.
    let p_default = extract_sparse_1hop_2hop_pairs(&g, 8, 42).unwrap();
    let p_mode_default =
        extract_sparse_1hop_2hop_pairs_with_mode(&g, 8, TwoHopSamplingMode::default(), None, 42)
            .unwrap();
    assert_eq!(p_default, p_mode_default);
    assert_eq!(
        TwoHopSamplingMode::default(),
        TwoHopSamplingMode::TwoStepRandomWalk
    );
}

#[test]
fn test_two_step_random_walk_boundary_graphs() {
    let empty = Graph::<f64>::from_edges(0, &[], None, false, false).unwrap();
    let pe = extract_sparse_1hop_2hop_pairs_with_mode(
        &empty,
        8,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        42,
    )
    .unwrap();
    assert!(pe.is_empty());

    let single = Graph::<f64>::from_edges(1, &[], None, false, false).unwrap();
    let ps = extract_sparse_1hop_2hop_pairs_with_mode(
        &single,
        8,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        42,
    )
    .unwrap();
    assert!(ps.is_empty());

    let path = Graph::<f64>::from_edges(4, &[(0, 1), (1, 2), (2, 3)], None, false, false).unwrap();
    let p0 = extract_sparse_1hop_2hop_pairs_with_mode(
        &path,
        0,
        TwoHopSamplingMode::TwoStepRandomWalk,
        None,
        42,
    )
    .unwrap();
    assert_eq!(p0.num_1hop(), 3);
    assert!(p0.u2().is_empty());
}

#[test]
fn test_two_step_random_walk_zero_bounce_on_degree2_bridges() {
    // Vertex 0 connects to 16 degree-2 bridges 1..=16 -> 17..=32, and each 17..=32 also
    // connects to a 30-node clique 33..=62 so their own rows rarely revisit 0. With cap = 15
    // (max_draws = 60, pot(0) = 16), zero-bounce reliably collects >= 15 2-hop pairs on 0.
    let mut edges = Vec::new();
    for i in 1..=16u32 {
        edges.push((0, i));
        edges.push((i, 16 + i));
        for c in 33..=62u32 {
            edges.push((16 + i, c));
        }
    }
    for a in 33..=62u32 {
        for b in (a + 1)..=62u32 {
            edges.push((a, b));
        }
    }
    let g = Graph::<f64>::from_edges(63, &edges, None, false, false).unwrap();
    for seed in 0..32u64 {
        let p = extract_sparse_1hop_2hop_pairs_with_mode(
            &g,
            15,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            seed,
        )
        .unwrap();
        let zero_deg2 = p.u2().iter().filter(|&&a| a == 0).count();
        assert!(
            zero_deg2 >= 15,
            "seed {seed} collected only {zero_deg2}/15 2-hop pairs across degree-2 bridges"
        );
    }

    // Also verify a directed input graph canonicalizes cleanly and avoids bounce across
    // 10 degree-2 bridges (0 -> i -> 10+i) with cap = 8.
    let mut dir_edges = Vec::new();
    for i in 1..=10u32 {
        dir_edges.push((0, i));
        dir_edges.push((i, 10 + i));
    }
    let g_dir = Graph::<f64>::from_edges(21, &dir_edges, None, true, false).unwrap();
    for seed in 0..32u64 {
        let p = extract_sparse_1hop_2hop_pairs_with_mode(
            &g_dir,
            8,
            TwoHopSamplingMode::TwoStepRandomWalk,
            None,
            seed,
        )
        .unwrap();
        let zero_deg2 = p.u2().iter().filter(|&&a| a == 0).count();
        assert!(
            zero_deg2 >= 7,
            "seed {seed} collected only {zero_deg2}/8 2-hop pairs across degree-2 bridges"
        );
    }
}

#[test]
fn test_two_step_random_walk_n_truncated_2hop_accounting() {
    // 1. max_2hop_per_node == 0 && n > 2 counts every node with a neighbor w having deg(w) > 1.
    // Path 0-1-2-3 plus isolated edge 4-5: nodes {0, 1, 2, 3} each touch a bridge with deg > 1,
    // while nodes {4, 5} only touch deg == 1.
    let g_zero =
        Graph::<f64>::from_edges(6, &[(0, 1), (1, 2), (2, 3), (4, 5)], None, false, false).unwrap();
    let (p_zero, trunc_zero) = extract_sparse_1hop_2hop_pairs_inner(&g_zero, 0, 42).unwrap();
    assert!(p_zero.u2().is_empty());
    assert_eq!(trunc_zero, 4);
    let (_, _, stats_zero) = build_capped_12hop_knn(&g_zero, 0, 42).unwrap();
    assert_eq!(stats_zero.n_truncated_2hop, 4);

    // n == 2 never reports 2-hop truncation even at cap == 0.
    let g_two = Graph::<f64>::from_edges(2, &[(0, 1)], None, false, false).unwrap();
    let (_, trunc_two) = extract_sparse_1hop_2hop_pairs_inner(&g_two, 0, 42).unwrap();
    assert_eq!(trunc_two, 0);

    // 2. pot > max_2hop_per_node counts truncated nodes while pot <= cap yields 0.
    // Star(5) 0-{1,2,3,4}: deg(0)=4, pot(0)=0 (leaves only), pot(leaf)=3.
    let g_star5 =
        Graph::<f64>::from_edges(5, &[(0, 1), (0, 2), (0, 3), (0, 4)], None, false, false).unwrap();
    let (_, _, stats_cap2) = build_capped_12hop_knn(&g_star5, 2, 42).unwrap();
    assert_eq!(stats_cap2.n_truncated_2hop, 4);
    let (_, _, stats_cap3) = build_capped_12hop_knn(&g_star5, 3, 42).unwrap();
    assert_eq!(stats_cap3.n_truncated_2hop, 0);

    // 3. max_bridge_degree skipping counts nodes even when all bridges are skipped (non_leaf empty).
    // Node 0 -> 1 (deg=4: 0,2,3,4), plus disjoint path 5-6-7 (max deg=2 <= 2).
    let g_bridge = Graph::<f64>::from_edges(
        8,
        &[(0, 1), (1, 2), (1, 3), (1, 4), (5, 6), (6, 7)],
        None,
        false,
        false,
    )
    .unwrap();
    // With max_bridge_degree = Some(2) and cap = 10 (>= all remaining pot):
    // nodes {0, 2, 3, 4} each skip bridge 1 (deg=4 > 2); node 1 only has deg=1 neighbors;
    // nodes {5, 6, 7} have pot <= 1 <= 10. Exact count = 4.
    let (p_bridge, trunc_bridge) =
        capped_2hop::extract_sparse_1hop_2hop_pairs_random_walk(&g_bridge, 10, Some(2), 42)
            .unwrap();
    assert_eq!(trunc_bridge, 4);
    assert_eq!(p_bridge.num_2hop(), 1); // only (5, 7)
}

#[test]
fn test_exact_first_probing_when_pot_gt_cap_and_skipped_bridge_accounting() {
    // 6-clique (0..=5) where 0 connects to 6,7 and 1 connects to 8, plus 6-9.
    // For node 0: neighbors in clique have deg >= 5 -> pot(0) >= 21 > cap = 6,
    // yet unique 2-hop neighbors of every node are <= 6 (e.g., |H2(0)| = 2, |H2(6)| = 6).
    let mut edges = Vec::new();
    for a in 0..6u32 {
        for b in (a + 1)..6u32 {
            edges.push((a, b));
        }
    }
    edges.extend([(0, 6), (0, 7), (1, 8), (6, 9)]);
    let g = Graph::<f64>::from_edges(10, &edges, None, false, false).unwrap();

    let (p1, trunc1) =
        capped_2hop::extract_sparse_1hop_2hop_pairs_random_walk(&g, 6, None, 1).unwrap();
    let (p2, trunc2) =
        capped_2hop::extract_sparse_1hop_2hop_pairs_random_walk(&g, 6, None, 999).unwrap();
    let (_, adj2_exact) = extract_1hop_2hop_csr(&g).unwrap();
    // Every node has |H2(u)| <= 6, so exact-first must recover all exact pairs with 0 truncation.
    assert_eq!(trunc1, 0);
    assert_eq!(trunc2, 0);
    assert_eq!(p1, p2);
    assert_eq!(p1.num_2hop(), adj2_exact.num_edges());

    // When a bridge exceeds max_bridge_degree, skipped_bridge still counts truncation even if
    // |H2(u)| <= cap (both pot <= cap and pot > cap).
    // Bridge 0 has deg = 7 and bridge 1 has deg = 6 (> 5); only node 9 touches solely bridge 6 (deg = 2).
    let (p_b, trunc_b) =
        capped_2hop::extract_sparse_1hop_2hop_pairs_random_walk(&g, 6, Some(5), 42).unwrap();
    assert_eq!(trunc_b, 9);
    let pairs_b: Vec<(u32, u32)> = p_b
        .u2()
        .iter()
        .copied()
        .zip(p_b.v2().iter().copied())
        .collect();
    assert!(pairs_b.contains(&(0, 9)));
    assert!(!pairs_b.contains(&(0, 8)));

    // When |H2(0)| == cap + 1 (5 unique 2-hop neighbors, cap = 4), node 0 must trigger RW and
    // must NOT truncate exact_buf by vertex-ID order.
    let mut g_plus_edges = vec![(0, 1)];
    for v in 2..=6u32 {
        g_plus_edges.push((1, v));
    }
    let g_plus = Graph::<f64>::from_edges(7, &g_plus_edges, None, false, false).unwrap();
    let mut seen_6 = false;
    for seed in 0..32u64 {
        let (p_rw, trunc_rw) =
            capped_2hop::extract_sparse_1hop_2hop_pairs_random_walk(&g_plus, 4, None, seed)
                .unwrap();
        // Nodes 0 and 2..=6 each have |H2| = 5 > 4 (node 1 has pot = 0).
        assert_eq!(trunc_rw, 6);
        if p_rw
            .u2()
            .iter()
            .zip(p_rw.v2().iter())
            .any(|(&a, &b)| a == 0 && b == 6)
        {
            seen_6 = true;
        }
    }
    assert!(
        seen_6,
        "RW fallback must sample high-ID 2-hop neighbors without ID bias"
    );
}

#[test]
fn test_empirical_random_walk_weights_ra_and_rw_scaling() {
    // Diamond + asymmetric bridge graph:
    // 0 -- {1, 2} -- 3 (multi-bridge: deg(1)=2 -> 1/1 = 1.0, deg(2)=4 -> 1/3) => RA(0,3) = 4/3.
    // 2 also connects to leaves 4, 5.
    let edges = vec![(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (2, 5)];
    let g = Graph::<f64>::from_edges(6, &edges, None, false, false).unwrap();

    let (sp_unc, w_unc) = capped_2hop::extract_uncapped_1hop_2hop_pairs_ra(&g, None).unwrap();
    let (sp_cap, w_cap, trunc_cap) =
        capped_2hop::extract_sparse_1hop_2hop_pairs_random_walk_weighted(&g, 10, None, 42).unwrap();
    assert_eq!(trunc_cap, 0);
    assert_eq!(sp_unc, sp_cap);
    assert_eq!(w_unc.len(), sp_unc.num_2hop());
    assert_eq!(w_cap.len(), sp_cap.num_2hop());

    let pos_03 = sp_unc
        .u2()
        .iter()
        .zip(sp_unc.v2().iter())
        .position(|(&u, &v)| u == 0 && v == 3)
        .unwrap();
    assert!((w_unc[pos_03] - (4.0_f32 / 3.0_f32)).abs() < 1e-6);
    assert!((w_cap[pos_03] - w_unc[pos_03]).abs() < 1e-6);

    // With max_bridge_degree = Some(2): bridge 2 (deg=4) is excluded, so RA(0,3) = 1.0 via bridge 1.
    let (sp_b2, w_b2) = capped_2hop::extract_uncapped_1hop_2hop_pairs_ra(&g, Some(2)).unwrap();
    let pos_03_b2 = sp_b2
        .u2()
        .iter()
        .zip(sp_b2.v2().iter())
        .position(|(&u, &v)| u == 0 && v == 3)
        .unwrap();
    assert!((w_b2[pos_03_b2] - 1.0).abs() < 1e-6);

    // RW-sampled multiplicity test: vertex 0 connects to 4 parallel degree-2 bridges {1..=4} -> 5,
    // plus 4 single-bridge degree-2 neighbors {6..=9} -> {10..=13}, with cap = 4 (< 5 unique 2-hop).
    // Expected RA(0, 5) = 4.0, expected RA(0, 10) = 1.0 (ratio ~ 4:1).
    let mut rw_edges = Vec::new();
    for b in 1..=4u32 {
        rw_edges.push((0, b));
        rw_edges.push((b, 5));
    }
    for k in 0..4u32 {
        let b = 6 + k;
        let t = 10 + k;
        rw_edges.push((0, b));
        rw_edges.push((b, t));
        // Give t another path so its own row also stays exact/high degree.
        rw_edges.push((t, 14));
    }
    let g_rw = Graph::<f64>::from_edges(15, &rw_edges, None, false, false).unwrap();
    let mut sum_w05 = 0.0_f64;
    let mut cnt_w05 = 0usize;
    let mut sum_other = 0.0_f64;
    let mut cnt_other = 0usize;
    for seed in 0..64u64 {
        let (sp_r, w_r, _) =
            capped_2hop::extract_sparse_1hop_2hop_pairs_random_walk_weighted(&g_rw, 4, None, seed)
                .unwrap();
        assert_eq!(w_r.len(), sp_r.num_2hop());
        for ((&u, &v), &w) in sp_r.u2().iter().zip(sp_r.v2().iter()).zip(w_r.iter()) {
            assert!(w.is_finite() && w > 0.0);
            if u == 0 && v == 5 {
                sum_w05 += w as f64;
                cnt_w05 += 1;
            } else if u == 0 && (10..=13).contains(&v) {
                sum_other += w as f64;
                cnt_other += 1;
            }
        }
    }
    let mean_05 = sum_w05 / (cnt_w05 as f64);
    let mean_other = sum_other / (cnt_other as f64);
    assert!(
        mean_05 > mean_other * 2.5,
        "expected multi-bridge weight ({mean_05:.3}) >> single-bridge ({mean_other:.3})"
    );
}
