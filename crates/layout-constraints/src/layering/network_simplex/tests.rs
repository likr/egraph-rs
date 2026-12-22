use super::{
    CoreError, solve_component_network_simplex, solve_component_network_simplex_with_limit,
};

fn brute_force_best_cut_neg(edges: &[(u32, u32)], rank: &[i64]) -> i64 {
    edges
        .iter()
        .map(|&(u, v)| rank[v as usize] - rank[u as usize])
        .sum()
}

#[test]
fn network_simplex_spine_branch_and_k44_reach_optimal_total_length() {
    // K-branch spine where legacy full-DFS cost Theta(K(K+M)).
    // Vertex ordering: 0..branches is the spine (0 -> 1 -> ... -> branches),
    // terminal sink is `sink = branches`, and each branch leaf `b` has `b -> leaf -> sink`.
    let branches = 60usize;
    let sink = branches as u32;
    let mut edges = Vec::new();
    for b in 0..branches {
        let u = b as u32;
        let v = (b + 1) as u32;
        edges.push((u, v));
        let leaf = (branches + 1 + b) as u32;
        edges.push((u, leaf));
        edges.push((leaf, sink));
    }
    let k = 2 * branches + 1;
    let mut rank = vec![0i64; k];
    for (b, slot) in rank.iter_mut().enumerate().take(branches + 1) {
        *slot = (b as i64) * 2;
    }
    for b in 0..branches {
        rank[branches + 1 + b] = (b as i64) * 2 + 1;
    }
    solve_component_network_simplex(k, &edges, &mut rank).unwrap();
    for &(u, v) in &edges {
        assert!(rank[v as usize] - rank[u as usize] >= 1);
    }

    // K_{4,4} multi-valued cut graph where initial ranks are intentionally loose.
    let mut k44_edges = Vec::new();
    for u in 0..4u32 {
        for v in 4..8u32 {
            k44_edges.push((u, v));
        }
    }
    let mut rank_k44 = vec![0i64, 0, 0, 0, 10, 10, 10, 10];
    solve_component_network_simplex(8, &k44_edges, &mut rank_k44).unwrap();
    // Optimal K_{4,4} gap is 1 for every bipartite edge -> sum = 16.
    assert_eq!(brute_force_best_cut_neg(&k44_edges, &rank_k44), 16);
}

#[test]
fn network_simplex_returns_error_instead_of_silent_truncation_on_max_pivots() {
    // Node 1 hangs from 0 via 0->1 (tight) and pulls down toward 4 and 7 (cut_val = -1).
    let edges = [
        (0u32, 1u32),
        (0, 2),
        (2, 3),
        (3, 4),
        (1, 4),
        (0, 5),
        (5, 6),
        (6, 7),
        (1, 7),
    ];
    let mut rank = vec![0i64, 1, 1, 2, 3, 1, 2, 3];
    let res = solve_component_network_simplex_with_limit(8, &edges, &mut rank, 0);
    assert!(matches!(res, Err(CoreError::NumericalBreakdown(_))));

    // With sufficient pivots, optimal ranks are reached without error.
    solve_component_network_simplex_with_limit(8, &edges, &mut rank, 16).unwrap();
    assert_eq!(rank[1], 2);
}
