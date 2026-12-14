use egraph_core::{DeterministicRng, Graph};

use super::*;
use crate::knn::extract_1hop_2hop_csr;

fn random_permutation(n: usize, rng: &mut DeterministicRng) -> Vec<u32> {
    let mut perm: Vec<u32> = (0..n as u32).collect();
    rng.shuffle(&mut perm);
    perm
}

fn permute_graph(n: usize, edges: &[(u32, u32)], perm: &[u32]) -> Graph<f64> {
    let perm_edges: Vec<(u32, u32)> = edges
        .iter()
        .map(|&(u, v)| (perm[u as usize], perm[v as usize]))
        .collect();
    Graph::<f64>::from_edges(n, &perm_edges, None, false, false).unwrap()
}

fn map_pairs_sorted(us: &[u32], vs: &[u32], perm: &[u32]) -> Vec<(u32, u32)> {
    let mut mapped: Vec<(u32, u32)> = us
        .iter()
        .zip(vs.iter())
        .map(|(&u, &v)| {
            let pu = perm[u as usize];
            let pv = perm[v as usize];
            if pu < pv { (pu, pv) } else { (pv, pu) }
        })
        .collect();
    mapped.sort_unstable();
    mapped
}

type PairVecs = (Vec<(u32, u32)>, Vec<(u32, u32)>);

fn collect_pairs(pairs: &Sparse12HopPairs) -> PairVecs {
    let p1 = pairs
        .u1()
        .iter()
        .copied()
        .zip(pairs.v1().iter().copied())
        .collect();
    let p2 = pairs
        .u2()
        .iter()
        .copied()
        .zip(pairs.v2().iter().copied())
        .collect();
    (p1, p2)
}

fn pearson_corr(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let denom = (vx * vy).sqrt();
    if denom == 0.0 { 0.0 } else { num / denom }
}

fn per_node_2hop_degrees(n: usize, pairs: &Sparse12HopPairs) -> Vec<usize> {
    let mut deg2 = vec![0usize; n];
    for (&u, &v) in pairs.u2().iter().zip(pairs.v2().iter()) {
        deg2[u as usize] += 1;
        deg2[v as usize] += 1;
    }
    deg2
}

fn mean_2hop_recall(n: usize, adj2_deg: &[usize], pairs: &Sparse12HopPairs) -> f64 {
    let deg2 = per_node_2hop_degrees(n, pairs);
    let mut sum = 0.0;
    let mut count = 0usize;
    for u in 0..n {
        if adj2_deg[u] > 0 {
            sum += (deg2[u].min(adj2_deg[u]) as f64) / (adj2_deg[u] as f64);
            count += 1;
        }
    }
    if count == 0 {
        1.0
    } else {
        sum / (count as f64)
    }
}

#[test]
fn test_sample_non_u_neighbor_guarded_regular_and_irregular_slices() {
    let mut rng = DeterministicRng::from_seed_u64(42);
    // Regular slice containing u=5: never bounces back to 5, hits all other elements uniformly.
    let regular = [1u32, 5, 9, 12];
    let mut seen = [false; 4];
    for _ in 0..200 {
        let v = capped_2hop_extract::sample_non_u_neighbor_guarded(&regular, 5, &mut rng);
        assert_ne!(v, 5);
        if let Some(pos) = regular.iter().position(|&x| x == v) {
            seen[pos] = true;
        }
    }
    assert!(seen[0] && !seen[1] && seen[2] && seen[3]);

    // Regular degree-2 slices [u, z] and [z, u]: 0/100 bounces back to u.
    for _ in 0..100 {
        assert_eq!(
            capped_2hop_extract::sample_non_u_neighbor(&[5, 9], 5, &mut rng),
            9
        );
        assert_eq!(
            capped_2hop_extract::sample_non_u_neighbor(&[2, 5], 5, &mut rng),
            2
        );
    }

    // Irregular slice lacking u=99: fallback reaches the last element too.
    let irregular = [10u32, 20, 30];
    let mut seen_irr = [false; 3];
    for _ in 0..200 {
        let v = capped_2hop_extract::sample_non_u_neighbor_guarded(&irregular, 99, &mut rng);
        if let Some(pos) = irregular.iter().position(|&x| x == v) {
            seen_irr[pos] = true;
        }
    }
    assert!(seen_irr.iter().all(|&s| s));
}

#[test]
fn test_under_cap_exact_vertex_permutation_bit_identity() {
    // Includes triangles where raw bridge sum (deg_w - 1) > cap=6 while distinct valid 2-hop
    // candidates per node are <= 6, plus a disconnected component and degree-1 leaves.
    let n = 18usize;
    let mut edges = vec![
        // Clique 0..=4 (triangles make pot > 6 yet 0..=4 only have 2-hop neighbors {5, 6})
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 3),
        (2, 4),
        (3, 4),
        // Bridges out of the clique
        (3, 5),
        (4, 6),
        (5, 7),
        (6, 8),
        (7, 9),
        // Dead-end leaves
        (0, 10),
        (0, 11),
        // Disconnected local component
        (12, 13),
        (13, 14),
        (14, 15),
        (15, 16),
        (16, 17),
    ];
    edges.sort_unstable();
    let g = Graph::<f64>::from_edges(n, &edges, None, false, false).unwrap();
    let cap = 6usize;

    let (_, adj2_exact) = extract_1hop_2hop_csr(&g).unwrap();
    let exact_2_count = adj2_exact.num_edges();

    let mut perm_rng = DeterministicRng::from_seed_u64(2026);
    for mode in [
        TwoHopSamplingMode::DegreeOrderedHubSuppressed,
        TwoHopSamplingMode::TwoStepRandomWalk,
    ] {
        let base = extract_sparse_1hop_2hop_pairs_with_mode(&g, cap, mode, None, 42).unwrap();
        assert_eq!(base.num_2hop(), exact_2_count);

        for _ in 0..5 {
            let perm = random_permutation(n, &mut perm_rng);
            let g_perm = permute_graph(n, &edges, &perm);
            let p_perm =
                extract_sparse_1hop_2hop_pairs_with_mode(&g_perm, cap, mode, None, 99).unwrap();

            let exp1 = map_pairs_sorted(base.u1(), base.v1(), &perm);
            let exp2 = map_pairs_sorted(base.u2(), base.v2(), &perm);
            let (act1, act2) = collect_pairs(&p_perm);
            assert_eq!(act1, exp1, "under-cap 1-hop mismatch for {mode:?}");
            assert_eq!(act2, exp2, "under-cap 2-hop mismatch for {mode:?}");
        }
    }

    // Also verify build_capped_12hop_knn exactness when under cap across permutations.
    let (knn_base, k2_base, stats_base) = build_capped_12hop_knn(&g, cap, 42).unwrap();
    assert_eq!(stats_base.n_2hop, adj2_exact.nnz());
    for _ in 0..5 {
        let perm = random_permutation(n, &mut perm_rng);
        let g_perm = permute_graph(n, &edges, &perm);
        let (knn_perm, k2_perm, stats_perm) = build_capped_12hop_knn(&g_perm, cap, 77).unwrap();
        assert_eq!(stats_perm.n_1hop, stats_base.n_1hop);
        assert_eq!(stats_perm.n_2hop, stats_base.n_2hop);
        assert_eq!(knn_perm.nnz(), knn_base.nnz());
        for u in 0..n {
            assert_eq!(k2_perm[perm[u] as usize], k2_base[u]);
        }
    }
}

#[test]
fn test_oversized_row_statistical_invariance_and_zero_id_bias() {
    // Vertex-transitive circulant graph on N = 500 nodes with uniform degree 14 (< 64) and
    // uniform 2-hop degree >> cap = 8. Any vertex-ID tie bias or bridge prefix bias creates
    // systematic correlation between vertex_id and sampled k2_deg.
    let n = 500usize;
    let offsets = [1usize, 2, 3, 5, 8, 13, 21];
    let mut edges = Vec::with_capacity(n * offsets.len());
    for u in 0..n {
        for &d in &offsets {
            let v = (u + d) % n;
            if u < v {
                edges.push((u as u32, v as u32));
            } else {
                edges.push((v as u32, u as u32));
            }
        }
    }
    edges.sort_unstable();
    edges.dedup();
    let g = Graph::<f64>::from_edges(n, &edges, None, false, false).unwrap();
    let (_, adj2_exact) = extract_1hop_2hop_csr(&g).unwrap();
    let adj2_deg: Vec<usize> = (0..n).map(|u| adj2_exact.degree(u)).collect();

    let cap = 8usize;
    let mut perm_rng = DeterministicRng::from_seed_u64(1337);
    let perms: Vec<Vec<u32>> = (0..5)
        .map(|_| random_permutation(n, &mut perm_rng))
        .collect();
    let perm_graphs: Vec<Graph<f64>> = perms
        .iter()
        .map(|perm| permute_graph(n, &edges, perm))
        .collect();

    let ids: Vec<f64> = (0..n).map(|u| u as f64).collect();

    for mode in [
        TwoHopSamplingMode::DegreeOrderedHubSuppressed,
        TwoHopSamplingMode::TwoStepRandomWalk,
    ] {
        // 1. Statistical permutation invariance across 5 random vertex permutations and 4 seeds.
        let mut orig_recalls = Vec::new();
        let mut perm_recalls = vec![Vec::new(); 5];
        let mut mean_deg_by_id = vec![0.0_f64; n];
        let seeds = [11u64, 29, 42, 77, 103, 211, 307, 409];

        for &seed in &seeds {
            let p_orig =
                extract_sparse_1hop_2hop_pairs_with_mode(&g, cap, mode, None, seed).unwrap();
            let deg_orig = per_node_2hop_degrees(n, &p_orig);
            for (u, &d) in deg_orig.iter().enumerate() {
                mean_deg_by_id[u] += d as f64;
            }
            orig_recalls.push(mean_2hop_recall(n, &adj2_deg, &p_orig));

            for (pi, g_perm) in perm_graphs.iter().enumerate() {
                let p_perm =
                    extract_sparse_1hop_2hop_pairs_with_mode(g_perm, cap, mode, None, seed)
                        .unwrap();
                let deg_perm = per_node_2hop_degrees(n, &p_perm);
                for (u, &d) in deg_perm.iter().enumerate() {
                    mean_deg_by_id[u] += d as f64;
                }
                perm_recalls[pi].push(mean_2hop_recall(n, &adj2_deg, &p_perm));
            }
        }

        let mean_orig_recall = orig_recalls.iter().sum::<f64>() / (orig_recalls.len() as f64);
        for (pi, recalls) in perm_recalls.iter().enumerate() {
            let mean_perm_recall = recalls.iter().sum::<f64>() / (recalls.len() as f64);
            assert!(
                (mean_orig_recall - mean_perm_recall).abs() <= 0.01,
                "{mode:?} perm {pi} recall drift: orig={mean_orig_recall:.5}, perm={mean_perm_recall:.5}"
            );
        }

        let rho = pearson_corr(&ids, &mean_deg_by_id);
        assert!(
            rho.abs() < 0.05,
            "{mode:?} retained vertex_id vs k2_deg correlation rho={rho:.5}"
        );
    }
}

#[test]
fn test_tied_degree_hubs_and_truncated_bridge_balanced_coverage() {
    // Vertex 0 connects to 16 tied-degree bridges 1..=16 (each deg = 10 <= 64, with 9 private
    // leaves per bridge). With cap = 8, old ascending-ID ordering always picked bridge 1 only.
    let num_bridges = 16usize;
    let leaves_per_bridge = 9usize;
    let n = 1 + num_bridges + num_bridges * leaves_per_bridge;
    let mut edges = Vec::new();
    for b in 1..=num_bridges {
        edges.push((0u32, b as u32));
        let base = 1 + num_bridges + (b - 1) * leaves_per_bridge;
        for l in 0..leaves_per_bridge {
            edges.push((b as u32, (base + l) as u32));
        }
    }
    let g = Graph::<f64>::from_edges(n, &edges, None, false, false).unwrap();

    for mode in [
        TwoHopSamplingMode::DegreeOrderedHubSuppressed,
        TwoHopSamplingMode::TwoStepRandomWalk,
    ] {
        let mut bridge_hits = vec![0usize; num_bridges];
        for seed in 0..200u64 {
            let pairs = extract_sparse_1hop_2hop_pairs_with_mode(&g, 8, mode, None, seed).unwrap();
            for (&a, &b) in pairs.u2().iter().zip(pairs.v2().iter()) {
                if a == 0 {
                    let leaf_idx = (b as usize) - (1 + num_bridges);
                    bridge_hits[leaf_idx / leaves_per_bridge] += 1;
                }
            }
        }
        let min_hits = *bridge_hits.iter().min().unwrap();
        let max_hits = *bridge_hits.iter().max().unwrap();
        assert!(
            min_hits >= 50,
            "{mode:?} tied-degree bridge starvation: min={min_hits}, hits={bridge_hits:?}"
        );
        assert!(
            max_hits <= min_hits * 3,
            "{mode:?} tied-degree bridge imbalance: min={min_hits}, max={max_hits}"
        );
    }

    // Single truncated medium hub (deg = 40 <= 64) in DegreeOrderedHubSuppressed: coprime-stride
    // traversal must sample uniformly across all 39 leaves 2..=40 without low-ID prefix bias.
    let m = 41usize;
    let mut hub_edges = vec![(0u32, 1u32)];
    for v in 2..m as u32 {
        hub_edges.push((1, v));
    }
    let g_hub = Graph::<f64>::from_edges(m, &hub_edges, None, false, false).unwrap();
    let mut leaf_counts = vec![0usize; m - 2];
    for seed in 0..400u64 {
        let pairs = extract_sparse_1hop_2hop_pairs_with_mode(
            &g_hub,
            8,
            TwoHopSamplingMode::DegreeOrderedHubSuppressed,
            None,
            seed,
        )
        .unwrap();
        for (&a, &b) in pairs.u2().iter().zip(pairs.v2().iter()) {
            if a == 0 {
                leaf_counts[(b as usize) - 2] += 1;
            }
        }
    }
    let min_leaf = *leaf_counts.iter().min().unwrap();
    assert!(
        min_leaf >= 40,
        "coprime-stride left under-sampled leaves: min={min_leaf}, counts={leaf_counts:?}"
    );
    let leaf_ids: Vec<f64> = (2..m).map(|v| v as f64).collect();
    let leaf_freqs: Vec<f64> = leaf_counts.iter().map(|&c| c as f64).collect();
    let leaf_rho = pearson_corr(&leaf_ids, &leaf_freqs);
    assert!(
        leaf_rho.abs() < 0.25,
        "truncated bridge showed leaf ID correlation rho={leaf_rho:.4}"
    );
}

#[test]
fn test_random_walk_2hop_large_graph_matches_reference_rng_bit_for_bit() {
    use super::capped_2hop_extract::sample_non_u_neighbor;
    use super::extract_sparse_1hop_2hop_pairs_random_walk;
    use crate::knn::two_hop::canonical_unweighted_1hop;
    use egraph_core::VisitStamp;
    use std::collections::BTreeSet;

    let n = 400usize;
    let mut edges = Vec::new();
    for u in 0..n as u32 {
        edges.push((u, (u + 1) % n as u32));
        if u % 10 == 0 {
            for k in 1..=25u32 {
                edges.push((u, (u + k * 7) % n as u32));
            }
        }
    }
    let g = Graph::<f64>::from_edges(n, &edges, None, false, false).unwrap();
    let max_2hop = 16usize;
    let seed = 42u64;

    let (actual, actual_trunc) =
        extract_sparse_1hop_2hop_pairs_random_walk(&g, max_2hop, None, seed).unwrap();

    // Exact reference matching pre-optimization PRNG stream & symmetry.
    let adj1 = canonical_unweighted_1hop(&g).unwrap();
    let mut rng = DeterministicRng::from_seed_u64(seed);
    let mut stamp = VisitStamp::new(n);
    let mut non_leaf = Vec::new();
    let mut expected_2hop = BTreeSet::new();
    let mut expected_trunc = 0usize;
    for u in 0..n {
        let n1_u = adj1.neighbors(u);
        if n1_u.is_empty() {
            continue;
        }
        stamp.clear();
        stamp.mark(u);
        non_leaf.clear();
        let mut pot = 0usize;
        for &w in n1_u {
            stamp.mark(w as usize);
            let dw = adj1.degree(w as usize);
            if dw > 1 {
                non_leaf.push(w);
                pot = pot.saturating_add(dw - 1);
            }
        }
        if non_leaf.is_empty() {
            continue;
        }
        let u_u32 = u as u32;
        let mut exact_buf = Vec::new();
        let mut exceeded = false;
        if pot > max_2hop {
            'probe: for &w in &non_leaf {
                for &v in adj1.neighbors(w as usize) {
                    if stamp.visit(v as usize) {
                        if exact_buf.len() >= max_2hop {
                            exceeded = true;
                            break 'probe;
                        }
                        exact_buf.push(v);
                    }
                }
            }
        }
        if pot <= max_2hop {
            for &w in &non_leaf {
                for &v in adj1.neighbors(w as usize) {
                    if stamp.visit(v as usize) {
                        expected_2hop.insert(if u_u32 < v { (u_u32, v) } else { (v, u_u32) });
                    }
                }
            }
        } else if !exceeded {
            for &v in &exact_buf {
                expected_2hop.insert(if u_u32 < v { (u_u32, v) } else { (v, u_u32) });
            }
        } else {
            expected_trunc += 1;
            stamp.clear();
            stamp.mark(u);
            for &w in n1_u {
                stamp.mark(w as usize);
            }
            let mut collected = 0usize;
            for _ in 0..(max_2hop * 4) {
                let w = non_leaf[rng.gen_range_usize(non_leaf.len())];
                let v = sample_non_u_neighbor(adj1.neighbors(w as usize), u_u32, &mut rng);
                if stamp.visit(v as usize) {
                    expected_2hop.insert(if u_u32 < v { (u_u32, v) } else { (v, u_u32) });
                    collected += 1;
                    if collected >= max_2hop {
                        break;
                    }
                }
            }
        }
    }

    let actual_2hop: Vec<(u32, u32)> = actual
        .u2()
        .iter()
        .copied()
        .zip(actual.v2().iter().copied())
        .collect();
    let expected_vec: Vec<(u32, u32)> = expected_2hop.into_iter().collect();
    assert_eq!(actual_trunc, expected_trunc);
    assert_eq!(actual_2hop, expected_vec);
}
