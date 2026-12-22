use egraph_core::Graph;

use super::{CodingTreeNode, combine_delta, compress_delta, compute_sel_weights};
use crate::sel::SelConfig;
use crate::sel::k_tree::build_k_tree;

#[test]
fn sel_combine_delta_is_exact_zero_on_bridged_k4_final_merge() {
    // Two K_4 clusters joined by 1 bridge: V_1 = V_2 = 13, g_1 = g_2 = 1, c = 1, V_G = 26.
    let n1 = CodingTreeNode {
        parent: None,
        children: vec![],
        partition: vec![0, 1, 2, 3],
        vol: 13.0,
        g: 1.0,
        merged: false,
        child_h: 1,
        child_cut: 0.0,
        depth: 0,
        e_increase: 0.0,
        a_increase: 0.0,
    };
    let n2 = CodingTreeNode {
        partition: vec![4, 5, 6, 7],
        ..n1.clone()
    };
    let d = combine_delta(&n1, &n2, 1.0, 26.0);
    assert!(
        d.abs() < 1e-15,
        "expected 0.0 on bridged K_4 final merge, got {d}"
    );
}

#[test]
fn sel_weights_and_se_target_are_scale_invariant_across_six_orders() {
    let mut edges = Vec::new();
    let mut base_w = Vec::new();
    for u in 0..4u32 {
        for v in (u + 1)..4u32 {
            edges.push((u, v));
            base_w.push(5.0);
            edges.push((4 + u, 4 + v));
            base_w.push(5.0);
        }
    }
    edges.push((3, 4));
    base_w.push(1.0);
    edges.sort_unstable_by_key(|&(u, v)| (u, v));

    let cfg = SelConfig::default();
    let mut ref_se: Option<f64> = None;
    let mut ref_mod: Option<Vec<f64>> = None;

    for scale in [1e-3_f64, 1.0, 1e3] {
        let scaled_w: Vec<f64> = base_w.iter().map(|&w| w * scale).collect();
        let mut node_vol = vec![0.0_f64; 8];
        let mut total_vol = 0.0_f64;
        for (&(u, v), &w) in edges.iter().zip(scaled_w.iter()) {
            node_vol[u as usize] += w;
            node_vol[v as usize] += w;
            total_vol += 2.0 * w;
        }
        let (se, modulated) = compute_sel_weights(8, &edges, &scaled_w, &node_vol, total_vol, &cfg);
        if let (Some(r_se), Some(r_mod)) = (ref_se, ref_mod.as_ref()) {
            assert!(
                (se - r_se).abs() < 1e-12,
                "scale={scale}: se_target {se} != {r_se}"
            );
            for (a, b) in modulated.iter().zip(r_mod.iter()) {
                assert!(
                    (a - b).abs() < 1e-12,
                    "scale={scale}: modulated weight {a} != {b}"
                );
            }
        } else {
            ref_se = Some(se);
            ref_mod = Some(modulated);
        }
    }

    // Also ensure Graph<()> default path executes cleanly.
    let g = Graph::<()>::from_unweighted_edges(8, &edges, false, false).unwrap();
    assert_eq!(g.num_edges(), edges.len());
}

#[test]
fn sel_k_tree_stale_cmp_heap_guard_keeps_compress_delta_unshifted() {
    let mut nodes = vec![
        Some(CodingTreeNode {
            parent: None,
            children: vec![],
            partition: vec![0],
            vol: 1.0,
            g: 1.0,
            merged: false,
            child_h: 0,
            child_cut: 0.0,
            depth: 0,
            e_increase: 0.0,
            a_increase: 0.0,
        }),
        Some(CodingTreeNode {
            parent: None,
            children: vec![],
            partition: vec![1],
            vol: 2.0,
            g: 1.0,
            merged: false,
            child_h: 0,
            child_cut: 0.0,
            depth: 0,
            e_increase: 0.0,
            a_increase: 0.0,
        }),
        Some(CodingTreeNode {
            parent: None,
            children: vec![],
            partition: vec![2],
            vol: 2.0,
            g: 1.0,
            merged: false,
            child_h: 0,
            child_cut: 0.0,
            depth: 0,
            e_increase: 0.0,
            a_increase: 0.0,
        }),
        Some(CodingTreeNode {
            parent: None,
            children: vec![],
            partition: vec![3],
            vol: 1.0,
            g: 1.0,
            merged: false,
            child_h: 0,
            child_cut: 0.0,
            depth: 0,
            e_increase: 0.0,
            a_increase: 0.0,
        }),
    ];
    let mut adj = vec![
        vec![(1, 1.0)],
        vec![(0, 1.0), (2, 1.0)],
        vec![(1, 1.0), (3, 1.0)],
        vec![(2, 1.0)],
    ];
    let root = build_k_tree(&mut nodes, &[0, 1, 2, 3], &mut adj, 6.0, Some(2));
    assert!(nodes[root].as_ref().unwrap().child_h <= 2);

    let p = nodes[root].as_ref().unwrap();
    let leaf = nodes[0].as_ref().unwrap();
    assert_eq!(compress_delta(leaf, p), 0.0);
}
