use egraph_core::Graph;

use crate::perplexity::{
    BridgeCompConfig, Hop2Budget, RowNormalized12HopAffinities, RowNormalized12HopConfig,
    SparseProbabilities, TwoHopScoringMode, apply_escape_gated_bridge_compensation,
    build_escape_tether_weights, build_row_normalized_12hop_probabilities, find_tarjan_bridges,
    graph_12hop_row_normalized_probabilities,
};

fn grid_graph(rows: usize, cols: usize) -> Graph<()> {
    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let u = (r * cols + c) as u32;
            if r + 1 < rows {
                edges.push((u, u + cols as u32));
            }
            if c + 1 < cols {
                edges.push((u, u + 1));
            }
        }
    }
    Graph::from_unweighted_edges(rows * cols, &edges, false, false).unwrap()
}

fn barbell_graph(c1: usize, c2: usize) -> Graph<()> {
    let mut edges = Vec::new();
    for i in 0..c1 {
        for j in (i + 1)..c1 {
            edges.push((i as u32, j as u32));
        }
    }
    for i in c1..(c1 + c2) {
        for j in (i + 1)..(c1 + c2) {
            edges.push((i as u32, j as u32));
        }
    }
    edges.push(((c1 - 1) as u32, c1 as u32));
    Graph::from_unweighted_edges(c1 + c2, &edges, false, false).unwrap()
}

#[test]
fn bridge_comp_is_bit_exact_zero_on_mesh_and_boosts_barbell_bridge() {
    let mesh = grid_graph(6, 6);
    assert!(find_tarjan_bridges(&mesh).is_empty());
    let probs_mesh_orig = graph_12hop_row_normalized_probabilities(&mesh, 0.5, None, 42).unwrap();
    let mut probs_mesh = probs_mesh_orig.clone();
    let rep_m = apply_escape_gated_bridge_compensation(&mut probs_mesh, &mesh, 0.5, 12.0).unwrap();
    assert_eq!(rep_m.total_bridges, 0);
    assert_eq!(rep_m.boosted_bridges, 0);
    assert_eq!(rep_m.max_applied_mult, 1.0);
    assert_eq!(probs_mesh.values(), probs_mesh_orig.values());

    let barb = barbell_graph(20, 20);
    let bridges = find_tarjan_bridges(&barb);
    assert_eq!(bridges.len(), 1);
    assert_eq!(
        (bridges[0].u, bridges[0].v, bridges[0].small_side),
        (19, 20, 20)
    );
    let mut probs_b = graph_12hop_row_normalized_probabilities(&barb, 0.5, None, 42).unwrap();
    let pos_19_20 = (probs_b.indptr()[19]..probs_b.indptr()[20])
        .find(|&p| probs_b.indices()[p as usize] == 20)
        .unwrap() as usize;
    let w_before = probs_b.values()[pos_19_20];
    let rep_b = apply_escape_gated_bridge_compensation(&mut probs_b, &barb, 0.5, 12.0).unwrap();
    assert_eq!(rep_b.total_bridges, 1);
    assert_eq!(rep_b.boosted_bridges, 1);
    assert!(rep_b.max_applied_mult > 1.5 && rep_b.max_applied_mult <= 12.0);
    assert!(probs_b.values()[pos_19_20] > w_before * 1.4);
    let total_sum: f64 = probs_b.values().iter().sum();
    assert!((total_sum - 1.0).abs() < 1e-12);
    // Symmetry must remain intact after compensation and renormalization.
    let pos_20_19 = (probs_b.indptr()[20]..probs_b.indptr()[21])
        .find(|&p| probs_b.indices()[p as usize] == 19)
        .unwrap() as usize;
    assert!((probs_b.values()[pos_19_20] - probs_b.values()[pos_20_19]).abs() < 1e-15);

    let tw = build_escape_tether_weights(&probs_b, &barb, 0.5, 5.0).unwrap();
    assert!(tw[pos_19_20] > 0.0);
    assert!((tw[pos_19_20] - tw[pos_20_19]).abs() < 1e-6);
}

#[test]
fn tarjan_bridges_handles_boundary_and_directed_reciprocal_graphs() {
    let g_empty = Graph::<()>::from_unweighted_edges(0, &[], false, false).unwrap();
    assert!(find_tarjan_bridges(&g_empty).is_empty());

    let g_single = Graph::<()>::from_unweighted_edges(1, &[], false, false).unwrap();
    assert!(find_tarjan_bridges(&g_single).is_empty());

    // Directed graph with reciprocal edges forming a 3-cycle + 1 pendant bridge (2 -> 3).
    let g_dir = Graph::<()>::from_unweighted_edges(
        4,
        &[(0, 1), (1, 0), (1, 2), (2, 0), (2, 3)],
        true,
        false,
    )
    .unwrap();
    let bridges = find_tarjan_bridges(&g_dir);
    assert_eq!(bridges.len(), 1);
    assert_eq!(
        (bridges[0].u, bridges[0].v, bridges[0].small_side),
        (2, 3, 1)
    );

    // Validation errors fail fast.
    let mut probs = SparseProbabilities::empty(3);
    assert!(apply_escape_gated_bridge_compensation(&mut probs, &g_dir, 0.5, 4.0).is_err());
    let mut probs_ok = graph_12hop_row_normalized_probabilities(&g_dir, 0.5, None, 42).unwrap();
    assert!(apply_escape_gated_bridge_compensation(&mut probs_ok, &g_dir, 0.0, 4.0).is_err());
    assert!(apply_escape_gated_bridge_compensation(&mut probs_ok, &g_dir, 0.5, 0.5).is_err());
    assert!(build_escape_tether_weights(&probs_ok, &g_dir, f64::NAN, 1.0).is_err());
}

#[test]
fn factorized_bridge_comp_is_bit_exact_on_mesh_and_matches_csr_on_barbell() {
    let mesh = grid_graph(6, 6);
    let base_cfg = RowNormalized12HopConfig::new()
        .with_w2(0.5)
        .with_max_2hop_per_node(Some(64))
        .with_seed(42);
    let comp_cfg = BridgeCompConfig::default();

    let fact_base = RowNormalized12HopAffinities::from_graph_with_config(&mesh, &base_cfg).unwrap();
    let mut fact_comp = fact_base.clone();
    let mesh_report = fact_comp
        .apply_escape_gated_bridge_compensation(comp_cfg.b_target, comp_cfg.max_mult)
        .unwrap();
    assert_eq!(mesh_report.total_bridges, 0);
    assert_eq!(mesh_report.boosted_bridges, 0);
    assert!(fact_comp.bridge_boosts().is_empty());
    assert_eq!(fact_comp.bridge_renorm_scale().to_bits(), 1.0_f64.to_bits());
    assert_eq!(
        fact_comp
            .row_scale()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        fact_base
            .row_scale()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        fact_comp
            .row_scale_2hop()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        fact_base
            .row_scale_2hop()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        fact_comp.to_sparse_probabilities().unwrap().values(),
        fact_base.to_sparse_probabilities().unwrap().values()
    );

    // Barbell graph: factorized bridge compensation must match dense-CSR bridge compensation.
    let bb = barbell_graph(12, 12);
    let bb_base = RowNormalized12HopAffinities::from_graph_with_config(&bb, &base_cfg).unwrap();
    let mut bb_csr = bb_base.to_sparse_probabilities().unwrap();
    let csr_report = apply_escape_gated_bridge_compensation(
        &mut bb_csr,
        &bb,
        comp_cfg.b_target,
        comp_cfg.max_mult,
    )
    .unwrap();

    let mut bb_fact = bb_base.clone();
    let fact_report = bb_fact
        .apply_escape_gated_bridge_compensation(comp_cfg.b_target, comp_cfg.max_mult)
        .unwrap();
    assert_eq!(fact_report.total_bridges, 1);
    assert_eq!(fact_report.boosted_bridges, csr_report.boosted_bridges);
    assert!((fact_report.max_applied_mult - csr_report.max_applied_mult).abs() <= 1e-12);
    assert!(!bb_fact.bridge_boosts().is_empty());

    let bb_fact_probs = bb_fact.to_sparse_probabilities().unwrap();
    assert_eq!(bb_fact_probs.indices(), bb_csr.indices());
    assert_eq!(bb_fact_probs.indptr(), bb_csr.indptr());
    let sum_fact: f64 = bb_fact_probs.values().iter().sum();
    assert!((sum_fact - 1.0).abs() <= 1e-12);
    for (&a, &b) in bb_fact_probs.values().iter().zip(bb_csr.values().iter()) {
        assert!((a - b).abs() <= 1e-13, "factorized {a} != csr {b}");
    }

    // Re-applying with Hop2Budget::Capped preserves parity with CSR bridge compensation.
    let capped_cfg = base_cfg
        .clone()
        .with_hop2_budget(Hop2Budget::Capped { alpha: 0.25 })
        .with_bridge_comp(Some(comp_cfg));
    let bb_capped = RowNormalized12HopAffinities::from_graph_with_config(&bb, &capped_cfg).unwrap();
    let bb_capped_no_bc = RowNormalized12HopAffinities::from_graph_with_config(
        &bb,
        &base_cfg
            .clone()
            .with_hop2_budget(Hop2Budget::Capped { alpha: 0.25 }),
    )
    .unwrap();
    let mut csr_capped = bb_capped_no_bc.to_sparse_probabilities().unwrap();
    apply_escape_gated_bridge_compensation(
        &mut csr_capped,
        &bb,
        comp_cfg.b_target,
        comp_cfg.max_mult,
    )
    .unwrap();
    for (&a, &b) in bb_capped
        .to_sparse_probabilities()
        .unwrap()
        .values()
        .iter()
        .zip(csr_capped.values().iter())
    {
        assert!((a - b).abs() <= 1e-13, "capped {a} != csr {b}");
    }

    // Non-factorizable scored path honors `RowNormalized12HopConfig::bridge_comp`.
    let scored_no_bc = build_row_normalized_12hop_probabilities(
        &bb,
        &base_cfg
            .clone()
            .with_twohop_scoring(TwoHopScoringMode::AdamicAdar),
    )
    .unwrap();
    let mut scored_csr = scored_no_bc.clone();
    apply_escape_gated_bridge_compensation(
        &mut scored_csr,
        &bb,
        comp_cfg.b_target,
        comp_cfg.max_mult,
    )
    .unwrap();
    let scored_with_bc = build_row_normalized_12hop_probabilities(
        &bb,
        &base_cfg
            .with_twohop_scoring(TwoHopScoringMode::AdamicAdar)
            .with_bridge_comp(Some(comp_cfg)),
    )
    .unwrap();
    assert_eq!(scored_with_bc.values(), scored_csr.values());
}

#[test]
fn bridge_comp_config_validates_inputs() {
    assert!(BridgeCompConfig::default().validate().is_ok());
    assert!(
        BridgeCompConfig::new()
            .with_b_target(0.0)
            .validate()
            .is_err()
    );
    assert!(
        BridgeCompConfig::new()
            .with_max_mult(0.9)
            .validate()
            .is_err()
    );
    assert!(
        BridgeCompConfig::new()
            .with_b_target(f64::NAN)
            .validate()
            .is_err()
    );
}
