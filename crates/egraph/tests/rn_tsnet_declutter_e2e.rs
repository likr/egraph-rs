#![cfg(all(feature = "layout", feature = "metrics", feature = "neighborhood"))]
//! End-to-end facade tests for `RN-tsNET`, `graph t-SNE`, `L-tsNET`,
//! structural twin decluttering (`TwinDeclutterer`), and structured
//! `MetricReport` degeneracy/cluster-area diagnostics.

use egraph::core::DeterministicRng;
use egraph::metrics::{
    ClusterAreaConfig, LayoutDegeneracy, layout_degeneracy, neighborhood_preservation_2hop,
};
use egraph::prelude::*;

/// Builds a deterministic twin-heavy hub-and-clique graph where each clique hub
/// attaches multiple structural-twin leaf sets that collapse under `RN-tsNET`.
fn make_planted_twin_hub_clique_graph() -> (Graph<()>, Vec<u32>) {
    let mut edges = Vec::new();
    let mut labels = Vec::new();

    // Three 4-cliques connected in a triangle of bridges, each with 12 twin leaves
    // attached to its primary hub and 4 twin leaves attached to a secondary hub.
    let num_clusters = 3usize;
    let mut clique_anchors = Vec::with_capacity(num_clusters);
    let mut next_id = 0u32;

    for c in 0..num_clusters {
        let base = next_id;
        next_id += 4;
        for _ in 0..4 {
            labels.push(c as u32);
        }
        for i in 0..4u32 {
            for j in (i + 1)..4u32 {
                edges.push((base + i, base + j));
            }
        }
        clique_anchors.push(base);

        // Primary hub structural twins (degree 1, identical 1-hop and 2-hop sets).
        for _ in 0..12 {
            let leaf = next_id;
            next_id += 1;
            labels.push(c as u32);
            edges.push((base, leaf));
        }

        // Secondary hub structural twins (degree 1 attached to `base + 1`).
        for _ in 0..4 {
            let leaf = next_id;
            next_id += 1;
            labels.push(c as u32);
            edges.push((base + 1, leaf));
        }
    }

    // Bridge edges connecting the three clique clusters.
    edges.push((clique_anchors[0], clique_anchors[1]));
    edges.push((clique_anchors[1], clique_anchors[2]));
    edges.push((clique_anchors[2], clique_anchors[0]));

    let graph = Graph::<()>::from_unweighted_edges(next_id as usize, &edges, false, false)
        .expect("valid twin-heavy hub-clique graph");
    (graph, labels)
}

/// Builds a deterministic medium clustered graph (`n = 132 > 120`) to exercise
/// `L-tsNET` Partial BFS `k = 120` truncation and `graph t-SNE` 1-hop affinities.
fn make_medium_clustered_graph(communities: usize, per_comm: usize, seed: u64) -> Graph<()> {
    let n = communities * per_comm;
    let mut rng = DeterministicRng::from_seed_u64(seed);
    let mut edges = Vec::new();
    for c in 0..communities {
        let base = c * per_comm;
        for i in 0..per_comm {
            let u = (base + i) as u32;
            let v = (base + (i + 1) % per_comm) as u32;
            let v2 = (base + (i + 2) % per_comm) as u32;
            edges.push((u, v));
            edges.push((u, v2));
            for j in (i + 3)..per_comm {
                if rng.next_f64() < 0.25 {
                    edges.push((u, (base + j) as u32));
                }
            }
        }
    }
    for c in 0..communities {
        let next_c = (c + 1) % communities;
        edges.push(((c * per_comm) as u32, (next_c * per_comm) as u32));
        edges.push(((c * per_comm + 1) as u32, (next_c * per_comm + 1) as u32));
    }
    Graph::<()>::from_unweighted_edges(n, &edges, false, true).expect("valid medium graph")
}

fn expected_degeneracy_scalar(deg: &LayoutDegeneracy, num_nodes: usize) -> f64 {
    let bbox_penalty = if deg.is_bbox_degenerate && num_nodes > 1 {
        1.0
    } else {
        0.0
    };
    deg.duplicate_ratio_f32
        .max(deg.zero_length_edge_ratio)
        .max(bbox_penalty)
}

fn verify_rn_tsnet_and_declutter_for_scalar<S>(graph: &Graph<()>)
where
    S: egraph::core::Scalar + 'static,
    Layout2d<S>: DefaultTsNetBackend,
    <Layout2d<S> as DefaultTsNetBackend>::Backend:
        Default + egraph::layout::TsNetRepulsion<Layout2d<S>>,
    <Layout2d<S> as DefaultTsNetBackend>::StepKernels:
        Default + egraph::layout::TsNetStepKernels<Layout2d<S>>,
{
    let n = graph.num_nodes();
    let cfg = TsNetConfig::rn_tsnet(n).with_seed(42);
    let mut solver = TsNetSolver::<Layout2d<S>>::rn_tsnet(graph, cfg).expect("rn_tsnet init");
    let mut layout = Layout2d::<S>::init(n, 42, 0.5).expect("layout init");

    assert_eq!(
        solver.run(&mut layout).expect("rn_tsnet run"),
        SolverStatus::Completed
    );
    assert_eq!(solver.current_effective_lr(), 0.0);
    assert!(layout.is_all_finite());

    let metric_cfg = MetricConfig::default();
    let targets = [
        MetricTarget::LayoutDegeneracy,
        MetricTarget::NeighborhoodPreservation2Hop,
    ];
    let inputs = MetricInputs::<Layout2d<S>>::new();

    let pre_report = evaluate_metrics_with_inputs(graph, &layout, &targets, &metric_cfg, &inputs)
        .expect("pre-declutter metrics");
    let pre_deg = pre_report
        .layout_degeneracy_detail()
        .expect("pre-declutter degeneracy detail");
    let pre_np2 = pre_report
        .neighborhood_preservation_2hop
        .expect("pre-declutter NP2");
    assert!(
        pre_deg.near_collision_ratio > 0.0,
        "expected structural twin collisions before decluttering, got {pre_deg:?}"
    );

    let mut declutter =
        TwinDeclutterer::<S>::new(TwinDeclutterConfig::new()).expect("twin declutterer");
    declutter.apply(&mut layout).expect("declutter apply");
    assert!(
        declutter.last_moved_count() > 0,
        "expected TwinDeclutterer::last_moved_count() > 0"
    );
    assert!(layout.is_all_finite());

    let post_report = evaluate_metrics_with_inputs(graph, &layout, &targets, &metric_cfg, &inputs)
        .expect("post-declutter metrics");
    let post_deg = post_report
        .layout_degeneracy_detail()
        .expect("post-declutter degeneracy detail");
    let direct_deg = layout_degeneracy(graph, &layout).expect("direct layout_degeneracy");
    assert_eq!(post_deg, &direct_deg);
    assert_eq!(
        post_report.layout_degeneracy.map(f64::to_bits),
        Some(expected_degeneracy_scalar(post_deg, n).to_bits())
    );

    assert!(
        post_deg.near_collision_ratio < 0.01,
        "expected near_collision_ratio < 0.01 after decluttering, got {}",
        post_deg.near_collision_ratio
    );
    assert_eq!(
        post_deg.zero_length_edges, 0,
        "expected zero_length_edges == 0 after decluttering, got {}",
        post_deg.zero_length_edges
    );

    let post_np2 = post_report
        .neighborhood_preservation_2hop
        .expect("post-declutter NP2");
    let np2_delta = post_np2 - pre_np2;
    assert!(
        np2_delta >= -0.005,
        "expected post-declutter NP2 delta >= -0.005, got {np2_delta} (pre={pre_np2}, post={post_np2})"
    );
}

#[test]
fn rn_tsnet_planted_twin_declutter_f64_and_f32() {
    let (graph, _labels) = make_planted_twin_hub_clique_graph();
    verify_rn_tsnet_and_declutter_for_scalar::<f64>(&graph);
    verify_rn_tsnet_and_declutter_for_scalar::<f32>(&graph);
}

#[test]
fn graph_tsne_and_l_tsnet_facade_workflows() {
    // 1. graph t-SNE (`w2 = 0.0` exact 1-hop row-normalized affinities).
    let (twin_graph, _) = make_planted_twin_hub_clique_graph();
    let n_twin = twin_graph.num_nodes();
    let gt_cfg = TsNetConfig::graph_tsne(n_twin).with_seed(42);

    let mut gt_solver =
        TsNetSolver::<Layout2d<f64>>::graph_tsne(&twin_graph, gt_cfg).expect("graph_tsne init");
    assert!(gt_solver.probabilities_csr().is_none());
    assert!(matches!(
        gt_solver.affinity_ir(),
        TsNetAffinityIr::UndirectedFactorized12Hop { .. }
    ));
    let gt_probs = gt_solver
        .to_sparse_probabilities()
        .expect("gt_solver to_sparse_probabilities");
    assert_eq!(gt_probs.indptr().len(), n_twin + 1);
    // Undirected simple graph 1-hop affinities contain only direct edges (`2 * |E|`).
    assert_eq!(gt_probs.indices().len(), twin_graph.num_edges() * 2);
    assert_eq!(gt_solver.num_edges(), twin_graph.num_edges() * 2);
    assert_eq!(gt_solver.num_undirected_edges(), twin_graph.num_edges());

    let rn_1hop_cfg = TsNetConfig::rn_tsnet(n_twin).with_seed(42);
    let rn_1hop_solver =
        TsNetSolver::<Layout2d<f64>>::rn_tsnet_with_options(&twin_graph, 0.0, Some(0), rn_1hop_cfg)
            .expect("rn 1hop init");
    assert!(rn_1hop_solver.probabilities_csr().is_none());
    assert_eq!(
        gt_probs,
        rn_1hop_solver
            .to_sparse_probabilities()
            .expect("rn_1hop_solver to_sparse_probabilities"),
        "graph_tsne must match rn_tsnet_with_options configured with w2=0 and max_2hop=Some(0)"
    );

    let rn_2hop_solver = TsNetSolver::<Layout2d<f64>>::rn_tsnet(
        &twin_graph,
        TsNetConfig::rn_tsnet(n_twin).with_seed(42),
    )
    .expect("rn 2hop init");
    assert!(rn_2hop_solver.probabilities_csr().is_none());
    assert!(
        rn_2hop_solver.num_edges() > gt_probs.indices().len(),
        "expected 1+2-hop rn_tsnet to include 2-hop neighbors beyond 1-hop graph_tsne"
    );

    let mut gt_layout = Layout2d::<f64>::init(n_twin, 42, 0.5).expect("gt layout");
    assert_eq!(
        gt_solver.run(&mut gt_layout).expect("graph_tsne run"),
        SolverStatus::Completed
    );
    assert!(gt_layout.is_all_finite());
    assert_eq!(gt_solver.current_effective_lr(), 0.0);

    // 2. L-tsNET boundary cases: n == 0, n == 1, n == 2, and disconnected graph.
    let l_fast_cfg = TsNetConfig::l_tsnet().with_stages(vec![
        TsNetStage::new()
            .with_iterations(8)
            .with_exaggeration(4.0)
            .with_lambda_c(0.1)
            .with_lambda_r(0.0),
        TsNetStage::new()
            .with_iterations(8)
            .with_exaggeration(1.0)
            .with_lambda_c(0.01)
            .with_lambda_r(0.6),
    ]);

    let g0 = Graph::<()>::from_unweighted_edges(0, &[], false, false).expect("g0");
    let mut s0 = TsNetSolver::<Layout2d<f64>>::l_tsnet(&g0, 1, 1.0, l_fast_cfg.clone())
        .expect("l_tsnet n=0");
    let mut l0 = Layout2d::<f64>::zeros(0);
    assert_eq!(s0.run(&mut l0).expect("run n=0"), SolverStatus::Converged);

    let g1 = Graph::<()>::from_unweighted_edges(1, &[], false, false).expect("g1");
    let mut s1 = TsNetSolver::<Layout2d<f64>>::l_tsnet(&g1, 1, 1.0, l_fast_cfg.clone())
        .expect("l_tsnet n=1");
    let mut l1 = Layout2d::<f64>::from_xy(vec![2.25], vec![-1.5]).expect("l1");
    assert_eq!(s1.run(&mut l1).expect("run n=1"), SolverStatus::Converged);
    assert_eq!((l1.x(), l1.y()), (&[2.25][..], &[-1.5][..]));

    let g2 = Graph::<()>::from_unweighted_edges(2, &[(0, 1)], false, false).expect("g2");
    let (k2, p2) = l_tsnet_knn_params(2).expect("l_tsnet params n=2");
    let mut s2 = TsNetSolver::<Layout2d<f64>>::l_tsnet(&g2, k2, p2, l_fast_cfg.clone())
        .expect("l_tsnet n=2");
    let mut l2 = Layout2d::<f64>::init(2, 7, 0.5).expect("l2");
    assert_eq!(s2.run(&mut l2).expect("run n=2"), SolverStatus::Completed);
    assert!(l2.is_all_finite());

    let g_disc = Graph::<()>::from_unweighted_edges(
        8,
        &[(0, 1), (1, 2), (2, 0), (4, 5), (5, 6), (6, 7), (7, 4)],
        false,
        false,
    )
    .expect("disconnected");
    let (kd, pd) = l_tsnet_knn_params(8).expect("l_tsnet params n=8");
    let mut s_disc = TsNetSolver::<Layout2d<f64>>::l_tsnet(&g_disc, kd, pd, l_fast_cfg)
        .expect("l_tsnet disconnected");
    let mut l_disc = Layout2d::<f64>::init(8, 11, 0.5).expect("l_disc");
    assert_eq!(
        s_disc.run(&mut l_disc).expect("run disconnected"),
        SolverStatus::Completed
    );
    assert!(l_disc.is_all_finite());

    // 3. L-tsNET on a medium graph (`n = 132 > 120`, exercising `k = 120` Partial BFS).
    let med_graph = make_medium_clustered_graph(4, 33, 99);
    let n_med = med_graph.num_nodes();
    let (k_med, p_med) = l_tsnet_knn_params(n_med).expect("l_tsnet params medium");
    let med_cfg = TsNetConfig::l_tsnet().with_stages(vec![
        TsNetStage::new()
            .with_iterations(40)
            .with_exaggeration(4.0)
            .with_lambda_c(0.1)
            .with_lambda_r(0.0),
        TsNetStage::new()
            .with_iterations(40)
            .with_exaggeration(1.0)
            .with_lambda_c(0.01)
            .with_lambda_r(0.6),
    ]);
    let mut s_med = TsNetSolver::<Layout2d<f64>>::l_tsnet(&med_graph, k_med, p_med, med_cfg)
        .expect("l_tsnet medium");
    let mut l_med = Layout2d::<f64>::init(n_med, 42, 0.5).expect("l_med");
    assert_eq!(
        s_med.run(&mut l_med).expect("run medium"),
        SolverStatus::Completed
    );
    assert!(l_med.is_all_finite());
    assert_eq!(s_med.current_effective_lr(), 0.0);
    let np2_med = neighborhood_preservation_2hop(&med_graph, &l_med).expect("medium NP2");
    assert!(
        np2_med > 0.25,
        "expected medium L-tsNET NP2 > 0.25, got {np2_med}"
    );
}

#[test]
fn evaluate_metrics_with_inputs_populates_degeneracy_and_cluster_area_subreports() {
    let (graph, labels) = make_planted_twin_hub_clique_graph();
    let n = graph.num_nodes();

    let mut solver =
        TsNetSolver::<Layout2d<f64>>::rn_tsnet(&graph, TsNetConfig::rn_tsnet(n).with_seed(42))
            .expect("rn_tsnet");
    let mut layout = Layout2d::<f64>::init(n, 42, 0.5).expect("init layout");
    assert_eq!(
        solver.run(&mut layout).expect("run"),
        SolverStatus::Completed
    );
    let mut declutter =
        TwinDeclutterer::<f64>::new(TwinDeclutterConfig::new()).expect("declutterer");
    declutter.apply(&mut layout).expect("declutter");

    let cfg = MetricConfig::new().with_cluster_area(ClusterAreaConfig::new());

    // Unrequested sub-reports must remain `None`.
    let base_inputs = MetricInputs::<Layout2d<f64>>::new().with_labels(Some(&labels));
    let unrelated = evaluate_metrics_with_inputs(
        &graph,
        &layout,
        &[MetricTarget::NeighborhoodPreservation2Hop],
        &cfg,
        &base_inputs,
    )
    .expect("unrelated metrics");
    assert!(unrelated.layout_degeneracy.is_none());
    assert!(unrelated.layout_degeneracy_detail.is_none());
    assert!(unrelated.layout_degeneracy_detail().is_none());
    assert!(unrelated.cluster_area_faithfulness.is_none());
    assert!(unrelated.cluster_area_report.is_none());
    assert!(unrelated.cluster_area_report().is_none());

    // Requesting both `LayoutDegeneracy` and `ClusterAreaFaithfulness` populates sub-reports
    // and keeps scalar summaries bit-identical.
    let node_weights: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * ((i % 4) as f64)).collect();
    let weighted_inputs = MetricInputs::<Layout2d<f64>>::new()
        .with_labels(Some(&labels))
        .with_node_weights(Some(&node_weights));
    let report = evaluate_metrics_with_inputs(
        &graph,
        &layout,
        &[
            MetricTarget::LayoutDegeneracy,
            MetricTarget::ClusterAreaFaithfulness,
        ],
        &cfg,
        &weighted_inputs,
    )
    .expect("full report");

    let deg_detail = report
        .layout_degeneracy_detail
        .as_ref()
        .expect("layout_degeneracy_detail populated");
    assert_eq!(report.layout_degeneracy_detail(), Some(deg_detail));
    assert_eq!(
        report.layout_degeneracy.map(f64::to_bits),
        Some(expected_degeneracy_scalar(deg_detail, n).to_bits())
    );
    assert_eq!(deg_detail.num_nodes, n);
    assert!(deg_detail.near_collision_ratio < 0.01);
    assert_eq!(deg_detail.zero_length_edges, 0);

    let area_report = report
        .cluster_area_report
        .as_ref()
        .expect("cluster_area_report populated");
    assert_eq!(report.cluster_area_report(), Some(area_report));
    assert_eq!(
        report.cluster_area_faithfulness.map(f64::to_bits),
        Some(area_report.caf.to_bits())
    );
    assert_eq!(area_report.num_clusters, 3);
    assert_eq!(area_report.num_nodes, n);
    assert!(area_report.caf.is_finite());
    assert!(area_report.spatial_coherence.is_finite());
    assert!(area_report.effective_boundary_r95.is_finite());
}
