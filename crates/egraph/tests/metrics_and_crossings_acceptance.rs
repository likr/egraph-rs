#![cfg(all(feature = "spatial", feature = "metrics"))]

use std::collections::BTreeSet;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_3};

use egraph::core::{DeterministicRng, Graph, Layout2d, ManifoldKind, ManifoldLayout2d};
use egraph::metrics::{
    ClusterAreaConfig, MetricConfig, MetricTarget, RtaWeighting, cluster_area_faithfulness,
    cluster_area_faithfulness_detail, degree_relative_neighborhood_edges,
    degree_relative_neighborhood_preservation, evaluate_metrics, evaluate_metrics_with_communities,
    landmark_stratified_rta_detail_with_weighting, landmark_stratified_rta_with_weighting,
};
use egraph::spatial::{
    TorusView, crossing_edges_hyperbolic, crossing_edges_spherical, hyperbolic_crossing_number,
    spherical_crossing_number, torus_crossing_edges, torus_crossing_number,
};

#[cfg(feature = "eval-baselines")]
use egraph::core::NodeExtents2d;
#[cfg(feature = "eval-baselines")]
use egraph::metrics::{sprawlter_nn, sprawlter_nn_detail};

#[test]
fn t50_rta_weighting_boundary_continuity_and_low_budget() {
    // 64-node path with a localized distortion near one end so short-range and long-range
    // octave strata have strongly different accuracies and imbalanced pair counts.
    let n = 64usize;
    let edges: Vec<(u32, u32)> = (0..n - 1).map(|i| (i as u32, (i + 1) as u32)).collect();
    let graph = Graph::<f64>::from_edges(n, &edges, None, false, false).expect("valid path");

    let mut xs: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut ys = vec![0.0_f64; n];
    // Fold only the first 10 vertices back and forth while preserving large-scale order.
    for i in 0..10 {
        xs[i] = ((i * 7) % 10) as f64 * 0.8;
        ys[i] = if i % 2 == 0 { 0.4 } else { -0.4 };
    }
    let layout = Layout2d::from_xy(xs, ys).expect("valid layout");

    let eval_rta = |budget: usize, seed: u64, w: RtaWeighting| {
        landmark_stratified_rta_detail_with_weighting(&graph, &layout, 6, budget, 1, seed, w)
            .expect("rta")
    };
    let exact_micro = eval_rta(1_000_000, 42, RtaWeighting::MicroPopulation);
    assert!(exact_micro.is_exact);
    let total_comparable = exact_micro.num_triplets;
    let n_strata = exact_micro.num_strata;
    assert!(total_comparable > 200 && n_strata >= 4);

    let exact_macro = eval_rta(1_000_000, 42, RtaWeighting::MacroOctave);
    assert!(exact_macro.is_exact);
    assert!((exact_micro.rta - exact_macro.rta).abs() >= 1e-3);

    // Continuity across total_comparable == num_triplets boundary (no S * Cov jump).
    let at_boundary = eval_rta(total_comparable, 42, RtaWeighting::MicroPopulation);
    assert!(at_boundary.is_exact && (at_boundary.rta - exact_micro.rta).abs() < 1e-12);

    let below_micro = eval_rta(total_comparable - 1, 42, RtaWeighting::MicroPopulation);
    assert!(!below_micro.is_exact && (below_micro.rta - exact_micro.rta).abs() < 0.03);

    let below_macro = eval_rta(total_comparable - 1, 42, RtaWeighting::MacroOctave);
    assert!(!below_macro.is_exact && (below_macro.rta - exact_macro.rta).abs() < 0.03);

    // Low-budget regime (num_triplets < n_strata): unbiased over seeds without truncation.
    let low_budget = 2usize;
    assert!(low_budget < n_strata);
    let (mut sum_micro, mut sum_macro) = (0.0_f64, 0.0_f64);
    let n_seeds = 48usize;
    for s in 1..=n_seeds {
        let m = landmark_stratified_rta_with_weighting(
            &graph,
            &layout,
            6,
            low_budget,
            1,
            s as u64,
            RtaWeighting::MicroPopulation,
        )
        .expect("low micro");
        let a = landmark_stratified_rta_with_weighting(
            &graph,
            &layout,
            6,
            low_budget,
            1,
            s as u64,
            RtaWeighting::MacroOctave,
        )
        .expect("low macro");
        assert!((0.0..=1.0).contains(&m) && (0.0..=1.0).contains(&a));
        sum_micro += m;
        sum_macro += a;
    }
    let mean_micro = sum_micro / (n_seeds as f64);
    let mean_macro = sum_macro / (n_seeds as f64);
    assert!(
        (mean_micro - exact_micro.rta).abs() < 0.15,
        "low-budget micro mean {mean_micro} far from exact {}",
        exact_micro.rta
    );
    assert!(
        (mean_macro - exact_macro.rta).abs() < 0.15,
        "low-budget macro mean {mean_macro} far from exact {}",
        exact_macro.rta
    );

    // Dispatcher integration via MetricConfig::with_rta_weighting.
    let cfg = MetricConfig::default()
        .with_rta_num_landmarks(6)
        .with_rta_num_triplets(1_000_000)
        .with_rta_min_degree(1)
        .with_rta_seed(42)
        .with_rta_weighting(RtaWeighting::MacroOctave);
    let rep = evaluate_metrics(
        &graph,
        &layout,
        &[MetricTarget::LandmarkStratifiedRta],
        &cfg,
    )
    .expect("dispatcher macro rta");
    assert!((rep.landmark_stratified_rta.unwrap() - exact_macro.rta).abs() < 1e-12);
}

#[test]
fn t51_cluster_area_caf_raw_vs_caf_pareto_monotonicity() {
    // 3-cluster Pareto counterexample:
    // Cluster 0: small target weight p_0 (~4%) occupying a large disk (large q_0).
    // Cluster 1: large target weight p_1 (~84%), well-resolved (s_1 ~ 1).
    // Cluster 2: medium target weight p_2 (~12%), collapsed to a point (s_2 ~ 0).
    // Improving Cluster 0 from mixed/interleaved (s_0 low) to resolved (s_0 high) while
    // leaving Clusters 1 and 2 untouched increases caf_raw monotonically while CAF_norm can drop.
    let mut rng = DeterministicRng::from_seed_u64(42);
    let n0 = 40usize;
    let n1 = 840usize;
    let n2 = 120usize;

    let mut xs_base = Vec::with_capacity(n0 + n1 + n2);
    let mut ys_base = Vec::with_capacity(n0 + n1 + n2);
    let mut labels = Vec::with_capacity(n0 + n1 + n2);

    // Cluster 1: resolved square patch centered at (0, 0) (kept identical in A and B).
    for i in 0..n1 {
        let gx = (i % 30) as f64 * 0.08 - 1.16;
        let gy = (i / 30) as f64 * 0.08 - 1.12;
        xs_base.push(gx);
        ys_base.push(gy);
        labels.push(1);
    }
    // Cluster 2: collapsed to a single point at (8.0, 0.0) (kept identical in A and B).
    for _ in 0..n2 {
        xs_base.push(8.0);
        ys_base.push(0.0);
        labels.push(2);
    }

    // Layout A: Cluster 0 points scattered sparsely across a large remote region (low density/coherence).
    let mut xs_a = xs_base.clone();
    let mut ys_a = ys_base.clone();
    let mut labels_a = labels.clone();
    for i in 0..n0 {
        let gx = (i % 8) as f64 * 0.65 - 10.0 + (rng.next_f64() - 0.5) * 0.02;
        let gy = (i / 8) as f64 * 0.65 - 1.5 + (rng.next_f64() - 0.5) * 0.02;
        xs_a.push(gx);
        ys_a.push(gy);
        labels_a.push(0);
    }

    // Layout B: Same Clusters 1 and 2, while Cluster 0 is consolidated into a clean coherent patch
    // of high density/coherence (strict Pareto improvement for Cluster 0).
    let mut xs_b = xs_base;
    let mut ys_b = ys_base;
    let mut labels_b = labels;
    for i in 0..n0 {
        let gx = (i % 8) as f64 * 0.14 - 8.5;
        let gy = (i / 8) as f64 * 0.14 - 0.35;
        xs_b.push(gx);
        ys_b.push(gy);
        labels_b.push(0);
    }

    let lay_a = Layout2d::from_xy(xs_a, ys_a).expect("layout A");
    let lay_b = Layout2d::from_xy(xs_b, ys_b).expect("layout B");
    let cfg = ClusterAreaConfig::default();
    let rep_a = cluster_area_faithfulness(&lay_a, &labels_a, &cfg).expect("caf A");
    let rep_b = cluster_area_faithfulness(&lay_b, &labels_b, &cfg).expect("caf B");

    assert!((0.0..=1.0).contains(&rep_a.caf_raw));
    assert!((0.0..=1.0).contains(&rep_b.caf_raw));
    assert!(
        rep_b.caf_raw > rep_a.caf_raw,
        "caf_raw must strictly increase under Cluster 0 Pareto improvement: {} vs {}",
        rep_a.caf_raw,
        rep_b.caf_raw
    );
    // Also verify metric dispatcher carries ClusterAreaReport.caf_raw cleanly.
    let g = Graph::<f64>::from_edges(lay_b.len(), &[(0, 1)], None, false, false).expect("graph");
    let m_rep = evaluate_metrics_with_communities(
        &g,
        &lay_b,
        &[MetricTarget::ClusterAreaFaithfulness],
        &MetricConfig::default(),
        Some(&labels_b),
    )
    .expect("dispatcher caf");
    let ca_rep = m_rep.cluster_area_report.expect("cluster_area_report");
    assert!((ca_rep.caf_raw - rep_b.caf_raw).abs() < 1e-12);
}

#[test]
fn t81_hyperbolic_rho25_and_spherical_coplanar_crossings() {
    let g = Graph::<f64>::from_edges(4, &[(0, 1), (2, 3)], None, false, false).expect("2-edge");

    // Hyperbolic Lorentz layout at rho = 25 with exact pi/3 crossing angle and poincare_eps = 1e-15.
    let mut lor = ManifoldLayout2d::<f64>::from_xy(
        ManifoldKind::HyperbolicLorentz,
        vec![
            8033232360.311239,
            161351785185.57742,
            46362870566.627785,
            123022146979.26086,
        ],
        vec![0.0, 0.0, -1.8440100998683988, 1.8440100998683988],
    )
    .expect("lorentz rho=25");
    lor.set_poincare_eps(1e-15).expect("set poincare eps");

    assert_eq!(hyperbolic_crossing_number(&g, &lor).expect("hcnt"), 1);
    let hpairs = crossing_edges_hyperbolic(&g, &lor).expect("hpairs");
    assert_eq!(hpairs.len(), 1);
    let ang = hpairs[0].angle_rad.expect("angle_rad");
    assert!(
        (ang - FRAC_PI_3).abs() < 1e-12,
        "rho=25 expected pi/3, got {ang}"
    );
    assert!((hpairs[0].cos_sq - 0.25).abs() < 1e-12);

    // Disjoint Poincaré chords near boundary (r ~ 1 - 2e-7): zero 1e-5 clamping false crossings.
    let mut no_false = ManifoldLayout2d::<f64>::zeros(ManifoldKind::HyperbolicPoincare, 4);
    no_false.set_poincare_eps(1e-12).expect("eps");
    no_false.set_point(0, 1.0 - 2e-7, -0.002).unwrap();
    no_false.set_point(1, 1.0 - 2e-7, 0.002).unwrap();
    no_false.set_point(2, 1.0 - 5e-7, -0.001).unwrap();
    no_false.set_point(3, 1.0 - 5e-7, 0.001).unwrap();
    assert_eq!(hyperbolic_crossing_number(&g, &no_false).unwrap(), 0);
    assert!(crossing_edges_hyperbolic(&g, &no_false).unwrap().is_empty());

    // Spherical coplanar overlapping great-circle arcs -> 1 crossing with angle 0.0.
    let sph_ov = ManifoldLayout2d::<f64>::from_xy(
        ManifoldKind::Spherical,
        vec![0.0, 2.0, 1.0, 3.0],
        vec![FRAC_PI_2; 4],
    )
    .expect("sph overlap");
    assert_eq!(spherical_crossing_number(&g, &sph_ov).unwrap(), 1);
    let spairs = crossing_edges_spherical(&g, &sph_ov).unwrap();
    assert_eq!(spairs.len(), 1);
    assert_eq!(spairs[0].angle_rad, Some(0.0));
    assert!((spairs[0].cos_sq - 1.0).abs() < 1e-12);

    // Spherical coplanar disjoint and single-endpoint-touching arcs -> 0 crossings.
    let sph_disj = ManifoldLayout2d::<f64>::from_xy(
        ManifoldKind::Spherical,
        vec![0.0, 1.0, 1.5, 2.5],
        vec![FRAC_PI_2; 4],
    )
    .expect("sph disjoint");
    assert_eq!(spherical_crossing_number(&g, &sph_disj).unwrap(), 0);
}

#[cfg(feature = "eval-baselines")]
#[test]
fn t82_sprawlter_nn_detail_pathologies() {
    // 1. Overlap-reward / clamp-masking paradox: slight overlap yields A_NN < 1.0 so clamp
    // masks the penalty, whereas sprawlter_nn_detail exposes clamp_masked and unclamped_score.
    let lay_mask = Layout2d::from_xy(vec![0.0, 0.9], vec![0.0, 0.0]).unwrap();
    let radii_mask = vec![0.5_f64, 0.5_f64];
    let det_mask =
        sprawlter_nn_detail(&lay_mask, NodeExtents2d::from_radii(&radii_mask).unwrap()).unwrap();
    assert_eq!(det_mask.overlap_count, 1);
    assert!(det_mask.a_nn_unclamped < 1.0);
    assert!(det_mask.clamp_masked);
    assert!((det_mask.a_nn - 1.0).abs() < 1e-12);
    assert!(det_mask.unclamped_score > det_mask.sprawlter_nn);

    // 2. 1-ULP contact jump (+0.20 * m_ij^0.7): touching vs 1e-12 interior overlap.
    let lay_sep = Layout2d::from_xy(vec![0.0, 1.0 + 1e-12], vec![0.0, 0.0]).unwrap();
    let lay_ov = Layout2d::from_xy(vec![0.0, 1.0 - 1e-12], vec![0.0, 0.0]).unwrap();
    let d_sep =
        sprawlter_nn_detail(&lay_sep, NodeExtents2d::from_radii(&radii_mask).unwrap()).unwrap();
    let d_ov =
        sprawlter_nn_detail(&lay_ov, NodeExtents2d::from_radii(&radii_mask).unwrap()).unwrap();
    assert_eq!(d_sep.overlap_count, 0);
    assert_eq!(d_sep.a_nn_unclamped, 0.0);
    assert_eq!(d_ov.overlap_count, 1);
    assert!(d_ov.a_nn_unclamped >= 0.20 - 1e-6);

    // 3. eps^(-0.7) sensitivity when adding a tiny disjoint eps x eps box while A_NN > 0.
    let lay_2 = Layout2d::from_xy(vec![0.0, 0.2], vec![0.0, 0.0]).unwrap();
    let s_2 = sprawlter_nn(&lay_2, NodeExtents2d::from_radii(&[0.5, 0.5]).unwrap()).unwrap();
    let lay_3 = Layout2d::from_xy(vec![0.0, 0.2, 5.0], vec![0.0, 0.0, 0.0]).unwrap();
    let s_3 = sprawlter_nn(
        &lay_3,
        NodeExtents2d::from_radii(&[0.5, 0.5, 1e-3]).unwrap(),
    )
    .unwrap();
    assert!(
        s_3 > 100.0 * s_2,
        "expected eps^(-0.7) blowup: s_2={s_2}, s_3={s_3}"
    );
}

#[test]
fn t88_torus_crossing_at_1e165_edge_scale() {
    let g = Graph::<f64>::from_edges(4, &[(0, 1), (2, 3)], None, false, false).expect("2-edge");
    let s = 1e-165_f64;
    let layout = Layout2d::from_xy(vec![s, 3.0 * s, s, 3.0 * s], vec![s, 3.0 * s, 3.0 * s, s])
        .expect("1e-165 torus coords");
    let view = TorusView::new(&layout, 1.0, 1.0).expect("torus view");

    assert_eq!(torus_crossing_number(&g, &view).unwrap(), 1);
    let pairs = torus_crossing_edges(&g, &view).unwrap();
    assert_eq!(pairs.len(), 1);
    let ang = pairs[0].angle_rad.expect("angle");
    assert!(
        (ang - FRAC_PI_2).abs() < 1e-12,
        "expected pi/2 at 1e-165 scale, got {ang}"
    );
    assert!(pairs[0].cos_sq < 1e-12);
}

fn brute_force_drng_edges(pts: &[[f64; 2]], deg: &[usize]) -> BTreeSet<(u32, u32)> {
    let n = pts.len();
    let mut out = BTreeSet::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let d_ij_sq = (pts[i][0] - pts[j][0]).powi(2) + (pts[i][1] - pts[j][1]).powi(2);
            if d_ij_sq <= 0.0 {
                continue;
            }
            let k_uv = deg[i].min(deg[j]);
            let mut count = 0usize;
            for k in 0..n {
                if k == i || k == j {
                    continue;
                }
                let d_ik_sq = (pts[i][0] - pts[k][0]).powi(2) + (pts[i][1] - pts[k][1]).powi(2);
                let d_jk_sq = (pts[j][0] - pts[k][0]).powi(2) + (pts[j][1] - pts[k][1]).powi(2);
                if d_ik_sq.max(d_jk_sq) < d_ij_sq * (1.0 - 1e-12) {
                    count += 1;
                    if count > k_uv {
                        break;
                    }
                }
            }
            if count <= k_uv {
                out.insert((i as u32, j as u32));
            }
        }
    }
    out
}

#[test]
fn t90_high_degree_hub_drng_exact_parity() {
    // N = 380 with two hubs (deg >= 329 >= 319) to exercise retry schedule & Pass 2b.
    let n = 380usize;
    let hub_deg = 330usize;
    let mut edges: Vec<(u32, u32)> = (1..=hub_deg).map(|v| (0_u32, v as u32)).collect();
    for v in 2..=hub_deg {
        edges.push((1_u32, v as u32));
    }
    for u in 2..(n - 1) {
        edges.push((u as u32, (u + 1) as u32));
    }
    let graph = Graph::<f64>::from_edges(n, &edges, None, false, false).expect("hub graph");
    assert!(graph.degree(0) >= 256);
    assert!(graph.degree(1) >= 256);

    let layout = Layout2d::<f64>::init(n, 77, 10.0).expect("layout");
    let pts: Vec<[f64; 2]> = (0..n).map(|i| [layout.x()[i], layout.y()[i]]).collect();
    let deg: Vec<usize> = (0..n).map(|i| graph.degree(i)).collect();

    let oracle_edges = brute_force_drng_edges(&pts, &deg);
    let got_edges: BTreeSet<(u32, u32)> = degree_relative_neighborhood_edges(&graph, &layout)
        .expect("drng edges")
        .into_iter()
        .collect();
    assert_eq!(
        got_edges, oracle_edges,
        "dRNG edge discrepancy on hub graph"
    );

    let q_got = degree_relative_neighborhood_preservation(&graph, &layout).expect("q_drng");
    let rep = evaluate_metrics(
        &graph,
        &layout,
        &[MetricTarget::DegreeRelativeNeighborhoodPreservation],
        &MetricConfig::default(),
    )
    .expect("dispatcher drng");
    assert!((q_got - rep.degree_relative_neighborhood_preservation.unwrap()).abs() < 1e-12);
}

#[test]
fn t91_mec_l_shape_centering_escape_invariance() {
    // n = 11 L-shape (plus symmetric arms for Q_0.95 outlier separation) where coordinate-wise
    // median coincides with vertex 0 at (0, 0), trapping naive Weiszfeld while Vardi-Zhang
    // escapes cleanly to the true L1 geometric median.
    let mut xs_trapped = vec![0.0_f64];
    let mut ys_trapped = vec![0.0_f64];
    let mut labels = vec![0_u32];
    for _copy in 0..2 {
        for i in 1..=5 {
            xs_trapped.push(i as f64);
            ys_trapped.push(0.0);
            labels.push(0);
            xs_trapped.push(0.0);
            ys_trapped.push(i as f64);
            labels.push(1);
        }
    }
    // Single outlier inside 1.5*r0 from (0, 0) (trapped) but outside 1.5*r0 from true L1 median.
    xs_trapped.push(-5.15);
    ys_trapped.push(-5.15);
    labels.push(1);

    let mut xs_escaped = xs_trapped.clone();
    let mut ys_escaped = ys_trapped.clone();
    xs_escaped[0] = 1e-8;
    ys_escaped[0] = 1e-8;

    let lay_trapped = Layout2d::from_xy(xs_trapped, ys_trapped).expect("trapped layout");
    let lay_escaped = Layout2d::from_xy(xs_escaped, ys_escaped).expect("escaped layout");

    let cfg = ClusterAreaConfig::default().with_boundary_r95(1.0);
    let rep_trapped =
        cluster_area_faithfulness_detail(&lay_trapped, &labels, &cfg).expect("detail trapped");
    let rep_escaped =
        cluster_area_faithfulness_detail(&lay_escaped, &labels, &cfg).expect("detail escaped");

    assert!((rep_trapped.report.caf - rep_escaped.report.caf).abs() < 1e-6);
    assert!((rep_trapped.report.caf_raw - rep_escaped.report.caf_raw).abs() < 1e-6);
    assert!((rep_trapped.report.in_frac - rep_escaped.report.in_frac).abs() < 1e-6);
    assert!(
        (rep_trapped.report.effective_boundary_r95 - rep_escaped.report.effective_boundary_r95)
            .abs()
            < 1e-6
    );
}
