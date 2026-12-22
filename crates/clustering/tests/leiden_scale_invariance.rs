use egraph_clustering::{LeidenConfig, LeidenObjective, leiden};
use egraph_core::Graph;

#[test]
fn leiden_cpm_with_default_min_quality_gain_is_scale_invariant_across_extreme_weights() {
    let edges = [
        (0u32, 1u32),
        (1, 2),
        (2, 0),
        (0, 3),
        (1, 3),
        (3, 4),
        (4, 5),
        (5, 6),
        (6, 4),
        (2, 5),
    ];
    let base_w = [3.0, 3.0, 3.0, 0.5, 0.5, 0.2, 4.0, 4.0, 4.0, 0.3];

    let mut ref_labels: Option<Vec<u32>> = None;
    let mut ref_num_comms: Option<usize> = None;

    for alpha in [1.0_f64, 1e12, 1e6, 1e-6, 1e-9, 1e-12] {
        let ws: Vec<f64> = base_w.iter().map(|&w| w * alpha).collect();
        let g = Graph::from_edges(7, &edges, Some(&ws), false, false).unwrap();
        let cfg = LeidenConfig::new()
            .with_objective(LeidenObjective::Cpm)
            .with_resolution(0.6 * alpha)
            .with_randomness(0.5)
            .with_seed(17);
        let res = leiden(&g, &cfg).unwrap();

        if let (Some(rl), Some(rc)) = (ref_labels.as_ref(), ref_num_comms) {
            assert_eq!(
                res.num_communities, rc,
                "CPM community count drifted at alpha={alpha}: got {} (labels={:?}), expected {} (labels={:?})",
                res.num_communities, res.labels, rc, rl
            );
            assert_eq!(
                &res.labels, rl,
                "CPM labels drifted at alpha={alpha}: got {:?}, expected {:?}",
                res.labels, rl
            );
        } else {
            assert!(
                res.num_communities < 7,
                "expected non-trivial baseline CPM partition at alpha={alpha}"
            );
            ref_labels = Some(res.labels);
            ref_num_comms = Some(res.num_communities);
        }
    }
}
