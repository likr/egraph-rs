use super::super::*;
use crate::{
    ClusterAreaConfig, cluster_area_faithfulness, cluster_area_faithfulness_with_weights,
    layout_degeneracy,
};
use egraph_core::{
    CoreResult, Graph, Layout2d, Layout3d, LayoutStorage, ManifoldKind, ManifoldLayout2d,
    MetricSpace,
};

struct ExternalMetricStub {
    coords: Vec<[f64; 2]>,
}

impl LayoutStorage for ExternalMetricStub {
    type Scalar = f64;

    fn len(&self) -> usize {
        self.coords.len()
    }

    fn validate_finite(&self) -> CoreResult<()> {
        Ok(())
    }
}

impl MetricSpace for ExternalMetricStub {
    fn distance(&self, i: usize, j: usize) -> f64 {
        let dx = self.coords[i][0] - self.coords[j][0];
        let dy = self.coords[i][1] - self.coords[j][1];
        dx.hypot(dy)
    }
}

#[inline]
fn expected_degeneracy_scalar(deg: &crate::LayoutDegeneracy, n: usize) -> f64 {
    let bbox_penalty = if deg.is_bbox_degenerate && n > 1 {
        1.0
    } else {
        0.0
    };
    deg.duplicate_ratio_f32
        .max(deg.zero_length_edge_ratio)
        .max(bbox_penalty)
}

#[test]
fn test_detail_reports_are_none_when_unrequested() {
    let g =
        Graph::<f64>::from_edges(4, &[(0, 1), (1, 2), (2, 3), (3, 0)], None, false, false).unwrap();
    let layout = Layout2d::from_xy(vec![0.0, 1.0, 1.0, 0.0], vec![0.0, 0.0, 1.0, 1.0]).unwrap();
    let labels = [0_u32, 0, 1, 1];
    let cfg = MetricConfig::default();

    let empty = evaluate_metrics(&g, &layout, &[], &cfg).unwrap();
    assert!(empty.layout_degeneracy.is_none());
    assert!(empty.layout_degeneracy_detail.is_none());
    assert!(empty.layout_degeneracy_detail().is_none());
    assert!(empty.cluster_area_faithfulness.is_none());
    assert!(empty.cluster_area_report.is_none());
    assert!(empty.cluster_area_report().is_none());

    let unrelated = evaluate_metrics_with_communities(
        &g,
        &layout,
        &[
            MetricTarget::AspectRatio,
            MetricTarget::ScaleNormalizedStress,
        ],
        &cfg,
        Some(&labels),
    )
    .unwrap();
    assert!(unrelated.layout_degeneracy.is_none());
    assert!(unrelated.layout_degeneracy_detail.is_none());
    assert!(unrelated.layout_degeneracy_detail().is_none());
    assert!(unrelated.cluster_area_faithfulness.is_none());
    assert!(unrelated.cluster_area_report.is_none());
    assert!(unrelated.cluster_area_report().is_none());
}

#[test]
fn test_layout_degeneracy_detail_populated_and_scalar_bit_identical() {
    let cfg = MetricConfig::default();
    let g = Graph::<f64>::from_edges(
        5,
        &[(0, 1), (1, 2), (2, 3), (3, 4), (0, 2)],
        None,
        false,
        false,
    )
    .unwrap();

    // 2D Euclidean layout with exact duplicate, near-collision, and zero-length edge (0, 1).
    let l2_dup = Layout2d::from_xy(
        vec![0.0_f64, 0.0, 1e-8, 5.0, 5.0],
        vec![0.0_f64, 0.0, 0.0, 0.0, 5.0],
    )
    .unwrap();
    let rep_2d = evaluate_metrics(&g, &l2_dup, &[MetricTarget::LayoutDegeneracy], &cfg).unwrap();
    let exp_2d = layout_degeneracy(&g, &l2_dup).unwrap();
    let exp_2d_scalar = expected_degeneracy_scalar(&exp_2d, l2_dup.len());
    assert_eq!(rep_2d.layout_degeneracy_detail.as_ref(), Some(&exp_2d));
    assert_eq!(rep_2d.layout_degeneracy_detail(), Some(&exp_2d));
    assert_eq!(
        rep_2d.layout_degeneracy.map(f64::to_bits),
        Some(exp_2d_scalar.to_bits())
    );
    assert!(exp_2d.zero_length_edges >= 1);
    assert!(exp_2d.near_collision_ratio > 0.0);

    // Collinear 2D layout triggers `is_bbox_degenerate` -> `bbox_penalty = 1.0`.
    let l2_collinear = Layout2d::from_xy(vec![0.0_f64, 1.0, 2.0, 3.0, 4.0], vec![0.0; 5]).unwrap();
    let rep_col =
        evaluate_metrics(&g, &l2_collinear, &[MetricTarget::LayoutDegeneracy], &cfg).unwrap();
    let exp_col = layout_degeneracy(&g, &l2_collinear).unwrap();
    assert!(exp_col.is_bbox_degenerate);
    assert_eq!(rep_col.layout_degeneracy_detail.as_ref(), Some(&exp_col));
    assert_eq!(
        rep_col.layout_degeneracy.map(f64::to_bits),
        Some(expected_degeneracy_scalar(&exp_col, l2_collinear.len()).to_bits())
    );

    // 3D Euclidean layout.
    let l3 = Layout3d::from_xyz(
        vec![0.0_f32, 0.0, 1.0, 2.0, 2.0],
        vec![0.0_f32, 0.0, 1.0, 0.0, 1.0],
        vec![0.0_f32, 0.0, 0.5, 1.0, 0.5],
    )
    .unwrap();
    let rep_3d = evaluate_metrics(&g, &l3, &[MetricTarget::LayoutDegeneracy], &cfg).unwrap();
    let exp_3d = layout_degeneracy(&g, &l3).unwrap();
    assert_eq!(rep_3d.layout_degeneracy_detail.as_ref(), Some(&exp_3d));
    assert_eq!(
        rep_3d.layout_degeneracy.map(f64::to_bits),
        Some(expected_degeneracy_scalar(&exp_3d, l3.len()).to_bits())
    );

    // Manifold layout (non-index metric path).
    let ml = ManifoldLayout2d::<f64>::from_xy(
        ManifoldKind::Spherical,
        vec![0.0, 0.0, 0.4, 0.8, 1.2],
        vec![0.0, 0.0, 0.3, -0.2, 0.5],
    )
    .unwrap();
    let rep_ml = evaluate_metrics(&g, &ml, &[MetricTarget::LayoutDegeneracy], &cfg).unwrap();
    let exp_ml = layout_degeneracy(&g, &ml).unwrap();
    assert_eq!(rep_ml.layout_degeneracy_detail.as_ref(), Some(&exp_ml));
    assert_eq!(
        rep_ml.layout_degeneracy.map(f64::to_bits),
        Some(expected_degeneracy_scalar(&exp_ml, ml.len()).to_bits())
    );

    // External MetricSpace layout (non-index metric path).
    let ext = ExternalMetricStub {
        coords: vec![[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    };
    let rep_ext = evaluate_metrics(&g, &ext, &[MetricTarget::LayoutDegeneracy], &cfg).unwrap();
    let exp_ext = layout_degeneracy(&g, &ext).unwrap();
    assert_eq!(rep_ext.layout_degeneracy_detail.as_ref(), Some(&exp_ext));
    assert_eq!(
        rep_ext.layout_degeneracy.map(f64::to_bits),
        Some(expected_degeneracy_scalar(&exp_ext, ext.len()).to_bits())
    );
}

#[test]
fn test_cluster_area_report_populated_and_scalar_bit_identical() {
    let g = Graph::<f64>::from_edges(
        8,
        &[
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (2, 4),
        ],
        None,
        false,
        false,
    )
    .unwrap();
    let layout = Layout2d::from_xy(
        vec![0.0, 1.0, 1.0, 0.0, 5.0, 6.0, 6.0, 5.0],
        vec![0.0, 0.0, 1.0, 1.0, 5.0, 5.0, 6.0, 6.0],
    )
    .unwrap();
    let labels = [0_u32, 0, 0, 0, 1, 1, 1, 1];
    let cfg = MetricConfig::new().with_cluster_area(ClusterAreaConfig::new());

    let rep = evaluate_metrics_with_communities(
        &g,
        &layout,
        &[MetricTarget::ClusterAreaFaithfulness],
        &cfg,
        Some(&labels),
    )
    .unwrap();
    let exp = cluster_area_faithfulness(&layout, &labels, &cfg.cluster_area).unwrap();
    assert_eq!(rep.cluster_area_report.as_ref(), Some(&exp));
    assert_eq!(rep.cluster_area_report(), Some(&exp));
    assert_eq!(
        rep.cluster_area_faithfulness.map(f64::to_bits),
        Some(exp.caf.to_bits())
    );
    assert_eq!(exp.num_clusters, 2);
    assert_eq!(exp.num_nodes, 8);
    assert!(rep.layout_degeneracy.is_none());
    assert!(rep.layout_degeneracy_detail.is_none());

    // Weighted G-CAF also populates full ClusterAreaReport and matches scalar caf bit-for-bit.
    let node_weights = [1.0, 1.5, 2.0, 2.5, 1.0, 1.0, 2.0, 2.0];
    let rep_w = evaluate_metrics_with_community_weights(
        &g,
        &layout,
        &[
            MetricTarget::ClusterAreaFaithfulness,
            MetricTarget::LayoutDegeneracy,
        ],
        &cfg,
        Some(&labels),
        Some(&node_weights),
        None,
    )
    .unwrap();
    let exp_w = cluster_area_faithfulness_with_weights(
        &layout,
        &labels,
        &cfg.cluster_area,
        Some(&node_weights),
        None,
    )
    .unwrap();
    assert_eq!(rep_w.cluster_area_report.as_ref(), Some(&exp_w));
    assert_eq!(rep_w.cluster_area_report(), Some(&exp_w));
    assert_eq!(
        rep_w.cluster_area_faithfulness.map(f64::to_bits),
        Some(exp_w.caf.to_bits())
    );
    assert!(rep_w.layout_degeneracy_detail.is_some());
}
