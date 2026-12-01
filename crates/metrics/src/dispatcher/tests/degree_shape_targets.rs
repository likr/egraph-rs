use super::super::*;
use crate::{
    degree_constrained_gabriel_graph_preservation,
    degree_constrained_gabriel_graph_preservation_with_sectors,
    degree_constrained_relative_neighborhood_preservation,
    degree_constrained_relative_neighborhood_preservation_with_sectors,
    degree_gabriel_graph_preservation, degree_gabriel_graph_preservation_with_sectors,
    degree_relative_neighborhood_preservation,
    degree_relative_neighborhood_preservation_with_sectors,
};
use egraph_core::{
    CoreError, CoreResult, Graph, Layout2d, Layout3d, LayoutNd, LayoutStorage, ManifoldKind,
    ManifoldLayout2d, MetricSpace,
};

struct ExternalSpace2d {
    pts: Vec<[f64; 2]>,
}

impl LayoutStorage for ExternalSpace2d {
    type Scalar = f64;

    fn len(&self) -> usize {
        self.pts.len()
    }

    fn validate_finite(&self) -> CoreResult<()> {
        Ok(())
    }
}

impl MetricSpace for ExternalSpace2d {
    fn distance(&self, i: usize, j: usize) -> f64 {
        let dx = self.pts[i][0] - self.pts[j][0];
        let dy = self.pts[i][1] - self.pts[j][1];
        dx.hypot(dy)
    }
}

#[test]
fn test_dispatcher_degree_shape_selectivity_and_getters() {
    let g = Graph::<f64>::from_edges(
        6,
        &[(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3)],
        None,
        false,
        false,
    )
    .unwrap();
    let layout = Layout2d::from_xy(
        vec![0.0, 1.0, 0.5, 2.0, 3.0, 2.5],
        vec![0.0, 0.0, 0.8, 0.2, 0.2, 1.0],
    )
    .unwrap();
    let cfg = MetricConfig::default();

    let empty = evaluate_metrics(&g, &layout, &[], &cfg).unwrap();
    assert_eq!(empty.degree_relative_neighborhood_preservation(), None);
    assert_eq!(empty.degree_gabriel_graph_preservation(), None);
    assert_eq!(
        empty.degree_constrained_relative_neighborhood_preservation(),
        None
    );
    assert_eq!(empty.degree_constrained_gabriel_graph_preservation(), None);

    let single = evaluate_metrics(
        &g,
        &layout,
        &[MetricTarget::DegreeGabrielGraphPreservation],
        &cfg,
    )
    .unwrap();
    assert_eq!(
        single.degree_gabriel_graph_preservation,
        Some(degree_gabriel_graph_preservation(&g, &layout).unwrap())
    );
    assert_eq!(
        single.degree_gabriel_graph_preservation(),
        single.degree_gabriel_graph_preservation
    );
    assert!(single.degree_relative_neighborhood_preservation.is_none());
    assert!(
        single
            .degree_constrained_gabriel_graph_preservation
            .is_none()
    );
    assert!(
        single
            .degree_constrained_relative_neighborhood_preservation
            .is_none()
    );
    assert!(single.gabriel_graph_preservation.is_none());

    let all_four = [
        MetricTarget::DegreeRelativeNeighborhoodPreservation,
        MetricTarget::DegreeGabrielGraphPreservation,
        MetricTarget::DegreeConstrainedRelativeNeighborhoodPreservation,
        MetricTarget::DegreeConstrainedGabrielGraphPreservation,
    ];
    let rep = evaluate_metrics(&g, &layout, &all_four, &cfg).unwrap();
    assert_eq!(
        rep.degree_relative_neighborhood_preservation()
            .map(f64::to_bits),
        Some(
            degree_relative_neighborhood_preservation(&g, &layout)
                .unwrap()
                .to_bits()
        )
    );
    assert_eq!(
        rep.degree_gabriel_graph_preservation().map(f64::to_bits),
        Some(
            degree_gabriel_graph_preservation(&g, &layout)
                .unwrap()
                .to_bits()
        )
    );
    assert_eq!(
        rep.degree_constrained_relative_neighborhood_preservation()
            .map(f64::to_bits),
        Some(
            degree_constrained_relative_neighborhood_preservation(&g, &layout)
                .unwrap()
                .to_bits()
        )
    );
    assert_eq!(
        rep.degree_constrained_gabriel_graph_preservation()
            .map(f64::to_bits),
        Some(
            degree_constrained_gabriel_graph_preservation(&g, &layout)
                .unwrap()
                .to_bits()
        )
    );

    let cfg_s1 = MetricConfig::new().with_proximity_num_sectors(1);
    let rep_s1 = evaluate_metrics(&g, &layout, &all_four, &cfg_s1).unwrap();
    assert_eq!(
        rep_s1.degree_relative_neighborhood_preservation,
        Some(degree_relative_neighborhood_preservation_with_sectors(&g, &layout, 1).unwrap())
    );
    assert_eq!(
        rep_s1.degree_gabriel_graph_preservation,
        Some(degree_gabriel_graph_preservation_with_sectors(&g, &layout, 1).unwrap())
    );
    assert_eq!(
        rep_s1.degree_constrained_relative_neighborhood_preservation,
        Some(
            degree_constrained_relative_neighborhood_preservation_with_sectors(&g, &layout, 1)
                .unwrap()
        )
    );
    assert_eq!(
        rep_s1.degree_constrained_gabriel_graph_preservation,
        Some(degree_constrained_gabriel_graph_preservation_with_sectors(&g, &layout, 1).unwrap())
    );
}

#[test]
fn test_dispatcher_degree_shape_spaces_boundaries_and_sectors_error() {
    let g_unit = Graph::<()>::from_unweighted_edges(
        6,
        &[(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3)],
        false,
        false,
    )
    .unwrap();
    let all_four = [
        MetricTarget::DegreeRelativeNeighborhoodPreservation,
        MetricTarget::DegreeGabrielGraphPreservation,
        MetricTarget::DegreeConstrainedRelativeNeighborhoodPreservation,
        MetricTarget::DegreeConstrainedGabrielGraphPreservation,
    ];
    let cfg = MetricConfig::default();

    let l2_32 = Layout2d::from_xy(
        vec![0.0_f32, 1.0, 0.5, 2.0, 3.0, 2.5],
        vec![0.0_f32, 0.0, 0.8, 0.2, 0.2, 1.0],
    )
    .unwrap();
    let r2 = evaluate_metrics(&g_unit, &l2_32, &all_four, &cfg).unwrap();
    assert_eq!(
        r2.degree_gabriel_graph_preservation,
        Some(degree_gabriel_graph_preservation(&g_unit, &l2_32).unwrap())
    );

    let l3 = Layout3d::from_xyz(
        vec![0.0, 1.0, 0.5, 2.0, 3.0, 2.5],
        vec![0.0, 0.0, 0.8, 0.2, 0.2, 1.0],
        vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    )
    .unwrap();
    let r3 = evaluate_metrics(&g_unit, &l3, &all_four, &cfg).unwrap();
    assert_eq!(
        r3.degree_constrained_gabriel_graph_preservation,
        Some(degree_constrained_gabriel_graph_preservation(&g_unit, &l3).unwrap())
    );

    let lnd = LayoutNd::from_flat(6, 4, &[0.1; 24]).unwrap();
    let rnd = evaluate_metrics(&g_unit, &lnd, &all_four, &cfg).unwrap();
    assert_eq!(
        rnd.degree_relative_neighborhood_preservation,
        Some(degree_relative_neighborhood_preservation(&g_unit, &lnd).unwrap())
    );

    let ml = ManifoldLayout2d::<f64>::init(ManifoldKind::Spherical, 6, 42, 0.4).unwrap();
    let rml = evaluate_metrics(&g_unit, &ml, &all_four, &cfg).unwrap();
    assert_eq!(
        rml.degree_constrained_relative_neighborhood_preservation,
        Some(degree_constrained_relative_neighborhood_preservation(&g_unit, &ml).unwrap())
    );

    let ext = ExternalSpace2d {
        pts: vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [0.5, 0.8],
            [2.0, 0.2],
            [3.0, 0.2],
            [2.5, 1.0],
        ],
    };
    let rext = evaluate_metrics(&g_unit, &ext, &all_four, &cfg).unwrap();
    assert_eq!(
        rext.degree_gabriel_graph_preservation,
        Some(degree_gabriel_graph_preservation(&g_unit, &ext).unwrap())
    );

    // Lazy sector validation on empty layout.
    let g0 = Graph::<f64>::from_edges(0, &[], None, false, false).unwrap();
    let l0 = Layout2d::<f64>::zeros(0);
    let bad_sectors = MetricConfig::new().with_proximity_num_sectors(0);
    for &target in &all_four {
        assert!(matches!(
            evaluate_metrics(&g0, &l0, &[target], &bad_sectors),
            Err(CoreError::InvalidInput(_))
        ));
    }
    let r0 = evaluate_metrics(&g0, &l0, &all_four, &cfg).unwrap();
    assert_eq!(r0.degree_relative_neighborhood_preservation(), Some(0.0));
    assert_eq!(r0.degree_gabriel_graph_preservation(), Some(0.0));
    assert_eq!(
        r0.degree_constrained_relative_neighborhood_preservation(),
        Some(0.0)
    );
    assert_eq!(
        r0.degree_constrained_gabriel_graph_preservation(),
        Some(0.0)
    );

    let g1 = Graph::<f64>::from_edges(1, &[], None, false, false).unwrap();
    let l1 = Layout2d::from_xy(vec![1.0], vec![2.0]).unwrap();
    let r1 = evaluate_metrics(&g1, &l1, &all_four, &cfg).unwrap();
    assert_eq!(r1.degree_relative_neighborhood_preservation(), Some(1.0));
    assert_eq!(r1.degree_gabriel_graph_preservation(), Some(1.0));
    assert_eq!(
        r1.degree_constrained_relative_neighborhood_preservation(),
        Some(1.0)
    );
    assert_eq!(
        r1.degree_constrained_gabriel_graph_preservation(),
        Some(1.0)
    );
}
