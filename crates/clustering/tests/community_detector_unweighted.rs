use egraph_clustering::{
    CommunityDetector, LabelPropagation, LabelPropagationConfig, Leiden, LeidenConfig, Louvain,
    LouvainConfig, SpectralClustering, SpectralClusteringConfig,
};
use egraph_core::{CoreError, Graph};

fn make_unweighted_barbell() -> Graph<()> {
    let mut edges = Vec::new();
    for i in 0..5u32 {
        for j in (i + 1)..5 {
            edges.push((i, j));
            edges.push((5 + i, 5 + j));
        }
    }
    edges.push((4, 5));
    Graph::<()>::from_unweighted_edges(10, &edges, false, false).unwrap()
}

fn make_unweighted_disconnected_with_singleton() -> Graph<()> {
    let mut edges = Vec::new();
    for i in 0..4u32 {
        for j in (i + 1)..4 {
            edges.push((i, j));
            edges.push((4 + i, 4 + j));
        }
    }
    // Vertex 8 is an isolated singleton.
    Graph::<()>::from_unweighted_edges(9, &edges, false, false).unwrap()
}

#[test]
fn unweighted_dyn_community_detectors_recover_barbell_and_degenerate_graphs() {
    let louvain = Louvain::new(LouvainConfig::default());
    let leiden = Leiden::new(LeidenConfig::default());
    let lpa = LabelPropagation::new(LabelPropagationConfig::default());
    let spectral = SpectralClustering::new(SpectralClusteringConfig::default());

    let detectors: [&dyn CommunityDetector<()>; 4] = [&louvain, &leiden, &lpa, &spectral];

    let barbell = make_unweighted_barbell();
    for det in detectors {
        let res = det.detect(&barbell).unwrap();
        assert_eq!(res.num_clusters(), 2);
        assert_eq!(res.labels().len(), 10);
        assert_eq!(&res.labels()[..5], &[0, 0, 0, 0, 0]);
        assert_eq!(&res.labels()[5..], &[1, 1, 1, 1, 1]);
        assert!(res.converged());
    }

    let singleton = Graph::<()>::from_unweighted_edges(1, &[], false, false).unwrap();
    for det in detectors {
        let res = det.detect(&singleton).unwrap();
        assert_eq!(res.num_clusters(), 1);
        assert_eq!(res.labels(), &[0]);
        assert!(res.converged());
    }

    let empty = Graph::<()>::from_unweighted_edges(0, &[], false, false).unwrap();
    for det in detectors {
        let res = det.detect(&empty).unwrap();
        assert_eq!(res.num_clusters(), 0);
        assert!(res.labels().is_empty());
        assert!(res.converged());
    }
}

#[test]
fn unweighted_dyn_community_detectors_handle_disconnected_with_singleton() {
    let louvain = Louvain::default();
    let leiden = Leiden::default();
    let lpa = LabelPropagation::default();
    let spectral = SpectralClustering::new(SpectralClusteringConfig::default().with_k(3));

    let detectors: [&dyn CommunityDetector<()>; 4] = [&louvain, &leiden, &lpa, &spectral];
    let disc = make_unweighted_disconnected_with_singleton();

    for det in detectors {
        let res = det.detect(&disc).unwrap();
        assert_eq!(res.num_clusters(), 3);
        assert_eq!(res.labels().len(), 9);
        assert_eq!(&res.labels()[..4], &[0, 0, 0, 0]);
        assert_eq!(&res.labels()[4..8], &[1, 1, 1, 1]);
        assert_eq!(res.labels()[8], 2);
    }
}

#[test]
fn weighted_default_and_f32_detectors_validate_negative_and_nonfinite_weights() {
    let louvain = Louvain::default();
    let leiden = Leiden::default();
    let lpa = LabelPropagation::default();
    let spectral = SpectralClustering::default();

    // Verify default type parameter (`W = f64`) remains intact on CommunityDetector.
    let f64_detectors: [&dyn CommunityDetector; 3] = [&louvain, &leiden, &lpa];

    let neg =
        Graph::from_edges(3, &[(0, 1), (1, 2)], Some(&[1.0_f64, -0.5]), false, false).unwrap();
    for det in f64_detectors {
        assert!(matches!(det.detect(&neg), Err(CoreError::InvalidInput(_))));
    }

    // Zero-weight edges treat vertices as isolated across Louvain, Leiden, and LabelPropagation.
    let zero_w =
        Graph::from_edges(3, &[(0, 1), (1, 2)], Some(&[0.0_f64, 0.0]), false, false).unwrap();
    for det in f64_detectors {
        let res = det.detect(&zero_w).unwrap();
        assert_eq!(res.num_clusters(), 3);
        assert_eq!(res.labels(), &[0, 1, 2]);
    }

    // Graph construction itself rejects non-finite weights before clustering.
    assert!(matches!(
        Graph::from_edges(
            3,
            &[(0, 1), (1, 2)],
            Some(&[1.0_f64, f64::NAN]),
            false,
            false
        ),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        Graph::from_edges(
            3,
            &[(0, 1), (1, 2)],
            Some(&[1.0_f64, f64::INFINITY]),
            false,
            false,
        ),
        Err(CoreError::NonFiniteValue { .. })
    ));

    // SpectralClustering filters non-positive and non-finite edge weights cleanly.
    let sp_neg = spectral.detect(&neg).unwrap();
    assert_eq!(sp_neg.labels().len(), 3);
    assert!(
        sp_neg
            .labels()
            .iter()
            .all(|&l| (l as usize) < sp_neg.num_clusters())
    );

    // Verify f32 graphs also work uniformly via &dyn CommunityDetector<f32>.
    let f32_detectors: [&dyn CommunityDetector<f32>; 4] = [&louvain, &leiden, &lpa, &spectral];
    let mut edges = Vec::new();
    let mut weights = Vec::new();
    for i in 0..4u32 {
        for j in (i + 1)..4 {
            edges.push((i, j));
            weights.push(5.0_f32);
            edges.push((4 + i, 4 + j));
            weights.push(5.0_f32);
        }
    }
    edges.push((3, 4));
    weights.push(0.1_f32);
    let wg32 = Graph::from_edges(8, &edges, Some(&weights), false, false).unwrap();
    for det in f32_detectors {
        let res = det.detect(&wg32).unwrap();
        assert_eq!(res.num_clusters(), 2);
        assert_eq!(&res.labels()[..4], &[0, 0, 0, 0]);
        assert_eq!(&res.labels()[4..], &[1, 1, 1, 1]);
    }
}
