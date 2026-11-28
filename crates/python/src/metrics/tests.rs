//! Pure-Rust unit tests for layout quality metric enum mappings.

use egraph::metrics::MetricTarget;

use crate::enums::PyMetricTarget;

#[test]
fn test_metric_target_round_trip() {
    let cases = [
        (
            PyMetricTarget::ScaleNormalizedStress,
            MetricTarget::ScaleNormalizedStress,
            "MetricTarget.ScaleNormalizedStress",
        ),
        (
            PyMetricTarget::SampledScaleNormalizedStress,
            MetricTarget::SampledScaleNormalizedStress,
            "MetricTarget.SampledScaleNormalizedStress",
        ),
        (
            PyMetricTarget::NeighborhoodPreservation1Hop,
            MetricTarget::NeighborhoodPreservation1Hop,
            "MetricTarget.NeighborhoodPreservation1Hop",
        ),
        (
            PyMetricTarget::NeighborhoodPreservation2Hop,
            MetricTarget::NeighborhoodPreservation2Hop,
            "MetricTarget.NeighborhoodPreservation2Hop",
        ),
        (
            PyMetricTarget::ClusterAreaFaithfulness,
            MetricTarget::ClusterAreaFaithfulness,
            "MetricTarget.ClusterAreaFaithfulness",
        ),
        (
            PyMetricTarget::NorMetrics,
            MetricTarget::NorMetrics,
            "MetricTarget.NorMetrics",
        ),
    ];
    for (py_val, core_val, repr_str) in cases {
        assert_eq!(py_val.to_core(), core_val);
        assert_eq!(PyMetricTarget::from_core(core_val), py_val);
        assert_eq!(py_val.repr_str(), repr_str);
    }
}
