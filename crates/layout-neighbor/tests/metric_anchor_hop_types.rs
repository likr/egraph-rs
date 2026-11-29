use egraph_core::{CoreError, CoreResult};
use egraph_layout_neighbor::{MetricAnchorWeighting, UnifiedMetricAnchor};

#[test]
fn unified_metric_anchor_u16_and_u8_match_u32_bit_exact() -> CoreResult<()> {
    // Two disconnected 4-node paths (nodes 0..4 and 4..8) so unreachable sentinels are exercised.
    let n = 8usize;
    let pivots = [0u32, 4u32];
    let dists_u32: Vec<u32> = vec![
        0,
        1,
        2,
        3,
        u32::MAX,
        u32::MAX,
        u32::MAX,
        u32::MAX,
        u32::MAX,
        u32::MAX,
        u32::MAX,
        u32::MAX,
        0,
        1,
        2,
        3,
    ];
    let dists_u16: Vec<u16> = dists_u32
        .iter()
        .map(|&d| if d == u32::MAX { u16::MAX } else { d as u16 })
        .collect();
    let dists_u8: Vec<u8> = dists_u32
        .iter()
        .map(|&d| if d == u32::MAX { u8::MAX } else { d as u8 })
        .collect();

    for weighting in [
        MetricAnchorWeighting::BalancedInvD2,
        MetricAnchorWeighting::InversePower { power: 1.5 },
        MetricAnchorWeighting::LongRangeGated {
            d_gate: 1.0,
            power: 1.5,
        },
        MetricAnchorWeighting::RelativeLongRangeGated {
            median_frac: 0.5,
            power: 1.5,
        },
    ] {
        let a32 = UnifiedMetricAnchor::from_hop_pivots(n, &pivots, &dists_u32, 2, weighting, 0.05)?;
        let a16 =
            UnifiedMetricAnchor::from_hop_pivots_u16(n, &pivots, &dists_u16, 2, weighting, 0.05)?;
        let a8 =
            UnifiedMetricAnchor::from_hop_pivots_u8(n, &pivots, &dists_u8, 2, weighting, 0.05)?;

        assert_eq!(a16.pivots(), a32.pivots());
        assert_eq!(a8.pivots(), a32.pivots());
        assert_eq!(a16.pivot_distances(), a32.pivot_distances());
        assert_eq!(a8.pivot_distances(), a32.pivot_distances());
        assert_eq!(a16.weights(), a32.weights());
        assert_eq!(a8.weights(), a32.weights());
        assert_eq!(a16.sum_wd2(), a32.sum_wd2());
        assert_eq!(a8.sum_wd2(), a32.sum_wd2());
        assert_eq!(a16.active_fraction(), a32.active_fraction());
        assert_eq!(a8.active_fraction(), a32.active_fraction());
    }

    // Resolve helpers on MetricAnchorWeighting match across u32/u16/u8.
    let w_rel = MetricAnchorWeighting::RelativeLongRangeGated {
        median_frac: 0.5,
        power: 2.0,
    };
    assert_eq!(
        w_rel.resolve_for_dists_u16(&dists_u16),
        w_rel.resolve_for_dists_u32(&dists_u32)
    );
    assert_eq!(
        w_rel.resolve_for_dists_u8(&dists_u8),
        w_rel.resolve_for_dists_u32(&dists_u32)
    );

    // Validation errors fail fast for u16 and u8.
    assert!(matches!(
        UnifiedMetricAnchor::from_hop_pivots_u16(
            n,
            &pivots,
            &dists_u16[..5],
            2,
            MetricAnchorWeighting::BalancedInvD2,
            0.05
        ),
        Err(CoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        UnifiedMetricAnchor::from_hop_pivots_u8(
            n,
            &pivots,
            &dists_u8,
            2,
            MetricAnchorWeighting::BalancedInvD2,
            0.0
        ),
        Err(CoreError::InvalidInput(_))
    ));
    Ok(())
}
