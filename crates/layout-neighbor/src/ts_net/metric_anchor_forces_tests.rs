use super::super::metric_anchor_weighting::MetricAnchorWeighting;
use super::*;

#[test]
fn t8_2_newton_ss_bsm_scale_matches_exact_equilibrium_and_fixes_counterexample() {
    // 3-node setup where node 0 is the sole pivot and d=[1, 10], r=[0.5, 15.0].
    // With BalancedInvD2 (w ~ d^-2), alpha_LS = 1.0 while SS-BSM equilibrium alpha* = 0.637679.
    let pivots = [0u32];
    let f64_dists = [0.0_f64, 1.0, 10.0];
    let anchor = UnifiedMetricAnchor::from_f64_pivots(
        3,
        &pivots,
        &f64_dists,
        1,
        MetricAnchorWeighting::BalancedInvD2,
        0.05,
    )
    .unwrap();
    let x = [0.0_f64, 0.5, 15.0];
    let y = [0.0_f64, 0.0, 0.0];
    let alpha = anchor.compute_scale_alpha_2d(&x, &y);
    assert!(
        (alpha - 0.637_679).abs() < 1e-4,
        "expected SS-BSM alpha* ~ 0.637679, got {alpha}"
    );

    // Verify soft_eps clamping and zero duplicate pivot-pivot force addition.
    let anchor2 = UnifiedMetricAnchor::from_f64_pivots(
        2,
        &[0u32, 1u32],
        &[0.0, 1.0, 1.0, 0.0],
        2,
        MetricAnchorWeighting::BalancedInvD2,
        0.25,
    )
    .unwrap();
    let mut mx = [0.0_f64; 2];
    let mut my = [0.0_f64; 2];
    anchor2
        .accumulate_forces_2d_buffer_with_alpha(
            &[0.0_f64, 0.5],
            &[0.0_f64, 0.0],
            ForceBufferMut::Soa2d {
                x: &mut mx,
                y: &mut my,
            },
            0.1, // alpha * d_raw = 0.1 < soft_eps = 0.25 -> clamped to d = 0.25
        )
        .unwrap();
    // Active CSR has symmetric entries (0->1) and (1->0) each with weight 0.5.
    // Force on node 1 along +x before zero-mean: 0.5 * (0.5 - 0.25) / (0.5 + 0.25) = 1/6.
    // Antisymmetric node 0 gets -1/6; zero-mean preserves +/- 1/6.
    assert!((mx[1] - 1.0 / 6.0).abs() < 1e-6, "got mx[1]={}", mx[1]);
    assert!((mx[0] + 1.0 / 6.0).abs() < 1e-6, "got mx[0]={}", mx[0]);
}
