use std::f64::consts::{FRAC_PI_2, FRAC_PI_3};

use egraph_core::{Graph, ManifoldKind, ManifoldLayout2d};

use super::super::double_double::Dd;
use super::super::torus_clip::ClippedTorusSeg;
use super::super::torus_exact::{ShiftedF64, ShiftedPt, dd_intersection_xy};
use super::super::torus_repair::{
    RepairDiagnostic, RepairTier, both_intersect, ensure_intersecting_pair_with_diag,
};
use super::super::{
    crossing_edges_hyperbolic, crossing_edges_spherical, hyperbolic_crossing_number,
    spherical_crossing_number,
};

#[test]
fn test_spherical_coplanar_great_circle_overlap_and_mpmath_oracle() {
    // 1. Overlapping coplanar equator arcs: [0.0, 2.0] and [1.0, 3.0] -> 1 crossing with angle 0.
    let g = Graph::<f64>::from_edges(4, &[(0, 1), (2, 3)], None, false, false).unwrap();
    let sph_ov = ManifoldLayout2d::<f64>::from_xy(
        ManifoldKind::Spherical,
        vec![0.0, 2.0, 1.0, 3.0],
        vec![FRAC_PI_2; 4],
    )
    .unwrap();
    assert_eq!(spherical_crossing_number(&g, &sph_ov).unwrap(), 1);
    let ov_pairs = crossing_edges_spherical(&g, &sph_ov).unwrap();
    assert_eq!(ov_pairs.len(), 1);
    assert_eq!(ov_pairs[0].angle_rad, Some(0.0));
    assert!((ov_pairs[0].cos_sq - 1.0).abs() < 1e-12);

    // 2. Wrap-around coplanar equator arcs: [6.0, 1.0] (reversed orientation) vs [0.5, 2.0] -> 1 crossing.
    let sph_wrap = ManifoldLayout2d::<f64>::from_xy(
        ManifoldKind::Spherical,
        vec![6.0, 1.0, 2.0, 0.5],
        vec![FRAC_PI_2; 4],
    )
    .unwrap();
    assert_eq!(spherical_crossing_number(&g, &sph_wrap).unwrap(), 1);

    // 3. Disjoint coplanar equator arcs ([0.0, 1.0] and [1.5, 2.5]) and single-point touch ([0, 1] and [1, 2]):
    // zero strictly positive interior overlap -> 0 crossings.
    let sph_disj = ManifoldLayout2d::<f64>::from_xy(
        ManifoldKind::Spherical,
        vec![0.0, 1.0, 1.5, 2.5],
        vec![FRAC_PI_2; 4],
    )
    .unwrap();
    assert_eq!(spherical_crossing_number(&g, &sph_disj).unwrap(), 0);
    let sph_touch = ManifoldLayout2d::<f64>::from_xy(
        ManifoldKind::Spherical,
        vec![0.0, 1.0, 1.0, 2.0],
        vec![FRAC_PI_2; 4],
    )
    .unwrap();
    assert_eq!(spherical_crossing_number(&g, &sph_touch).unwrap(), 0);

    // 4. Tilted great-circle crossing verified against 60-digit mpmath oracle.
    let sph_mp = ManifoldLayout2d::<f64>::from_xy(
        ManifoldKind::Spherical,
        vec![0.2, 1.9, 1.3, 0.7],
        vec![1.1, 0.8, 1.9, 0.3],
    )
    .unwrap();
    let mp_pairs = crossing_edges_spherical(&g, &sph_mp).unwrap();
    assert_eq!(mp_pairs.len(), 1);
    assert!(
        (mp_pairs[0].angle_rad.unwrap() - 1.521_792_683_457_649_8).abs() < 1e-12,
        "sph_ang={:?}",
        mp_pairs[0].angle_rad
    );
    assert!((mp_pairs[0].cos_sq - 0.002_399_435_503_750_964).abs() < 1e-12);
}

#[test]
fn test_hyperbolic_high_rho_poincare_eps_and_mpmath_angles() {
    let g = Graph::<f64>::from_edges(4, &[(0, 1), (2, 3)], None, false, false).unwrap();

    // 1. 60-digit mpmath crossing angle (pi/3) at rho = 5, 10, 15, 20, 25, 30 via HyperbolicLorentz
    // with poincare_eps = 1e-15 (impossible under Beltrami-Klein or hardcoded 1e-5 clamping).
    let fixtures: &[(f64, [(f64, f64); 4])] = &[
        (
            5.0,
            [
                (16.542627287634996, 0.0),
                (332.57006480258445, 0.0),
                (95.54948666637236, -1.8440100998683988),
                (253.56320542384708, 1.8440100998683988),
            ],
        ),
        (
            10.0,
            [
                (2457.3843184153825, 0.0),
                (49357.8855003152, 0.0),
                (14182.509613890337, -1.8440100998683988),
                (37632.76020484025, 1.8440100998683988),
            ],
        ),
        (
            15.0,
            [
                (364708.1849231652, 0.0),
                (7325359.714476724, 0.0),
                (2104871.067311555, -1.8440100998683988),
                (5585196.8320883345, 1.8440100998683988),
            ],
        ),
        (
            20.0,
            [
                (54127493.87511537, 0.0),
                (1087179776.7882442, 0.0),
                (312390564.6033976, -1.8440100998683988),
                (828916706.059962, 1.8440100998683988),
            ],
        ),
        (
            25.0,
            [
                (8033232360.311239, 0.0),
                (161351785185.57742, 0.0),
                (46362870566.627785, -1.8440100998683988),
                (123022146979.26086, 1.8440100998683988),
            ],
        ),
        (
            30.0,
            [
                (1192237392398.8389, 0.0),
                (23946728166231.863, 0.0),
                (6880860085857.095, -1.8440100998683988),
                (18258105472773.605, 1.8440100998683988),
            ],
        ),
    ];

    for &(rho, pts) in fixtures {
        let mut lor = ManifoldLayout2d::<f64>::from_xy(
            ManifoldKind::HyperbolicLorentz,
            pts.iter().map(|p| p.0).collect(),
            pts.iter().map(|p| p.1).collect(),
        )
        .unwrap();
        lor.set_poincare_eps(1e-15).unwrap();
        let pairs = crossing_edges_hyperbolic(&g, &lor).unwrap();
        assert_eq!(pairs.len(), 1, "rho={rho}: expected 1 crossing");
        let ang = pairs[0].angle_rad.unwrap();
        assert!(
            (ang - FRAC_PI_3).abs() < 1e-12,
            "rho={rho}: expected pi/3 ({FRAC_PI_3}), got {ang}"
        );
        assert!(
            (pairs[0].cos_sq - 0.25).abs() < 1e-12,
            "rho={rho}: cos_sq={}",
            pairs[0].cos_sq
        );
    }

    // 2. Zero 1e-5 false-crossing counterexample beyond rho ~ 12.2:
    // Two disjoint tangential chords at r = 1 - 2e-7 (rho ~ 16.1) that collide if clamped to 1 - 1e-5.
    let r_a = 1.0 - 2e-7;
    let r_b = 1.0 - 5e-7;
    let mut no_false = ManifoldLayout2d::<f64>::zeros(ManifoldKind::HyperbolicPoincare, 4);
    no_false.set_poincare_eps(1e-12).unwrap();
    no_false.set_point(0, r_a, -0.002).unwrap();
    no_false.set_point(1, r_a, 0.002).unwrap();
    no_false.set_point(2, r_b, -0.001).unwrap();
    no_false.set_point(3, r_b, 0.001).unwrap();
    assert_eq!(hyperbolic_crossing_number(&g, &no_false).unwrap(), 0);
    assert!(crossing_edges_hyperbolic(&g, &no_false).unwrap().is_empty());

    // 3. Nested concentric arcs (K = 0) verifying sweep parity and no quadratic blowup.
    let m_conc = 40usize;
    let mut c_edges = Vec::with_capacity(m_conc);
    let mut c_xs = Vec::with_capacity(2 * m_conc);
    let mut c_ys = Vec::with_capacity(2 * m_conc);
    for i in 0..m_conc {
        let r = 0.2 + 0.7 * ((i as f64) / (m_conc as f64));
        c_xs.push(r * (-0.4_f64).cos());
        c_ys.push(r * (-0.4_f64).sin());
        c_xs.push(r * (0.4_f64).cos());
        c_ys.push(r * (0.4_f64).sin());
        c_edges.push(((2 * i) as u32, (2 * i + 1) as u32));
    }
    let g_conc = Graph::<f64>::from_edges(2 * m_conc, &c_edges, None, false, false).unwrap();
    let lay_conc =
        ManifoldLayout2d::<f64>::from_xy(ManifoldKind::HyperbolicPoincare, c_xs, c_ys).unwrap();
    assert_eq!(hyperbolic_crossing_number(&g_conc, &lay_conc).unwrap(), 0);
}

#[test]
fn test_torus_exact_1e165_rescaling_and_repair_diagnostics() {
    // 1. Sub-1e-165 edge deltas on O(1)-shifted coordinates must NOT underflow det inside dd_intersection_xy.
    let s = 1e-165_f64;
    let a1 = ShiftedPt::new(ShiftedF64::new(0.0, 1), ShiftedF64::new(0.0, 1));
    let a2 = ShiftedPt::new(ShiftedF64::new(2.0 * s, 1), ShiftedF64::new(2.0 * s, 1));
    let b1 = ShiftedPt::new(ShiftedF64::new(0.0, 1), ShiftedF64::new(2.0 * s, 1));
    let b2 = ShiftedPt::new(ShiftedF64::new(2.0 * s, 1), ShiftedF64::new(0.0, 1));
    let (xi, yi) = dd_intersection_xy(a1, a2, b1, b2)
        .expect("1e-165 crossing on O(1)-shifted coords must not underflow det");
    assert!((xi.hi - 1.0).abs() == 0.0 && (xi.lo - s).abs() <= 1e-180);
    assert!((yi.hi - 1.0).abs() == 0.0 && (yi.lo - s).abs() <= 1e-180);

    // 2. Diagnostic tracking over Tier 1 / Tier 2 / Tier 3 repair and Tier 1/2 angular distortion <= 1e-12.
    let mut diag = RepairDiagnostic::default();
    let one_ulp = 2.0_f64.powi(-53);
    let ca = ClippedTorusSeg {
        coords: [0.0, 0.5, 0.5, 0.5],
        free_dd: [None, Some(Dd::from_f64(0.5)), None, None],
    };
    let cb = ClippedTorusSeg {
        coords: [0.25, 0.5 + one_ulp, 0.75, 0.75],
        free_dd: [None; 4],
    };
    let (ra, rb, tier, ang_dist) =
        ensure_intersecting_pair_with_diag(&ca, &cb, Dd::from_f64(0.25), Dd::from_f64(0.5));
    assert!(both_intersect(ra, rb));
    assert!(
        matches!(tier, RepairTier::Tier1Bracket | RepairTier::Tier2UlpNudge),
        "unexpected repair tier: {tier:?}, ra={ra:?}, rb={rb:?}"
    );
    assert!(
        ang_dist <= 1e-12,
        "expected Tier 1/2 angular distortion <= 1e-12, got {ang_dist}"
    );
    diag.record(tier, ang_dist);
    assert_eq!(diag.tier1_count + diag.tier2_count, 1);
    assert_eq!(diag.tier3_count, 0);
}
