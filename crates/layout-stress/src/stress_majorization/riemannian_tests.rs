use super::*;
use crate::stress_majorization::StressMajorizationSolver;
use egraph_core::{Graph, IterativeSolver, ManifoldKind, ManifoldLayout2d};

#[test]
fn test_t19_phi_kappa_and_curvature_probe_accuracy() {
    assert!((phi_kappa(0.0, 5.0) - 1.0).abs() < 1e-14);
    let r = 3.0_f64;
    let expected_h = r / r.tanh();
    assert!((phi_kappa(-1.0, r) - expected_h).abs() < 1e-12);
    let expected_s = 1.2 / 1.2_f64.tan();
    assert!((phi_kappa(1.0, 1.2) - expected_s).abs() < 1e-12);

    let mut log_buf = [0.0_f64; 2];
    let mut step_buf = [0.0_f64; 2];

    let mut hyp =
        ManifoldLayout2d::<f64>::init(ManifoldKind::HyperbolicLorentz, 6, 7, 1.5).unwrap();
    hyp.set_scale(2.0).unwrap();
    let k_hyp = probe_sectional_curvature(&hyp, 6, 2, 1e-4, &mut log_buf, &mut step_buf)
        .unwrap()
        .unwrap();
    assert!(
        (k_hyp - (-0.25)).abs() < 1e-4,
        "expected kappa=-0.25 for scale=2.0 Lorentz, got {k_hyp}"
    );

    let mut sph = ManifoldLayout2d::<f64>::init(ManifoldKind::Spherical, 6, 7, 1.0).unwrap();
    sph.set_scale(2.0).unwrap();
    let k_sph = probe_sectional_curvature(&sph, 6, 2, 1e-4, &mut log_buf, &mut step_buf)
        .unwrap()
        .unwrap();
    assert!(
        (k_sph - 0.25).abs() < 1e-4,
        "expected kappa=+0.25 for scale=2.0 Spherical, got {k_sph}"
    );

    let mut tor = ManifoldLayout2d::<f64>::init(ManifoldKind::Torus2d, 6, 7, 1.0).unwrap();
    tor.set_torus_extents(3.0, 2.0).unwrap();
    let k_tor = probe_sectional_curvature(&tor, 6, 2, 1e-4, &mut log_buf, &mut step_buf)
        .unwrap()
        .unwrap();
    assert!(
        k_tor.abs() < 1e-6,
        "expected kappa=0 for Torus2d, got {k_tor}"
    );
}

#[test]
fn test_t19_hyperbolic_alpha_one_acceptance_and_spherical_hemisphere_guard() {
    // Symmetric hyperbolic configuration where Euclidean Jacobi-SMACOF alpha=1 overshoots
    // and increases stress, while D_i^Riem accepts alpha=1 on the first step across radii.
    for r_val in [4.0_f64, 6.0, 10.0, 15.0] {
        let a = 1.45_f64;
        let x1 = (r_val * a.cos(), r_val * a.sin());
        let x2 = (r_val * a.cos(), -r_val * a.sin());
        let layout_init = ManifoldLayout2d::<f64>::from_xy(
            ManifoldKind::HyperbolicLorentz,
            vec![0.0, x1.0, x2.0],
            vec![0.0, x1.1, x2.1],
        )
        .unwrap();
        let dists = [
            0.0, 1.0, 1.0, //
            1.0, 0.0, 4.0, //
            1.0, 4.0, 0.0,
        ];
        let cfg = StressMajorizationConfig::new()
            .with_max_iterations(1)
            .with_backtrack_alphas(vec![1.0]);
        let mut solver =
            StressMajorizationSolver::<ManifoldLayout2d<f64>>::from_distance_matrix(3, &dists, cfg)
                .unwrap();
        let mut layout = layout_init.clone();
        let s0 = solver.compute_stress(&layout).unwrap();
        solver.step(&mut layout).unwrap();
        let s1 = solver.compute_stress(&layout).unwrap();
        assert!(
            s1 < s0,
            "H^2 R={r_val}: alpha=1 must decrease stress under D_i^Riem ({s0} -> {s1})"
        );
    }

    // Larger H^2 grid test: verify >= 95% alpha=1 acceptance across 25 steps.
    let mut edges = Vec::new();
    for r in 0..4 {
        for c in 0..4 {
            let u = (r * 4 + c) as u32;
            if c + 1 < 4 {
                edges.push((u, u + 1));
            }
            if r + 1 < 4 {
                edges.push((u, u + 4));
            }
        }
    }
    let grid = Graph::<f64>::from_edges(16, &edges, None, false, false).unwrap();
    let mut l_grid =
        ManifoldLayout2d::<f64>::init(ManifoldKind::HyperbolicLorentz, 16, 13, 3.0).unwrap();
    let cfg_alpha1 = StressMajorizationConfig::new()
        .with_max_iterations(25)
        .with_epsilon(1e-12)
        .with_backtrack_alphas(vec![1.0]);
    let mut s_grid =
        StressMajorizationSolver::<ManifoldLayout2d<f64>>::from_graph(&grid, cfg_alpha1).unwrap();
    let mut accepted = 0usize;
    let mut total = 0usize;
    for _ in 0..25 {
        let before = s_grid.compute_stress(&l_grid).unwrap();
        let st = s_grid.step(&mut l_grid).unwrap();
        let after = s_grid.compute_stress(&l_grid).unwrap();
        total += 1;
        if after < before {
            accepted += 1;
        }
        if st.is_finished() {
            break;
        }
    }
    assert!(
        accepted * 100 >= total * 95,
        "expected >= 95% alpha=1 acceptance on H^2, got {accepted}/{total}"
    );

    // Spherical past-equator compressed edge guard (r=2.8 > pi/2, d_target=3.0):
    // stress must decrease monotonically without overshooting.
    let mut l_sph = ManifoldLayout2d::<f64>::from_xy(
        ManifoldKind::Spherical,
        vec![0.0, 2.8],
        vec![std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2],
    )
    .unwrap();
    let dists_sph = [0.0, 3.0, 3.0, 0.0];
    let mut s_sph = StressMajorizationSolver::<ManifoldLayout2d<f64>>::from_distance_matrix(
        2,
        &dists_sph,
        StressMajorizationConfig::new()
            .with_max_iterations(5)
            .with_backtrack_alphas(vec![1.0]),
    )
    .unwrap();
    let sph_before = s_sph.compute_stress(&l_sph).unwrap();
    s_sph.step(&mut l_sph).unwrap();
    let sph_after = s_sph.compute_stress(&l_sph).unwrap();
    assert!(
        sph_after < sph_before,
        "Spherical past-equator compressed edge failed to decrease: {sph_before} -> {sph_after}"
    );
}
