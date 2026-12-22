use super::riemannian_probe::detect_sectional_curvature;
use crate::kamada_kawai::{KamadaKawaiConfig, KamadaKawaiSolver};
use egraph_core::{IterativeSolver, ManifoldKind, ManifoldLayout2d, MetricSpace};

#[test]
fn test_t48_hyperbolic_xi_gt_critical_converges_monotonically() {
    // Hyperbolic H^2_{-1} with stretched neighbors at r = 2.2 > xi* = 1.91500805
    // and target l = 1.0: flat H_Eucl overshoots with multiplier 1 - 2.2*coth(2.2) = -1.25469,
    // whereas H_Riem with phi_kappa(2.2) contracts directly toward y = 0 in a single step.
    // Outer vertices use exact pairwise layout distances so vertex 0 dominates max_delta.
    let r = 2.2_f64;
    let xr = r.sinh();
    let mut xs = vec![0.0];
    let mut ys = vec![0.5];
    for dy in [-0.04, 0.0, 0.04] {
        xs.push(-xr);
        ys.push(dy);
        xs.push(xr);
        ys.push(dy);
    }
    let n = xs.len();
    let mut layout =
        ManifoldLayout2d::<f64>::from_xy(ManifoldKind::HyperbolicLorentz, xs, ys).unwrap();
    let mut dists = vec![0.0; n * n];
    for i in 1..n {
        dists[i] = 1.0;
        dists[i * n] = 1.0;
        for j in (i + 1)..n {
            let d = layout.distance(i, j);
            dists[i * n + j] = d;
            dists[j * n + i] = d;
        }
    }
    let cfg = KamadaKawaiConfig::new()
        .with_eps(1e-8)
        .with_max_inner_iters(1)
        .with_max_iterations(Some(5));
    let mut solver =
        KamadaKawaiSolver::<ManifoldLayout2d<f64>>::from_distance_matrix(n, &dists, cfg).unwrap();
    let y_before = layout.y()[0].abs();
    solver.step(&mut layout).unwrap();
    let y_after = layout.y()[0].abs();
    assert!(
        y_after < y_before * 0.15,
        "H^2 Newton must contract rapidly under H_Riem without overshooting: {y_before} -> {y_after}"
    );
}

#[test]
fn test_t48_spherical_beyond_equator_compressed_min_and_stretched_saddle() {
    // Case A: Compressed strict minimum past equator on S^2_{+1} (r = 2.0 > pi/2, l = 2.5):
    // phi_kappa(2.0) = 2*cot(2) = -0.9153 < 0 and (1 - 2.5/2) = -0.25 < 0, so
    // H_yy^Riem = +0.4577 > 0 (strict SPD minimum). Newton must step toward y = pi/2 directly
    // rather than triggering the 0.1 steepest-descent fallback.
    let mut xs_c = vec![0.0];
    let mut ys_c = vec![std::f64::consts::FRAC_PI_2 - 0.5];
    for dlat in [-0.08, -0.04, 0.0, 0.04, 0.08] {
        xs_c.push(2.0);
        ys_c.push(std::f64::consts::FRAC_PI_2 + dlat);
        xs_c.push(std::f64::consts::TAU - 2.0);
        ys_c.push(std::f64::consts::FRAC_PI_2 + dlat);
    }
    let nc = xs_c.len();
    let mut l_comp = ManifoldLayout2d::<f64>::from_xy(ManifoldKind::Spherical, xs_c, ys_c).unwrap();
    let mut dists_comp = vec![0.0; nc * nc];
    for i in 1..nc {
        dists_comp[i] = 2.5;
        dists_comp[i * nc] = 2.5;
        for j in (i + 1)..nc {
            let d = l_comp.distance(i, j);
            dists_comp[i * nc + j] = d;
            dists_comp[j * nc + i] = d;
        }
    }
    let mut s_comp = KamadaKawaiSolver::<ManifoldLayout2d<f64>>::from_distance_matrix(
        nc,
        &dists_comp,
        KamadaKawaiConfig::new()
            .with_eps(1e-10)
            .with_max_inner_iters(1)
            .with_max_iterations(Some(3)),
    )
    .unwrap();
    s_comp.step(&mut l_comp).unwrap();
    let err_after = (l_comp.y()[0] - std::f64::consts::FRAC_PI_2).abs();
    assert!(
        err_after < 0.05,
        "Spherical compressed minimum must use Newton (err={err_after}), not steepest-descent fallback"
    );

    // Case B: Stretched saddle past equator on S^2_{+1} (r = 2.0 > pi/2, l = 1.0):
    // H_yy^Riem < 0 (saddle); H_Riem detects negative eigenvalue and falls back to descent
    // (moving away from equator y = pi/2, reducing energy instead of climbing uphill).
    let mut xs_s = vec![0.0];
    let mut ys_s = vec![std::f64::consts::FRAC_PI_2 - 0.35];
    for dlat in [-0.08, -0.04, 0.0, 0.04, 0.08] {
        xs_s.push(2.0);
        ys_s.push(std::f64::consts::FRAC_PI_2 + dlat);
        xs_s.push(std::f64::consts::TAU - 2.0);
        ys_s.push(std::f64::consts::FRAC_PI_2 + dlat);
    }
    let ns = xs_s.len();
    let mut l_saddle =
        ManifoldLayout2d::<f64>::from_xy(ManifoldKind::Spherical, xs_s, ys_s).unwrap();
    let mut dists_saddle = vec![0.0; ns * ns];
    for i in 1..ns {
        dists_saddle[i] = 1.0;
        dists_saddle[i * ns] = 1.0;
        for j in (i + 1)..ns {
            let d = l_saddle.distance(i, j);
            dists_saddle[i * ns + j] = d;
            dists_saddle[j * ns + i] = d;
        }
    }
    let mut s_saddle = KamadaKawaiSolver::<ManifoldLayout2d<f64>>::from_distance_matrix(
        ns,
        &dists_saddle,
        KamadaKawaiConfig::new()
            .with_eps(1e-10)
            .with_max_inner_iters(1)
            .with_max_iterations(Some(1)),
    )
    .unwrap();
    let y_dist_before = (l_saddle.y()[0] - std::f64::consts::FRAC_PI_2).abs();
    s_saddle.step(&mut l_saddle).unwrap();
    let y_dist_after = (l_saddle.y()[0] - std::f64::consts::FRAC_PI_2).abs();
    assert!(
        y_dist_after > y_dist_before,
        "Spherical stretched saddle must descend away from equator ({y_dist_before} -> {y_dist_after})"
    );
}

#[test]
fn test_t48_near_boundary_collinear_probe_does_not_perturb_node() {
    // Collinear nodes near the HyperbolicPoincare unit-disk boundary clamp:
    // outward orthogonal probe hits the boundary clamp, so exact anchor restoration + inward
    // retry must recover negative curvature without perturbing node m.
    let mut layout = ManifoldLayout2d::<f64>::from_xy(
        ManifoldKind::HyperbolicPoincare,
        vec![0.99999_f64, 0.99999_f64, 0.99999_f64],
        vec![-0.001_f64, 0.0_f64, 0.001_f64],
    )
    .unwrap();
    let x_before = layout.x()[1];
    let y_before = layout.y()[1];
    let mut log_buf = [0.0_f64; 2];
    let kappa = detect_sectional_curvature(&mut layout, 1, 3, 2, 1e-12, &mut log_buf).unwrap();
    assert!(
        kappa < -0.5,
        "expected hyperbolic kappa < -0.5, got {kappa}"
    );
    assert!(
        (layout.x()[1] - x_before).abs() < 1e-12 && (layout.y()[1] - y_before).abs() < 1e-12,
        "collinear boundary probe perturbed node 1: ({}, {}) -> ({}, {})",
        x_before,
        y_before,
        layout.x()[1],
        layout.y()[1]
    );

    // f32 boundary clamp (eps = 1e-6)
    let mut layout_f32 = ManifoldLayout2d::<f32>::from_xy(
        ManifoldKind::HyperbolicPoincare,
        vec![0.999998_f32, 0.999998_f32],
        vec![-0.001_f32, 0.0_f32],
    )
    .unwrap();
    let xf_before = layout_f32.x()[1];
    let yf_before = layout_f32.y()[1];
    let kappa_f32 =
        detect_sectional_curvature(&mut layout_f32, 1, 2, 2, 1e-12, &mut log_buf).unwrap();
    assert!(
        kappa_f32 < 0.0,
        "expected hyperbolic f32 kappa < 0, got {kappa_f32}"
    );
    assert!(
        (layout_f32.x()[1] - xf_before).abs() < 1e-6
            && (layout_f32.y()[1] - yf_before).abs() < 1e-6,
        "f32 collinear boundary probe perturbed node 1: ({xf_before}, {yf_before}) -> ({}, {})",
        layout_f32.x()[1],
        layout_f32.y()[1]
    );
}
