use egraph_core::Graph;

use super::*;
use crate::knn::extract_sparse_1hop_2hop_pairs;

#[test]
fn test_horvitz_thompson_gamma_r3() {
    let g = compute_horvitz_thompson_gamma(1.0, 1600, 16).unwrap();
    assert!((g - 10.0).abs() < 1e-12);
    assert_eq!(compute_horvitz_thompson_gamma(1.0, 0, 16).unwrap(), 0.0);
    assert_eq!(compute_horvitz_thompson_gamma(0.5, 9, 0).unwrap(), 1.5);
    assert!(compute_horvitz_thompson_gamma(-0.1, 10, 4).is_err());
    assert!(compute_horvitz_thompson_gamma(f64::NAN, 10, 4).is_err());
}

#[test]
fn test_regularized_dog_varadhan_landmarks_alt_and_floor() {
    let edges: Vec<(u32, u32)> = (0..16)
        .map(|i| (i, (i + 1) % 16))
        .chain([(0, 8), (4, 12)])
        .collect();
    let g = Graph::<f64>::from_edges(16, &edges, None, false, false).unwrap();

    let est = estimate_dog_varadhan_params(&g, 2.0, 48.0).unwrap();
    let cfg = DogVaradhanConfig::from_estimate(&est);
    let (lm1, st1) = compute_regularized_dog_varadhan_landmarks(&g, &cfg).unwrap();
    let (lm2, st2) = compute_regularized_dog_varadhan_landmarks(&g, &cfg).unwrap();
    assert_eq!(lm1, lm2);
    assert_eq!(st1, st2);
    assert!(st1.used_coarse_scaffold);
    assert_eq!(st1.beta_eff, cfg.beta_floor);
    assert!(st1.beta_recommended >= 1e-4 && st1.beta_recommended <= 0.5);
    assert!(lm1.d_dog().iter().all(|&v| v.is_finite() && v >= 0.0));
    assert!(
        lm1.d_coarse()
            .unwrap()
            .iter()
            .all(|&v| v.is_finite() && v >= 0.0)
    );

    let pairs = extract_sparse_1hop_2hop_pairs(&g, 8, 42).unwrap();
    let mut d1 = lm1.alt_pair_distances(pairs.u1(), pairs.v1()).unwrap();
    let mut d2 = lm1.alt_pair_distances(pairs.u2(), pairs.v2()).unwrap();
    let mut d3 = lm1.alt_pair_distances(&[0, 1], &[8, 9]).unwrap();
    let floor = apply_relative_distance_floor(&mut d1, &mut d2, &mut d3, 1e-6, 0.5).unwrap();
    assert!(floor >= 1e-6);
    assert!(
        d1.iter()
            .chain(d2.iter())
            .chain(d3.iter())
            .all(|&d| d >= floor)
    );

    // Empty and singleton graphs
    let empty = Graph::<f64>::from_edges(0, &[], None, false, false).unwrap();
    let (le, se) = compute_regularized_dog_varadhan_landmarks(&empty, &cfg).unwrap();
    assert_eq!(le.num_nodes(), 0);
    assert!(!se.used_coarse_scaffold);
    assert!(le.alt_pair_distances(&[], &[]).unwrap().is_empty());
    assert!(le.alt_pair_distances(&[0], &[0]).is_err());

    let single = Graph::<f64>::from_edges(1, &[], None, false, false).unwrap();
    let (ls, ss) = compute_regularized_dog_varadhan_landmarks(&single, &cfg).unwrap();
    assert_eq!(ls.num_nodes(), 1);
    assert_eq!(ss.n_landmarks, 1);
    assert_eq!(ls.alt_pair_distances(&[0], &[0]).unwrap(), vec![0.0]);

    // Disconnected graph and NaN config rejection
    let disc =
        Graph::<f64>::from_edges(6, &[(0, 1), (1, 2), (3, 4), (4, 5)], None, false, false).unwrap();
    let (ld, _sd) = compute_regularized_dog_varadhan_landmarks(&disc, &cfg).unwrap();
    let d_disc = ld.alt_pair_distances(&[0, 3], &[2, 5]).unwrap();
    assert!(d_disc.iter().all(|v| v.is_finite() && *v >= 0.0));

    let mut bad_cfg = cfg.clone();
    bad_cfg.t1 = f64::NAN;
    assert!(compute_regularized_dog_varadhan_landmarks(&g, &bad_cfg).is_err());

    let mut bad_cfg2 = cfg.clone();
    bad_cfg2.t_coarse = f64::NAN;
    assert!(compute_regularized_dog_varadhan_landmarks(&g, &bad_cfg2).is_err());

    // Fine DoG table and beta_recommended must match identically whether coarse scaffold is enabled or disabled.
    let cfg_fine_only = cfg.clone().with_degree(25).with_t_coarse(0.0);
    let cfg_dual = cfg.clone().with_degree(25).with_t_coarse(48.0);
    let (lm_f, st_f) = compute_regularized_dog_varadhan_landmarks(&g, &cfg_fine_only).unwrap();
    let (lm_d, st_d) = compute_regularized_dog_varadhan_landmarks(&g, &cfg_dual).unwrap();
    assert_eq!(lm_f.landmarks(), lm_d.landmarks());
    assert!((st_f.beta_recommended - st_d.beta_recommended).abs() < 1e-14);
    for (&a, &b) in lm_f.d_dog().iter().zip(lm_d.d_dog().iter()) {
        assert!((a - b).abs() < 1e-13);
    }
    assert!(lm_f.d_coarse().is_none());
    assert!(lm_d.d_coarse().is_some());

    // Custom matrix via anisotropic_laplacian + explicit Lanczos estimate + t_coarse=0.0
    let aniso = egraph_linalg::anisotropic_laplacian(
        &g,
        egraph_linalg::AnisotropicLaplacianConfig::new()
            .with_alpha(0.0)
            .with_beta(-0.5)
            .with_degree_reg(0.0)
            .with_degree_cap(None)
            .with_reweighted_degree_norm(false),
    )
    .unwrap();
    let aniso_lmax = aniso
        .matrix
        .estimate_lambda_max_lanczos_with_config(&egraph_linalg::SpectrumEstimateConfig::default())
        .unwrap();
    let (lm_from_mat, st_from_mat) = compute_regularized_dog_varadhan_landmarks_from_matrix(
        &g,
        &aniso.matrix,
        aniso_lmax,
        &cfg_fine_only,
    )
    .unwrap();
    assert!(!st_from_mat.used_coarse_scaffold);
    assert!(lm_from_mat.d_coarse().is_none());
    assert!(
        lm_from_mat
            .d_dog()
            .iter()
            .all(|&v| v.is_finite() && v >= 0.0)
    );

    // Combinatorial Laplacian with large lambda_max > 2.0 and explicit application-side estimation
    let l_comb = egraph_linalg::combinatorial_laplacian(&g);
    let comb_est = estimate_dog_varadhan_params_from_matrix(
        &g,
        &l_comb,
        &egraph_linalg::SpectrumEstimateConfig::default(),
        0.0,
    )
    .unwrap();
    let cfg_comb = DogVaradhanConfig::from_estimate(&comb_est);
    let (lm_comb, st_comb) = compute_regularized_dog_varadhan_landmarks_from_matrix(
        &g,
        &l_comb,
        comb_est.lambda_max,
        &cfg_comb,
    )
    .unwrap();
    assert_eq!(st_comb.degree, cfg_comb.degree);
    assert!(st_comb.degree >= 40);
    assert!(lm_comb.d_dog().iter().all(|&v| v.is_finite() && v >= 0.0));

    // Zero matrix fast path
    let edgeless = Graph::<f64>::from_edges(4, &[], None, false, false).unwrap();
    let l_zero = egraph_linalg::combinatorial_laplacian(&edgeless);
    let (lm_zero, _) =
        compute_regularized_dog_varadhan_landmarks_from_matrix(&edgeless, &l_zero, 0.0, &cfg_comb)
            .unwrap();
    assert!(lm_zero.d_dog().iter().all(|&v| v.is_finite() && v >= 0.0));
}

#[test]
fn test_pivoted_rhgh_landmarks_determinism_and_monotonicity() {
    // Path of 10 nodes: ALT distances along the path must increase monotonically from 0.
    let edges: Vec<(u32, u32)> = (0..9).map(|i| (i, i + 1)).collect();
    let g = Graph::<f64>::from_edges(10, &edges, None, false, false).unwrap();

    let topo_est = estimate_rhgh_topology_params(&g);
    assert!(topo_est.gamma >= 0.5 && topo_est.gamma <= 32.0);
    assert!(topo_est.p_exp >= 0.6 && topo_est.p_exp <= 0.9);
    let cfg = RhghLandmarkConfig::from_topology_estimate(&topo_est)
        .with_n_landmarks(10)
        .with_num_probes(32)
        .with_min_degree(1)
        .with_seed(42);
    let (lm1, st1) = compute_pivoted_rhgh_landmarks(&g, &cfg).unwrap();
    let (lm2, st2) = compute_pivoted_rhgh_landmarks(&g, &cfg).unwrap();
    assert_eq!(lm1, lm2);
    assert_eq!(st1, st2);
    assert!(st1.all_converged);
    assert!(st1.gamma >= 0.5 && st1.gamma <= 32.0);
    assert!(st1.p_exp >= 0.6 && st1.p_exp <= 0.9);
    assert!(lm1.d_dog().iter().all(|&v| v.is_finite() && v >= 0.0));

    let (rhgh_res, rhgh_st) = compute_pivoted_rhgh_landmarks_result(&g, &cfg).unwrap();
    assert_eq!(rhgh_st, st1);
    assert_eq!(rhgh_res.num_nodes(), 10);
    assert_eq!(rhgh_res.num_landmarks(), 10);
    assert_eq!(rhgh_res.d_rhgh(), lm1.d_dog());
    assert_eq!(
        rhgh_res.alt_pair_distances(&[0, 0], &[1, 9]).unwrap(),
        lm1.alt_pair_distances(&[0, 0], &[1, 9]).unwrap()
    );
    let converted: DogVaradhanLandmarks = rhgh_res.into();
    assert_eq!(converted, lm1);

    let d01 = lm1.alt_pair_distances(&[0], &[1]).unwrap()[0];
    let d05 = lm1.alt_pair_distances(&[0], &[5]).unwrap()[0];
    let d09 = lm1.alt_pair_distances(&[0], &[9]).unwrap()[0];
    assert!(d01 > 0.0 && d05 > d01 && d09 > d05);

    // Empty, singleton, edgeless, and invalid configs.
    let empty = Graph::<f64>::from_edges(0, &[], None, false, false).unwrap();
    assert_eq!(
        compute_pivoted_rhgh_landmarks(&empty, &cfg)
            .unwrap()
            .0
            .num_nodes(),
        0
    );
    let single = Graph::<f64>::from_edges(1, &[], None, false, false).unwrap();
    assert_eq!(
        compute_pivoted_rhgh_landmarks(&single, &cfg)
            .unwrap()
            .0
            .num_landmarks(),
        1
    );
    let edgeless = Graph::<f64>::from_edges(4, &[], None, false, false).unwrap();
    let (le, se) = compute_pivoted_rhgh_landmarks(&edgeless, &cfg).unwrap();
    assert!(se.all_converged);
    assert!(le.d_dog().iter().all(|&v| v.is_finite() && v >= 0.0));

    let bad_gamma = cfg.clone().with_gamma(-1.0);
    assert!(compute_pivoted_rhgh_landmarks(&g, &bad_gamma).is_err());
    let bad_p = cfg.with_p_exp(f64::NAN);
    assert!(compute_pivoted_rhgh_landmarks(&g, &bad_p).is_err());
}

#[test]
fn test_landmarks_encapsulation_and_validation() {
    let empty_dog = DogVaradhanLandmarks::empty(0).unwrap();
    assert!(empty_dog.is_empty());
    let non_empty_dog = DogVaradhanLandmarks::empty(3).unwrap();
    assert!(!non_empty_dog.is_empty());
    assert_eq!(non_empty_dog.num_landmarks(), 0);

    let dog = DogVaradhanLandmarks::new_validated(2, vec![0], vec![0.0, 1.5], Some(vec![0.0, 3.0]))
        .unwrap();
    assert_eq!(dog.num_nodes(), 2);
    assert_eq!(dog.num_landmarks(), 1);
    let (n, lms, d_dog, d_coarse) = dog.into_parts();
    assert_eq!(n, 2);
    assert_eq!(lms, vec![0]);
    assert_eq!(d_dog, vec![0.0, 1.5]);
    assert_eq!(d_coarse, Some(vec![0.0, 3.0]));

    assert!(DogVaradhanLandmarks::new_validated(2, vec![2], vec![0.0, 1.0], None).is_err());
    assert!(DogVaradhanLandmarks::new_validated(2, vec![0], vec![0.0], None).is_err());
    assert!(DogVaradhanLandmarks::new_validated(2, vec![0], vec![0.0, -1.0], None).is_err());
    assert!(
        DogVaradhanLandmarks::new_validated(2, vec![0], vec![0.0, 1.0], Some(vec![0.0])).is_err()
    );
    assert!(
        DogVaradhanLandmarks::new_validated(2, vec![0], vec![0.0, 1.0], Some(vec![0.0, f64::NAN]))
            .is_err()
    );

    let empty_rhgh = RhghLandmarks::empty(0).unwrap();
    assert!(empty_rhgh.is_empty());
    let rhgh = RhghLandmarks::new_validated(2, vec![1], vec![2.0, 0.0]).unwrap();
    assert!(!rhgh.is_empty());
    let (rn, rlms, rd) = rhgh.into_parts();
    assert_eq!(rn, 2);
    assert_eq!(rlms, vec![1]);
    assert_eq!(rd, vec![2.0, 0.0]);

    assert!(RhghLandmarks::new_validated(2, vec![5], vec![0.0, 1.0]).is_err());
    assert!(RhghLandmarks::new_validated(2, vec![0], vec![0.0, f64::INFINITY]).is_err());
}

#[test]
fn test_dog_varadhan_landmarks_unit_weighted_csr_graph() {
    let edges: Vec<(u32, u32)> = (0..16)
        .map(|i| (i, (i + 1) % 16))
        .chain([(0, 8), (4, 12)])
        .collect();
    let g_unit = Graph::<()>::from_unweighted_edges(16, &edges, false, false).unwrap();
    let g_f64 = Graph::<f64>::from_edges(16, &edges, None, false, false).unwrap();

    let cfg = DogVaradhanConfig::default();
    let (lm_unit, st_unit) = compute_regularized_dog_varadhan_landmarks(&g_unit, &cfg).unwrap();
    let (lm_f64, st_f64) = compute_regularized_dog_varadhan_landmarks(&g_f64, &cfg).unwrap();
    assert_eq!(lm_unit, lm_f64);
    assert_eq!(st_unit, st_f64);

    let l_comb = egraph_linalg::combinatorial_laplacian(&g_unit);
    let lmax = l_comb
        .estimate_lambda_max_lanczos_with_config(&egraph_linalg::SpectrumEstimateConfig::default())
        .unwrap();
    let (lm_mat_unit, st_mat_unit) =
        compute_regularized_dog_varadhan_landmarks_from_matrix(&g_unit, &l_comb, lmax, &cfg)
            .unwrap();
    let (lm_mat_f64, st_mat_f64) =
        compute_regularized_dog_varadhan_landmarks_from_matrix(&g_f64, &l_comb, lmax, &cfg)
            .unwrap();
    assert_eq!(lm_mat_unit, lm_mat_f64);
    assert_eq!(st_mat_unit, st_mat_f64);
}

#[test]
fn test_varadhan_configs_accessors_validation_and_spectrum_config() {
    let mut dog = DogVaradhanConfig::default();
    let dog_orig = dog.clone();
    assert_eq!(dog.n_landmarks(), 64);
    assert_eq!(dog.min_degree(), 2);
    assert_eq!(dog.jl_dim(), 64);
    assert_eq!(dog.eps_psd().to_bits(), 1e-4_f64.to_bits());
    assert_eq!(dog.lambda_max().to_bits(), 2.0_f64.to_bits());
    assert!(dog.degree_normalize());
    assert_eq!(dog.p_exp().to_bits(), 0.5_f64.to_bits());
    assert_eq!(dog.eps_sim().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(dog.t_coarse().to_bits(), 48.0_f64.to_bits());
    assert_eq!(dog.seed(), 42);
    assert_eq!(dog.degree(), 40);
    assert_eq!(dog.coarse_degree(), 75);
    assert!(dog.validate().is_ok());

    assert!(dog.set_t1(0.0).is_err());
    assert!(dog.set_t2(f64::NAN).is_err());
    assert!(dog.set_alpha(-1.0).is_err());
    assert!(dog.set_beta_floor(1.0).is_err());
    assert!(dog.set_degree(0).is_err());
    assert!(dog.set_coarse_degree(0).is_err());
    assert!(dog.set_n_landmarks(0).is_err());
    assert!(dog.set_jl_dim(0).is_err());
    assert!(dog.set_eps_psd(-1e-3).is_err());
    assert!(dog.set_lambda_max(0.0).is_err());
    assert!(dog.set_p_exp(0.0).is_err());
    assert!(dog.set_eps_sim(0.0).is_err());
    assert!(dog.set_t_coarse(-1.0).is_err());
    assert_eq!(dog, dog_orig);

    let custom_spec = egraph_linalg::SpectrumEstimateConfig::new()
        .with_lanczos_steps(8)
        .with_lanczos_safety_factor(1.10)
        .with_seed(99);

    let edges: Vec<(u32, u32)> = (0..10).map(|i| (i, (i + 1) % 10)).collect();
    let g = Graph::<()>::from_unweighted_edges(10, &edges, false, false).unwrap();
    let l_comb = egraph_linalg::combinatorial_laplacian(&g);
    let lmax_custom = l_comb
        .estimate_lambda_max_lanczos_with_config(&custom_spec)
        .unwrap();
    let (lm, _st) =
        compute_regularized_dog_varadhan_landmarks_from_matrix(&g, &l_comb, lmax_custom, &dog)
            .unwrap();
    assert!(lm.d_dog().iter().all(|&v| v.is_finite() && v >= 0.0));

    let mut rhgh = RhghLandmarkConfig::default();
    let rhgh_orig = rhgh.clone();
    assert_eq!(rhgh.n_landmarks(), 64);
    assert_eq!(rhgh.min_degree(), 2);
    assert_eq!(rhgh.num_probes(), 64);
    assert_eq!(rhgh.rel_tol().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(rhgh.max_iterations(), 500);
    assert!(rhgh.normalize_1hop());
    assert_eq!(rhgh.seed(), 42);
    assert!(rhgh.set_gamma(0.0).is_err());
    assert!(rhgh.set_p_exp(-1.0).is_err());
    assert!(rhgh.set_n_landmarks(0).is_err());
    assert!(rhgh.set_num_probes(0).is_err());
    assert!(rhgh.set_rel_tol(-1e-3).is_err());
    assert!(rhgh.set_max_iterations(0).is_err());
    assert_eq!(rhgh, rhgh_orig);
    rhgh.set_normalize_1hop(false).unwrap().set_seed(7).unwrap();
    assert!(!rhgh.normalize_1hop());
    assert_eq!(rhgh.seed(), 7);
}

#[test]
fn test_t43_2_rhgh_phi0_deflation_eliminates_hub_zero_collapse() {
    // K_{2, 100} bi-hub graph: hubs 0 and 1 each connect to leaves 2..102.
    let mut edges = Vec::with_capacity(200);
    for leaf in 2..102u32 {
        edges.push((0, leaf));
        edges.push((1, leaf));
    }
    let g = Graph::<f64>::from_edges(102, &edges, None, false, false).unwrap();

    // Exact dense resolvent G = (I + gamma * L_sym)^{-1} for gamma = 32.0.
    let gamma = 32.0_f64;
    let (l_sym, _) = egraph_linalg::symmetric_normalized_laplacian(&g);
    let a_dense = l_sym
        .scale_and_shift(gamma, 1.0)
        .unwrap()
        .to_dense()
        .unwrap();
    let (evals, evecs) = egraph_linalg::symmetric_eigen_jacobi(&a_dense, 102, 200, 1e-13).unwrap();
    let mut g_00 = 0.0_f64;
    let mut g_11 = 0.0_f64;
    let mut g_01 = 0.0_f64;
    for k in 0..102 {
        let inv_l = 1.0 / evals[k];
        g_00 += evecs[k] * evecs[k] * inv_l;
        g_11 += evecs[102 + k] * evecs[102 + k] * inv_l;
        g_01 += evecs[k] * evecs[102 + k] * inv_l;
    }
    let psi_exact = g_01 / (g_00 * g_11).sqrt();
    let denom_gamma = (1.0 + 1.0 / gamma).ln();

    // Test both p=0.75 (default) and p=1.0 across 30 seeds with 1 landmark (making the other hub
    // a non-landmark JL-estimated node).
    for &p_exp in &[0.75_f64, 1.0_f64] {
        let exact_dist = (-psi_exact.ln() / denom_gamma).powf(p_exp);
        let mut errs = Vec::with_capacity(30);
        for seed in 1..=30u64 {
            let cfg = RhghLandmarkConfig::new()
                .with_gamma(gamma)
                .with_p_exp(p_exp)
                .with_n_landmarks(1)
                .with_min_degree(10)
                .with_num_probes(64)
                .with_normalize_1hop(false)
                .with_seed(seed);
            let (rhgh, stats) = compute_pivoted_rhgh_landmarks_result(&g, &cfg).unwrap();
            assert!(stats.all_converged);
            let lm = rhgh.landmarks()[0] as usize;
            let other_hub = if lm == 0 { 1 } else { 0 };
            let d = rhgh.d_rhgh()[other_hub];
            assert!(
                d > 0.5 * exact_dist,
                "zero-distance collapse on K_{{2,100}} p={p_exp} seed={seed}: d={d}, exact={exact_dist}"
            );
            errs.push((d - exact_dist).abs() / exact_dist);
        }
        let mean_rel_err = errs.iter().sum::<f64>() / (errs.len() as f64);
        assert!(
            mean_rel_err < 0.08,
            "excessive mean rel err for p={p_exp}: {mean_rel_err}"
        );
    }

    // Disconnected two-component bi-hub graph also runs cleanly with per-component phi_0 deflation.
    let mut disc_edges = edges;
    for leaf in 104..134u32 {
        disc_edges.push((102, leaf));
        disc_edges.push((103, leaf));
    }
    let g_disc = Graph::<f64>::from_edges(134, &disc_edges, None, false, false).unwrap();
    let disc_cfg = RhghLandmarkConfig::new()
        .with_gamma(32.0)
        .with_n_landmarks(4)
        .with_num_probes(32)
        .with_seed(7);
    let (disc_rhgh, disc_stats) =
        compute_pivoted_rhgh_landmarks_result(&g_disc, &disc_cfg).unwrap();
    assert!(disc_stats.all_converged);
    assert!(
        disc_rhgh
            .d_rhgh()
            .iter()
            .all(|&v| v.is_finite() && v >= 0.0)
    );
}

#[test]
fn test_t43_1_rhgh_dual_limits_combinatorial_hop_and_effective_resistance() {
    // Weighted 6-node graph where shortest weighted path (0-1-2: weight 20) differs from
    // shortest combinatorial hop path (0-3-4-5-2: 4 hops of weight 0.1 each = 0.4).
    let edges = vec![(0, 1), (1, 2), (0, 3), (3, 4), (4, 5), (5, 2)];
    let weights = vec![10.0, 10.0, 0.1, 0.1, 0.1, 0.1];
    let g = Graph::<f64>::from_edges(6, &edges, Some(&weights), false, false).unwrap();

    // 1. gamma -> 0^+ with p = 1.0 converges to combinatorial hop distance d_hop(0, 2) = 2.0,
    // NOT weighted shortest path 0.4. (Use gamma = 1e-5 so psi ~ 1e-10 stays above the 1e-15 floor.)
    let cfg_hop = RhghLandmarkConfig::new()
        .with_gamma(1e-5)
        .with_p_exp(1.0)
        .with_n_landmarks(6)
        .with_num_probes(64)
        .with_min_degree(1)
        .with_normalize_1hop(false)
        .with_rel_tol(1e-13)
        .with_seed(42);
    let (lm_hop, st_hop) = compute_pivoted_rhgh_landmarks(&g, &cfg_hop).unwrap();
    assert!(st_hop.all_converged);
    let d02_hop = lm_hop.alt_pair_distances(&[0], &[2]).unwrap()[0];
    assert!(
        (d02_hop - 2.0).abs() < 0.15,
        "gamma->0+ limit should approach combinatorial hop distance 2.0, got {d02_hop}"
    );

    // 2. gamma -> inf with p = 1.0 approaches (vol(G) / 2) * R_eff(i, j) on unweighted path P_4.
    let p4 = Graph::<f64>::from_edges(4, &[(0, 1), (1, 2), (2, 3)], None, false, false).unwrap();
    let vol = 6.0_f64; // sum of degrees = 1 + 2 + 2 + 1 = 6
    let cfg_res = RhghLandmarkConfig::new()
        .with_gamma(1e4)
        .with_p_exp(1.0)
        .with_n_landmarks(4)
        .with_num_probes(128)
        .with_min_degree(1)
        .with_normalize_1hop(false)
        .with_rel_tol(1e-12)
        .with_seed(42);
    let (lm_res, st_res) = compute_pivoted_rhgh_landmarks(&p4, &cfg_res).unwrap();
    assert!(st_res.all_converged);
    // On unweighted path P_4, R_eff(0, 3) = 3.0, so (vol / 2) * R_eff(0, 3) = 3 * 3 = 9.0.
    let d03_res = lm_res.alt_pair_distances(&[0], &[3]).unwrap()[0];
    assert!(
        (d03_res - 0.5 * vol * 3.0).abs() < 0.25,
        "gamma->inf limit should approach 9.0, got {d03_res}"
    );
}
