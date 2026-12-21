use egraph_core::{Graph, IterativeSolver, Layout2d, Layout3d, LayoutStorage};
use egraph_neighborhood::graph_12hop_row_normalized_probabilities;
use egraph_spatial_fft::{IbFftConfig, InterpolationOrder};

use super::{make_barbell_graph, make_grid_graph, make_stages, seeded_layout};
use crate::backends::{BarnesHut, Exact, FitFft, LinearFft};
use crate::ts_net::{
    DEFAULT_CSAFE_C_CLUST, DEFAULT_CSAFE_C_MESH, FieldAccelPolicy, LaplacianMajorizerScratch,
    MetricAnchorWeighting, ScaleNormalizedPolishConfig, TsNetConfig, TsNetSolver,
    UnifiedMetricAnchor, VirialScaleInitConfig, apply_bounded_chebyshev_2rhs,
    assemble_secant_laplacian_2d, compute_bochner_diagonal_majorizer, compute_cluster_safe_damping,
    evr2_gamma_target, evr2_gated_bsm_schedule, evr2_gated_bsm_schedule_with_params,
    run_scale_normalized_polish_2d, scale_normalized_attr_factor, virial_scale_init_2d,
};

fn symmetric_eigenvalues_jacobi(n: usize, a_in: &[f64]) -> Vec<f64> {
    let mut a = a_in.to_vec();
    for _ in 0..64 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a[p * n + q].abs());
                if a[p * n + q].abs() <= 1e-14 {
                    continue;
                }
                let apq = a[p * n + q];
                let tau = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        a[r * n + p] = c * arp - s * arq;
                        a[p * n + r] = a[r * n + p];
                        a[r * n + q] = s * arp + c * arq;
                        a[q * n + r] = a[r * n + q];
                    }
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
    }
    (0..n).map(|i| a[i * n + i]).collect()
}

fn eval_kl_energy(probs: &egraph_neighborhood::SparseProbabilities, layout: &Layout2d<f64>) -> f64 {
    let n = probs.num_nodes();
    let xs = layout.x();
    let ys = layout.y();
    let mut ea = 0.0;
    for i in 0..n {
        let (nbrs, vals) = probs.row(i);
        for (&j_u, &p) in nbrs.iter().zip(vals.iter()) {
            let j = j_u as usize;
            if j == i {
                continue;
            }
            let dx = xs[i] - xs[j];
            let dy = ys[i] - ys[j];
            ea += p * (dx * dx + dy * dy).ln_1p();
        }
    }
    let mut z = 0.0;
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = xs[i] - xs[j];
            let dy = ys[i] - ys[j];
            z += 1.0 / (1.0 + dx * dx + dy * dy);
        }
    }
    ea + z.ln()
}

#[test]
fn default_tsnet_config_unchanged_and_deterministic() {
    let cfg = TsNetConfig::default();
    assert_eq!(cfg.accel_policy(), FieldAccelPolicy::LegacyJacobs);
    assert_eq!(cfg.scale_normalized_polish(), None);

    let g = make_grid_graph(4, 4);
    let mut cfg_run = cfg.with_stages(make_stages(5, 5, 5, 0.0));
    cfg_run.learning_rate = 30.0;
    let mut l1 = seeded_layout::<f64>(g.num_nodes(), 1.0, 42);
    let mut l2 = l1.clone();

    let mut s1 = TsNetSolver::<Layout2d<f64>, Exact>::new(&g, cfg_run.clone()).unwrap();
    let mut s2 = TsNetSolver::<Layout2d<f64>, Exact>::new(&g, cfg_run).unwrap();
    s1.run(&mut l1).unwrap();
    s2.run(&mut l2).unwrap();
    assert_eq!(l1.x(), l2.x());
    assert_eq!(l1.y(), l2.y());
    assert_eq!(s1.arn_restarts(), 0);
    assert_eq!(s1.last_virial_scale(), 1.0);
}

#[test]
fn bounded_chebyshev_is_strictly_spd_and_contained_in_unit_interval() {
    let g = make_grid_graph(5, 5);
    let n = g.num_nodes();
    let probs = graph_12hop_row_normalized_probabilities(&g, 0.5, None, 42).unwrap();
    let lay = seeded_layout::<f64>(n, 4.0, 42);
    let mut attr_x = vec![0.0; n];
    let mut attr_y = vec![0.0; n];
    let mut sc = LaplacianMajorizerScratch::new(n, probs.nnz());
    assemble_secant_laplacian_2d(
        &probs,
        lay.x(),
        lay.y(),
        1.0,
        1.0,
        &mut attr_x,
        &mut attr_y,
        &mut sc.edge_w_lap,
        &mut sc.diag_lap,
    );
    let mut bochner = vec![0.0; n];
    let phi1_dummy = vec![1.0; n];
    compute_bochner_diagonal_majorizer(&phi1_dummy, n as f64, &mut bochner);
    assert!(bochner.iter().all(|&v| v > 0.0 && v.is_finite()));

    compute_cluster_safe_damping(
        lay.x(),
        lay.y(),
        &sc.diag_lap,
        &phi1_dummy,
        n as f64,
        DEFAULT_CSAFE_C_MESH,
        DEFAULT_CSAFE_C_CLUST,
        &mut sc.damp_diag,
    );

    let mut a_mat = vec![0.0_f64; n * n];
    for i in 0..n {
        a_mat[i * n + i] = sc.diag_lap[i] + sc.damp_diag[i];
        let s = probs.indptr()[i] as usize;
        let e = probs.indptr()[i + 1] as usize;
        for (pos, &j_u) in probs.indices()[s..e].iter().enumerate() {
            let j = j_u as usize;
            a_mat[i * n + j] -= sc.edge_w_lap[s + pos];
        }
    }
    let mut l_chol = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a_mat[i * n + j];
            for k in 0..j {
                sum -= l_chol[i * n + k] * l_chol[j * n + k];
            }
            l_chol[i * n + j] = if i == j {
                sum.max(1e-30).sqrt()
            } else {
                sum / l_chol[j * n + j]
            };
        }
    }

    let edge_w = sc.edge_w_lap.clone();
    let diag_l = sc.diag_lap.clone();
    let damp_d = sc.damp_diag.clone();
    let zeros = vec![0.0_f64; n];
    for k_cheb in [3usize, 5, 8] {
        let mut p_mat = vec![0.0_f64; n * n];
        let mut ej = vec![0.0_f64; n];
        for j in 0..n {
            ej.fill(0.0);
            ej[j] = 1.0;
            let (ux, _) = apply_bounded_chebyshev_2rhs(
                &probs, &edge_w, &diag_l, &damp_d, &ej, &zeros, k_cheb, 0.04, &mut sc,
            );
            for i in 0..n {
                p_mat[i * n + j] = ux[i];
            }
        }
        let mut max_p = 0.0_f64;
        let mut max_asym = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                max_p = max_p.max(p_mat[i * n + j].abs());
                max_asym = max_asym.max((p_mat[i * n + j] - p_mat[j * n + i]).abs());
            }
        }
        assert!(
            max_asym / max_p < 1e-13,
            "BoundedCheb(k={k_cheb}) asymmetry: {}",
            max_asym / max_p
        );
        let mut pl = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0;
                for m in j..n {
                    acc += 0.5 * (p_mat[i * n + m] + p_mat[m * n + i]) * l_chol[m * n + j];
                }
                pl[i * n + j] = acc;
            }
        }
        let mut ltpl = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0;
                for m in i..n {
                    acc += l_chol[m * n + i] * pl[m * n + j];
                }
                ltpl[i * n + j] = acc;
            }
        }
        let evals = symmetric_eigenvalues_jacobi(n, &ltpl);
        let lmin = evals.iter().copied().fold(f64::INFINITY, f64::min);
        let lmax = evals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            lmin > 0.0 && lmax <= 1.0 + 1e-9,
            "BoundedCheb(k={k_cheb}) spectrum out of (0, 1]: [{lmin}, {lmax}]"
        );
    }
}

#[test]
fn virial_scale_init_and_preconditioned_arn_across_backends_and_backings() {
    let g = make_barbell_graph(12);
    let n = g.num_nodes();
    let probs = graph_12hop_row_normalized_probabilities(&g, 0.5, None, 42).unwrap();

    let make_compact_barbell = |seed: u64| -> Layout2d<f64> {
        let mut lay = seeded_layout::<f64>(n, 0.15, seed);
        let (xm, _) = lay.xy_mut();
        for x in &mut xm[..12] {
            *x -= 0.6;
        }
        for x in &mut xm[12..24] {
            *x += 0.6;
        }
        lay
    };

    for order in [InterpolationOrder::Bilinear, InterpolationOrder::Cubic] {
        let mut lay_v = make_compact_barbell(7);
        let rep = virial_scale_init_2d(
            &mut lay_v,
            &probs,
            &IbFftConfig::default().with_order(order),
            &VirialScaleInitConfig::default(),
        )
        .unwrap();
        assert!(rep.accepted && rep.kl_after < rep.kl_before);
        assert!(
            rep.scale_factor > 1.0 && rep.scale_factor <= 20.0,
            "expected s* in (1, 20] for {order:?}, got {}",
            rep.scale_factor
        );
        assert!((rep.v_p_final - rep.v_q_final).abs() < 1e-4);
    }

    // Factorized RN-tsNET + FitFft + CSafe-BCheb5-ARN + ScaleNormalizedPolish.
    let arn_stages = || {
        vec![
            crate::ts_net::TsNetStage::new()
                .with_iterations(20)
                .with_exaggeration(1.0)
                .with_lambda_kl(1.0)
                .with_lambda_c(0.0),
        ]
    };
    for policy in [
        FieldAccelPolicy::csafe_bcheb5_arn(true),
        FieldAccelPolicy::csafe_pcg5_arn(true),
    ] {
        let cfg = TsNetConfig::rn_tsnet(n)
            .with_stages(arn_stages())
            .with_node_scaled_lrs(n, 3.0)
            .with_accel_policy(policy)
            .with_scale_normalized_polish(Some(ScaleNormalizedPolishConfig::default()));
        let mut l1 = make_compact_barbell(19);
        let mut l2 = l1.clone();
        let kl0 = eval_kl_energy(&probs, &l1);
        let mut s1 = TsNetSolver::<Layout2d<f64>, FitFft>::rn_tsnet(&g, cfg.clone()).unwrap();
        let mut s2 = TsNetSolver::<Layout2d<f64>, FitFft>::rn_tsnet(&g, cfg).unwrap();
        s1.run(&mut l1).unwrap();
        s2.run(&mut l2).unwrap();
        LayoutStorage::validate_finite(&l1).unwrap();
        assert_eq!(l1.x(), l2.x());
        assert_eq!(l1.y(), l2.y());
        assert!(s1.last_virial_scale() > 1.0);
        let kl1 = eval_kl_energy(&probs, &l1);
        assert!(kl1 < kl0, "expected KL decrease: {kl0} -> {kl1}");
    }

    // WeightedCsr + Exact + LinearFft + CSafe-BCheb5-ARN.
    let csr_cfg = TsNetConfig::pure_2hop()
        .with_stages(arn_stages())
        .with_accel_policy(FieldAccelPolicy::csafe_bcheb5_arn(true))
        .with_scale_normalized_polish(Some(ScaleNormalizedPolishConfig::default()));
    let mut l_ex = make_compact_barbell(23);
    let mut s_ex = TsNetSolver::<Layout2d<f64>, Exact>::new(&g, csr_cfg.clone()).unwrap();
    s_ex.run(&mut l_ex).unwrap();
    LayoutStorage::validate_finite(&l_ex).unwrap();
    assert!(s_ex.last_virial_scale() > 1.0);

    let mut l_lin = make_compact_barbell(23);
    let mut s_lin = TsNetSolver::<Layout2d<f64>, LinearFft>::new(&g, csr_cfg).unwrap();
    s_lin.run(&mut l_lin).unwrap();
    LayoutStorage::validate_finite(&l_lin).unwrap();
    assert!(s_lin.last_virial_scale() > 1.0);
}

#[test]
fn scale_normalized_polish_gradient_evr2_helpers_and_fail_fast_validation() {
    let g = make_grid_graph(4, 4);
    let n = g.num_nodes();
    let probs = graph_12hop_row_normalized_probabilities(&g, 0.5, None, 42).unwrap();
    let lay = seeded_layout::<f64>(n, 2.5, 31);
    let b = 1.5_f64;
    let gamma = 1.6_f64;

    let eval_energy = |xs: &[f64], ys: &[f64]| -> f64 {
        let mut ea = 0.0_f64;
        for i in 0..n {
            let (nbrs, vals) = probs.row(i);
            for (&j_u, &p) in nbrs.iter().zip(vals.iter()) {
                let j = j_u as usize;
                let dx = xs[i] - xs[j];
                let dy = ys[i] - ys[j];
                let r2 = dx * dx + dy * dy;
                ea += p * r2.powf(b).ln_1p() / b;
            }
        }
        let mut z = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let dx = xs[i] - xs[j];
                let dy = ys[i] - ys[j];
                z += (1.0 + dx * dx + dy * dy).powf(-gamma);
            }
        }
        ea + z.ln() / gamma
    };

    let mut z = 0.0_f64;
    let mut rx = vec![0.0; n];
    for (i, rx_i) in rx.iter_mut().enumerate() {
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = lay.x()[i] - lay.x()[j];
            let dy = lay.y()[i] - lay.y()[j];
            let a = 1.0 + dx * dx + dy * dy;
            let k1 = a.powf(-gamma);
            let k2 = gamma * k1 / a;
            z += k1;
            *rx_i += k2 * dx;
        }
    }
    let eps = 1e-6_f64;
    for i in [0usize, 5, 11] {
        let (nbrs, vals) = probs.row(i);
        let mut ax = 0.0_f64;
        for (&j_u, &p) in nbrs.iter().zip(vals.iter()) {
            let j = j_u as usize;
            let dx = lay.x()[i] - lay.x()[j];
            let dy = lay.y()[i] - lay.y()[j];
            ax += p * scale_normalized_attr_factor(dx * dx + dy * dy, b) * dx;
        }
        let gx_an = 4.0 * (ax - (1.0 / gamma) * (rx[i] / z));
        let mut xp = lay.x().to_vec();
        let mut xm = lay.x().to_vec();
        xp[i] += eps;
        xm[i] -= eps;
        let gx_fd = (eval_energy(&xp, lay.y()) - eval_energy(&xm, lay.y())) / (2.0 * eps);
        assert!(
            (gx_an - gx_fd).abs() < 1e-7,
            "F_{{b,gamma}} grad mismatch at {i}: an={gx_an}, fd={gx_fd}"
        );
    }

    let mut lay_p = lay.clone();
    run_scale_normalized_polish_2d(
        &mut lay_p,
        &probs,
        5.0,
        8,
        &ScaleNormalizedPolishConfig::default(),
        &IbFftConfig::default(),
    )
    .unwrap();
    LayoutStorage::validate_finite(&lay_p).unwrap();

    // EVR2 gate helpers and UnifiedMetricAnchor composition.
    let s_low = evr2_gated_bsm_schedule(0.20).unwrap();
    assert_eq!(s_low.gate, 0.0);
    assert_eq!(s_low.lambda_s1, 0.0);
    let s_high = evr2_gated_bsm_schedule(0.80).unwrap();
    assert!((s_high.gate - 1.0).abs() < 1e-12);
    assert!((s_high.lambda_s1 - 0.25).abs() < 1e-12);
    assert_eq!(
        s_high.weighting,
        MetricAnchorWeighting::RelativeLongRangeGated {
            median_frac: 0.4,
            power: 1.0
        }
    );
    assert!((evr2_gamma_target(0.20).unwrap() - 1.0).abs() < 1e-12);
    assert!((evr2_gamma_target(0.80).unwrap() - 1.6).abs() < 1e-12);
    let s_custom =
        evr2_gated_bsm_schedule_with_params(0.5, 0.2, 0.6, [0.4, 0.2, 0.1], 0.3, 1.5).unwrap();
    assert!((s_custom.gate - 0.5).abs() < 1e-12);
    assert!((s_custom.lambda_s1 - 0.2).abs() < 1e-12);
    assert!(evr2_gated_bsm_schedule(1.5).is_err());
    assert!(evr2_gamma_target(f64::NAN).is_err());

    let pivots = [0u32, 3, 12, 15];
    let mut piv_dists = Vec::with_capacity(pivots.len() * n);
    for &p in &pivots {
        let (pr, pc) = ((p as usize) / 4, (p as usize) % 4);
        for v in 0..n {
            let (vr, vc) = (v / 4, v % 4);
            piv_dists.push((pr.abs_diff(vr) + pc.abs_diff(vc)) as u32);
        }
    }
    let anc = UnifiedMetricAnchor::from_hop_pivots(
        n,
        &pivots,
        &piv_dists,
        pivots.len(),
        s_high.weighting,
        0.05,
    )
    .unwrap();
    assert_eq!(anc.num_nodes(), n);

    // Fail-fast checks on invalid configs, 3D target, and BarnesHut with gamma_end > 1.
    assert!(
        TsNetConfig::default()
            .with_accel_policy(FieldAccelPolicy::CSafeBChebArn {
                k_cheb: 0,
                lambda0: 0.04,
                virial_init: false,
            })
            .validate()
            .is_err()
    );
    assert!(
        TsNetConfig::default()
            .with_scale_normalized_polish(Some(
                ScaleNormalizedPolishConfig::default().with_attr_b(0.5)
            ))
            .validate()
            .is_err()
    );
    let bad_bh = TsNetConfig::default()
        .with_scale_normalized_polish(Some(ScaleNormalizedPolishConfig::default()));
    assert!(TsNetSolver::<Layout2d<f64>, BarnesHut>::new(&g, bad_bh).is_err());
    let bad_3d =
        TsNetConfig::default().with_accel_policy(FieldAccelPolicy::csafe_bcheb5_arn(false));
    assert!(TsNetSolver::<Layout3d<f64>, BarnesHut>::new(&g, bad_3d).is_err());
    let g_empty = Graph::<f64>::from_edges(0, &[], None, false, false).unwrap();
    let mut lay_empty = Layout2d::<f64>::zeros(0);
    assert!(
        virial_scale_init_2d(
            &mut lay_empty,
            &egraph_neighborhood::SparseProbabilities::empty(0),
            &IbFftConfig::default(),
            &VirialScaleInitConfig::default(),
        )
        .is_ok()
    );
    let _ = g_empty;
}
