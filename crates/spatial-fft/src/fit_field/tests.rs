use super::*;
use crate::ibfft::InterpolationOrder;

fn brute_force_kl_and_entropy(
    layout: &Layout2d<f64>,
    epsilon_r: f64,
) -> (Vec<f64>, Vec<f64>, f64, Vec<f64>, Vec<f64>) {
    let n = layout.len();
    let mut kl_x = vec![0.0; n];
    let mut kl_y = vec![0.0; n];
    let mut ent_x = vec![0.0; n];
    let mut ent_y = vec![0.0; n];
    let mut total_z = 0.0;

    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = layout.x()[i] - layout.x()[j];
            let dy = layout.y()[i] - layout.y()[j];
            let d_sq = dx * dx + dy * dy;
            let w = 1.0 / (1.0 + d_sq);
            total_z += w;
            let w2 = w * w;
            kl_x[i] += w2 * dx;
            kl_y[i] += w2 * dy;

            let ke = 1.0 / (epsilon_r + d_sq);
            ent_x[i] += ke * dx;
            ent_y[i] += ke * dy;
        }
    }

    let denom = total_z.max(1e-12);
    for i in 0..n {
        kl_x[i] /= denom;
        kl_y[i] /= denom;
    }
    (kl_x, kl_y, denom, ent_x, ent_y)
}

#[test]
fn test_fit_field_fused_fft_call_counts_and_accuracy_bilinear_and_cubic() {
    let layout = Layout2d::from_xy(
        vec![-3.1, -1.8, -0.4, 0.2, 1.3, 2.7, -2.5, 2.1, 0.7, -1.0],
        vec![-2.2, 1.5, -0.7, 2.4, -1.9, 0.8, 2.6, -2.8, 0.3, -0.1],
    )
    .unwrap();
    let eps_r = 0.05;
    let (ex_kl_x, ex_kl_y, ex_z, ex_ent_x, ex_ent_y) = brute_force_kl_and_entropy(&layout, eps_r);

    for (order, max_kl_err, max_ent_rel_err, max_z_rel_err) in [
        (InterpolationOrder::Bilinear, 5e-3, 1e-2, 0.02),
        (InterpolationOrder::Cubic, 1e-3, 1e-3, 0.01),
    ] {
        let mut field =
            FitField2d::<f64>::new(FitFieldConfig::default().with_order(order)).unwrap();
        let mut out = FitFieldOutput::new();

        field.reset_fft_2d_call_count();
        field.evaluate(&layout, &mut out).unwrap();

        assert_eq!(out.stats.particle_forward_ffts, 2);
        assert!(out.stats.total_fft_2d_calls <= 8);
        assert_eq!(out.stats.total_fft_2d_calls, 8);
        assert_eq!(field.fft_2d_call_count(), 8);

        let z_rel = (out.total_z - ex_z).abs() / ex_z;
        assert!(z_rel < max_z_rel_err, "{order:?}: z_rel={z_rel}");

        for i in 0..layout.len() {
            let kl_err =
                (out.kl_repulsion_x[i] - ex_kl_x[i]).hypot(out.kl_repulsion_y[i] - ex_kl_y[i]);
            assert!(kl_err < max_kl_err, "{order:?}[{i}]: kl_err={kl_err}");

            let ent_norm = ex_ent_x[i].hypot(ex_ent_y[i]).max(1e-6);
            let ent_rel = (out.entropy_repulsion_x[i] - ex_ent_x[i])
                .hypot(out.entropy_repulsion_y[i] - ex_ent_y[i])
                / ent_norm;
            assert!(
                ent_rel < max_ent_rel_err,
                "{order:?}[{i}]: ent_rel={ent_rel}"
            );
        }
    }
}

#[test]
fn test_fit_field_kl_only_uses_five_ffts_and_f32_supported() {
    let layout = Layout2d::from_xy(vec![0.0_f32, 1.0, -1.0], vec![0.5, -0.5, 0.2]).unwrap();
    let mut field =
        FitField2d::<f32>::new(FitFieldConfig::default().with_compute_entropy(false)).unwrap();
    let mut out = FitFieldOutput::new();

    field.evaluate(&layout, &mut out).unwrap();
    assert_eq!(out.stats.particle_forward_ffts, 2);
    assert_eq!(out.stats.total_fft_2d_calls, 5);
    assert!(out.entropy_repulsion_x.is_empty());
    assert!(out.total_z.is_finite() && out.total_z > 0.0);
}

#[test]
fn test_fit_field_validation_errors() {
    assert!(matches!(
        FitField2d::<f64>::new(FitFieldConfig::default().with_epsilon_r(0.0)),
        Err(CoreError::InvalidInput(_))
    ));

    let mut field = FitField2d::<f64>::default();
    let bad = Layout2d::from_xy(vec![0.0, f64::NAN], vec![0.0, 1.0]).unwrap();
    let mut out = FitFieldOutput::new();
    assert!(matches!(
        field.evaluate(&bad, &mut out),
        Err(CoreError::NonFiniteValue { .. })
    ));
}

#[test]
fn test_fit_field_euclidean_layout_and_builders() {
    use crate::ibfft::IbFftConfig;
    use egraph_core::{Layout3d, LayoutNd};

    let ib_cfg = IbFftConfig::default().with_span_scaled_grid(28, 64, 512);
    let cfg = FitFieldConfig::default()
        .with_ibfft(ib_cfg)
        .with_order(InterpolationOrder::Cubic)
        .with_epsilon_r(0.1)
        .with_compute_entropy(true);
    assert_eq!(
        cfg.ibfft.grid_policy,
        crate::ibfft::IbFftGridPolicy::SpanScaled {
            intervals: 28,
            min_grid_dim: 64,
            max_grid_dim: 512,
        }
    );
    assert_eq!(cfg.ibfft.order, InterpolationOrder::Cubic);
    assert_eq!(cfg.epsilon_r, 0.1);
    assert!(cfg.compute_entropy);

    let xs = vec![-1.5, -0.5, 0.5, 1.5, 0.0];
    let ys = vec![0.2, -0.8, 1.1, -0.3, 0.4];
    let l2 = Layout2d::from_xy(xs.clone(), ys.clone()).unwrap();
    let mut flat = Vec::with_capacity(xs.len() * 2);
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        flat.push(x);
        flat.push(y);
    }
    let lnd2 = LayoutNd::from_flat(xs.len(), 2, &flat).unwrap();

    let mut f_l2 = FitField2d::<f64>::new(cfg.clone()).unwrap();
    let mut f_euc_2d = FitField2d::<f64>::new(cfg.clone()).unwrap();
    let mut f_euc_nd = FitField2d::<f64>::new(cfg).unwrap();
    let mut out1 = FitFieldOutput::new();
    let mut out2 = FitFieldOutput::new();
    let mut out3 = FitFieldOutput::new();

    f_l2.evaluate(&l2, &mut out1).unwrap();
    f_euc_2d.evaluate_euclidean(&l2, &mut out2).unwrap();
    f_euc_nd.evaluate_euclidean(&lnd2, &mut out3).unwrap();

    assert_eq!(out1.kl_repulsion_x, out2.kl_repulsion_x);
    assert_eq!(out1.kl_repulsion_y, out2.kl_repulsion_y);
    assert_eq!(out1.kl_repulsion_x, out3.kl_repulsion_x);
    assert_eq!(out1.kl_repulsion_y, out3.kl_repulsion_y);
    assert_eq!(out1.total_z, out3.total_z);
    assert_eq!(f_l2.last_stats(), f_euc_nd.last_stats());
    assert_eq!(f_l2.grid_spec(), f_euc_nd.grid_spec());
    assert_eq!(f_l2.config(), f_euc_nd.config());

    let l3 = Layout3d::<f64>::zeros(4);
    assert!(matches!(
        f_euc_nd.evaluate_euclidean(&l3, &mut out3),
        Err(CoreError::DimensionMismatch {
            expected: 2,
            actual: 3,
            ..
        })
    ));
    let lnd1 = LayoutNd::<f64>::zeros(4, 1).unwrap();
    assert!(matches!(
        f_euc_nd.evaluate_euclidean(&lnd1, &mut out3),
        Err(CoreError::DimensionMismatch {
            expected: 2,
            actual: 1,
            ..
        })
    ));
}

fn brute_force_kernel_kl(
    layout: &Layout2d<f64>,
    kernel: FieldRepulsionKernel,
) -> (Vec<f64>, Vec<f64>, f64) {
    let n = layout.len();
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for i in 0..n {
        min_x = min_x.min(layout.x()[i]);
        max_x = max_x.max(layout.x()[i]);
        min_y = min_y.min(layout.y()[i]);
        max_y = max_y.max(layout.y()[i]);
    }
    let span = (max_x - min_x).max(max_y - min_y).max(1e-4);
    let s = kernel.screen_inv_sq_from_span(span);

    let mut kl_x = vec![0.0; n];
    let mut kl_y = vec![0.0; n];
    let mut total_z = 0.0;
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = layout.x()[i] - layout.x()[j];
            let dy = layout.y()[i] - layout.y()[j];
            let (k1, k2) = kernel.eval_k1_k2(dx * dx + dy * dy, 0.0, s);
            total_z += k1;
            kl_x[i] += k2 * dx;
            kl_y[i] += k2 * dy;
        }
    }
    let denom = total_z.max(1e-12);
    for i in 0..n {
        kl_x[i] /= denom;
        kl_y[i] /= denom;
    }
    (kl_x, kl_y, denom)
}

#[test]
fn test_field_repulsion_kernel_variational_derivative_and_validation() {
    let kernels = [
        FieldRepulsionKernel::Cauchy,
        FieldRepulsionKernel::GeneralizedCauchy { gamma: 1.5 },
        FieldRepulsionKernel::GeneralizedCauchy { gamma: 2.0 },
        FieldRepulsionKernel::GeneralizedCauchy { gamma: 2.75 },
        FieldRepulsionKernel::ScreenedCauchy {
            screen_frac: 0.3,
            min_screen: 1.0,
        },
    ];
    let eps = 1e-6;
    for kernel in kernels {
        kernel.validate().unwrap();
        let s = kernel.screen_inv_sq_from_span(10.0);
        for &r2 in &[0.05, 0.5, 2.0, 9.0, 36.0] {
            let (_k1, k2) = kernel.eval_k1_k2(r2, 0.0, s);
            let (k1_p, _) = kernel.eval_k1_k2(r2 + eps, 0.0, s);
            let (k1_m, _) = kernel.eval_k1_k2(r2 - eps, 0.0, s);
            let fd = -(k1_p - k1_m) / (2.0 * eps);
            assert!(
                (k2 - fd).abs() <= 1e-8 * (1.0 + k2.abs()),
                "derivative mismatch for {kernel:?} at r2={r2}: k2={k2}, fd={fd}"
            );
        }
    }

    // Invalid parameters must fail fast.
    for bad in [
        FieldRepulsionKernel::GeneralizedCauchy { gamma: 0.25 },
        FieldRepulsionKernel::GeneralizedCauchy { gamma: 0.0 },
        FieldRepulsionKernel::GeneralizedCauchy { gamma: 6.1 },
        FieldRepulsionKernel::GeneralizedCauchy { gamma: f64::NAN },
        FieldRepulsionKernel::ScreenedCauchy {
            screen_frac: 0.0,
            min_screen: 1.0,
        },
        FieldRepulsionKernel::ScreenedCauchy {
            screen_frac: 0.3,
            min_screen: -0.5,
        },
        FieldRepulsionKernel::ScreenedCauchy {
            screen_frac: f64::INFINITY,
            min_screen: 1.0,
        },
    ] {
        assert!(matches!(bad.validate(), Err(CoreError::InvalidInput(_))));
        assert!(matches!(
            FitField2d::<f64>::new(FitFieldConfig::default().with_repulsion_kernel(bad)),
            Err(CoreError::InvalidInput(_))
        ));
    }
}

#[test]
fn test_fit_field_generalized_and_screened_cauchy_match_bruteforce() {
    let layout = Layout2d::<f64>::init(96, 42, 6.0).unwrap();
    let kernels = [
        FieldRepulsionKernel::GeneralizedCauchy { gamma: 1.5 },
        FieldRepulsionKernel::GeneralizedCauchy { gamma: 2.0 },
        FieldRepulsionKernel::ScreenedCauchy {
            screen_frac: 0.35,
            min_screen: 1.0,
        },
    ];
    for order in [InterpolationOrder::Bilinear, InterpolationOrder::Cubic] {
        let mut field = FitField2d::<f64>::new(
            FitFieldConfig::default()
                .with_order(order)
                .with_compute_entropy(false),
        )
        .unwrap();
        let mut out = FitFieldOutput::<f64>::new();
        for kernel in kernels {
            field.set_repulsion_kernel(kernel).unwrap();
            field.evaluate(&layout, &mut out).unwrap();
            let (ref_x, ref_y, ref_z) = brute_force_kernel_kl(&layout, kernel);
            let rel_z = (out.total_z - ref_z).abs() / ref_z;
            assert!(
                rel_z < 3e-2,
                "Z mismatch for {kernel:?} ({order:?}): rel_z={rel_z}"
            );

            let mut err_sq = 0.0;
            let mut ref_sq = 0.0;
            for i in 0..layout.len() {
                let ex = out.kl_repulsion_x[i] - ref_x[i];
                let ey = out.kl_repulsion_y[i] - ref_y[i];
                err_sq += ex * ex + ey * ey;
                ref_sq += ref_x[i] * ref_x[i] + ref_y[i] * ref_y[i];
            }
            let rel_l2 = (err_sq / ref_sq.max(1e-18)).sqrt();
            let tol = match order {
                InterpolationOrder::Bilinear => 4e-2,
                InterpolationOrder::Cubic => 1.5e-2,
            };
            assert!(
                rel_l2 < tol,
                "KL force mismatch for {kernel:?} ({order:?}): rel_l2={rel_l2} (tol={tol})"
            );
        }
    }
}

#[test]
fn test_fit_field_kernel_adversarial_boundaries_and_extreme_aspect() {
    // Underflowing min_screen (where 1 / min_screen^2 overflows f64) must fail fast.
    let underflow_kernel = FieldRepulsionKernel::ScreenedCauchy {
        screen_frac: 1e-200,
        min_screen: 1e-200,
    };
    assert!(matches!(
        underflow_kernel.validate(),
        Err(CoreError::InvalidInput(_))
    ));
    // Direct eval_k1_k2 must never produce NaN even at extreme r2 or huge screen_inv_sq.
    let (k1_zero, k2_zero) = underflow_kernel.eval_k1_k2(0.0, 0.0, 1e100);
    assert!(k1_zero.is_finite() && k2_zero.is_finite());
    let (k1_huge, k2_huge) = underflow_kernel.eval_k1_k2(1e250, 0.0, 1e100);
    assert_eq!((k1_huge, k2_huge), (0.0, 0.0));

    // Extreme 40:1 aspect-ratio strip + gamma boundary values (0.251, 6.0) + min_screen clamp.
    let n = 60usize;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for i in 0..n {
        xs.push((i as f64) * 0.4); // span ~ 23.6
        ys.push(((i % 3) as f64 - 1.0) * 0.3); // span ~ 0.6
    }
    let strip = Layout2d::<f64>::from_xy(xs, ys).unwrap();
    let edge_kernels = [
        FieldRepulsionKernel::GeneralizedCauchy { gamma: 0.251 },
        FieldRepulsionKernel::GeneralizedCauchy { gamma: 6.0 },
        FieldRepulsionKernel::ScreenedCauchy {
            screen_frac: 1e-6,
            min_screen: 0.5,
        },
        FieldRepulsionKernel::ScreenedCauchy {
            screen_frac: 0.2,
            min_screen: 1.0,
        },
    ];
    let mut field = FitField2d::<f64>::new(
        FitFieldConfig::default()
            .with_order(InterpolationOrder::Cubic)
            .with_compute_entropy(false),
    )
    .unwrap();
    let mut out = FitFieldOutput::<f64>::new();
    for kernel in edge_kernels {
        field.set_repulsion_kernel(kernel).unwrap();
        field.evaluate(&strip, &mut out).unwrap();
        assert!(out.total_z.is_finite() && out.total_z > 0.0);
        assert!(out.kl_repulsion_x.iter().all(|v| v.is_finite()));
        assert!(out.kl_repulsion_y.iter().all(|v| v.is_finite()));
        let (ref_x, ref_y, ref_z) = brute_force_kernel_kl(&strip, kernel);
        let rel_z = (out.total_z - ref_z).abs() / ref_z.max(1e-12);
        assert!(
            rel_z < 7e-2,
            "strip Z mismatch for {kernel:?}: rel_z={rel_z}"
        );
        let mut err_sq = 0.0;
        let mut ref_sq = 0.0;
        for i in 0..n {
            let ex = out.kl_repulsion_x[i] - ref_x[i];
            let ey = out.kl_repulsion_y[i] - ref_y[i];
            err_sq += ex * ex + ey * ey;
            ref_sq += ref_x[i] * ref_x[i] + ref_y[i] * ref_y[i];
        }
        let rel_l2 = (err_sq / ref_sq.max(1e-18)).sqrt();
        assert!(
            rel_l2 < 9e-2,
            "strip KL mismatch for {kernel:?}: rel_l2={rel_l2}"
        );
    }
}

#[test]
fn test_eval_self_z_separable_matches_4d_reference_including_boundary_clamps() {
    use crate::ibfft::{
        IbFftConfig, IbFftGridSpec, cell_grid_indices, eval_self_z_separable, stencil_axis,
    };

    let kernels = [
        FieldRepulsionKernel::Cauchy,
        FieldRepulsionKernel::GeneralizedCauchy { gamma: 1.75 },
        FieldRepulsionKernel::ScreenedCauchy {
            screen_frac: 0.3,
            min_screen: 1.0,
        },
    ];

    for order in [InterpolationOrder::Bilinear, InterpolationOrder::Cubic] {
        let spec = IbFftGridSpec::from_bounds(
            -10.0,
            10.0,
            -8.0,
            8.0,
            &IbFftConfig::default().with_order(order),
        )
        .unwrap();
        let len = order.stencil_len();
        let coords = [
            (-5.0, -5.0),
            (0.0, 0.0),
            (0.37, 0.81),
            (spec.nx as f64 - 0.5, spec.ny as f64 - 0.5),
            (spec.nx as f64 + 3.2, spec.ny as f64 + 4.5),
            (12.34, 15.67),
        ];

        for kernel in kernels {
            let screen_inv_sq = kernel.screen_inv_sq(&spec);
            let mut k1_local = [[0.0_f64; 7]; 7];
            for (du_idx, row) in k1_local.iter_mut().enumerate() {
                let dx = (du_idx as isize - 3) as f64 * spec.hx;
                for (dv_idx, cell) in row.iter_mut().enumerate() {
                    let dy = (dv_idx as isize - 3) as f64 * spec.hy;
                    *cell = kernel
                        .eval_k1_k2(dx * dx + dy * dy, spec.softening_sq, screen_inv_sq)
                        .0;
                }
            }
            let mut k1_nonneg = [[0.0_f64; 4]; 4];
            for (du, row) in k1_nonneg[..len].iter_mut().enumerate() {
                let dx = du as f64 * spec.hx;
                for (dv, cell) in row[..len].iter_mut().enumerate() {
                    let dy = dv as f64 * spec.hy;
                    *cell = kernel
                        .eval_k1_k2(dx * dx + dy * dy, spec.softening_sq, screen_inv_sq)
                        .0;
                }
            }

            for &(u_real, v_real) in &coords {
                let (u0, wu) = stencil_axis(u_real, spec.nx, order);
                let (v0, wv) = stencil_axis(v_real, spec.ny, order);
                let (u_idx, v_idx, cell_len) = cell_grid_indices(u0, v0, order);
                assert_eq!(cell_len, len);

                let mut ref_self_z = 0.0;
                for (k1, &uk1) in u_idx[..len].iter().enumerate() {
                    for (l1, &vl1) in v_idx[..len].iter().enumerate() {
                        let w1 = wu[k1] * wv[l1];
                        for (k2, &uk2) in u_idx[..len].iter().enumerate() {
                            let du = (uk2 as isize - uk1 as isize + 3) as usize;
                            for (l2, &vl2) in v_idx[..len].iter().enumerate() {
                                let dv = (vl2 as isize - vl1 as isize + 3) as usize;
                                ref_self_z += w1 * (wu[k2] * wv[l2]) * k1_local[du][dv];
                            }
                        }
                    }
                }

                let fast_self_z = eval_self_z_separable(&wu, &wv, &k1_nonneg, len);
                assert!(
                    (fast_self_z - ref_self_z).abs() < 1e-14,
                    "{order:?} {kernel:?} ({u_real}, {v_real}): fast={fast_self_z} vs ref={ref_self_z}"
                );
            }
        }
    }
}
