use egraph_core::{DeterministicRng, EuclideanLayout, Layout2d, Scalar};
use egraph_spatial_fft::{
    Complex32, Complex64, DensityFieldKernel, EntropyKernel, Fft2dEngine, Fft2dWorkspace,
    Fft2dWorkspaceF32, FieldRepulsionKernel, FitField2d, FitFieldConfig, FitFieldEvaluator,
    FitFieldOutput, IbFft2d, IbFftConfig, IbFftGridSpec, InterpolationOrder, R2cFft2dEngine,
    R2cFft2dWorkspaceF32, ScreenedPoissonConfig, ScreenedPoissonEvaluator, ScreenedPoissonField2d,
    ScreenedPoissonOutput, SmoothFft2dWorkspace, SmoothFft2dWorkspaceF32,
    SmoothR2cFft2dWorkspaceF32,
};

fn brute_force_2d_conv(a: &[Complex64], b: &[Complex64], w: usize, h: usize) -> Vec<Complex64> {
    let mut out = vec![Complex64::ZERO; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sum = Complex64::ZERO;
            for ky in 0..h {
                let sy = (y + h - ky) % h;
                for kx in 0..w {
                    let sx = (x + w - kx) % w;
                    sum += a[sy * w + sx] * b[ky * w + kx];
                }
            }
            out[y * w + x] = sum;
        }
    }
    out
}

fn run_fft2d_f64_generic<E: Fft2dEngine<Complex64>>(engine: &mut E, w: usize, h: usize) {
    let mut rng = DeterministicRng::from_seed_u64(101);
    let mut vec1d: Vec<Complex64> = (0..w)
        .map(|_| Complex64::new(rng.next_f64() * 2.0 - 1.0, rng.next_f64() * 2.0 - 1.0))
        .collect();
    let orig1d = vec1d.clone();
    engine.fft_1d(&mut vec1d, false).unwrap();
    engine.fft_1d(&mut vec1d, true).unwrap();
    for (a, b) in vec1d.iter().zip(orig1d.iter()) {
        assert!((*a - *b).norm_sq().sqrt() < 1e-12);
    }

    let sig: Vec<Complex64> = (0..w * h)
        .map(|_| Complex64::new(rng.next_f64() * 2.0 - 1.0, rng.next_f64() * 2.0 - 1.0))
        .collect();
    let ker: Vec<Complex64> = (0..w * h)
        .map(|_| Complex64::new(rng.next_f64() * 2.0 - 1.0, rng.next_f64() * 2.0 - 1.0))
        .collect();
    let expected = brute_force_2d_conv(&sig, &ker, w, h);

    engine.reset_fft_2d_call_count();
    assert_eq!(engine.fft_2d_call_count(), 0);
    let mut ker_fft = ker;
    engine.fft_2d(&mut ker_fft, w, h, false).unwrap();
    let mut conv = sig;
    engine
        .convolve_2d_in_place(&mut conv, &ker_fft, w, h)
        .unwrap();
    assert_eq!(engine.fft_2d_call_count(), 3);

    for (a, b) in conv.iter().zip(expected.iter()) {
        assert!((*a - *b).norm_sq().sqrt() < 1e-10);
    }
}

fn run_fft2d_f32_generic<E: Fft2dEngine<Complex32>>(engine: &mut E, w: usize, h: usize) {
    let mut rng = DeterministicRng::from_seed_u64(202);
    let mut vec1d: Vec<Complex32> = (0..w)
        .map(|_| {
            Complex32::new(
                (rng.next_f64() * 2.0 - 1.0) as f32,
                (rng.next_f64() * 2.0 - 1.0) as f32,
            )
        })
        .collect();
    let orig1d = vec1d.clone();
    engine.fft_1d(&mut vec1d, false).unwrap();
    engine.fft_1d(&mut vec1d, true).unwrap();
    for (a, b) in vec1d.iter().zip(orig1d.iter()) {
        assert!((a.re - b.re).hypot(a.im - b.im) < 1e-5);
    }

    let sig64: Vec<Complex64> = (0..w * h)
        .map(|_| Complex64::new(rng.next_f64() * 2.0 - 1.0, rng.next_f64() * 2.0 - 1.0))
        .collect();
    let ker64: Vec<Complex64> = (0..w * h)
        .map(|_| Complex64::new(rng.next_f64() * 2.0 - 1.0, rng.next_f64() * 2.0 - 1.0))
        .collect();
    let expected = brute_force_2d_conv(&sig64, &ker64, w, h);

    let mut sig32: Vec<Complex32> = sig64
        .iter()
        .map(|c| Complex32::new(c.re as f32, c.im as f32))
        .collect();
    let mut ker32: Vec<Complex32> = ker64
        .iter()
        .map(|c| Complex32::new(c.re as f32, c.im as f32))
        .collect();

    engine.reset_fft_2d_call_count();
    engine.fft_2d(&mut ker32, w, h, false).unwrap();
    engine
        .convolve_2d_in_place(&mut sig32, &ker32, w, h)
        .unwrap();
    assert_eq!(engine.fft_2d_call_count(), 3);

    for (a, b) in sig32.iter().zip(expected.iter()) {
        let err = (f64::from(a.re) - b.re).hypot(f64::from(a.im) - b.im);
        assert!(err < 1e-3, "f32 conv err {err}");
    }
}

fn run_r2c_generic(engine: &mut dyn R2cFft2dEngine, w: usize, h: usize) {
    let mut rng = DeterministicRng::from_seed_u64(303);
    let stride = w / 2 + 1;
    let mut real = vec![0.0_f32; w * h];
    for v in &mut real {
        *v = (rng.next_f64() * 2.0 - 1.0) as f32;
    }
    let mut buf = vec![Complex32::ZERO; h * stride];
    for y in 0..h {
        for x in 0..w {
            let slot = &mut buf[y * stride + (x >> 1)];
            if (x & 1) == 0 {
                slot.re = real[y * w + x];
            } else {
                slot.im = real[y * w + x];
            }
        }
    }

    engine.reset_fft_2d_call_count();
    engine.r2c_2d(&mut buf, w, h).unwrap();
    engine.c2r_2d(&mut buf, w, h).unwrap();
    assert_eq!(engine.fft_2d_call_count(), 2);
    assert!(engine.workspace_memory_bytes() > 0);

    let mut max_err = 0.0_f32;
    for y in 0..h {
        for x in 0..w {
            let slot = buf[y * stride + (x >> 1)];
            let got = if (x & 1) == 0 { slot.re } else { slot.im };
            max_err = max_err.max((got - real[y * w + x]).abs());
        }
    }
    assert!(max_err < 1e-5, "r2c roundtrip {w}x{h} max_err={max_err}");
}

fn exact_fit_field_reference(
    xs: &[f64],
    ys: &[f64],
    eps_r: f64,
    entropy_kernel: EntropyKernel,
) -> (f64, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = xs.len();
    let mut total_z = 0.0;
    let mut sum_x = vec![0.0; n];
    let mut sum_y = vec![0.0; n];
    let mut ent_x = vec![0.0; n];
    let mut ent_y = vec![0.0; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = xs[i] - xs[j];
            let dy = ys[i] - ys[j];
            let r2 = dx * dx + dy * dy;
            let k1 = 1.0 / (1.0 + r2);
            let k2 = k1 * k1;
            total_z += k1;
            sum_x[i] += dx * k2;
            sum_y[i] += dy * k2;
            let ke = match entropy_kernel {
                EntropyKernel::InverseSquaredSoftened => 1.0 / (eps_r + r2),
                EntropyKernel::InverseDistanceLinear => {
                    let r = r2.sqrt().max(1e-6);
                    1.0 / (r * (r + eps_r))
                }
                _ => unreachable!(),
            };
            ent_x[i] += dx * ke;
            ent_y[i] += dy * ke;
        }
    }
    for i in 0..n {
        sum_x[i] /= total_z;
        sum_y[i] /= total_z;
    }
    (total_z, sum_x, sum_y, ent_x, ent_y)
}

fn exercise_fit_field_generic<S: Scalar, E: FitFieldEvaluator<S>>(
    eval: &mut E,
    layout: &Layout2d<S>,
) -> FitFieldOutput<S> {
    let cfg = eval.config().clone();
    eval.set_config(cfg).unwrap();
    eval.set_epsilon_r(0.08).unwrap();
    eval.set_repulsion_kernel(FieldRepulsionKernel::Cauchy)
        .unwrap();
    eval.set_compute_entropy(false);
    eval.set_entropy_kernel(EntropyKernel::InverseSquaredSoftened);
    eval.update_stage_config(0.05, true, EntropyKernel::InverseSquaredSoftened)
        .unwrap();

    let mut out_xy = FitFieldOutput::new();
    eval.evaluate_xy(layout.x(), layout.y(), &mut out_xy)
        .unwrap();
    let mut out_eu = FitFieldOutput::new();
    eval.evaluate_euclidean(layout, &mut out_eu).unwrap();

    assert!(eval.grid_spec().is_some());
    assert!(eval.fft_2d_call_count() >= 6);
    assert_eq!(out_xy.kl_repulsion_x.len(), layout.len());
    assert_eq!(out_eu.kl_repulsion_x.len(), layout.len());
    out_eu
}

fn exercise_screened_poisson_generic<
    S: Scalar,
    L: EuclideanLayout<Scalar = S> + ?Sized,
    E: ScreenedPoissonEvaluator<S>,
>(
    eval: &mut E,
    xs: &[S],
    ys: &[S],
    layout: &L,
    bounds: [f64; 4],
) -> ScreenedPoissonOutput<S> {
    let cfg = eval.config().clone();
    eval.set_config(cfg).unwrap();

    let mut out_xy = ScreenedPoissonOutput::new();
    eval.evaluate_xy(xs, ys, &mut out_xy).unwrap();
    assert!(eval.density_grid().is_some());
    assert!(eval.density_grid_dim() > 0);
    assert!(eval.workspace_memory_bytes() > 0);

    let mut out_eu = ScreenedPoissonOutput::new();
    eval.evaluate_euclidean(layout, &mut out_eu).unwrap();
    assert_eq!(out_xy.force_x.len(), xs.len());
    assert_eq!(out_eu.force_x.len(), xs.len());

    let mut out_bounds = ScreenedPoissonOutput::new();
    eval.evaluate_xy_in_bounds(xs, ys, bounds, &mut out_bounds)
        .unwrap();
    let mut out_eu_bounds = ScreenedPoissonOutput::new();
    eval.evaluate_euclidean_in_bounds(layout, bounds, &mut out_eu_bounds)
        .unwrap();
    assert_eq!(out_bounds.force_x.len(), xs.len());
    assert_eq!(out_eu_bounds.force_x.len(), xs.len());
    out_eu_bounds
}

#[test]
fn test_fft2d_and_r2c_engine_traits_and_dyn_dispatch() {
    let mut ws64 = Fft2dWorkspace::new();
    run_fft2d_f64_generic(&mut ws64, 16, 8);
    let dyn64: &mut dyn Fft2dEngine<Complex64> = &mut ws64;
    let mut buf64 = vec![Complex64::new(1.0, -0.5); 8];
    dyn64.fft_1d(&mut buf64, false).unwrap();

    let mut smooth64 = SmoothFft2dWorkspace::new();
    run_fft2d_f64_generic(&mut smooth64, 15, 12);

    let mut ws32 = Fft2dWorkspaceF32::new();
    run_fft2d_f32_generic(&mut ws32, 16, 8);
    let dyn32: &mut dyn Fft2dEngine<Complex32> = &mut ws32;
    let mut buf32 = vec![Complex32::new(1.0, -0.5); 8];
    dyn32.fft_1d(&mut buf32, false).unwrap();

    let mut smooth32 = SmoothFft2dWorkspaceF32::new();
    run_fft2d_f32_generic(&mut smooth32, 15, 12);

    let mut r2c = R2cFft2dWorkspaceF32::new();
    run_r2c_generic(&mut r2c, 16, 8);

    let mut smooth_r2c = SmoothR2cFft2dWorkspaceF32::new();
    run_r2c_generic(&mut smooth_r2c, 30, 15);
}

#[test]
fn test_field_evaluator_traits_and_portable_accuracy() {
    let mut rng = DeterministicRng::from_seed_u64(42);
    let n = 64;
    let xs64: Vec<f64> = (0..n).map(|_| rng.next_f64() * 6.0 - 3.0).collect();
    let ys64: Vec<f64> = (0..n).map(|_| rng.next_f64() * 6.0 - 3.0).collect();
    let xs32: Vec<f32> = xs64.iter().map(|&v| v as f32).collect();
    let ys32: Vec<f32> = ys64.iter().map(|&v| v as f32).collect();

    let l64 = Layout2d::from_xy(xs64.clone(), ys64.clone()).unwrap();
    let l32 = Layout2d::from_xy(xs32.clone(), ys32.clone()).unwrap();

    for order in [InterpolationOrder::Bilinear, InterpolationOrder::Cubic] {
        let fit_cfg = FitFieldConfig::default().with_order(order).with_ibfft(
            IbFftConfig::default()
                .with_order(order)
                .with_span_scaled_grid(48, 64, 256),
        );
        let mut fit64 = FitField2d::<f64>::new(fit_cfg.clone()).unwrap();
        let mut fit32 = FitField2d::<f32>::new(fit_cfg).unwrap();

        let out64 = exercise_fit_field_generic(&mut fit64, &l64);
        let out32 = exercise_fit_field_generic(&mut fit32, &l32);

        let (exact_z, exact_klx, exact_kly, exact_ex, exact_ey) =
            exact_fit_field_reference(&xs64, &ys64, 0.05, EntropyKernel::InverseSquaredSoftened);

        let rel_z = (out64.total_z - exact_z).abs() / exact_z;
        assert!(rel_z < 5e-3, "{order:?} f64 rel_z={rel_z}");
        let rel_z32 = (f64::from(out32.total_z) - out64.total_z).abs() / out64.total_z;
        assert!(rel_z32 < 1e-3, "{order:?} f32 vs f64 rel_z={rel_z32}");

        let mut kl_err_sq = 0.0;
        let mut kl_norm_sq = 0.0;
        let mut ent_err_sq = 0.0;
        let mut ent_norm_sq = 0.0;
        let mut f32_kl_diff_sq = 0.0;
        for i in 0..n {
            let dkx = out64.kl_repulsion_x[i] - exact_klx[i];
            let dky = out64.kl_repulsion_y[i] - exact_kly[i];
            kl_err_sq += dkx * dkx + dky * dky;
            kl_norm_sq += exact_klx[i] * exact_klx[i] + exact_kly[i] * exact_kly[i];

            let dex = out64.entropy_repulsion_x[i] - exact_ex[i];
            let dey = out64.entropy_repulsion_y[i] - exact_ey[i];
            ent_err_sq += dex * dex + dey * dey;
            ent_norm_sq += exact_ex[i] * exact_ex[i] + exact_ey[i] * exact_ey[i];

            let fkdx = f64::from(out32.kl_repulsion_x[i]) - out64.kl_repulsion_x[i];
            let fkdy = f64::from(out32.kl_repulsion_y[i]) - out64.kl_repulsion_y[i];
            f32_kl_diff_sq += fkdx * fkdx + fkdy * fkdy;
        }
        let kl_rel_l2 = (kl_err_sq / kl_norm_sq).sqrt();
        let ent_rel_l2 = (ent_err_sq / ent_norm_sq).sqrt();
        let f32_rel_l2 = (f32_kl_diff_sq / kl_norm_sq).sqrt();
        assert!(kl_rel_l2 < 5e-3, "{order:?} kl_rel_l2={kl_rel_l2}");
        assert!(ent_rel_l2 < 1e-2, "{order:?} ent_rel_l2={ent_rel_l2}");
        assert!(f32_rel_l2 < 5e-4, "{order:?} f32_rel_l2={f32_rel_l2}");
    }

    let sp_cfg = ScreenedPoissonConfig::default()
        .with_kernel(DensityFieldKernel::ScreenedPoisson)
        .with_grid_size(64)
        .with_padding_factor(2)
        .with_rho_max_factor(0.5);
    let mut sp64 = ScreenedPoissonField2d::<f64>::new(sp_cfg.clone()).unwrap();
    let mut sp32 = ScreenedPoissonField2d::<f32>::new(sp_cfg).unwrap();
    let bounds = [-3.5, -3.5, 3.5, 3.5];
    let sp_out64 = exercise_screened_poisson_generic(&mut sp64, &xs64, &ys64, &l64, bounds);
    let sp_out32 = exercise_screened_poisson_generic(&mut sp32, &xs32, &ys32, &l32, bounds);
    for i in 0..n {
        assert!((sp_out64.force_x[i] - f64::from(sp_out32.force_x[i])).abs() < 1e-4);
        assert!((sp_out64.force_y[i] - f64::from(sp_out32.force_y[i])).abs() < 1e-4);
    }
}

#[test]
fn test_ibfft_grid_spec_public_from_bounds_and_portable_cauchy() {
    let cfg = IbFftConfig::default();
    let spec_p2 = IbFftGridSpec::from_bounds(-2.0, 2.0, -1.5, 1.5, &cfg).unwrap();
    let spec_sm = IbFftGridSpec::from_bounds_smooth(-2.0, 2.0, -1.5, 1.5, &cfg).unwrap();
    assert!(spec_p2.nx.is_power_of_two() && spec_p2.ny.is_power_of_two());
    assert!(spec_sm.nx >= 64 && spec_sm.ny >= 64);

    let mut ws = Fft2dWorkspace::new();
    let mut ib32 = IbFft2d::<f32>::with_order(InterpolationOrder::Cubic);
    let layout = Layout2d::from_xy(
        vec![-1.2_f32, -0.4, 0.2, 0.9, 1.5, -0.8, 0.6, 1.1],
        vec![0.7_f32, -0.9, 0.3, -0.2, 0.8, 1.2, -1.1, 0.1],
    )
    .unwrap();
    ib32.prepare(&mut ws, &layout).unwrap();
    let n = layout.len();
    let (mut phi, mut fx, mut fy) = (vec![0.0_f32; n], vec![0.0_f32; n], vec![0.0_f32; n]);
    ib32.evaluate_isotropic_kernel(&mut ws, |d2| 1.0 / (1.0 + d2), &mut phi, &mut fx, &mut fy)
        .unwrap();
    for (i, &phi_i) in phi.iter().enumerate() {
        let mut exact_phi = 0.0;
        for j in 0..n {
            let dx = f64::from(layout.x()[i] - layout.x()[j]);
            let dy = f64::from(layout.y()[i] - layout.y()[j]);
            exact_phi += 1.0 / (1.0 + dx * dx + dy * dy);
        }
        assert!((f64::from(phi_i) - exact_phi).abs() < 5e-3);
    }
}
