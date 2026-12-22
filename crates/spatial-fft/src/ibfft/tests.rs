use super::*;

#[test]
fn test_ibfft_default_is_bilinear_and_matches_exact_cauchy() {
    let mut ws = Fft2dWorkspace::new();
    let mut ibfft = IbFft2d::<f64>::default();
    assert_eq!(ibfft.config().order, InterpolationOrder::Bilinear);

    let layout = Layout2d::from_xy(
        vec![-1.2, -0.4, 0.2, 0.9, 1.5, -0.8, 0.6, 1.1],
        vec![0.7, -0.9, 0.3, -0.2, 0.8, 1.2, -1.1, 0.1],
    )
    .unwrap();
    let n = layout.len();

    let fwd = ibfft.prepare(&mut ws, &layout).unwrap();
    assert_eq!(fwd, 2);

    let mut phi_1 = vec![0.0; n];
    let mut fx = vec![0.0; n];
    let mut fy = vec![0.0; n];
    ibfft
        .evaluate_isotropic_kernel(
            &mut ws,
            |d_sq| 1.0 / (1.0 + d_sq),
            &mut phi_1,
            &mut fx,
            &mut fy,
        )
        .unwrap();
    assert_eq!(ws.fft_2d_call_count(), 5);

    // Compare against exact O(N^2) sum (including K(0) = 1.0 self term in phi_1).
    for i in 0..n {
        let mut exact_phi = 0.0;
        let mut exact_fx = 0.0;
        let mut exact_fy = 0.0;
        for j in 0..n {
            let dx = layout.x()[i] - layout.x()[j];
            let dy = layout.y()[i] - layout.y()[j];
            let k = 1.0 / (1.0 + dx * dx + dy * dy);
            exact_phi += k;
            exact_fx += dx * k;
            exact_fy += dy * k;
        }
        assert!(
            (phi_1[i] - exact_phi).abs() < 5e-3,
            "phi_1[{i}]={} vs {exact_phi}",
            phi_1[i]
        );
        assert!((fx[i] - exact_fx).abs() < 5e-3);
        assert!((fy[i] - exact_fy).abs() < 5e-3);
    }
}

#[test]
fn test_ibfft_cubic_preserves_order_and_explicit_softening_policy() {
    let mut ws = Fft2dWorkspace::new();
    // Extreme coordinate span (> 512): must NEVER silently downgrade Cubic -> Bilinear or inject
    // grid-spacing softening unless explicitly opted in via KernelSofteningPolicy::GridSpacingFloor.
    let cfg_fixed_soft = IbFftConfig::default().with_order(InterpolationOrder::Cubic);
    let mut ibfft = IbFft2d::<f32>::new(cfg_fixed_soft).unwrap();

    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for k in 0..12 {
        let v = -1200.0_f32 + (k as f32) * 240.0;
        xs.push(v);
        ys.push(v * 0.5);
    }
    let layout = Layout2d::from_xy(xs, ys).unwrap();
    ibfft.prepare(&mut ws, &layout).unwrap();
    let spec = ibfft.grid_spec().unwrap().clone();
    assert_eq!(spec.nx, 512);
    assert_eq!(spec.ny, 512);
    assert_eq!(spec.order, InterpolationOrder::Cubic);
    assert_eq!(spec.softening_sq, 0.0);

    // Opt-in GridSpacingFloor computes softening_sq explicitly without altering order.
    let cfg_floor = IbFftConfig::default()
        .with_order(InterpolationOrder::Cubic)
        .with_softening_policy(KernelSofteningPolicy::GridSpacingFloor { scale: 0.5 });
    let mut ibfft_floor = IbFft2d::<f32>::new(cfg_floor).unwrap();
    ibfft_floor.prepare(&mut ws, &layout).unwrap();
    let spec_floor = ibfft_floor.grid_spec().unwrap().clone();
    assert_eq!(spec_floor.order, InterpolationOrder::Cubic);
    assert!(spec_floor.softening_sq > 0.0);

    let mut phi_1 = vec![0.0_f32; layout.len()];
    let mut fx = vec![0.0_f32; layout.len()];
    let mut fy = vec![0.0_f32; layout.len()];
    ibfft_floor
        .evaluate_isotropic_kernel(
            &mut ws,
            |d_sq| 1.0 / (1.0 + spec_floor.softening_sq + d_sq),
            &mut phi_1,
            &mut fx,
            &mut fy,
        )
        .unwrap();
    assert!(phi_1.iter().all(|v| v.is_finite()));
    assert!(fx.iter().all(|v| v.is_finite()));
    assert!(fy.iter().all(|v| v.is_finite()));

    // Fixed grid policy enforces exact dimensions and fails fast on non-power-of-two in radix-2 mode.
    let mut ib_fixed = IbFft2d::<f64>::new(
        IbFftConfig::default()
            .with_fixed_grid(128, 64)
            .with_fixed_softening(0.25),
    )
    .unwrap();
    let l64 = Layout2d::from_xy(vec![-500.0, 500.0], vec![-500.0, 500.0]).unwrap();
    ib_fixed.prepare(&mut ws, &l64).unwrap();
    let sp_fixed = ib_fixed.grid_spec().unwrap();
    assert_eq!((sp_fixed.nx, sp_fixed.ny), (128, 64));
    assert_eq!(sp_fixed.softening_sq, 0.25);

    let mut ib_smooth_fixed =
        IbFft2d::<f64>::new(IbFftConfig::default().with_fixed_grid(96, 96)).unwrap();
    assert!(matches!(
        ib_smooth_fixed.prepare(&mut ws, &l64),
        Err(CoreError::InvalidInput(_))
    ));
    let mut ws_smooth = crate::smooth_fft::SmoothFft2dWorkspace::new();
    ib_smooth_fixed
        .prepare_smooth(&mut ws_smooth, &l64)
        .unwrap();
    assert_eq!(
        (
            ib_smooth_fixed.grid_spec().unwrap().nx,
            ib_smooth_fixed.grid_spec().unwrap().ny
        ),
        (96, 96)
    );

    // Cubic requires grid >= 32 (fail fast rather than silently bumping 16 -> 32).
    assert!(matches!(
        IbFftConfig::default()
            .with_order(InterpolationOrder::Cubic)
            .with_fixed_grid(16, 32)
            .validate(),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        InterpolationOrder::from_order(2),
        Err(CoreError::InvalidInput(_))
    ));
}

#[test]
fn test_ibfft_euclidean_layout_entrypoints_and_config_builders() {
    use egraph_core::{Layout3d, LayoutNd};

    let cfg = IbFftConfig::default()
        .with_order(InterpolationOrder::Cubic)
        .with_span_scaled_grid(30, 32, 256);
    assert_eq!(cfg.order, InterpolationOrder::Cubic);
    assert_eq!(
        cfg.grid_policy,
        IbFftGridPolicy::SpanScaled {
            intervals: 30,
            min_grid_dim: 32,
            max_grid_dim: 256,
        }
    );

    let xs = vec![-1.2, -0.4, 0.2, 0.9, 1.5, -0.8];
    let ys = vec![0.7, -0.9, 0.3, -0.2, 0.8, 1.2];
    let l2 = Layout2d::from_xy(xs.clone(), ys.clone()).unwrap();
    let mut flat = Vec::with_capacity(xs.len() * 2);
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        flat.push(x);
        flat.push(y);
    }
    let lnd2 = LayoutNd::from_flat(xs.len(), 2, &flat).unwrap();

    let mut ws1 = Fft2dWorkspace::new();
    let mut ib1 = IbFft2d::<f64>::new(cfg.clone()).unwrap();
    let fwd1 = ib1.prepare(&mut ws1, &l2).unwrap();

    let mut ws2 = Fft2dWorkspace::new();
    let mut ib2 = IbFft2d::<f64>::new(cfg.clone()).unwrap();
    let fwd2 = ib2.prepare_euclidean(&mut ws2, &l2).unwrap();

    let mut ws3 = Fft2dWorkspace::new();
    let mut ib3 = IbFft2d::<f64>::new(cfg).unwrap();
    let fwd3 = ib3.prepare_euclidean(&mut ws3, &lnd2).unwrap();

    assert_eq!(fwd1, fwd2);
    assert_eq!(fwd1, fwd3);
    assert_eq!(ib1.grid_spec(), ib2.grid_spec());
    assert_eq!(ib1.grid_spec(), ib3.grid_spec());

    let mut phi1 = vec![0.0; xs.len()];
    let mut fx1 = vec![0.0; xs.len()];
    let mut fy1 = vec![0.0; xs.len()];
    ib1.evaluate_isotropic_kernel(
        &mut ws1,
        |d2| 1.0 / (1.0 + d2),
        &mut phi1,
        &mut fx1,
        &mut fy1,
    )
    .unwrap();

    let mut phi3 = vec![0.0; xs.len()];
    let mut fx3 = vec![0.0; xs.len()];
    let mut fy3 = vec![0.0; xs.len()];
    ib3.evaluate_isotropic_kernel(
        &mut ws3,
        |d2| 1.0 / (1.0 + d2),
        &mut phi3,
        &mut fx3,
        &mut fy3,
    )
    .unwrap();
    assert_eq!(phi1, phi3);
    assert_eq!(fx1, fx3);
    assert_eq!(fy1, fy3);

    // Non-2D Euclidean layouts fail fast with DimensionMismatch.
    let l3 = Layout3d::<f64>::zeros(4);
    assert!(matches!(
        ib3.prepare_euclidean(&mut ws3, &l3),
        Err(CoreError::DimensionMismatch {
            expected: 2,
            actual: 3,
            ..
        })
    ));
    let lnd4 = LayoutNd::<f64>::zeros(4, 4).unwrap();
    assert!(matches!(
        ib3.prepare_euclidean(&mut ws3, &lnd4),
        Err(CoreError::DimensionMismatch {
            expected: 2,
            actual: 4,
            ..
        })
    ));
}

#[test]
fn test_ibfft_compact_bilinear_sizes_and_smooth_oracle() {
    use super::grid_spec::{CompactBinnedParticleF32, CompactBinnedParticleF64};
    use crate::smooth_fft::{SmoothFft2dWorkspace, is_smooth_235};

    assert_eq!(std::mem::size_of::<CompactBinnedParticleF32>(), 20);
    assert_eq!(std::mem::size_of::<CompactBinnedParticleF64>(), 40);

    // Compact Bilinear f32 uses only binned_bilinear_f32 (zero BinnedParticle allocations).
    let l32 = Layout2d::from_xy(
        vec![-1.2_f32, -0.4, 0.2, 0.9, 1.5, -0.8, 0.6, 1.1],
        vec![0.7_f32, -0.9, 0.3, -0.2, 0.8, 1.2, -1.1, 0.1],
    )
    .unwrap();
    let mut ib32 = IbFft2d::<f32>::default();
    let mut ws_smooth = SmoothFft2dWorkspace::new();
    ib32.prepare_smooth(&mut ws_smooth, &l32).unwrap();
    assert_eq!(ib32.binned.capacity(), 0);
    assert_eq!(ib32.binned_bilinear_f64.capacity(), 0);
    assert_eq!(ib32.binned_bilinear_f32.len(), l32.len());

    // Smooth adaptive grid chooses 235-smooth dimensions smaller than power-of-two when span ~ 140.
    let wide = Layout2d::from_xy(
        (0..10).map(|i| -60.0 + (i as f64) * 14.0).collect(),
        (0..10).map(|i| -60.0 + (i as f64) * 14.0).collect(),
    )
    .unwrap();
    let mut ib_pow2 = IbFft2d::<f64>::default();
    let mut ws_pow2 = Fft2dWorkspace::new();
    ib_pow2.prepare(&mut ws_pow2, &wide).unwrap();
    let mut ib_smooth = IbFft2d::<f64>::default();
    ib_smooth.prepare_smooth(&mut ws_smooth, &wide).unwrap();
    let sp2 = ib_pow2.grid_spec().unwrap();
    let sps = ib_smooth.grid_spec().unwrap();
    assert_eq!(sp2.pad_nx, 512);
    assert!(is_smooth_235(sps.nx) && is_smooth_235(sps.ny));
    assert!(sps.pad_nx < sp2.pad_nx);

    // Smooth evaluate_isotropic_kernel_smooth matches exact O(N^2) sum.
    let layout = Layout2d::from_xy(
        vec![-1.2, -0.4, 0.2, 0.9, 1.5, -0.8, 0.6, 1.1],
        vec![0.7, -0.9, 0.3, -0.2, 0.8, 1.2, -1.1, 0.1],
    )
    .unwrap();
    let n = layout.len();
    let mut ib = IbFft2d::<f64>::default();
    ib.prepare_euclidean_smooth(&mut ws_smooth, &layout)
        .unwrap();
    let mut phi_1 = vec![0.0; n];
    let mut fx = vec![0.0; n];
    let mut fy = vec![0.0; n];
    ib.evaluate_isotropic_kernel_smooth(
        &mut ws_smooth,
        |d_sq| 1.0 / (1.0 + d_sq),
        &mut phi_1,
        &mut fx,
        &mut fy,
    )
    .unwrap();
    for i in 0..n {
        let mut exact_phi = 0.0;
        let mut exact_fx = 0.0;
        let mut exact_fy = 0.0;
        for j in 0..n {
            let dx = layout.x()[i] - layout.x()[j];
            let dy = layout.y()[i] - layout.y()[j];
            let k = 1.0 / (1.0 + dx * dx + dy * dy);
            exact_phi += k;
            exact_fx += dx * k;
            exact_fy += dy * k;
        }
        assert!((phi_1[i] - exact_phi).abs() < 5e-3);
        assert!((fx[i] - exact_fx).abs() < 5e-3);
        assert!((fy[i] - exact_fy).abs() < 5e-3);
    }
}

#[test]
fn test_ibfft_f32_cubic_prepare_and_evaluate_matches_exact() {
    use crate::smooth_fft::SmoothFft2dWorkspace;

    let xs = vec![-1.2_f32, -0.4, 0.2, 0.9, 1.5, -0.8, 0.6, 1.1];
    let ys = vec![0.7_f32, -0.9, 0.3, -0.2, 0.8, 1.2, -1.1, 0.1];
    let n = xs.len();

    let mut ib_pow2 = IbFft2d::<f32>::with_order(InterpolationOrder::Cubic);
    let mut ws_pow2 = Fft2dWorkspace::new();
    let fft_calls = ib_pow2.prepare_xy(&mut ws_pow2, &xs, &ys).unwrap();
    assert_eq!(fft_calls, 2);
    assert_eq!(ib_pow2.binned.len(), n);
    assert!(ib_pow2.binned_cubic_f32.is_empty());

    let mut phi_pow2 = vec![0.0_f32; n];
    let mut fx_pow2 = vec![0.0_f32; n];
    let mut fy_pow2 = vec![0.0_f32; n];
    ib_pow2
        .evaluate_isotropic_kernel(
            &mut ws_pow2,
            |d_sq| 1.0 / (1.0 + d_sq),
            &mut phi_pow2,
            &mut fx_pow2,
            &mut fy_pow2,
        )
        .unwrap();

    let mut ib_smooth = IbFft2d::<f32>::with_order(InterpolationOrder::Cubic);
    let mut ws_smooth = SmoothFft2dWorkspace::new();
    let smooth_calls = ib_smooth
        .prepare_xy_smooth(&mut ws_smooth, &xs, &ys)
        .unwrap();
    assert_eq!(smooth_calls, 2);
    assert_eq!(ib_smooth.binned.len(), n);
    assert!(ib_smooth.binned_cubic_f32.is_empty());

    let mut phi_smooth = vec![0.0_f32; n];
    let mut fx_smooth = vec![0.0_f32; n];
    let mut fy_smooth = vec![0.0_f32; n];
    ib_smooth
        .evaluate_isotropic_kernel_smooth(
            &mut ws_smooth,
            |d_sq| 1.0 / (1.0 + d_sq),
            &mut phi_smooth,
            &mut fx_smooth,
            &mut fy_smooth,
        )
        .unwrap();

    for i in 0..n {
        let mut exact_phi = 0.0_f64;
        let mut exact_fx = 0.0_f64;
        let mut exact_fy = 0.0_f64;
        for j in 0..n {
            let dx = f64::from(xs[i] - xs[j]);
            let dy = f64::from(ys[i] - ys[j]);
            let k = 1.0 / (1.0 + dx * dx + dy * dy);
            exact_phi += k;
            exact_fx += dx * k;
            exact_fy += dy * k;
        }
        assert!(phi_pow2[i].is_finite() && fx_pow2[i].is_finite() && fy_pow2[i].is_finite());
        assert!((f64::from(phi_pow2[i]) - exact_phi).abs() < 5e-3);
        assert!((f64::from(fx_pow2[i]) - exact_fx).abs() < 5e-3);
        assert!((f64::from(fy_pow2[i]) - exact_fy).abs() < 5e-3);
        assert!(phi_smooth[i].is_finite() && fx_smooth[i].is_finite() && fy_smooth[i].is_finite());
        assert!((f64::from(phi_smooth[i]) - exact_phi).abs() < 5e-3);
        assert!((f64::from(fx_smooth[i]) - exact_fx).abs() < 5e-3);
        assert!((f64::from(fy_smooth[i]) - exact_fy).abs() < 5e-3);
    }
}

#[test]
fn test_kronecker_r2_ema_slope_and_bspline_weights() {
    let bspline_cubic_weights = |t: f64| -> [f64; 4] {
        let omt = 1.0 - t;
        let t2 = t * t;
        let t3 = t2 * t;
        [
            (omt * omt * omt) * (1.0 / 6.0),
            (4.0 - 6.0 * t2 + 3.0 * t3) * (1.0 / 6.0),
            (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) * (1.0 / 6.0),
            t3 * (1.0 / 6.0),
        ]
    };

    // Cardinal cubic B-spline weights are strictly non-negative and form a partition of unity.
    for step in 0..=20 {
        let t = (step as f64) / 20.0;
        let w = bspline_cubic_weights(t);
        let sum: f64 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-13);
        assert!(w.iter().all(|&wi| wi >= -1e-15));
    }

    // Compare KroneckerR2 vs LCG pseudo-IID phase jitter over EMA decay mu in {0.90, 0.98}.
    // Periodic 2D aliasing signal f(px, py) = cos(2*pi*(px + 2*py)) along an edge pair.
    let mut phi_2 = 1.324717957244746_f64;
    for _ in 0..16 {
        phi_2 = (1.0 + phi_2).powf(1.0 / 3.0);
    }
    let alpha1 = 1.0 / phi_2;
    let alpha2 = 1.0 / (phi_2 * phi_2);

    let run_ema = |mu: f64, use_kronecker: bool| -> f64 {
        let mut ema = 0.0_f64;
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut sq_sum = 0.0_f64;
        let burn_in = 120usize;
        let total = 500usize;
        for t in 1..=total {
            let (px, py) = if use_kronecker {
                (((t as f64) * alpha1).fract(), ((t as f64) * alpha2).fract())
            } else {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u1 = ((seed >> 11) as f64) * (1.0 / 9007199254740992.0);
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u2 = ((seed >> 11) as f64) * (1.0 / 9007199254740992.0);
                (u1, u2)
            };
            // Bilinear-filtered residual of e^{i 2 pi (px + 2 py)} + B-spline-weighted term.
            let wb = bspline_cubic_weights(px);
            let obs = (std::f64::consts::TAU * (px + 2.0 * py)).cos() * (0.5 + wb[1] + wb[2]);
            ema = mu * ema + (1.0 - mu) * obs;
            if t > burn_in {
                sq_sum += ema * ema;
            }
        }
        (sq_sum / ((total - burn_in) as f64)).sqrt()
    };

    let kr_90 = run_ema(0.90, true);
    let kr_98 = run_ema(0.98, true);
    let iid_90 = run_ema(0.90, false);
    let iid_98 = run_ema(0.98, false);
    // 5x smaller (1 - mu) yields ~5x smaller RMS for KroneckerR2 vs ~sqrt(5)=2.24x for IID.
    assert!(
        kr_90 / kr_98 > 3.5,
        "KroneckerR2 EMA should scale ~O(1-mu): ratio={}",
        kr_90 / kr_98
    );
    assert!(
        kr_98 < iid_98,
        "KroneckerR2 RMS ({kr_98}) should beat IID ({iid_98}) at mu=0.98"
    );
    assert!(iid_90 / iid_98 < 3.2);
}
