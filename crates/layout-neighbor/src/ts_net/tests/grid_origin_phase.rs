use std::f64::consts::TAU;

use egraph_core::{DeterministicRng, IterativeSolver, Layout2d};
use egraph_spatial_fft::{
    FieldRepulsionKernel, FitField2d, FitFieldConfig, FitFieldOutput, GridOriginPhasePolicy,
    IbFftConfig,
};

use crate::backends::{FitFft, IbFft, LinearFft};
use crate::ts_net::{TsNetConfig, TsNetSolver};

use super::{make_barbell_graph, make_stages};

fn peak_grid_fourier_amp(coords: &[f64], f_min: f64, f_max: f64, steps: usize) -> f64 {
    let inv_n = 1.0 / (coords.len() as f64);
    let mut best = 0.0_f64;
    for k in 0..=steps {
        let f = f_min + (f_max - f_min) * (k as f64) / (steps as f64);
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for &c in coords {
            let ang = TAU * f * c;
            re += ang.cos();
            im += ang.sin();
        }
        best = best.max((re * re + im * im).sqrt() * inv_n);
    }
    best
}

fn simulate_dense_cluster(policy: GridOriginPhasePolicy) -> (f64, f64) {
    let n = 360usize;
    let mut rng = DeterministicRng::from_seed_u64(7);
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        let ang = rng.next_f64() * TAU;
        let rad = 3.5 * rng.next_f64().sqrt();
        xs.push(rad * ang.cos());
        ys.push(rad * ang.sin());
    }
    let mut vx = vec![0.0_f64; n];
    let mut vy = vec![0.0_f64; n];
    let mut field = FitField2d::<f64>::new(
        FitFieldConfig::default()
            .with_ibfft(
                IbFftConfig::default()
                    .with_fixed_grid(16, 16)
                    .with_grid_origin_phase_policy(policy),
            )
            .with_repulsion_kernel(FieldRepulsionKernel::Cauchy)
            .with_compute_entropy(false),
    )
    .unwrap();
    let mut out = FitFieldOutput::new();
    for _ in 0..180 {
        field.evaluate_xy(&xs, &ys, &mut out).unwrap();
        for i in 0..n {
            // Weak harmonic confinement balancing Cauchy repulsion at h ~ 1.0 cell spacing.
            let gx = -2.5e-5 * xs[i] + out.kl_repulsion_x[i];
            let gy = -2.5e-5 * ys[i] + out.kl_repulsion_y[i];
            vx[i] = 0.8 * vx[i] + 150.0 * gx;
            vy[i] = 0.8 * vy[i] + 150.0 * gy;
            xs[i] += vx[i];
            ys[i] += vy[i];
        }
    }
    let hx = field.grid_spec().unwrap().hx;
    let hy = field.grid_spec().unwrap().hy;
    let fx = peak_grid_fourier_amp(&xs, 0.7 / hx, 1.3 / hx, 80);
    let fy = peak_grid_fourier_amp(&ys, 0.7 / hy, 1.3 / hy, 80);
    (fx, fy)
}

#[test]
fn fft_solver_backends_default_to_kronecker_r2_and_support_fixed_opt_out() {
    assert_eq!(
        FitFft::default().grid_origin_phase_policy(),
        GridOriginPhasePolicy::KroneckerR2
    );
    assert_eq!(
        LinearFft::default().grid_origin_phase_policy(),
        GridOriginPhasePolicy::KroneckerR2
    );
    assert_eq!(
        IbFft::default().grid_origin_phase_policy(),
        GridOriginPhasePolicy::KroneckerR2
    );

    let g = make_barbell_graph(8);
    let cfg = TsNetConfig::pure_2hop()
        .with_seed(42)
        .with_stages(make_stages(6, 6, 6, 0.0));

    let mut s_r2_a = TsNetSolver::<Layout2d<f64>, LinearFft>::new(&g, cfg.clone()).unwrap();
    let mut s_r2_b = TsNetSolver::<Layout2d<f64>, LinearFft>::new_with_backend(
        &g,
        cfg.clone(),
        LinearFft::new().with_grid_origin_phase_policy(GridOriginPhasePolicy::KroneckerR2),
    )
    .unwrap();
    let mut s_fix = TsNetSolver::<Layout2d<f64>, LinearFft>::new_with_backend(
        &g,
        cfg,
        LinearFft::new().with_grid_origin_phase_policy(GridOriginPhasePolicy::Fixed),
    )
    .unwrap();

    let mut l_r2_a = Layout2d::<f64>::init(g.num_nodes(), 42, 1.0).unwrap();
    let mut l_r2_b = l_r2_a.clone();
    let mut l_fix = l_r2_a.clone();
    s_r2_a.run(&mut l_r2_a).unwrap();
    s_r2_b.run(&mut l_r2_b).unwrap();
    s_fix.run(&mut l_fix).unwrap();

    for i in 0..g.num_nodes() {
        assert_eq!(l_r2_a.x()[i].to_bits(), l_r2_b.x()[i].to_bits());
        assert_eq!(l_r2_a.y()[i].to_bits(), l_r2_b.y()[i].to_bits());
    }
    let differs = (0..g.num_nodes()).any(|i| {
        l_r2_a.x()[i].to_bits() != l_fix.x()[i].to_bits()
            || l_r2_a.y()[i].to_bits() != l_fix.y()[i].to_bits()
    });
    assert!(
        differs,
        "KroneckerR2 and Fixed should produce distinct trajectories"
    );
}

#[test]
fn kronecker_r2_suppresses_cartesian_grid_clumping_vs_fixed() {
    let (fx_fix, fy_fix) = simulate_dense_cluster(GridOriginPhasePolicy::Fixed);
    let (fx_r2, fy_r2) = simulate_dense_cluster(GridOriginPhasePolicy::KroneckerR2);
    let max_fix = fx_fix.max(fy_fix);
    let max_r2 = fx_r2.max(fy_r2);
    assert!(
        max_r2 < 0.5 * max_fix,
        "expected KroneckerR2 to slash grid-locking amplitude: fixed=({fx_fix:.3},{fy_fix:.3}), r2=({fx_r2:.3},{fy_r2:.3})"
    );
}
