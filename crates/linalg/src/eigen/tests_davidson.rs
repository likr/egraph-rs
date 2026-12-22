use egraph_core::{CoreError, CoreResult, Graph};

use crate::csr_matrix::symmetric_normalized_laplacian;
use crate::operator::{FnOperator, LinearOperator};

use super::{
    GeneralizedDavidsonEigen, LanczosEigen, smallest_eigenpairs_from_inverse_operator,
    smallest_sym_laplacian_eigenpairs, smallest_sym_laplacian_eigenpairs_preconditioned,
    symmetric_eigen_jacobi,
};

pub(super) fn make_grid_unit(rows: usize, cols: usize, periodic: bool) -> Graph<()> {
    let n = rows * cols;
    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let u = (r * cols + c) as u32;
            if c + 1 < cols {
                edges.push((u, u + 1));
            } else if periodic && cols > 2 {
                edges.push((u, (r * cols) as u32));
            }
            if r + 1 < rows {
                edges.push((u, u + cols as u32));
            } else if periodic && rows > 2 {
                edges.push((u, c as u32));
            }
        }
    }
    Graph::<()>::from_unweighted_edges(n, &edges, false, true).unwrap()
}

pub(super) struct BlockCountingOp<O> {
    inner: O,
    apply_calls: usize,
    block_calls: usize,
    pub(super) max_block_width: usize,
}

impl<O> BlockCountingOp<O> {
    pub(super) fn new(inner: O) -> Self {
        Self {
            inner,
            apply_calls: 0,
            block_calls: 0,
            max_block_width: 0,
        }
    }
}

impl<O: LinearOperator<f64>> LinearOperator<f64> for BlockCountingOp<O> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn apply(&mut self, x: &[f64], y: &mut [f64]) -> CoreResult<()> {
        self.apply_calls += 1;
        self.inner.apply(x, y)
    }

    fn apply_block(&mut self, x_cols: &[&[f64]], y_cols: &mut [&mut [f64]]) -> CoreResult<()> {
        self.block_calls += 1;
        self.max_block_width = self.max_block_width.max(x_cols.len());
        self.inner.apply_block(x_cols, y_cols)
    }
}

/// Exact spectral inverse operator $(L_{\mathrm{sym}} + \sigma I)^{-1}$ for testing.
pub(super) struct ExactShiftInvertOp {
    n: usize,
    evals: Vec<f64>,
    evecs: Vec<f64>,
    sigma: f64,
    proj: Vec<f64>,
}

impl ExactShiftInvertOp {
    pub(super) fn from_graph(graph: &Graph<()>, sigma: f64) -> (Self, Vec<f64>) {
        let (l_sym, inv_sqrt_deg) = symmetric_normalized_laplacian(graph);
        let n = graph.num_nodes();
        let dense = l_sym.to_dense().unwrap();
        let (evals, evecs) = symmetric_eigen_jacobi(&dense, n, 120, 1e-13).unwrap();
        (
            Self {
                n,
                evals,
                evecs,
                sigma,
                proj: vec![0.0; n],
            },
            inv_sqrt_deg,
        )
    }
}

impl LinearOperator<f64> for ExactShiftInvertOp {
    fn dim(&self) -> usize {
        self.n
    }

    fn apply(&mut self, x: &[f64], y: &mut [f64]) -> CoreResult<()> {
        let n = self.n;
        self.proj.fill(0.0);
        for row in 0..n {
            let xr = x[row];
            for k in 0..n {
                self.proj[k] += self.evecs[row * n + k] * xr;
            }
        }
        for k in 0..n {
            self.proj[k] /= self.evals[k] + self.sigma;
        }
        for row in 0..n {
            let mut acc = 0.0_f64;
            for k in 0..n {
                acc += self.evecs[row * n + k] * self.proj[k];
            }
            y[row] = acc;
        }
        Ok(())
    }
}

#[test]
fn test_lanczos_and_shift_invert_invoke_apply_block_and_deflate_v0() {
    let g = make_grid_unit(10, 10, false);
    let n = g.num_nodes();
    let (l_sym, _) = symmetric_normalized_laplacian(&g);

    // 1. Direct Lanczos invokes apply_block with block width 4.
    let mut counting_l = BlockCountingOp::new(l_sym);
    let lanczos = LanczosEigen::new(1e-6, 400, 42);
    let (evals, _) = lanczos
        .smallest_eigenpairs_operator(&mut counting_l, 4, Some(2.5))
        .unwrap();
    assert!(evals[0].abs() < 1e-7);
    assert!(counting_l.block_calls > 0);
    assert!(
        counting_l.max_block_width >= 4,
        "expected block width >= 4, got {}",
        counting_l.max_block_width
    );

    // 2. Shift-invert Lanczos deflates v0, invokes apply_block, and uses compact default subspace.
    let sigma = 0.05;
    let (exact_inv, inv_sqrt_deg) = ExactShiftInvertOp::from_graph(&g, sigma);
    let ref_evals = exact_inv.evals.clone();
    let mut counting_inv = BlockCountingOp::new(exact_inv);
    let res = smallest_eigenpairs_from_inverse_operator(
        &mut counting_inv,
        inv_sqrt_deg.clone(),
        4,
        sigma,
        &LanczosEigen::new(1e-7, 200, 42),
    )
    .unwrap();
    assert!(counting_inv.block_calls > 0);
    assert!(
        counting_inv.max_block_width >= 4,
        "expected DeflatedOperator to preserve block width >= 4, got {}",
        counting_inv.max_block_width
    );
    assert_eq!(res.num_modes, 4);

    // Verify eigenvalues match dense Jacobi and every eigenvector is orthogonal to v0.
    let mut v0: Vec<f64> = inv_sqrt_deg.iter().map(|&inv| 1.0 / inv).collect();
    let v0_nrm = v0.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in &mut v0 {
        *v /= v0_nrm;
    }
    for m in 0..4 {
        assert!(
            (res.lambdas[m] - ref_evals[1 + m]).abs() < 1e-6,
            "mode {m}: {} vs {}",
            res.lambdas[m],
            ref_evals[1 + m]
        );
        let dot0: f64 = (0..n).map(|i| res.vectors[i * 4 + m] * v0[i]).sum();
        assert!(
            dot0.abs() < 1e-11,
            "mode {m} not orthogonal to v0: dot0={dot0}"
        );
    }

    // 3. Minimal connected graph n=2: v0 deflation solves in 1 subspace dim.
    let g2 = Graph::<()>::from_unweighted_edges(2, &[(0, 1)], false, false).unwrap();
    let (mut inv2, isd2) = ExactShiftInvertOp::from_graph(&g2, 0.1);
    let r2 = smallest_eigenpairs_from_inverse_operator(
        &mut inv2,
        isd2,
        1,
        0.1,
        &LanczosEigen::new(1e-8, 20, 7),
    )
    .unwrap();
    assert_eq!(r2.num_modes, 1);
    assert!((r2.lambdas[0] - 2.0).abs() < 1e-10);

    // 4. Edgeless graph: L_sym = I, no v0 nullspace.
    let g_iso = Graph::<()>::from_unweighted_edges(6, &[], false, false).unwrap();
    let (mut inv_iso, isd_iso) = ExactShiftInvertOp::from_graph(&g_iso, 0.1);
    let r_iso = smallest_eigenpairs_from_inverse_operator(
        &mut inv_iso,
        isd_iso,
        3,
        0.1,
        &LanczosEigen::new(1e-8, 20, 7),
    )
    .unwrap();
    assert_eq!(r_iso.num_modes, 3);
    for &lam in &r_iso.lambdas {
        assert!((lam - 1.0).abs() < 1e-10, "expected 1.0, got {lam}");
    }

    // 5. Negative inv_sqrt_deg rejected fail-fast.
    let mut bad_isd = vec![1.0; n];
    bad_isd[0] = -0.5;
    assert!(matches!(
        smallest_eigenpairs_from_inverse_operator(
            &mut counting_inv,
            bad_isd,
            2,
            sigma,
            &LanczosEigen::default(),
        ),
        Err(CoreError::InvalidInput(_))
    ));
}

#[test]
fn test_generalized_davidson_matches_jacobi_on_grid_torus_and_disconnected() {
    // 1. 10x10 2D grid with exact shift-invert preconditioner & block-counting wrapper.
    let grid = make_grid_unit(10, 10, false);
    let (exact_inv, _) = ExactShiftInvertOp::from_graph(&grid, 0.02);
    let ref_evals = exact_inv.evals.clone();
    let mut precond = BlockCountingOp::new(exact_inv);
    let cfg = GeneralizedDavidsonEigen::new(1e-6, 30, 42).with_block_size(Some(6));
    let res =
        smallest_sym_laplacian_eigenpairs_preconditioned(&grid, &mut precond, 5, &cfg).unwrap();
    assert_eq!(res.num_modes, 5);
    assert!(precond.block_calls >= 1);
    assert!(precond.max_block_width >= 5);
    for m in 0..5 {
        assert!(
            (res.lambdas[m] - ref_evals[1 + m]).abs() < 1e-6,
            "grid mode {m}: {} vs {}",
            res.lambdas[m],
            ref_evals[1 + m]
        );
    }

    // 2. 10x10 periodic torus (multiplicity-4 degenerate lowest shell) with crude identity precond.
    let torus = make_grid_unit(10, 10, true);
    let n_t = torus.num_nodes();
    let mut id_precond = FnOperator::new(n_t, |x: &[f64], y: &mut [f64]| {
        y.copy_from_slice(x);
        Ok(())
    });
    let cfg_t = GeneralizedDavidsonEigen::new(1e-5, 80, 11).with_block_size(Some(6));
    let res_t =
        smallest_sym_laplacian_eigenpairs_preconditioned(&torus, &mut id_precond, 4, &cfg_t)
            .unwrap();
    let expected_lam1 = 0.5 * (1.0 - (std::f64::consts::TAU / 10.0).cos());
    for (idx, &lam) in res_t.lambdas.iter().enumerate() {
        assert!(
            (lam - expected_lam1).abs() < 1e-5,
            "torus mode {idx}: got {lam}, expected {expected_lam1}"
        );
    }

    // 3. Disconnected graph (two 12-cycles + 2 isolated vertices): all component zero modes deflated.
    let mut edges = Vec::new();
    for i in 0..12u32 {
        edges.push((i, (i + 1) % 12));
        edges.push((12 + i, 12 + ((i + 1) % 12)));
    }
    let disc = Graph::<()>::from_unweighted_edges(26, &edges, false, false).unwrap();
    let (mut disc_precond, _) = ExactShiftInvertOp::from_graph(&disc, 0.05);
    let res_disc = smallest_sym_laplacian_eigenpairs_preconditioned(
        &disc,
        &mut disc_precond,
        4,
        &GeneralizedDavidsonEigen::new(1e-6, 40, 9),
    )
    .unwrap();
    let ref_disc = smallest_sym_laplacian_eigenpairs(&disc, 4, 1e-8, 200, 9).unwrap();
    let expected_c12 = 1.0 - (std::f64::consts::TAU / 12.0).cos();
    assert!(res_disc.lambdas[0] > 1e-3);
    for m in 0..4 {
        assert!((res_disc.lambdas[m] - expected_c12).abs() < 1e-6);
        assert!(
            (res_disc.lambdas[m] - ref_disc.lambdas[m]).abs() < 1e-6,
            "disconnected mode {m}: {} vs {}",
            res_disc.lambdas[m],
            ref_disc.lambdas[m]
        );
    }
}
