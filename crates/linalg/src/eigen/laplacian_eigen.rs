use egraph_core::{CoreError, CoreResult, EdgeWeight, Graph};

use crate::csr_matrix::symmetric_normalized_laplacian;
use crate::operator::{DeflatedOperator, LinearOperator};

use super::jacobi::symmetric_eigen_jacobi;
use super::lanczos::LanczosEigen;

/// Result of computing the smallest nontrivial eigenpairs of $L_{\mathrm{sym}}$.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct EigenResult {
    /// Smallest nontrivial eigenvalues sorted in ascending order.
    pub lambdas: Vec<f64>,
    /// Row-major orthonormal eigenvectors of shape `(num_nodes, num_modes)`.
    pub vectors: Vec<f64>,
    /// Inverse square-root degree vector $D^{-1/2}$ (`0.0` for isolated vertices).
    pub inv_sqrt_deg: Vec<f64>,
    /// Number of vertices in the graph.
    pub num_nodes: usize,
    /// Number of returned nontrivial modes (`min(n_modes, num_nodes - 1)` when `num_nodes >= 2`).
    pub num_modes: usize,
    /// Whether the dense Jacobi fallback path was used instead of iterative Lanczos.
    pub used_dense_fallback: bool,
    /// Number of Lanczos thick-restart iterations executed (`0` when using dense Jacobi fallback).
    pub iterations: usize,
}

fn validate_eigenpair_config(n_modes: usize, config: &LanczosEigen) -> CoreResult<()> {
    if n_modes == 0 {
        return Err(CoreError::invalid_input("n_modes must be >= 1"));
    }
    config.validate()
}

/// Computes the smallest `n_modes` nontrivial eigenpairs of $L_{\mathrm{sym}} = I - D^{-1/2} A D^{-1/2}$
/// using an explicit [`LanczosEigen`] configuration (including optional `subspace_dim`),
/// skipping the trivial $\lambda_0 \approx 0$ mode cleanly.
///
/// Uses dense [`symmetric_eigen_jacobi`] fallback when `n <= max(48, 2 * actual_modes + 4)`,
/// and SpMV-only block thick-restart [`LanczosEigen`] on the shifted operator
/// $M v = 2.5 v - L_{\mathrm{sym}} v$ for larger graphs.
pub fn smallest_sym_laplacian_eigenpairs_with_config<W: EdgeWeight>(
    graph: &Graph<W>,
    n_modes: usize,
    config: &LanczosEigen,
) -> CoreResult<EigenResult> {
    validate_eigenpair_config(n_modes, config)?;

    let (l_sym, inv_sqrt_deg) = symmetric_normalized_laplacian(graph);
    let n = graph.num_nodes();
    if n <= 1 {
        return Ok(EigenResult {
            lambdas: Vec::new(),
            vectors: Vec::new(),
            inv_sqrt_deg,
            num_nodes: n,
            num_modes: 0,
            used_dense_fallback: true,
            iterations: 0,
        });
    }

    let nullspace_basis = build_component_nullspace_basis_from_graph(graph, &inv_sqrt_deg)?;
    let k_null = nullspace_basis.len();
    let actual_modes = if k_null == 0 {
        n_modes.min(n - 1)
    } else {
        n_modes.min(n.saturating_sub(k_null))
    };
    if actual_modes == 0 {
        return Ok(EigenResult {
            lambdas: Vec::new(),
            vectors: Vec::new(),
            inv_sqrt_deg,
            num_nodes: n,
            num_modes: 0,
            used_dense_fallback: true,
            iterations: 0,
        });
    }
    let use_dense = n <= 48usize.max(2 * actual_modes + 4);

    if use_dense {
        let dense = l_sym.to_dense()?;
        let (evals, evecs) = symmetric_eigen_jacobi(&dense, n, 120, config.tol.min(1e-12))?;
        let skip = k_null;
        let lambdas: Vec<f64> = evals[skip..skip + actual_modes]
            .iter()
            .map(|&v| v.max(0.0))
            .collect();
        let mut vectors = vec![0.0_f64; n * actual_modes];
        for row in 0..n {
            for m in 0..actual_modes {
                vectors[row * actual_modes + m] = evecs[row * n + (skip + m)];
            }
        }
        return Ok(EigenResult {
            lambdas,
            vectors,
            inv_sqrt_deg,
            num_nodes: n,
            num_modes: actual_modes,
            used_dense_fallback: true,
            iterations: 0,
        });
    }

    let shift = config.laplacian_shift;
    let mut l_sym_ref = &l_sym;
    let (raw_lambdas, vectors, iterations) = config.smallest_eigenpairs_operator_deflated_basis(
        &mut l_sym_ref,
        actual_modes,
        Some(shift),
        &nullspace_basis,
    )?;

    let lambdas: Vec<f64> = raw_lambdas.into_iter().map(|lam| lam.max(0.0)).collect();

    Ok(EigenResult {
        lambdas,
        vectors,
        inv_sqrt_deg,
        num_nodes: n,
        num_modes: actual_modes,
        used_dense_fallback: false,
        iterations,
    })
}

/// Computes the smallest `n_modes` nontrivial eigenpairs of $L_{\mathrm{sym}} = I - D^{-1/2} A D^{-1/2}$,
/// skipping the trivial $\lambda_0 \approx 0$ mode cleanly.
///
/// Convenience wrapper around [`smallest_sym_laplacian_eigenpairs_with_config`] using
/// `LanczosEigen::new(tol, max_iters, seed)`.
pub fn smallest_sym_laplacian_eigenpairs<W: EdgeWeight>(
    graph: &Graph<W>,
    n_modes: usize,
    tol: f64,
    max_iters: usize,
    seed: u64,
) -> CoreResult<EigenResult> {
    let config = LanczosEigen::new(tol, max_iters, seed);
    smallest_sym_laplacian_eigenpairs_with_config(graph, n_modes, &config)
}

/// Constructs the orthonormal component nullspace basis $\{D^{1/2}\mathbf{1}_{C_c} / \|D^{1/2}\mathbf{1}_{C_c}\|\}$
/// across all non-trivial connected components $C_c$ (`|C_c| >= 2`, positive volume) of `graph`.
pub(super) fn build_component_nullspace_basis_from_graph<W: EdgeWeight>(
    graph: &Graph<W>,
    inv_sqrt_deg: &[f64],
) -> CoreResult<Vec<Vec<f64>>> {
    let n = inv_sqrt_deg.len();
    let mut vals = Vec::with_capacity(n);
    for &inv in inv_sqrt_deg {
        if !inv.is_finite() {
            return Err(CoreError::non_finite("inv_sqrt_deg"));
        }
        if inv < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "inv_sqrt_deg entries must be >= 0.0, got {inv}"
            )));
        }
        let val = if inv > 0.0 { 1.0 / inv } else { 0.0 };
        if !val.is_finite() {
            return Err(CoreError::numerical_breakdown(
                "1.0 / inv_sqrt_deg overflowed f64 while constructing nullspace basis",
            ));
        }
        vals.push(val);
    }

    let mut parent: Vec<usize> = (0..n).collect();
    let mut size = vec![1usize; n];
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for u in 0..n {
        if inv_sqrt_deg[u] == 0.0 {
            continue;
        }
        let nbrs = graph.neighbors(u);
        if let Some(ws) = graph.neighbor_weights(u) {
            for (&v_u32, &w) in nbrs.iter().zip(ws.iter()) {
                let v = v_u32 as usize;
                if v != u && inv_sqrt_deg[v] > 0.0 && w.weight_to_f64() > 0.0 {
                    let ru = find(&mut parent, u);
                    let rv = find(&mut parent, v);
                    if ru != rv {
                        if size[ru] < size[rv] {
                            parent[ru] = rv;
                            size[rv] += size[ru];
                        } else {
                            parent[rv] = ru;
                            size[ru] += size[rv];
                        }
                    }
                }
            }
        } else {
            for &v_u32 in nbrs {
                let v = v_u32 as usize;
                if v != u && inv_sqrt_deg[v] > 0.0 {
                    let ru = find(&mut parent, u);
                    let rv = find(&mut parent, v);
                    if ru != rv {
                        if size[ru] < size[rv] {
                            parent[ru] = rv;
                            size[rv] += size[ru];
                        } else {
                            parent[rv] = ru;
                            size[ru] += size[rv];
                        }
                    }
                }
            }
        }
    }

    let mut root_to_comp = vec![usize::MAX; n];
    let mut comp_norm_sq = Vec::new();
    let mut comp_id = vec![usize::MAX; n];
    for u in 0..n {
        if inv_sqrt_deg[u] == 0.0 {
            continue;
        }
        let r = find(&mut parent, u);
        if size[r] < 2 {
            continue;
        }
        let cid = if root_to_comp[r] == usize::MAX {
            let id = comp_norm_sq.len();
            root_to_comp[r] = id;
            comp_norm_sq.push(0.0_f64);
            id
        } else {
            root_to_comp[r]
        };
        comp_id[u] = cid;
        comp_norm_sq[cid] += vals[u] * vals[u];
    }

    let mut basis = Vec::with_capacity(comp_norm_sq.len());
    for &nsq in &comp_norm_sq {
        let norm = nsq.sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            return Err(CoreError::numerical_breakdown(
                "norm of component nullspace vector overflowed f64",
            ));
        }
        basis.push(vec![0.0_f64; n]);
    }
    for u in 0..n {
        let cid = comp_id[u];
        if cid != usize::MAX {
            let inv_norm = 1.0 / comp_norm_sq[cid].sqrt();
            basis[cid][u] = vals[u] * inv_norm;
        }
    }
    Ok(basis)
}

/// Constructs the unit trivial nullspace eigenvector $v_0 = D^{1/2}\mathbf{1} / \|D^{1/2}\mathbf{1}\|$
/// of $L_{\mathrm{sym}}$ from `inv_sqrt_deg`, returning `None` when all vertices are isolated
/// (`inv_sqrt_deg` is all zero).
pub(super) fn build_trivial_nullspace_unit(inv_sqrt_deg: &[f64]) -> CoreResult<Option<Vec<f64>>> {
    let mut v0 = Vec::with_capacity(inv_sqrt_deg.len());
    let mut norm_sq = 0.0_f64;
    for &inv in inv_sqrt_deg {
        if !inv.is_finite() {
            return Err(CoreError::non_finite("inv_sqrt_deg"));
        }
        if inv < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "inv_sqrt_deg entries must be >= 0.0, got {inv}"
            )));
        }
        let val = if inv > 0.0 { 1.0 / inv } else { 0.0 };
        if !val.is_finite() {
            return Err(CoreError::numerical_breakdown(
                "1.0 / inv_sqrt_deg overflowed f64 while constructing v0",
            ));
        }
        norm_sq += val * val;
        v0.push(val);
    }
    let norm = norm_sq.sqrt();
    if norm == 0.0 {
        return Ok(None);
    }
    if !norm.is_finite() {
        return Err(CoreError::numerical_breakdown(
            "norm of trivial nullspace vector v0 overflowed f64",
        ));
    }
    let inv_norm = 1.0 / norm;
    for x in &mut v0 {
        *x *= inv_norm;
    }
    Ok(Some(v0))
}

/// Computes the smallest `n_modes` nontrivial eigenpairs of $L_{\mathrm{sym}}$ via shift-invert
/// block thick-restart Lanczos using an externally supplied inverse shifted operator
/// `inv_shifted_op` representing $(L_{\mathrm{sym}} + \sigma I)^{-1}$ for `shift = sigma > 0`.
///
/// Explicitly deflates the known trivial nullspace eigenvector $v_0 = D^{1/2}\mathbf{1}$
/// reconstructed from `inv_sqrt_deg` so Lanczos searches strictly inside $v_0^\perp$ for
/// `actual_modes` eigenpairs (without wasting iterations on the dominant $\mu_0 = 1/\sigma$
/// mode), and uses a compact shift-invert default Krylov subspace `(2 * k + 8).max(24)` when
/// `lanczos.subspace_dim` is `None`.
pub fn smallest_eigenpairs_from_inverse_operator<O: LinearOperator<f64> + ?Sized>(
    inv_shifted_op: &mut O,
    inv_sqrt_deg: Vec<f64>,
    n_modes: usize,
    shift: f64,
    lanczos: &LanczosEigen,
) -> CoreResult<EigenResult> {
    validate_eigenpair_config(n_modes, lanczos)?;
    if !shift.is_finite() {
        return Err(CoreError::non_finite(
            "smallest_eigenpairs_from_inverse_operator::shift",
        ));
    }
    if shift <= 0.0 {
        return Err(CoreError::invalid_input(
            "shift must be strictly positive for shift-invert Lanczos",
        ));
    }
    let n = inv_shifted_op.dim();
    if inv_sqrt_deg.len() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            inv_sqrt_deg.len(),
            "smallest_eigenpairs_from_inverse_operator::inv_sqrt_deg",
        ));
    }
    let v0_opt = build_trivial_nullspace_unit(&inv_sqrt_deg)?;
    if n <= 1 {
        return Ok(EigenResult {
            lambdas: Vec::new(),
            vectors: Vec::new(),
            inv_sqrt_deg,
            num_nodes: n,
            num_modes: 0,
            used_dense_fallback: false,
            iterations: 0,
        });
    }

    let actual_modes = n_modes.min(n - 1);
    let max_dim = if v0_opt.is_some() { n - 1 } else { n };
    let compact_subspace = ((2 * actual_modes + 8).max(24)).min(max_dim);
    let eff_lanczos = if lanczos.subspace_dim.is_some() {
        lanczos.clone()
    } else {
        lanczos.clone().with_subspace_dim(Some(compact_subspace))
    };

    let (mu_desc, vectors, iterations) = if let Some(ref v0) = v0_opt {
        let mut deflated = DeflatedOperator::new(inv_shifted_op, v0);
        eff_lanczos.largest_eigenpairs_operator_deflated(&mut deflated, actual_modes, Some(v0))?
    } else {
        eff_lanczos.largest_eigenpairs_operator_deflated(inv_shifted_op, actual_modes, None)?
    };

    let mut lambdas = Vec::with_capacity(actual_modes);
    for &mu in &mu_desc {
        if !mu.is_finite() || mu <= 0.0 {
            return Err(CoreError::numerical_breakdown(
                "inverse operator produced non-positive or non-finite Ritz value",
            ));
        }
        let lam = (1.0 / mu - shift).max(0.0);
        if !lam.is_finite() {
            return Err(CoreError::numerical_breakdown(
                "shift-invert eigenvalue mapping overflowed f64",
            ));
        }
        lambdas.push(lam);
    }

    Ok(EigenResult {
        lambdas,
        vectors,
        inv_sqrt_deg,
        num_nodes: n,
        num_modes: actual_modes,
        used_dense_fallback: false,
        iterations,
    })
}
