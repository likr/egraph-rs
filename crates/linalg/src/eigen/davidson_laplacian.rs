use egraph_core::{CoreError, CoreResult, EdgeWeight, Graph};

use crate::csr_matrix::symmetric_normalized_laplacian;
use crate::operator::LinearOperator;

use super::davidson_config::GeneralizedDavidsonEigen;
use super::laplacian_eigen::{EigenResult, build_component_nullspace_basis_from_graph};

/// Canonicalizes the sign of each eigenvector column in a row-major `(num_nodes, num_modes)`
/// matrix `vectors` (`vectors[i * num_modes + m]`) so the largest-magnitude entry (breaking ties
/// by the smallest node index) is positive.
pub fn canonicalize_eigenpair_signs(
    vectors: &mut [f64],
    num_nodes: usize,
    num_modes: usize,
) -> CoreResult<()> {
    let expected_len = num_nodes.checked_mul(num_modes).ok_or_else(|| {
        CoreError::invalid_input("canonicalize_eigenpair_signs matrix size overflow")
    })?;
    if vectors.len() != expected_len {
        return Err(CoreError::dimension_mismatch(
            expected_len,
            vectors.len(),
            "canonicalize_eigenpair_signs::vectors",
        ));
    }
    if vectors.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::non_finite(
            "canonicalize_eigenpair_signs::vectors",
        ));
    }

    for m in 0..num_modes {
        let mut max_abs = -1.0_f64;
        let mut i_max = 0usize;
        for i in 0..num_nodes {
            let abs_val = vectors[i * num_modes + m].abs();
            if abs_val > max_abs {
                max_abs = abs_val;
                i_max = i;
            }
        }
        if max_abs > 0.0 && vectors[i_max * num_modes + m] < 0.0 {
            for i in 0..num_nodes {
                vectors[i * num_modes + m] = -vectors[i * num_modes + m];
            }
        }
    }
    Ok(())
}

/// Computes the smallest `n_modes` nontrivial eigenpairs of $L_{\mathrm{sym}} = I - D^{-1/2} A D^{-1/2}$
/// via preconditioned block [`GeneralizedDavidsonEigen`] using caller-supplied symmetric operator
/// `op`, preconditioner `precond`, and precomputed inverse square-root degree vector `inv_sqrt_deg`,
/// explicitly deflating $v_0^{(c)} = D^{1/2}\mathbf{1}_{C_c}$ across all non-trivial connected
/// components and canonicalizing eigenvector signs.
pub fn smallest_sym_laplacian_eigenpairs_with_ops<W, A, P>(
    graph: &Graph<W>,
    op: &mut A,
    precond: &mut P,
    inv_sqrt_deg: Vec<f64>,
    n_modes: usize,
    config: &GeneralizedDavidsonEigen,
) -> CoreResult<EigenResult>
where
    W: EdgeWeight,
    A: LinearOperator<f64> + ?Sized,
    P: LinearOperator<f64> + ?Sized,
{
    if n_modes == 0 {
        return Err(CoreError::invalid_input("n_modes must be >= 1"));
    }
    config.validate()?;

    let n = graph.num_nodes();
    if op.dim() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            op.dim(),
            "smallest_sym_laplacian_eigenpairs_with_ops::op",
        ));
    }
    if precond.dim() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            precond.dim(),
            "smallest_sym_laplacian_eigenpairs_with_ops::precond",
        ));
    }
    if inv_sqrt_deg.len() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            inv_sqrt_deg.len(),
            "smallest_sym_laplacian_eigenpairs_with_ops::inv_sqrt_deg",
        ));
    }

    let nullspace_basis = build_component_nullspace_basis_from_graph(graph, &inv_sqrt_deg)?;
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

    let k_null = nullspace_basis.len();
    if k_null == 0 {
        // Edgeless graph: L_sym = I, so every unit coordinate vector has exact eigenvalue 1.0.
        let actual_modes = n_modes.min(n - 1);
        let mut vectors = vec![0.0_f64; n * actual_modes];
        for m in 0..actual_modes {
            vectors[m * actual_modes + m] = 1.0;
        }
        canonicalize_eigenpair_signs(&mut vectors, n, actual_modes)?;
        return Ok(EigenResult {
            lambdas: vec![1.0_f64; actual_modes],
            vectors,
            inv_sqrt_deg,
            num_nodes: n,
            num_modes: actual_modes,
            used_dense_fallback: false,
            iterations: 0,
        });
    }

    let actual_modes = n_modes.min(n.saturating_sub(k_null));
    if actual_modes == 0 {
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

    let (raw_lambdas, mut vectors, iterations) = config
        .smallest_eigenpairs_preconditioned_deflated(op, precond, actual_modes, &nullspace_basis)?;
    let lambdas: Vec<f64> = raw_lambdas.into_iter().map(|lam| lam.max(0.0)).collect();
    canonicalize_eigenpair_signs(&mut vectors, n, actual_modes)?;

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

/// Computes the smallest `n_modes` nontrivial eigenpairs of $L_{\mathrm{sym}} = I - D^{-1/2} A D^{-1/2}$
/// via preconditioned block [`GeneralizedDavidsonEigen`], explicitly deflating
/// $v_0^{(c)} = D^{1/2}\mathbf{1}_{C_c}$ across all non-trivial connected components.
///
/// Any [`LinearOperator<f64>`] preconditioner (such as a single V-cycle `AmgPcgSolver`, an
/// inexact `AmgPcgInverseOperator`, or an external parallel `apply_block` preconditioner) can be
/// supplied directly without coupling `egraph-linalg` to linear-solver crates.
pub fn smallest_sym_laplacian_eigenpairs_preconditioned<W, P>(
    graph: &Graph<W>,
    precond: &mut P,
    n_modes: usize,
    config: &GeneralizedDavidsonEigen,
) -> CoreResult<EigenResult>
where
    W: EdgeWeight,
    P: LinearOperator<f64> + ?Sized,
{
    if n_modes == 0 {
        return Err(CoreError::invalid_input("n_modes must be >= 1"));
    }
    config.validate()?;

    let n = graph.num_nodes();
    if precond.dim() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            precond.dim(),
            "smallest_sym_laplacian_eigenpairs_preconditioned::precond",
        ));
    }

    let (l_sym, inv_sqrt_deg) = symmetric_normalized_laplacian(graph);
    let mut l_sym_ref = &l_sym;
    smallest_sym_laplacian_eigenpairs_with_ops(
        graph,
        &mut l_sym_ref,
        precond,
        inv_sqrt_deg,
        n_modes,
        config,
    )
}
