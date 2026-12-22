use std::borrow::Borrow;

use egraph_core::{CoreError, CoreResult, EdgeWeight, Graph};
use egraph_linalg::{
    EigenResult, GeneralizedDavidsonEigen, LaplacianKind, LinearOperator,
    smallest_sym_laplacian_eigenpairs_preconditioned,
};

use super::builder::AmgPcgSolver;
use super::config::{AmgPcgConfig, AmgPcgSolveResult};
use super::workspace::AmgPcgWorkspace;

/// Converged inverse linear operator $y \approx A^{-1} x$ backed by [`AmgPcgSolver::solve`].
///
/// Whereas [`AmgPcgSolver`]'s own [`LinearOperator<f64>`] implementation applies a single AMG
/// V-cycle preconditioner $M^{-1} x$, [`AmgPcgInverseOperator`] executes a full PCG solve from
/// a zero initial guess per column using a reusable [`AmgPcgWorkspace`]. This bridges
/// [`AmgPcgSolver`] directly into shift-invert
/// [`smallest_eigenpairs_from_inverse_operator`](egraph_linalg::smallest_eigenpairs_from_inverse_operator)
/// and into inexact-preconditioned [`GeneralizedDavidsonEigen`].
///
/// Generic over `S: Borrow<AmgPcgSolver>` so callers can construct either an owned adapter
/// ([`Self::new`]) or a zero-copy borrowed adapter ([`Self::borrowed`]).
#[derive(Debug, Clone)]
pub struct AmgPcgInverseOperator<S: Borrow<AmgPcgSolver> = AmgPcgSolver> {
    solver: S,
    ws: AmgPcgWorkspace,
    last_result: Option<AmgPcgSolveResult>,
}

impl AmgPcgInverseOperator<AmgPcgSolver> {
    /// Wraps an owned [`AmgPcgSolver`] together with a preallocated [`AmgPcgWorkspace`].
    pub fn new(solver: AmgPcgSolver) -> Self {
        let ws = solver.new_workspace();
        Self {
            solver,
            ws,
            last_result: None,
        }
    }

    /// Builds a shifted Laplacian [`AmgPcgSolver`] and wraps it directly as a converged inverse
    /// operator representing $(L + \sigma I)^{-1}$.
    pub fn from_shifted_laplacian<W: EdgeWeight>(
        graph: &Graph<W>,
        kind: LaplacianKind,
        shift: f64,
        config: AmgPcgConfig,
    ) -> CoreResult<Self> {
        let solver = AmgPcgSolver::from_laplacian(graph, kind, shift, config)?;
        Ok(Self::new(solver))
    }

    /// Consumes this adapter and returns the underlying [`AmgPcgSolver`].
    #[inline]
    pub fn into_solver(self) -> AmgPcgSolver {
        self.solver
    }
}

impl<'a> AmgPcgInverseOperator<&'a AmgPcgSolver> {
    /// Creates a borrowed [`AmgPcgInverseOperator`] referencing an existing [`AmgPcgSolver`]
    /// with its own reusable [`AmgPcgWorkspace`].
    pub fn borrowed(solver: &'a AmgPcgSolver) -> Self {
        let ws = solver.new_workspace();
        Self {
            solver,
            ws,
            last_result: None,
        }
    }
}

impl<S: Borrow<AmgPcgSolver>> AmgPcgInverseOperator<S> {
    /// Returns a reference to the underlying [`AmgPcgSolver`].
    #[inline]
    pub fn solver(&self) -> &AmgPcgSolver {
        self.solver.borrow()
    }

    /// Returns metadata from the most recent PCG solve executed by [`LinearOperator::apply`].
    #[inline]
    pub fn last_solve_result(&self) -> Option<&AmgPcgSolveResult> {
        self.last_result.as_ref()
    }
}

impl<S: Borrow<AmgPcgSolver>> LinearOperator<f64> for AmgPcgInverseOperator<S> {
    #[inline]
    fn dim(&self) -> usize {
        self.solver.borrow().num_nodes()
    }

    fn apply(&mut self, x: &[f64], y: &mut [f64]) -> CoreResult<()> {
        let solver = self.solver.borrow();
        let n = solver.num_nodes();
        if x.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                x.len(),
                "AmgPcgInverseOperator::apply::x",
            ));
        }
        if y.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                y.len(),
                "AmgPcgInverseOperator::apply::y",
            ));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite("AmgPcgInverseOperator::apply::x"));
        }
        y.fill(0.0);
        let res = solver.solve(x, y, &mut self.ws)?;
        self.last_result = Some(res);
        Ok(())
    }
}

impl AmgPcgSolver {
    /// Converts this solver into an owned converged inverse [`AmgPcgInverseOperator`].
    #[inline]
    pub fn into_inverse_operator(self) -> AmgPcgInverseOperator<AmgPcgSolver> {
        AmgPcgInverseOperator::new(self)
    }

    /// Creates a borrowed converged inverse [`AmgPcgInverseOperator`] sharing this AMG hierarchy.
    #[inline]
    pub fn as_inverse_operator(&self) -> AmgPcgInverseOperator<&AmgPcgSolver> {
        AmgPcgInverseOperator::borrowed(self)
    }
}

/// Computes the smallest `n_modes` nontrivial eigenpairs of $L_{\mathrm{sym}}$ via
/// AMG-PCG-preconditioned block [`GeneralizedDavidsonEigen`].
///
/// Builds a shifted symmetric normalized Laplacian hierarchy $(L_{\mathrm{sym}} + \sigma I)$
/// (`shift >= 0.0`, where `shift == 0.0` uses the unshifted pseudoinverse hierarchy for
/// $O(1)$ preconditioned conditioning) via [`AmgPcgSolver::from_laplacian`] and wraps it
/// in [`AmgPcgInverseOperator`] as an inexact shift-invert preconditioner while evaluating
/// exact $L_{\mathrm{sym}}$ Rayleigh-Ritz projections with full component nullspace deflation.
pub fn smallest_sym_laplacian_eigenpairs_amg<W: EdgeWeight>(
    graph: &Graph<W>,
    n_modes: usize,
    shift: f64,
    davidson_cfg: &GeneralizedDavidsonEigen,
    amg_cfg: AmgPcgConfig,
) -> CoreResult<EigenResult> {
    if n_modes == 0 {
        return Err(CoreError::invalid_input("n_modes must be >= 1"));
    }
    if !shift.is_finite() {
        return Err(CoreError::non_finite(
            "smallest_sym_laplacian_eigenpairs_amg::shift",
        ));
    }
    if shift < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "shift must be non-negative, got {shift}"
        )));
    }
    davidson_cfg.validate()?;

    let mut inv_op = AmgPcgInverseOperator::from_shifted_laplacian(
        graph,
        LaplacianKind::SymmetricNormalized,
        shift,
        amg_cfg,
    )?;
    smallest_sym_laplacian_eigenpairs_preconditioned(graph, &mut inv_op, n_modes, davidson_cfg)
}
