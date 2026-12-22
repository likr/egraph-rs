use super::config::{AmgCyclePolicy, AmgPcgConfig};

impl AmgPcgConfig {
    /// Creates a new [`AmgPcgConfig`] initialized with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the relative Euclidean residual stopping tolerance.
    #[inline]
    pub fn rel_tol(&self) -> f64 {
        self.rel_tol
    }

    /// Returns the absolute Euclidean residual stopping tolerance.
    #[inline]
    pub fn abs_tol(&self) -> f64 {
        self.abs_tol
    }

    /// Returns the maximum PCG iteration count.
    #[inline]
    pub fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// Returns the strength-of-connection threshold `theta`.
    #[inline]
    pub fn theta(&self) -> f64 {
        self.theta
    }

    /// Returns the maximum number of AMG hierarchy levels.
    #[inline]
    pub fn max_levels(&self) -> usize {
        self.max_levels
    }

    /// Returns the maximum dimension for the dense coarsest-grid solver.
    #[inline]
    pub fn max_coarse_size(&self) -> usize {
        self.max_coarse_size
    }

    /// Returns the number of forward Gauss-Seidel pre-smoothing sweeps.
    #[inline]
    pub fn pre_sweeps(&self) -> usize {
        self.pre_sweeps
    }

    /// Returns the number of backward Gauss-Seidel post-smoothing sweeps.
    #[inline]
    pub fn post_sweeps(&self) -> usize {
        self.post_sweeps
    }

    /// Returns the maximum aggregate size cap per coarsening level.
    #[inline]
    pub fn max_agg_size(&self) -> usize {
        self.max_agg_size
    }

    /// Returns the relative diagonal negativity tolerance.
    #[inline]
    pub fn diag_eps(&self) -> f64 {
        self.diag_eps
    }

    /// Returns the relative eigenvalue threshold for the coarsest pseudoinverse.
    #[inline]
    pub fn eig_eps(&self) -> f64 {
        self.eig_eps
    }

    /// Returns the input matrix symmetry validation tolerance.
    #[inline]
    pub fn sym_tol(&self) -> f64 {
        self.sym_tol
    }

    /// Returns the deterministic PRNG seed for optional tie-breaking.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns whether equal-degree ties are broken deterministically via `seed`.
    #[inline]
    pub fn randomize_ties(&self) -> bool {
        self.randomize_ties
    }

    /// Returns the exact residual recomputation interval in PCG steps.
    #[inline]
    pub fn residual_recompute_interval(&self) -> usize {
        self.residual_recompute_interval
    }

    /// Returns the number of symmetric Gauss-Seidel sweeps when coarsest coarsening stalls.
    #[inline]
    pub fn stalled_coarsest_sgs_sweeps(&self) -> usize {
        self.stalled_coarsest_sgs_sweeps
    }

    /// Returns the relative diagonal threshold below which smoother reciprocal diagonals are zeroed.
    #[inline]
    pub fn smoother_diag_eps(&self) -> f64 {
        self.smoother_diag_eps
    }

    /// Returns the maximum Jacobi rotation sweeps for the dense coarsest-grid solver.
    #[inline]
    pub fn jacobi_coarsest_max_sweeps(&self) -> usize {
        self.jacobi_coarsest_max_sweeps
    }

    /// Returns the convergence tolerance for dense coarsest-grid Jacobi eigendecomposition.
    #[inline]
    pub fn jacobi_coarsest_tol(&self) -> f64 {
        self.jacobi_coarsest_tol
    }

    /// Returns the multigrid cycle schedule `cycle_policy`.
    #[inline]
    pub fn cycle_policy(&self) -> AmgCyclePolicy {
        self.cycle_policy
    }

    /// Sets the relative Euclidean residual stopping tolerance `rel_tol`.
    pub fn with_rel_tol(mut self, rel_tol: f64) -> Self {
        self.rel_tol = rel_tol;
        self
    }

    /// Sets the absolute Euclidean residual stopping tolerance `abs_tol`.
    pub fn with_abs_tol(mut self, abs_tol: f64) -> Self {
        self.abs_tol = abs_tol;
        self
    }

    /// Sets the maximum PCG iterations `max_iterations`.
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets the strength-of-connection threshold `theta`.
    pub fn with_theta(mut self, theta: f64) -> Self {
        self.theta = theta;
        self
    }

    /// Sets the maximum number of AMG hierarchy levels `max_levels`.
    pub fn with_max_levels(mut self, max_levels: usize) -> Self {
        self.max_levels = max_levels;
        self
    }

    /// Sets the maximum dimension for the coarsest-grid solver `max_coarse_size`.
    pub fn with_max_coarse_size(mut self, max_coarse_size: usize) -> Self {
        self.max_coarse_size = max_coarse_size;
        self
    }

    /// Sets the number of forward Gauss-Seidel pre-smoothing sweeps `pre_sweeps`.
    pub fn with_pre_sweeps(mut self, pre_sweeps: usize) -> Self {
        self.pre_sweeps = pre_sweeps;
        self
    }

    /// Sets the number of backward Gauss-Seidel post-smoothing sweeps `post_sweeps`.
    pub fn with_post_sweeps(mut self, post_sweeps: usize) -> Self {
        self.post_sweeps = post_sweeps;
        self
    }

    /// Sets the maximum aggregate size cap per coarsening level `max_agg_size`.
    pub fn with_max_agg_size(mut self, max_agg_size: usize) -> Self {
        self.max_agg_size = max_agg_size;
        self
    }

    /// Sets the relative diagonal negativity tolerance `diag_eps`.
    pub fn with_diag_eps(mut self, diag_eps: f64) -> Self {
        self.diag_eps = diag_eps;
        self
    }

    /// Sets the relative eigenvalue threshold for the coarsest pseudoinverse `eig_eps`.
    pub fn with_eig_eps(mut self, eig_eps: f64) -> Self {
        self.eig_eps = eig_eps;
        self
    }

    /// Sets the input matrix symmetry validation tolerance `sym_tol`.
    pub fn with_sym_tol(mut self, sym_tol: f64) -> Self {
        self.sym_tol = sym_tol;
        self
    }

    /// Sets the deterministic PRNG seed `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets whether equal-degree ties are broken deterministically via the seeded PRNG.
    pub fn with_randomize_ties(mut self, randomize_ties: bool) -> Self {
        self.randomize_ties = randomize_ties;
        self
    }

    /// Sets the exact residual recomputation interval in PCG steps.
    pub fn with_residual_recompute_interval(mut self, residual_recompute_interval: usize) -> Self {
        self.residual_recompute_interval = residual_recompute_interval;
        self
    }

    /// Sets the number of symmetric Gauss-Seidel sweeps when coarsest coarsening stalls.
    pub fn with_stalled_coarsest_sgs_sweeps(mut self, stalled_coarsest_sgs_sweeps: usize) -> Self {
        self.stalled_coarsest_sgs_sweeps = stalled_coarsest_sgs_sweeps;
        self
    }

    /// Sets the relative diagonal threshold below which smoother reciprocal diagonals are zeroed.
    pub fn with_smoother_diag_eps(mut self, smoother_diag_eps: f64) -> Self {
        self.smoother_diag_eps = smoother_diag_eps;
        self
    }

    /// Sets the maximum Jacobi rotation sweeps for the dense coarsest-grid solver.
    pub fn with_jacobi_coarsest_max_sweeps(mut self, jacobi_coarsest_max_sweeps: usize) -> Self {
        self.jacobi_coarsest_max_sweeps = jacobi_coarsest_max_sweeps;
        self
    }

    /// Sets the convergence tolerance for dense coarsest-grid Jacobi eigendecomposition.
    pub fn with_jacobi_coarsest_tol(mut self, jacobi_coarsest_tol: f64) -> Self {
        self.jacobi_coarsest_tol = jacobi_coarsest_tol;
        self
    }

    /// Sets the multigrid cycle schedule `cycle_policy`.
    pub fn with_cycle_policy(mut self, cycle_policy: AmgCyclePolicy) -> Self {
        self.cycle_policy = cycle_policy;
        self
    }
}
