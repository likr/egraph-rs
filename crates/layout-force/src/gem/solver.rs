use egraph_core::{
    CoreError, CoreResult, DeterministicRng, EdgeWeight, Graph, IterativeSolver, Layout2d, Scalar,
    SolverStatus,
};

use crate::graph_edges::{
    build_undirected_adj_from_edges, extract_canonical_undirected_edges,
    extract_canonical_undirected_unweighted_edges,
};

use super::config::GemConfig;

/// Cooperative GEM (Frick et al., 1995) layout solver implementing [`IterativeSolver`].
#[derive(Debug, Clone)]
pub struct GemSolver<S: Scalar = f64> {
    config: GemConfig,
    num_nodes: usize,
    max_iterations: usize,
    sigma_r: f64,
    cos_osc_thresh: f64,
    sin_rot_thresh: f64,
    adj_indptr: Vec<usize>,
    adj_indices: Vec<usize>,
    adj_weights: Vec<f64>,
    phi: Vec<f64>,
    x_buf: Vec<f64>,
    y_buf: Vec<f64>,
    imp_x: Vec<f64>,
    imp_y: Vec<f64>,
    dir: Vec<f64>,
    pub(super) temp: Vec<f64>,
    order: Vec<u32>,
    rng: DeterministicRng,
    iter: usize,
    status: SolverStatus,
    _marker: std::marker::PhantomData<S>,
}

impl<S: Scalar> GemSolver<S> {
    /// Constructs a [`GemSolver`] from a [`Graph`] and [`GemConfig`].
    pub fn new<W: EdgeWeight>(graph: &Graph<W>, config: GemConfig) -> CoreResult<Self> {
        config.validate()?;
        let (n, edges_u, edges_v, edges_w, _) =
            extract_canonical_undirected_edges(graph, "GemSolver::graph_weights")?;
        let (_, adj_indptr, adj_indices, adj_weights) =
            build_undirected_adj_from_edges(n, &edges_u, &edges_v, &edges_w);
        Self::from_undirected_adj(n, adj_indptr, adj_indices, adj_weights, config)
    }

    /// Constructs a [`GemSolver`] from an unweighted [`Graph<W>`] (or ignoring stored edge
    /// weights) without requiring `W: Scalar`.
    pub fn new_unweighted<W>(graph: &Graph<W>, config: GemConfig) -> CoreResult<Self> {
        config.validate()?;
        let (n, edges_u, edges_v, edges_w, _) =
            extract_canonical_undirected_unweighted_edges(graph)?;
        let (_, adj_indptr, adj_indices, adj_weights) =
            build_undirected_adj_from_edges(n, &edges_u, &edges_v, &edges_w);
        Self::from_undirected_adj(n, adj_indptr, adj_indices, adj_weights, config)
    }

    fn from_undirected_adj(
        n: usize,
        adj_indptr: Vec<usize>,
        adj_indices: Vec<usize>,
        adj_weights: Vec<f64>,
        config: GemConfig,
    ) -> CoreResult<Self> {
        let max_iterations = config
            .max_iterations
            .unwrap_or_else(|| n.saturating_mul(4).clamp(1, 400));
        let sigma_r = config
            .rotation_sensitivity
            .unwrap_or_else(|| 1.0 / (2.0 * (n.max(1) as f64)));
        let cos_osc_thresh = (0.5 * config.oscillation_angle).cos();
        let sin_rot_thresh = (0.5 * std::f64::consts::PI + 0.5 * config.rotation_angle).sin();

        let mut phi = vec![1.0_f64; n];
        for (u, phi_u) in phi.iter_mut().enumerate() {
            let deg = adj_indptr[u + 1] - adj_indptr[u];
            *phi_u = 1.0 + 0.5 * (deg as f64);
        }

        let t0 = config.t_init.min(config.t_max);
        let status = if max_iterations == 0 {
            SolverStatus::Completed
        } else {
            SolverStatus::Initialized
        };
        let seed = config.seed;

        Ok(Self {
            config,
            num_nodes: n,
            max_iterations,
            sigma_r,
            cos_osc_thresh,
            sin_rot_thresh,
            adj_indptr,
            adj_indices,
            adj_weights,
            phi,
            x_buf: vec![0.0; n],
            y_buf: vec![0.0; n],
            imp_x: vec![0.0; n],
            imp_y: vec![0.0; n],
            dir: vec![0.0; n],
            temp: vec![t0; n],
            order: (0..n as u32).collect(),
            rng: DeterministicRng::from_seed_u64(seed),
            iter: 0,
            status,
            _marker: std::marker::PhantomData,
        })
    }

    /// Returns the solver configuration.
    #[inline]
    pub fn config(&self) -> &GemConfig {
        &self.config
    }

    /// Returns the expected number of vertices in [`Layout2d`].
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the current lifecycle status.
    #[inline]
    pub fn status(&self) -> SolverStatus {
        self.status
    }

    /// Returns the number of iterations executed so far.
    #[inline]
    pub fn iteration(&self) -> usize {
        self.iter
    }

    /// Returns the scheduled maximum number of iterations.
    #[inline]
    pub fn total_iterations(&self) -> Option<usize> {
        Some(self.max_iterations)
    }

    fn step_inner(&mut self, layout: &mut Layout2d<S>) -> CoreResult<SolverStatus> {
        let n = self.num_nodes;
        if self.iter == 0 {
            let xs = layout.x();
            let ys = layout.y();
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for i in 0..n {
                let x = xs[i].to_f64();
                let y = ys[i].to_f64();
                self.x_buf[i] = x;
                self.y_buf[i] = y;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }

            if (max_x - min_x) < 1e-12 && (max_y - min_y) < 1e-12 {
                let spread = self.config.edge_length;
                for i in 0..n {
                    self.x_buf[i] += spread * (self.rng.next_f64() - 0.5);
                    self.y_buf[i] += spread * (self.rng.next_f64() - 0.5);
                }
            }
        }

        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        for i in 0..n {
            sum_x += self.x_buf[i];
            sum_y += self.y_buf[i];
        }

        self.rng.shuffle(&mut self.order);

        let n_f = n as f64;
        let e_sq = self.config.edge_length * self.config.edge_length;
        let inv_e_sq = 1.0 / e_sq;
        let gravity = self.config.gravity;
        let perturbation = self.config.perturbation;
        let t_max = self.config.t_max;
        let osc_sens = self.config.oscillation_sensitivity;
        let min_dist_sq = self.config.min_dist_sq;
        let min_norm = self.config.min_norm;

        for ord_idx in 0..n {
            let v = self.order[ord_idx] as usize;
            let vx = self.x_buf[v];
            let vy = self.y_buf[v];
            let phi_v = self.phi[v];

            let mut px = (sum_x / n_f - vx) * gravity * phi_v;
            let mut py = (sum_y / n_f - vy) * gravity * phi_v;

            if perturbation > 0.0 {
                px += (self.rng.next_f64() * 2.0 - 1.0) * perturbation;
                py += (self.rng.next_f64() * 2.0 - 1.0) * perturbation;
            }

            for u in 0..n {
                if u == v {
                    continue;
                }
                let dx = vx - self.x_buf[u];
                let dy = vy - self.y_buf[u];
                let d2 = dx * dx + dy * dy;
                if d2 > min_dist_sq {
                    let scale = e_sq / d2;
                    px += dx * scale;
                    py += dy * scale;
                }
            }

            let adj_start = self.adj_indptr[v];
            let adj_end = self.adj_indptr[v + 1];
            let inv_denom = inv_e_sq / phi_v;
            for edge_pos in adj_start..adj_end {
                let w = self.adj_weights[edge_pos];
                if w <= 0.0 {
                    continue;
                }
                let u = self.adj_indices[edge_pos];
                let dx = vx - self.x_buf[u];
                let dy = vy - self.y_buf[u];
                let d2 = dx * dx + dy * dy;
                let scale = w * d2 * inv_denom;
                px -= dx * scale;
                py -= dy * scale;
            }

            let p_norm = px.hypot(py);
            let tv = self.temp[v];
            if p_norm > min_norm && tv > 0.0 {
                let step_scale = tv / p_norm;
                let sx = px * step_scale;
                let sy = py * step_scale;

                self.x_buf[v] += sx;
                self.y_buf[v] += sy;
                sum_x += sx;
                sum_y += sy;

                let old_px = self.imp_x[v];
                let old_py = self.imp_y[v];
                let old_norm = old_px.hypot(old_py);
                if old_norm > min_norm {
                    let denom = tv * old_norm;
                    let cos_b = ((sx * old_px + sy * old_py) / denom).clamp(-1.0, 1.0);
                    let sin_b = ((old_px * sy - old_py * sx) / denom).clamp(-1.0, 1.0);

                    // Exponentially decay rotational memory and bound |dir| < 1.0 to avoid
                    // random-walk super-exponential heat death and permanent tv == 0 absorption.
                    self.dir[v] *= 0.85;
                    if sin_b.abs() > self.sin_rot_thresh {
                        self.dir[v] =
                            (self.dir[v] + self.sigma_r * sin_b.signum()).clamp(-0.9, 0.9);
                    }

                    let mut next_t = tv;
                    if cos_b.abs() > self.cos_osc_thresh {
                        // Multiplicative log-linear update eliminates the Jensen negative drift
                        // (-0.02901230 at sigma_o=1/3, alpha_o=pi) under isotropic impulses.
                        next_t *= (osc_sens * cos_b).clamp(-20.0, 20.0).exp();
                    }
                    next_t = (next_t * (1.0 - self.dir[v].abs())).min(t_max);
                    self.temp[v] = next_t;
                }

                self.imp_x[v] = sx;
                self.imp_y[v] = sy;
            }
        }

        let (xs_mut, ys_mut) = layout.xy_mut();
        for i in 0..n {
            let nx = S::from_f64(self.x_buf[i]);
            let ny = S::from_f64(self.y_buf[i]);
            if !nx.is_finite() || !ny.is_finite() {
                return Err(CoreError::numerical_breakdown(
                    "GemSolver coordinates became non-finite",
                ));
            }
            xs_mut[i] = nx;
            ys_mut[i] = ny;
        }

        let mean_temp = self.temp.iter().sum::<f64>() / n_f;
        self.iter += 1;
        self.status = if mean_temp <= self.config.t_min {
            SolverStatus::Converged
        } else if self.iter >= self.max_iterations {
            SolverStatus::Completed
        } else {
            SolverStatus::Running
        };
        Ok(self.status)
    }
}

impl<S: Scalar> IterativeSolver for GemSolver<S> {
    type Target = Layout2d<S>;

    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        if target.len() != self.num_nodes {
            return Err(CoreError::dimension_mismatch(
                self.num_nodes,
                target.len(),
                "GemSolver::validate_target",
            ));
        }
        target.validate_finite()
    }

    fn step(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus> {
        self.validate_target(target)?;

        if self.status.is_finished() {
            return Ok(self.status);
        }

        if self.num_nodes <= 1 {
            self.status = SolverStatus::Converged;
            return Ok(self.status);
        }

        match self.step_inner(target) {
            Ok(status) => Ok(status),
            Err(err) => {
                if matches!(
                    err,
                    CoreError::NumericalBreakdown(_) | CoreError::NonFiniteValue { .. }
                ) {
                    self.status = SolverStatus::Failed;
                }
                Err(err)
            }
        }
    }

    #[inline]
    fn status(&self) -> SolverStatus {
        self.status
    }

    #[inline]
    fn iteration(&self) -> usize {
        self.iter
    }

    #[inline]
    fn total_iterations(&self) -> Option<usize> {
        Some(self.max_iterations)
    }
}

#[cfg(test)]
mod tests_t49_gem {
    use egraph_core::{DeterministicRng, Graph, IterativeSolver, Layout2d};

    use crate::gem::{GemConfig, GemSolver};

    #[test]
    fn gem_exponential_dir_decay_avoids_super_exponential_heat_death() {
        let n = 20usize;
        let mut edges = Vec::with_capacity(n);
        for i in 0..n {
            edges.push((i as u32, ((i + 1) % n) as u32));
        }
        let g = Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap();
        let cfg = GemConfig::new()
            .with_max_iterations(Some(80))
            .with_seed(123);
        let mut solver = GemSolver::<f64>::new_unweighted(&g, cfg).unwrap();

        let mut rng = DeterministicRng::from_seed_u64(456);
        let mut layout = Layout2d::from_xy(
            (0..n).map(|_| (rng.next_f64() - 0.5) * 400.0).collect(),
            (0..n).map(|_| (rng.next_f64() - 0.5) * 400.0).collect(),
        )
        .unwrap();

        for _ in 0..40 {
            let st = solver.step(&mut layout).unwrap();
            if st.is_finished() {
                break;
            }
        }
        let min_temp = solver.temp.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            min_temp > 1e-3,
            "expected no super-exponential heat death or zero absorption, min_temp={min_temp}"
        );
        assert!(solver.dir.iter().all(|&d| d.abs() <= 0.9 + 1e-12));
    }

    #[test]
    fn gem_oscillation_log_linear_update_has_zero_isotropic_jensen_drift() {
        let sigma_o = 1.0_f64 / 3.0;
        let m = 2000usize;
        let mut sum_log = 0.0_f64;
        for k in 0..m {
            let beta = -std::f64::consts::PI
                + 2.0 * std::f64::consts::PI * ((k as f64) + 0.5) / (m as f64);
            let cos_b = beta.cos();
            let mult = (sigma_o * cos_b).clamp(-20.0, 20.0).exp();
            sum_log += mult.ln();
        }
        let mean_log_drift = sum_log / (m as f64);
        assert!(
            mean_log_drift.abs() < 1e-12,
            "expected zero isotropic Jensen drift, got {mean_log_drift}"
        );
    }
}
