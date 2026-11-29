//! Structural Entropy Layout (`SEL`) solver.
//!
//! Implements Xue et al. (2025), "Structural Entropy Based Visualization of Social Networks"
//! (*Pacific Graphics 2025 Conference Papers*, Eurographics Association) and the reference defaults from
//! `IDEAS-Laboratory/SEL` (`master`):
//! - $k$-dimensional coding tree (`mode = 'v2'`, default `tree_depth = 5`, `+1` Laplace smoothing)
//!   with virtual global root handling for disconnected graphs and isolated vertices.
//! - Algorithm 1 Minimum Entropy Priority Queue (`pq_max_pops = 10`, unassigned sentinel `100.0`)
//!   assigning cross-partition structural entropy scores $W[i, j]$ to edges.
//! - Elbow threshold selection bounded by $\mathrm{SE}_{\mathrm{target}} \le 0.5 H_{\max}$.
//! - Five edge-weight modulation mappings (`Sigmoid`, `Linear`, `Tanh`, `CustomLogistic`, `Binary`).
//! - Cooperative layout optimization delegating to [`FruchtermanReingoldSolver`] (`Fr`) or
//!   [`TFdpSolver`] (`TFdp`).

mod coding_tree;
mod entropy;
mod k_tree;
#[cfg(test)]
mod tests;
mod tree_expand;

use coding_tree::compute_sel_weights;
use egraph_core::{
    CoreError, CoreResult, CsrGraph, EdgeWeight, IterativeSolver, Layout2d, Scalar, SolverStatus,
};
use egraph_layout_force::{FrBackend, FruchtermanReingoldConfig, FruchtermanReingoldSolver};
use egraph_layout_neighbor::{TFdpBackend2d, TFdpConfig, TFdpSolver};

/// Edge-weight modulation function applied to structural-entropy edge scores $W[i, j]$.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SelWeightMapping {
    /// $\sigma(1 - \mathrm{SE}_{\mathrm{target}} / W)$ when $W > \mathrm{SE}_{\mathrm{target}}$, else `0.0` (`default`).
    #[default]
    Sigmoid,
    /// Linear $1 - \mathrm{SE}_{\mathrm{target}} / W$ when $W > \mathrm{SE}_{\mathrm{target}}$, else `0.0`.
    Linear,
    /// $(\tanh(1 - \mathrm{SE}_{\mathrm{target}} / W) + 1) / 2$ when $W > \mathrm{SE}_{\mathrm{target}}$, else `0.0`.
    Tanh,
    /// Decaying logistic $(1 + \exp(10(z - 0.8)))^{-1}$ matching `IDEAS-Laboratory/SEL` `custom_logistic`.
    CustomLogistic,
    /// Binary `1.0` if $W > \mathrm{SE}_{\mathrm{target}}$, else `0.0`.
    Binary,
}

/// Underlying force-directed layout backend driven by SEL-modulated edge weights.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SelLayoutBackend {
    /// Classic Fruchterman–Reingold solver ([`FruchtermanReingoldSolver`], `default`).
    #[default]
    Fr,
    /// Bounded Student-$t$ force-directed placement ([`TFdpSolver`]).
    TFdp,
}

/// Hyperparameters for [`SelLayoutSolver`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct SelConfig {
    /// Target height of the $k$-dimensional coding tree (`default: 5`).
    pub tree_depth: usize,
    /// Maximum priority-queue pops in Algorithm 1 (`default: 10`).
    pub pq_max_pops: usize,
    /// Edge-weight mapping function (`default: SelWeightMapping::Sigmoid`).
    pub mapping: SelWeightMapping,
    /// Force-directed layout backend (`default: SelLayoutBackend::Fr`).
    pub layout_backend: SelLayoutBackend,
    /// Number of iterations forwarded to the backend solver when the nested backend config is `None` (`default: 200`).
    pub iterations: usize,
    /// Explicit deterministic RNG seed forwarded to the backend solver when the nested backend config is `None` (`default: 42`).
    pub seed: u64,
    /// Optional nested configuration for [`SelLayoutBackend::Fr`] (`default: None`).
    pub fr_config: Option<FruchtermanReingoldConfig>,
    /// Optional nested configuration for [`SelLayoutBackend::TFdp`] (`default: None`).
    pub t_fdp_config: Option<TFdpConfig>,
    /// Repulsion backend used by [`FruchtermanReingoldSolver`] when `layout_backend == Fr` (`default: FrBackend::Exact`).
    pub fr_backend: FrBackend,
    /// Repulsion backend used by [`TFdpSolver`] when `layout_backend == TFdp` (`default: TFdpBackend2d::IbFft`).
    pub t_fdp_backend: TFdpBackend2d,
}

impl Default for SelConfig {
    fn default() -> Self {
        Self {
            tree_depth: 5,
            pq_max_pops: 10,
            mapping: SelWeightMapping::Sigmoid,
            layout_backend: SelLayoutBackend::Fr,
            iterations: 200,
            seed: 42,
            fr_config: None,
            t_fdp_config: None,
            fr_backend: FrBackend::default(),
            t_fdp_backend: TFdpBackend2d::default(),
        }
    }
}

impl SelConfig {
    /// Creates a new [`SelConfig`] initialized with [`Self::default`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the target coding-tree height `tree_depth`.
    #[inline]
    pub fn with_tree_depth(mut self, tree_depth: usize) -> Self {
        self.tree_depth = tree_depth;
        self
    }

    /// Sets the maximum priority-queue pops `pq_max_pops` in Algorithm 1.
    #[inline]
    pub fn with_pq_max_pops(mut self, pq_max_pops: usize) -> Self {
        self.pq_max_pops = pq_max_pops;
        self
    }

    /// Sets the structural-entropy edge-weight mapping function.
    #[inline]
    pub fn with_mapping(mut self, mapping: SelWeightMapping) -> Self {
        self.mapping = mapping;
        self
    }

    /// Sets the force-directed layout backend.
    #[inline]
    pub fn with_layout_backend(mut self, layout_backend: SelLayoutBackend) -> Self {
        self.layout_backend = layout_backend;
        self
    }

    /// Sets the fallback iteration budget when nested solver configs are `None`.
    #[inline]
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Sets the fallback deterministic RNG seed when nested solver configs are `None`.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the optional nested configuration for [`FruchtermanReingoldSolver`].
    #[inline]
    pub fn with_fr_config(mut self, fr_config: Option<FruchtermanReingoldConfig>) -> Self {
        self.fr_config = fr_config;
        self
    }

    /// Sets the optional nested configuration for [`TFdpSolver`].
    #[inline]
    pub fn with_t_fdp_config(mut self, t_fdp_config: Option<TFdpConfig>) -> Self {
        self.t_fdp_config = t_fdp_config;
        self
    }

    /// Sets the repulsion backend used by [`FruchtermanReingoldSolver`].
    #[inline]
    pub fn with_fr_backend(mut self, fr_backend: FrBackend) -> Self {
        self.fr_backend = fr_backend;
        self
    }

    /// Sets the repulsion backend used by [`TFdpSolver`].
    #[inline]
    pub fn with_t_fdp_backend(mut self, t_fdp_backend: TFdpBackend2d) -> Self {
        self.t_fdp_backend = t_fdp_backend;
        self
    }

    /// Validates all SEL hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.tree_depth == 0 {
            return Err(CoreError::invalid_input("tree_depth must be >= 1"));
        }
        if self.pq_max_pops == 0 {
            return Err(CoreError::invalid_input("pq_max_pops must be >= 1"));
        }
        if let Some(ref fr) = self.fr_config {
            fr.validate()?;
        }
        if let Some(ref t_fdp) = self.t_fdp_config {
            t_fdp.validate()?;
        }
        self.fr_backend.validate()?;
        self.t_fdp_backend.validate()?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
enum SelBackendSolver<S: Scalar> {
    Fr(Box<FruchtermanReingoldSolver<Layout2d<S>, FrBackend>>),
    TFdp(Box<TFdpSolver<Layout2d<S>, TFdpBackend2d>>),
}

/// Cooperative Structural Entropy Layout (`SEL`) solver implementing [`IterativeSolver`].
#[derive(Debug, Clone)]
pub struct SelLayoutSolver<S: Scalar = f64> {
    config: SelConfig,
    num_nodes: usize,
    modulated_weights: Vec<f64>,
    se_target: f64,
    backend: SelBackendSolver<S>,
}

impl<S: Scalar> SelLayoutSolver<S> {
    /// Constructs a [`SelLayoutSolver`] from a [`CsrGraph`] and [`SelConfig`].
    pub fn new<W: EdgeWeight>(graph: &CsrGraph<W>, config: SelConfig) -> CoreResult<Self> {
        config.validate()?;
        let (n, edges_uv, orig_weights) = extract_canonical_undirected_edges(graph)?;
        Self::from_canonical_edges(n, edges_uv, orig_weights, config)
    }

    /// Constructs a [`SelLayoutSolver`] from an unweighted [`CsrGraph<W>`] (or ignoring stored
    /// edge weights) without requiring `W: Scalar`.
    pub fn new_unweighted<W>(graph: &CsrGraph<W>, config: SelConfig) -> CoreResult<Self> {
        config.validate()?;
        let (n, edges_uv, orig_weights) = extract_canonical_undirected_unweighted_edges(graph)?;
        Self::from_canonical_edges(n, edges_uv, orig_weights, config)
    }

    fn from_canonical_edges(
        n: usize,
        edges_uv: Vec<(u32, u32)>,
        orig_weights: Vec<f64>,
        config: SelConfig,
    ) -> CoreResult<Self> {
        let m = edges_uv.len();

        let (se_target, modulated_weights) = if n <= 1 || m == 0 {
            (0.0, vec![0.0; m])
        } else {
            let mut node_vol = vec![0.0_f64; n];
            let mut total_vol = 0.0_f64;
            for (&(u, v), &w) in edges_uv.iter().zip(orig_weights.iter()) {
                node_vol[u as usize] += w;
                node_vol[v as usize] += w;
                total_vol += 2.0 * w;
            }
            if total_vol <= 0.0 {
                (0.0, vec![0.0; m])
            } else {
                compute_sel_weights(n, &edges_uv, &orig_weights, &node_vol, total_vol, &config)
            }
        };

        let mod_graph = CsrGraph::from_edges(n, &edges_uv, Some(&modulated_weights), false, false)?;

        let backend = match config.layout_backend {
            SelLayoutBackend::Fr => {
                let fr_cfg = config.fr_config.clone().unwrap_or_else(|| {
                    FruchtermanReingoldConfig::new()
                        .with_iterations(config.iterations)
                        .with_seed(config.seed)
                });
                SelBackendSolver::Fr(Box::new(
                    FruchtermanReingoldSolver::<Layout2d<S>, FrBackend>::with_backend(
                        &mod_graph,
                        fr_cfg,
                        config.fr_backend.clone(),
                    )?,
                ))
            }
            SelLayoutBackend::TFdp => {
                let tfdp_cfg = config.t_fdp_config.clone().unwrap_or_else(|| {
                    TFdpConfig::new()
                        .with_iterations(config.iterations)
                        .with_seed(config.seed)
                });
                SelBackendSolver::TFdp(Box::new(
                    TFdpSolver::<Layout2d<S>, TFdpBackend2d>::new_with_backend(
                        &mod_graph,
                        tfdp_cfg,
                        config.t_fdp_backend.clone(),
                    )?,
                ))
            }
        };

        Ok(Self {
            config,
            num_nodes: n,
            modulated_weights,
            se_target,
            backend,
        })
    }

    /// Returns the solver configuration.
    #[inline]
    pub fn config(&self) -> &SelConfig {
        &self.config
    }

    /// Returns the expected number of vertices in [`Layout2d`].
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the SEL-modulated edge weights aligned with canonical sorted undirected edges `(u, v)` (`u < v`).
    #[inline]
    pub fn modulated_weights(&self) -> &[f64] {
        &self.modulated_weights
    }

    /// Returns the elbow-selected structural entropy threshold $\mathrm{SE}_{\mathrm{target}}$.
    #[inline]
    pub fn se_target(&self) -> f64 {
        self.se_target
    }

    /// Returns the current lifecycle status.
    #[inline]
    pub fn status(&self) -> SolverStatus {
        match &self.backend {
            SelBackendSolver::Fr(solver) => solver.status(),
            SelBackendSolver::TFdp(solver) => solver.status(),
        }
    }

    /// Returns the number of iterations executed so far.
    #[inline]
    pub fn iteration(&self) -> usize {
        match &self.backend {
            SelBackendSolver::Fr(solver) => solver.iteration(),
            SelBackendSolver::TFdp(solver) => solver.iteration(),
        }
    }

    /// Returns the scheduled iteration budget.
    #[inline]
    pub fn total_iterations(&self) -> Option<usize> {
        match &self.backend {
            SelBackendSolver::Fr(solver) => solver.total_iterations(),
            SelBackendSolver::TFdp(solver) => solver.total_iterations(),
        }
    }
}

impl<S: Scalar> IterativeSolver for SelLayoutSolver<S> {
    type Target = Layout2d<S>;

    #[inline]
    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        match &self.backend {
            SelBackendSolver::Fr(solver) => solver.validate_target(target),
            SelBackendSolver::TFdp(solver) => solver.validate_target(target),
        }
    }

    #[inline]
    fn step(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus> {
        match &mut self.backend {
            SelBackendSolver::Fr(solver) => solver.step(target),
            SelBackendSolver::TFdp(solver) => solver.step(target),
        }
    }

    #[inline]
    fn status(&self) -> SolverStatus {
        self.status()
    }

    #[inline]
    fn iteration(&self) -> usize {
        self.iteration()
    }

    #[inline]
    fn total_iterations(&self) -> Option<usize> {
        self.total_iterations()
    }
}

#[inline]
pub(super) fn map_entropy_weight(entropy: f64, se_target: f64, mapping: SelWeightMapping) -> f64 {
    if !entropy.is_finite() || entropy <= se_target || entropy <= 0.0 {
        return 0.0;
    }
    let z = 1.0 - se_target / entropy;
    match mapping {
        SelWeightMapping::Sigmoid => 1.0 / (1.0 + (-z).exp()),
        SelWeightMapping::Linear => z,
        SelWeightMapping::Tanh => 0.5 * (z.tanh() + 1.0),
        SelWeightMapping::CustomLogistic => {
            if z >= 1.0 {
                0.0
            } else if z <= 0.0 {
                1.0
            } else {
                1.0 / (1.0 + (10.0 * (z - 0.8)).exp())
            }
        }
        SelWeightMapping::Binary => 1.0,
    }
}

#[allow(clippy::type_complexity)]
fn extract_canonical_undirected_edges<W: EdgeWeight>(
    graph: &CsrGraph<W>,
) -> CoreResult<(usize, Vec<(u32, u32)>, Vec<f64>)> {
    let n = graph.num_nodes();
    if u32::try_from(n).is_err() {
        return Err(CoreError::invalid_csr("num_nodes exceeds u32::MAX"));
    }
    if let Some(ws) = graph.weights() {
        for &w in ws {
            let wf = w.weight_to_f64();
            if !wf.is_finite() {
                return Err(CoreError::non_finite("SelLayoutSolver::graph_weights"));
            }
            if wf < 0.0 {
                return Err(CoreError::invalid_input(
                    "graph edge weights must be non-negative",
                ));
            }
        }
    }

    let mut raw: Vec<(u32, u32, f64)> = Vec::with_capacity(graph.nnz());
    for u in 0..n {
        let u32_u = u as u32;
        let nbrs = graph.neighbors(u);
        let ws = graph.neighbor_weights(u);
        for (pos, &v_u32) in nbrs.iter().enumerate() {
            if u32_u == v_u32 {
                continue;
            }
            let (a, b) = if u32_u < v_u32 {
                (u32_u, v_u32)
            } else {
                (v_u32, u32_u)
            };
            raw.push((a, b, ws.map_or(1.0, |w| w[pos].weight_to_f64())));
        }
    }
    raw.sort_unstable_by_key(|x| (x.0, x.1));

    let weighted = graph.is_weighted();
    let mut edges_uv = Vec::new();
    let mut weights = Vec::new();
    let mut idx = 0usize;
    while idx < raw.len() {
        let (a, b, first_w) = raw[idx];
        let mut sum_w = first_w;
        let mut cnt = 1usize;
        idx += 1;
        while idx < raw.len() && raw[idx].0 == a && raw[idx].1 == b {
            sum_w += raw[idx].2;
            cnt += 1;
            idx += 1;
        }
        let merged_w = if weighted { sum_w / (cnt as f64) } else { 1.0 };
        edges_uv.push((a, b));
        weights.push(merged_w);
    }

    Ok((n, edges_uv, weights))
}

#[allow(clippy::type_complexity)]
fn extract_canonical_undirected_unweighted_edges<W>(
    graph: &CsrGraph<W>,
) -> CoreResult<(usize, Vec<(u32, u32)>, Vec<f64>)> {
    let n = graph.num_nodes();
    if u32::try_from(n).is_err() {
        return Err(CoreError::invalid_csr("num_nodes exceeds u32::MAX"));
    }
    let edges_uv = graph.canonical_undirected_edges();
    let weights = vec![1.0; edges_uv.len()];
    Ok((n, edges_uv, weights))
}
