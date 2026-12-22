//! Quadrilateral Simmelian Backbone extraction and layout solver (Nocaj, Ortmann & Brandes, 2015).
//!
//! Implements the hairball-untangling graph simplification pipeline from Nocaj et al. (2015):
//! 1. **Chiba–Nishizeki $O(m\,\alpha(G))$ quadrangle counting**: counts 4-cycles $q(u, v)$ containing
//!    each canonical undirected simple edge $(u, v)$.
//! 2. **Normalized quadrilateral embeddedness**:
//!    $$Q(u, v) = \frac{q(u, v)}{\sqrt{q(u)\,q(v)}}, \qquad q(v) = \sum_{w \in N(v)} q(v, w).$$
//! 3. **Tie-invariant Simmelian prefix-Jaccard reweighting**: ranks each vertex's neighbors by
//!    $Q(u, \cdot)$ descending (expanding ties symmetrically) and sets $w(u, v)$ to the maximum
//!    prefix Jaccard similarity.
//! 4. **Bucketed Union of Maximum Spanning Trees (`UMST`)**: processes equal-weight edge buckets
//!    before committing Union-Find merges so all edges belonging to any MST are preserved.
//! 5. **Backbone assembly & layout**: combines $E_{\text{UMST}}$ with top-`retain_ratio` edges and
//!    runs cooperative [`StressMajorizationSolver`] or [`SgdSolver`] via [`IterativeSolver`].

mod config;
mod config_accessors;
mod simmelian;
#[cfg(test)]
mod tests_config;
#[cfg(test)]
mod tests_simmelian;
#[cfg(test)]
mod tests_solver;
mod umst;

pub use config::{BackboneConfig, BackboneLayoutMode, BackboneResult, SimmelianBackbonePolicy};
pub use umst::{extract_quadrilateral_backbone, extract_quadrilateral_backbone_unweighted};

use egraph_core::{
    CoreError, CoreResult, EdgeWeight, Graph, IterativeSolver, Layout2d, Scalar, SolverStatus,
};
use egraph_layout_sgd::{SgdPairBuffer, SgdScheduleConfig, SgdSolver};
use egraph_layout_stress::{EuclideanPcg, StressMajorizationConfig, StressMajorizationSolver};
use egraph_linalg::{BfsWorkspace, DijkstraWorkspace};

#[derive(Debug, Clone)]
enum BackboneInnerSolver<S: Scalar> {
    StressMajorization(Box<StressMajorizationSolver<Layout2d<S>, EuclideanPcg>>),
    Sgd(Box<SgdSolver<Layout2d<S>>>),
}

/// Cooperative layout solver running Stress Majorization or SGD on the Quadrilateral Simmelian
/// Backbone extracted from a graph.
#[derive(Debug, Clone)]
pub struct BackboneSolver<S: Scalar = f64> {
    config: BackboneConfig,
    num_nodes: usize,
    backbone: BackboneResult,
    inner: BackboneInnerSolver<S>,
}

fn build_apsp_distance_matrix(backbone_csr: &Graph<f64>) -> CoreResult<Vec<f64>> {
    let n = backbone_csr.num_nodes();
    let total = n
        .checked_mul(n)
        .ok_or_else(|| CoreError::invalid_input("APSP distance matrix overflow"))?;
    let mut dists = vec![f64::INFINITY; total];
    if n == 0 {
        return Ok(dists);
    }

    if !backbone_csr.is_weighted() {
        let mut bfs = BfsWorkspace::new(n);
        for u in 0..n {
            bfs.bfs_from(backbone_csr, u, &mut dists[u * n..(u + 1) * n])?;
        }
        return Ok(dists);
    }

    // Convert edge strengths w > 0 into shortest-path edge lengths len = 1 / w.
    let orig_w = backbone_csr.weights().unwrap_or(&[]);
    let mut inv_w = Vec::with_capacity(orig_w.len());
    for &w in orig_w {
        let len = 1.0 / w;
        if !len.is_finite() || len <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "backbone edge weight {w} produces non-finite inverse edge length"
            )));
        }
        inv_w.push(len);
    }
    let length_graph = Graph::from_csr(
        backbone_csr.indptr(),
        backbone_csr.indices(),
        Some(&inv_w),
        false,
        false,
    )?;
    let mut dijk = DijkstraWorkspace::new(n);
    for u in 0..n {
        dijk.dijkstra_from(&length_graph, u, &mut dists[u * n..(u + 1) * n])?;
    }
    Ok(dists)
}

impl<S: Scalar> BackboneSolver<S> {
    /// Extracts the quadrilateral Simmelian backbone from `graph` and initializes the layout solver.
    pub fn new<W: EdgeWeight>(graph: &Graph<W>, config: BackboneConfig) -> CoreResult<Self> {
        config.validate()?;
        let n = graph.num_nodes();
        let backbone = extract_quadrilateral_backbone(graph, &config)?;
        Self::from_backbone(n, backbone, config)
    }

    /// Extracts the quadrilateral Simmelian backbone from an unweighted [`Graph<W>`] (or
    /// ignoring stored edge weights) without requiring `W: Scalar`.
    pub fn new_unweighted<W>(graph: &Graph<W>, config: BackboneConfig) -> CoreResult<Self> {
        config.validate()?;
        let n = graph.num_nodes();
        let backbone = extract_quadrilateral_backbone_unweighted(graph, &config)?;
        Self::from_backbone(n, backbone, config)
    }

    fn from_backbone(
        n: usize,
        backbone: BackboneResult,
        config: BackboneConfig,
    ) -> CoreResult<Self> {
        let inner = match config.layout_mode {
            BackboneLayoutMode::StressMajorization => {
                let sm_cfg = StressMajorizationConfig::new().with_max_iterations(config.iterations);
                let solver = if !backbone.backbone_csr.is_weighted() {
                    StressMajorizationSolver::<Layout2d<S>, EuclideanPcg>::from_unweighted_graph(
                        &backbone.backbone_csr,
                        sm_cfg,
                    )?
                } else {
                    let dists = build_apsp_distance_matrix(&backbone.backbone_csr)?;
                    StressMajorizationSolver::<Layout2d<S>, EuclideanPcg>::from_distance_matrix(
                        n, &dists, sm_cfg,
                    )?
                };
                BackboneInnerSolver::StressMajorization(Box::new(solver))
            }
            BackboneLayoutMode::Sgd => {
                let sched = SgdScheduleConfig::new(config.iterations);
                let solver = if !backbone.backbone_csr.is_weighted() {
                    SgdSolver::<Layout2d<S>>::full(&backbone.backbone_csr, sched, config.seed)?
                } else {
                    let dists = build_apsp_distance_matrix(&backbone.backbone_csr)?;
                    let mut buf = SgdPairBuffer::<S>::with_capacity(
                        n.saturating_mul(n.saturating_sub(1)) / 2,
                    );
                    for i in 0..n {
                        for j in (i + 1)..n {
                            let d = dists[i * n + j];
                            if d.is_finite() && d > 0.0 {
                                let w = 1.0 / (d * d);
                                let d_s = S::from_f64(d);
                                let w_s = S::from_f64(w);
                                if d_s.is_finite()
                                    && d_s > S::ZERO
                                    && w_s.is_finite()
                                    && w_s > S::ZERO
                                {
                                    buf.push_spring(i as u32, j as u32, d_s, w_s)?;
                                }
                            }
                        }
                    }
                    SgdSolver::<Layout2d<S>>::from_pair_buffer(n, buf, sched, config.seed)?
                };
                BackboneInnerSolver::Sgd(Box::new(solver))
            }
        };

        Ok(Self {
            config,
            num_nodes: n,
            backbone,
            inner,
        })
    }

    /// Returns the solver configuration.
    #[inline]
    pub fn config(&self) -> &BackboneConfig {
        &self.config
    }

    /// Returns the expected number of vertices in [`Layout2d`].
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the extracted [`BackboneResult`].
    #[inline]
    pub fn backbone_result(&self) -> &BackboneResult {
        &self.backbone
    }

    /// Returns the current lifecycle status.
    #[inline]
    pub fn status(&self) -> SolverStatus {
        match &self.inner {
            BackboneInnerSolver::StressMajorization(s) => s.status(),
            BackboneInnerSolver::Sgd(s) => s.status(),
        }
    }

    /// Returns the number of iterations executed so far.
    #[inline]
    pub fn iteration(&self) -> usize {
        match &self.inner {
            BackboneInnerSolver::StressMajorization(s) => s.iteration(),
            BackboneInnerSolver::Sgd(s) => s.iteration(),
        }
    }

    /// Returns the scheduled iteration budget.
    #[inline]
    pub fn total_iterations(&self) -> Option<usize> {
        match &self.inner {
            BackboneInnerSolver::StressMajorization(s) => s.total_iterations(),
            BackboneInnerSolver::Sgd(s) => s.total_iterations(),
        }
    }
}

impl<S: Scalar> IterativeSolver for BackboneSolver<S> {
    type Target = Layout2d<S>;

    #[inline]
    fn validate_target(&self, target: &Self::Target) -> CoreResult<()> {
        match &self.inner {
            BackboneInnerSolver::StressMajorization(s) => s.validate_target(target),
            BackboneInnerSolver::Sgd(s) => s.validate_target(target),
        }
    }

    #[inline]
    fn step(&mut self, target: &mut Self::Target) -> CoreResult<SolverStatus> {
        match &mut self.inner {
            BackboneInnerSolver::StressMajorization(s) => s.step(target),
            BackboneInnerSolver::Sgd(s) => s.step(target),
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
