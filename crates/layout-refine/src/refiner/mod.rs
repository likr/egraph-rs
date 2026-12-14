//! Pure-Rust $O(N \log N)$ `StaticKdTree` active-set spatial intruder refiner.
//!
//! Pure-Rust 2D $O(N \log N)$ `StaticKdTree` active-set spatial intruder refiner:
//! detects strictly $>2$-hop spatial false positives inside each vertex's $k_u$-NN ball
//! (plus optional 2-hop false negatives), protects 1-hop anchors, conditions pair weights,
//! and executes bounded-scale `SgdSolver` passes via [`SgdPairBuffer`] without distorting
//! already clean layouts.

mod backend;
mod basic_backend;
mod config;
mod config_accessors;
mod helpers;
mod stats;
mod step;
#[cfg(test)]
mod tests_basic;
#[cfg(test)]
mod tests_config;
#[cfg(test)]
mod tests_hubs;
#[cfg(test)]
mod tests_options;

pub use backend::{BasicSpatialIntruderBackend, SpatialIntruderBackend, SpatialRefinerRoundParams};
pub use config::{SpatialRefinerConfig, TwoHopRefinerStrategy};
pub use helpers::{default_non_hub_degree_threshold, estimate_two_hop_work};
pub use stats::{SpatialRefinerRoundStats, SpatialRefinerStats};

#[cfg(doc)]
use egraph_core::IterativeSolver;
use egraph_core::{CoreError, CoreResult, Graph, Layout2d, Scalar, SolverStatus};
#[cfg(doc)]
use egraph_layout_sgd::SgdPairBuffer;
use egraph_neighborhood::extract_sparse_1hop_2hop_pairs;
use helpers::{
    build_canonical_undirected_1hop, build_nonhub_2hop_csr_and_k_arr, compute_capped_2hop_sizes,
    compute_coords_std, compute_layout_scale,
};

/// Cooperative $O(N \log N)$ `StaticKdTree` active-set spatial intruder refiner implementing
/// [`IterativeSolver`].
///
/// Each call to [`IterativeSolver::step`] executes one refinement round via backend `B`.
#[derive(Debug, Clone)]
pub struct SpatialIntruderRefiner<
    S: Scalar = f64,
    B: SpatialIntruderBackend<S> = BasicSpatialIntruderBackend,
> {
    config: SpatialRefinerConfig,
    num_nodes: usize,
    u1: Vec<u32>,
    v1: Vec<u32>,
    adj1: Graph<()>,
    deg: Vec<usize>,
    non_hub_thresh: usize,
    adj2: Option<Graph<()>>,
    u2_hub: Vec<u32>,
    v2_hub: Vec<u32>,
    k_cap_capacity: usize,
    current_k_cap: usize,
    k_eff_round: usize,
    k_arr: Vec<usize>,
    scale_initialized: bool,
    initial_scale: f64,
    initial_std: f64,
    d_floor: f64,
    round: usize,
    status: SolverStatus,
    stats: SpatialRefinerStats,
    coords_f64: Vec<[f64; 2]>,
    backend: B,
    backend_state: B::State,
    _marker: std::marker::PhantomData<S>,
}

impl<S: Scalar> SpatialIntruderRefiner<S, BasicSpatialIntruderBackend> {
    /// Precomputes canonical undirected 1-hop topology and hub-safe 2-hop structures from `graph`.
    pub fn new<W>(graph: &Graph<W>, config: SpatialRefinerConfig) -> CoreResult<Self> {
        Self::new_with_backend(graph, config, BasicSpatialIntruderBackend)
    }
}

impl<S: Scalar, B: SpatialIntruderBackend<S>> SpatialIntruderRefiner<S, B> {
    /// Precomputes canonical undirected 1-hop topology and hub-safe 2-hop structures from `graph`
    /// with an explicit spatial intruder `backend`.
    pub fn new_with_backend<W>(
        graph: &Graph<W>,
        config: SpatialRefinerConfig,
        backend: B,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        let n = graph.num_nodes();
        if u32::try_from(n).is_err() {
            return Err(CoreError::invalid_csr("num_nodes exceeds u32::MAX"));
        }
        let backend_state = backend.init_state(n)?;

        let (adj1, u1, v1) = build_canonical_undirected_1hop(graph)?;
        let deg: Vec<usize> = (0..n).map(|u| adj1.degree(u)).collect();
        let non_hub_thresh = match config.two_hop_strategy {
            TwoHopRefinerStrategy::ExactNonHubCsr {
                non_hub_degree_threshold,
            }
            | TwoHopRefinerStrategy::SampledCapped {
                non_hub_degree_threshold,
                ..
            } => non_hub_degree_threshold.unwrap_or(usize::MAX),
            TwoHopRefinerStrategy::OneHopOnly => 0,
        };

        let k_eff = if n > 1 { config.k_cap.min(n - 1) } else { 0 };
        let trivial_early =
            n <= 2 || u1.is_empty() || config.iterations == 0 || config.sgd_iterations == 0;

        let (adj2, u2_hub, v2_hub, k_arr) = if trivial_early {
            (None, Vec::new(), Vec::new(), vec![0usize; n])
        } else {
            match config.two_hop_strategy {
                TwoHopRefinerStrategy::ExactNonHubCsr { .. } => {
                    let (non_hub_adj2, ks) =
                        build_nonhub_2hop_csr_and_k_arr(&adj1, &deg, non_hub_thresh, k_eff)?;
                    (Some(non_hub_adj2), Vec::new(), Vec::new(), ks)
                }
                TwoHopRefinerStrategy::SampledCapped {
                    max_2hop_per_node, ..
                } => {
                    let (u2_hub, v2_hub) = if config.w_fn > 0.0 || config.w_anchor2 > 0.0 {
                        let hub_pairs =
                            extract_sparse_1hop_2hop_pairs(&adj1, max_2hop_per_node, config.seed)?;
                        let (_, _, u2, v2) = hub_pairs.into_parts();
                        (u2, v2)
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    let ks = compute_capped_2hop_sizes(&adj1, &deg, k_eff);
                    (None, u2_hub, v2_hub, ks)
                }
                TwoHopRefinerStrategy::OneHopOnly => {
                    let ks: Vec<usize> = deg.iter().map(|&d| d.min(k_eff)).collect();
                    (None, Vec::new(), Vec::new(), ks)
                }
            }
        };

        let status = if config.iterations == 0 {
            SolverStatus::Completed
        } else {
            SolverStatus::Initialized
        };

        let stats = SpatialRefinerStats {
            rounds_executed: 0,
            n_anchors_total: 0,
            n_fn_total: 0,
            n_fp_total: 0,
            n_sep_total: 0,
            n_pairs_total: 0,
            initial_scale: 1.0,
            final_scale: 1.0,
            d_floor: 1e-3,
            scale_ratio: 1.0,
            two_hop_strategy: config.two_hop_strategy,
            hinge_fp: config.hinge_fp,
            round_stats: Vec::with_capacity(config.iterations),
        };

        let k_cap_capacity = config.k_cap;
        let current_k_cap = config.k_cap;

        Ok(Self {
            config,
            num_nodes: n,
            u1,
            v1,
            adj1,
            deg,
            non_hub_thresh,
            adj2,
            u2_hub,
            v2_hub,
            k_cap_capacity,
            current_k_cap,
            k_eff_round: k_eff,
            k_arr,
            scale_initialized: false,
            initial_scale: 1.0,
            initial_std: 0.0,
            d_floor: 1e-3,
            round: 0,
            status,
            stats,
            coords_f64: vec![[0.0, 0.0]; n],
            backend,
            backend_state,
            _marker: std::marker::PhantomData,
        })
    }

    /// Returns the refiner configuration.
    #[inline]
    pub fn config(&self) -> &SpatialRefinerConfig {
        &self.config
    }

    /// Returns a reference to the configured spatial intruder backend.
    #[inline]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Returns a mutable reference to the configured spatial intruder backend.
    #[inline]
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Returns the expected number of vertices in [`Layout2d`].
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns cumulative and per-round diagnostic statistics.
    #[inline]
    pub fn stats(&self) -> &SpatialRefinerStats {
        &self.stats
    }

    /// Returns the spatial $k$-NN cap active for the next refinement round.
    #[inline]
    pub fn current_k_cap(&self) -> usize {
        self.current_k_cap
    }

    /// Dynamically updates the spatial $k$-NN cap for subsequent refinement rounds.
    ///
    /// Shrinking or adjusting `k_cap` within the initially allocated capacity is $O(1)$ with
    /// zero heap allocations. Growing beyond initial capacity reallocates buffers on demand.
    pub fn set_k_cap(&mut self, k_cap: usize) -> CoreResult<()> {
        if k_cap == 0 {
            return Err(CoreError::invalid_input("k_cap must be >= 1"));
        }
        let n = self.num_nodes;
        let new_k_eff = if n > 1 { k_cap.min(n - 1) } else { 0 };
        let trivial_early = n <= 2
            || self.u1.is_empty()
            || self.config.iterations == 0
            || self.config.sgd_iterations == 0;
        if k_cap > self.k_cap_capacity && !trivial_early {
            self.k_arr = match self.config.two_hop_strategy {
                TwoHopRefinerStrategy::OneHopOnly => {
                    self.deg.iter().map(|&d| d.min(new_k_eff)).collect()
                }
                TwoHopRefinerStrategy::ExactNonHubCsr { .. }
                | TwoHopRefinerStrategy::SampledCapped { .. } => {
                    compute_capped_2hop_sizes(&self.adj1, &self.deg, new_k_eff)
                }
            };
            self.k_cap_capacity = k_cap;
        }
        self.current_k_cap = k_cap;
        self.k_eff_round = new_k_eff;
        Ok(())
    }

    fn sync_coords_from_layout(&mut self, layout: &Layout2d<S>) {
        let xs = layout.x();
        let ys = layout.y();
        for i in 0..self.num_nodes {
            self.coords_f64[i] = [xs[i].to_f64(), ys[i].to_f64()];
        }
    }

    fn update_final_scale_stats(&mut self) {
        let final_scale = compute_layout_scale(&self.coords_f64, &self.u1, &self.v1);
        let final_std = compute_coords_std(&self.coords_f64);
        self.stats.final_scale = final_scale;
        self.stats.scale_ratio = if self.initial_std > 1e-12 {
            final_std / self.initial_std
        } else {
            1.0
        };
    }
}
