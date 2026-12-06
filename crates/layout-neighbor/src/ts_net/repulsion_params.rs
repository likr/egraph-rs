/// Borrowed high-dimensional attraction affinity graph passed inside [`TsNetAttractionParams`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub enum TsNetAttractionGraph<'a> {
    /// Explicit symmetric joint-probability CSR (`indptr`, `indices`, `p_vals`).
    SymmetricWeightedCsr {
        /// CSR row pointer slice (`len == num_nodes + 1`).
        indptr: &'a [u32],
        /// CSR neighbor index slice (`len == nnz`).
        indices: &'a [u32],
        /// CSR symmetric joint probabilities (`len == nnz`).
        p_vals: &'a [f64],
    },
    /// Undirected factorized 1+2-hop row-normalized affinities (`u < v` half-storage).
    UndirectedFactorized12Hop {
        /// Number of vertices in the graph.
        num_nodes: usize,
        /// Canonical 1-hop source vertex slice (`u < v`).
        u1: &'a [u32],
        /// Canonical 1-hop target vertex slice (`u < v`).
        v1: &'a [u32],
        /// Active 2-hop source vertex slice (`u < v`; coarse prefix or full 2-hop).
        u2: &'a [u32],
        /// Active 2-hop target vertex slice (`u < v`; coarse prefix or full 2-hop).
        v2: &'a [u32],
        /// Active 2-hop affinity weight factor $w_2$.
        w2: f64,
        /// Per-node 1-hop scale factor $r_1[u]$ for the active stage.
        row_scale: &'a [f64],
        /// Per-node 2-hop scale factor $r_2[u]$ (with $w_2$ and any `Hop2Budget` folded in).
        row_scale_2hop: &'a [f64],
        /// Optional per-node degree-decay factor (empty when `degree_beta == 0.0`).
        deg_scale: &'a [f64],
    },
}

/// Borrowed attraction graph and stage parameters passed to
/// [`TsNetRepulsion::try_compute_attraction`](super::TsNetRepulsion::try_compute_attraction) and
/// [`TsNetRepulsion::try_compute_attraction_2d_soa`](super::TsNetRepulsion::try_compute_attraction_2d_soa).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TsNetAttractionParams<'a> {
    pub(super) graph: TsNetAttractionGraph<'a>,
    /// Optional per-edge 1-hop slack-tether weights (`len == nnz` when present on CSR graphs).
    pub edge_tether: Option<&'a [f32]>,
    /// Active stage early exaggeration multiplier.
    pub exaggeration: f64,
    /// Kernel-matched attractive multiplier (`gamma` for `GeneralizedCauchy`, `1.0` otherwise).
    pub attr_gamma: f64,
    /// Active stage Pseudo-Huber coercive 1-hop attraction weight (`0.0` disables).
    pub coercive_1hop: f64,
    /// Active stage harmonic / slack-tether linear 1-hop spring weight (`0.0` disables).
    pub spring_1hop: f64,
    /// Active stage slack-tether deadzone radius $r_0 \ge 0$.
    pub spring_deadzone: f64,
}

impl<'a> TsNetAttractionParams<'a> {
    /// Returns the high-dimensional attraction affinity graph representation.
    #[inline]
    pub fn graph(&self) -> TsNetAttractionGraph<'a> {
        self.graph
    }

    /// Returns `(indptr, indices, p_vals)` when backed by
    /// [`TsNetAttractionGraph::SymmetricWeightedCsr`], or `None` for factorized 1+2-hop affinities.
    #[inline]
    pub fn probabilities_csr(&self) -> Option<(&'a [u32], &'a [u32], &'a [f64])> {
        match self.graph {
            TsNetAttractionGraph::SymmetricWeightedCsr {
                indptr,
                indices,
                p_vals,
            } => Some((indptr, indices, p_vals)),
            TsNetAttractionGraph::UndirectedFactorized12Hop { .. } => None,
        }
    }

    /// Returns the optional per-edge 1-hop slack-tether weights.
    #[inline]
    pub fn edge_tether(&self) -> Option<&'a [f32]> {
        self.edge_tether
    }

    /// Returns the active stage early exaggeration multiplier.
    #[inline]
    pub fn exaggeration(&self) -> f64 {
        self.exaggeration
    }

    /// Returns the kernel-matched attractive multiplier.
    #[inline]
    pub fn attr_gamma(&self) -> f64 {
        self.attr_gamma
    }

    /// Returns the active stage Pseudo-Huber coercive 1-hop weight.
    #[inline]
    pub fn coercive_1hop(&self) -> f64 {
        self.coercive_1hop
    }

    /// Returns the active stage linear 1-hop spring weight.
    #[inline]
    pub fn spring_1hop(&self) -> f64 {
        self.spring_1hop
    }

    /// Returns the active stage slack-tether deadzone radius.
    #[inline]
    pub fn spring_deadzone(&self) -> f64 {
        self.spring_deadzone
    }
}

/// Force buffer layout passed inside [`TsNetUpdateParams`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub enum TsNetForceLayout<'a> {
    /// Row-major interleaved force buffers (`len == num_nodes * tangent_dim`).
    Interleaved {
        /// Row-major attractive forces (`len == num_nodes * tangent_dim`).
        attr_forces: &'a [f64],
        /// Row-major KL repulsive forces (`len == num_nodes * tangent_dim`).
        rep_forces: &'a [f64],
        /// Row-major entropy repulsive forces (`len == num_nodes * tangent_dim` when active, else empty).
        ent_forces: &'a [f64],
    },
    /// Planar Structure-of-Arrays 2D force buffers (`len == num_nodes` for active slices).
    Planar2d {
        /// Attractive force $x$-components (`len == num_nodes`).
        attr_x: &'a [f64],
        /// Attractive force $y$-components (`len == num_nodes`).
        attr_y: &'a [f64],
        /// KL repulsive force $x$-components (`len == num_nodes`).
        rep_x: &'a [f64],
        /// KL repulsive force $y$-components (`len == num_nodes`).
        rep_y: &'a [f64],
        /// Entropy repulsive force $x$-components (`len == num_nodes` when active, else empty).
        ent_x: &'a [f64],
        /// Entropy repulsive force $y$-components (`len == num_nodes` when active, else empty).
        ent_y: &'a [f64],
    },
}

/// Borrowed force buffers and integration parameters passed to
/// [`TsNetRepulsion::try_apply_update`](super::TsNetRepulsion::try_apply_update),
/// [`TsNetRepulsion::try_apply_update_with_gains`](super::TsNetRepulsion::try_apply_update_with_gains),
/// and [`TsNetRepulsion::try_apply_update_2d_soa`](super::TsNetRepulsion::try_apply_update_2d_soa).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TsNetUpdateParams<'a> {
    /// Row-major attractive forces (`len == num_nodes * tangent_dim` when [`TsNetForceLayout::Interleaved`], else empty).
    pub attr_forces: &'a [f64],
    /// Row-major KL repulsive forces (`len == num_nodes * tangent_dim` when [`TsNetForceLayout::Interleaved`], else empty).
    pub rep_forces: &'a [f64],
    /// Row-major entropy repulsive forces (`len == num_nodes * tangent_dim` when active and interleaved, else empty).
    pub ent_forces: &'a [f64],
    /// Unified interleaved or planar 2D force layout view.
    pub forces: TsNetForceLayout<'a>,
    /// Optional row-major metric skeleton anchor forces (`len == num_nodes * tangent_dim` when active).
    pub metric_forces: Option<&'a [f64]>,
    /// Precomputed inverse Jacobi factors (`len == num_nodes` when `jacobi_precondition`, else empty).
    pub inv_jacobi: &'a [f64],
    /// Whether per-vertex Jacobi preconditioning is enabled.
    pub jacobi_precondition: bool,
    /// Whether entropy repulsion is active in the current stage.
    pub compute_entropy: bool,
    /// Active stage KL divergence weight.
    pub lambda_kl: f64,
    /// Active stage quadratic centering weight.
    pub lambda_c: f64,
    /// Active stage entropy repulsion weight.
    pub lambda_r: f64,
    /// Active stage persistent metric anchor weight.
    pub lambda_metric: f64,
    /// Effective step learning rate (after stage capping, Stage-1 warmup, and final-stage cosine annealing).
    pub effective_lr: f64,
    /// Effective momentum factor in `[0.0, 1.0)` (resolving any stage override).
    pub momentum: f64,
    /// Whether Jacobs (1988) adaptive learning-rate gains are active.
    pub adaptive_gains: bool,
    /// Optional per-vertex step displacement norm ceiling `||v_i||_2 <= cap`.
    pub max_step_norm: Option<f64>,
}

impl<'a> TsNetUpdateParams<'a> {
    /// Returns the unified force buffer layout (`Interleaved` or `Planar2d`).
    #[inline]
    pub fn forces(&self) -> TsNetForceLayout<'a> {
        self.forces
    }

    /// Returns whether Jacobs (1988) adaptive learning-rate gains are enabled.
    #[inline]
    pub fn adaptive_gains(&self) -> bool {
        self.adaptive_gains
    }
}

/// Zero-copy borrowed planar 2D repulsion force slices returned by
/// [`TsNetRepulsion::try_compute_repulsion_2d_soa`](super::TsNetRepulsion::try_compute_repulsion_2d_soa).
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct TsNetRepulsion2dView<'a> {
    /// KL repulsive force $x$-components (`len == num_nodes`).
    pub rep_x: &'a [f64],
    /// KL repulsive force $y$-components (`len == num_nodes`).
    pub rep_y: &'a [f64],
    /// Entropy repulsive force $x$-components (`len == num_nodes` when `compute_entropy`, else empty).
    pub ent_x: &'a [f64],
    /// Entropy repulsive force $y$-components (`len == num_nodes` when `compute_entropy`, else empty).
    pub ent_y: &'a [f64],
}

impl<'a> TsNetRepulsion2dView<'a> {
    /// Constructs a [`TsNetRepulsion2dView`] from borrowed planar 2D repulsion force slices.
    #[inline]
    pub fn new(rep_x: &'a [f64], rep_y: &'a [f64], ent_x: &'a [f64], ent_y: &'a [f64]) -> Self {
        Self {
            rep_x,
            rep_y,
            ent_x,
            ent_y,
        }
    }

    /// Returns KL repulsive force $x$-components.
    #[inline]
    pub fn rep_x(&self) -> &'a [f64] {
        self.rep_x
    }

    /// Returns KL repulsive force $y$-components.
    #[inline]
    pub fn rep_y(&self) -> &'a [f64] {
        self.rep_y
    }

    /// Returns entropy repulsive force $x$-components.
    #[inline]
    pub fn ent_x(&self) -> &'a [f64] {
        self.ent_x
    }

    /// Returns entropy repulsive force $y$-components.
    #[inline]
    pub fn ent_y(&self) -> &'a [f64] {
        self.ent_y
    }
}
