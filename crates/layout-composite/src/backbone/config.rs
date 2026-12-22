use egraph_core::{CoreError, CoreResult, Graph};

/// Layout backend used by [`BackboneSolver`](super::BackboneSolver) on the extracted backbone graph.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BackboneLayoutMode {
    /// Gansner, Koren, & North (2005) Stress Majorization (Nocaj et al., 2015 default).
    #[default]
    StressMajorization,
    /// Full-APSP Stochastic Gradient Descent (`SgdSolver::full`).
    Sgd,
}

/// Edge scoring policy for [`BackboneConfig`] and [`BackboneSolver`](super::BackboneSolver).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SimmelianBackbonePolicy {
    /// Nocaj et al. (2015) 1-hop prefix-Jaccard on quadrangle-ranked neighborhoods.
    #[default]
    OneHopPrefixJaccard,
    /// Two-hop $C_4$-induced prefix-Jaccard (`M_A U M_B` over quadrangle/triangle witnesses),
    /// remaining non-zero on triangle-free graphs with 4-cycles.
    TwoHopC4InducedJaccard,
    /// Direct normalized quadrangle embeddedness $Q(u, v) = q(u, v) / \sqrt{q(u)\,q(v)}$
    /// (modulated by normalized input edge weights when `use_weights = true`).
    NormalizedQuadCount,
}

/// Configuration for Quadrilateral Simmelian Backbone extraction and layout.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct BackboneConfig {
    /// Fraction of top-ranked edges retained beyond `E_UMST`, in `[0.0, 1.0]` (`default: 0.2`).
    pub retain_ratio: f64,
    /// Layout edge weight scale assigned to `E_UMST` edges, finite `>= 0.0` (`default: 1.0`).
    pub umst_weight_scale: f64,
    /// Layout edge weight scale assigned to non-backbone edges, finite `>= 0.0` (`default: 0.0`,
    /// omitting non-backbone edges as in Nocaj et al. 2015 §3.2).
    pub non_backbone_weight_scale: f64,
    /// When `true` and the input graph carries edge weights, incorporate input edge weights into
    /// Simmelian ranking, UMST priority, and output backbone weights (`default: true`).
    pub use_weights: bool,
    /// Layout optimization backend (`default: BackboneLayoutMode::StressMajorization`).
    pub layout_mode: BackboneLayoutMode,
    /// Maximum layout optimization iterations (`default: 100`).
    pub iterations: usize,
    /// Deterministic RNG seed used when `layout_mode == BackboneLayoutMode::Sgd` (`default: 42`).
    pub seed: u64,
    /// Floating-point tie tolerance used for Simmelian prefix-Jaccard tie groups and UMST buckets
    /// (`>= 0.0`, `default: 1e-12`).
    pub weight_tie_eps: f64,
    /// Edge scoring policy (`default: SimmelianBackbonePolicy::OneHopPrefixJaccard`).
    pub simmelian_policy: SimmelianBackbonePolicy,
}

impl Default for BackboneConfig {
    fn default() -> Self {
        Self {
            retain_ratio: 0.2,
            umst_weight_scale: 1.0,
            non_backbone_weight_scale: 0.0,
            use_weights: true,
            layout_mode: BackboneLayoutMode::StressMajorization,
            iterations: 100,
            seed: 42,
            weight_tie_eps: 1e-12,
            simmelian_policy: SimmelianBackbonePolicy::OneHopPrefixJaccard,
        }
    }
}

impl BackboneConfig {
    /// Creates a new [`BackboneConfig`] initialized with [`Self::default`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the fraction of top-ranked edges retained beyond `E_UMST` in `[0.0, 1.0]`.
    #[inline]
    pub fn with_retain_ratio(mut self, retain_ratio: f64) -> Self {
        self.retain_ratio = retain_ratio;
        self
    }

    /// Sets the layout edge weight scale assigned to `E_UMST` edges.
    #[inline]
    pub fn with_umst_weight_scale(mut self, umst_weight_scale: f64) -> Self {
        self.umst_weight_scale = umst_weight_scale;
        self
    }

    /// Sets the layout edge weight scale assigned to non-backbone edges.
    #[inline]
    pub fn with_non_backbone_weight_scale(mut self, non_backbone_weight_scale: f64) -> Self {
        self.non_backbone_weight_scale = non_backbone_weight_scale;
        self
    }

    /// Sets whether input edge weights are incorporated into Simmelian ranking and UMST priority.
    #[inline]
    pub fn with_use_weights(mut self, use_weights: bool) -> Self {
        self.use_weights = use_weights;
        self
    }

    /// Sets the layout optimization backend.
    #[inline]
    pub fn with_layout_mode(mut self, layout_mode: BackboneLayoutMode) -> Self {
        self.layout_mode = layout_mode;
        self
    }

    /// Sets the maximum layout optimization iterations.
    #[inline]
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Sets the deterministic RNG seed used when `layout_mode == BackboneLayoutMode::Sgd`.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the floating-point tie tolerance `weight_tie_eps >= 0.0`.
    #[inline]
    pub fn with_weight_tie_eps(mut self, weight_tie_eps: f64) -> Self {
        self.weight_tie_eps = weight_tie_eps;
        self
    }

    /// Sets the Simmelian edge scoring policy.
    #[inline]
    pub fn with_simmelian_policy(mut self, simmelian_policy: SimmelianBackbonePolicy) -> Self {
        self.simmelian_policy = simmelian_policy;
        self
    }

    /// Validates all backbone extraction and layout hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.retain_ratio.is_finite() {
            return Err(CoreError::non_finite("BackboneConfig::retain_ratio"));
        }
        if !(0.0..=1.0).contains(&self.retain_ratio) {
            return Err(CoreError::invalid_input(format!(
                "retain_ratio must be in [0.0, 1.0], got {}",
                self.retain_ratio
            )));
        }
        if !self.umst_weight_scale.is_finite() {
            return Err(CoreError::non_finite("BackboneConfig::umst_weight_scale"));
        }
        if self.umst_weight_scale < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "umst_weight_scale must be >= 0.0, got {}",
                self.umst_weight_scale
            )));
        }
        if !self.non_backbone_weight_scale.is_finite() {
            return Err(CoreError::non_finite(
                "BackboneConfig::non_backbone_weight_scale",
            ));
        }
        if self.non_backbone_weight_scale < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "non_backbone_weight_scale must be >= 0.0, got {}",
                self.non_backbone_weight_scale
            )));
        }
        if !self.weight_tie_eps.is_finite() {
            return Err(CoreError::non_finite("BackboneConfig::weight_tie_eps"));
        }
        if self.weight_tie_eps < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "weight_tie_eps must be >= 0.0, got {}",
                self.weight_tie_eps
            )));
        }
        Ok(())
    }
}

/// Output of [`extract_quadrilateral_backbone`](super::extract_quadrilateral_backbone).
///
/// Canonical edge order: `simmelian_weights` and `edge_weights` are indexed identically to the
/// graph's unique undirected simple edges `(u, v)` with `u < v` sorted lexicographically by
/// `(u, v)`. Both `umst_edges` and `backbone_edges` follow the same `(u, v)` (`u < v`) order.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct BackboneResult {
    /// Simmelian prefix-Jaccard weights $w(u, v) \in [0, 1]$ aligned with canonical undirected
    /// simple edges `(u, v)` (`u < v`) sorted lexicographically.
    pub simmelian_weights: Vec<f64>,
    /// Canonical undirected edges `(u, v)` (`u < v`) belonging to the Union of Maximum Spanning Trees.
    pub umst_edges: Vec<(u32, u32)>,
    /// Canonical undirected edges `(u, v)` (`u < v`) in $E_{\text{UMST}} \cup E_{\text{threshold}}$.
    pub backbone_edges: Vec<(u32, u32)>,
    /// Assigned layout edge weights aligned with `simmelian_weights`: `umst_weight_scale` for
    /// `E_UMST` edges, `1.0` for non-UMST backbone edges, and `non_backbone_weight_scale` for
    /// remaining edges.
    pub edge_weights: Vec<f64>,
    /// Undirected CSR representation of the active backbone graph (unweighted when all active
    /// edges have unit weight `1.0`, weighted otherwise; omits zero-weight edges).
    pub backbone_csr: Graph<f64>,
}

impl BackboneResult {
    /// Replaces `simmelian_weights` on this [`BackboneResult`].
    #[inline]
    pub fn with_simmelian_weights(mut self, simmelian_weights: Vec<f64>) -> Self {
        self.simmelian_weights = simmelian_weights;
        self
    }

    /// Replaces `umst_edges` on this [`BackboneResult`].
    #[inline]
    pub fn with_umst_edges(mut self, umst_edges: Vec<(u32, u32)>) -> Self {
        self.umst_edges = umst_edges;
        self
    }

    /// Replaces `backbone_edges` on this [`BackboneResult`].
    #[inline]
    pub fn with_backbone_edges(mut self, backbone_edges: Vec<(u32, u32)>) -> Self {
        self.backbone_edges = backbone_edges;
        self
    }

    /// Replaces `edge_weights` on this [`BackboneResult`].
    #[inline]
    pub fn with_edge_weights(mut self, edge_weights: Vec<f64>) -> Self {
        self.edge_weights = edge_weights;
        self
    }

    /// Replaces `backbone_csr` on this [`BackboneResult`].
    #[inline]
    pub fn with_backbone_csr(mut self, backbone_csr: Graph<f64>) -> Self {
        self.backbone_csr = backbone_csr;
        self
    }
}
