use egraph_core::{CoreError, CoreResult};

/// Explicit strategy for 2-hop topological neighborhood handling inside
/// [`SpatialIntruderRefiner`](super::SpatialIntruderRefiner).
///
/// Selecting a strategy fixes the exact 2-hop representation with zero silent runtime switching.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TwoHopRefinerStrategy {
    /// Materializes the exact non-hub 2-hop CSR excluding bridge vertices whose degree strictly
    /// exceeds `non_hub_degree_threshold` (`None` = no bridge degree exclusion).
    ExactNonHubCsr {
        /// Optional upper bound on intermediate bridge vertex degree (`None` = unbounded).
        non_hub_degree_threshold: Option<usize>,
    },
    /// Avoids materializing a full 2-hop CSR; checks 2-hop membership on demand against
    /// non-hub common neighbors (up to `non_hub_degree_threshold`) and samples up to
    /// `max_2hop_per_node` 2-hop pairs per vertex when `w_fn > 0` or `w_anchor2 > 0`.
    SampledCapped {
        /// Per-vertex cap on sampled 2-hop pairs (`>= 1`).
        max_2hop_per_node: usize,
        /// Optional upper bound on intermediate bridge vertex degree (`None` = unbounded).
        non_hub_degree_threshold: Option<usize>,
    },
    /// Treats only 1-hop edges as topological neighbors (disables 2-hop extraction and masking).
    OneHopOnly,
}

impl Default for TwoHopRefinerStrategy {
    fn default() -> Self {
        Self::ExactNonHubCsr {
            non_hub_degree_threshold: Some(64),
        }
    }
}

impl TwoHopRefinerStrategy {
    /// Validates strategy parameters fail-fast.
    pub fn validate(self) -> CoreResult<()> {
        if let Self::SampledCapped {
            max_2hop_per_node, ..
        } = self
            && max_2hop_per_node == 0
        {
            return Err(CoreError::invalid_input(
                "TwoHopRefinerStrategy::SampledCapped::max_2hop_per_node must be >= 1",
            ));
        }
        Ok(())
    }
}

/// Hyperparameters for [`SpatialIntruderRefiner`](super::SpatialIntruderRefiner).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialRefinerConfig {
    /// Maximum number of outer active-set refinement iterations (`default: 4`).
    pub iterations: usize,
    /// Per-node spatial $k$-NN cap (`default: 32`).
    pub k_cap: usize,
    /// Repulsive hinge target multiplier relative to local empirical $k_u$-NN radius (`default: 1.2`).
    pub margin_scale: f64,
    /// Tier 1 (1-hop anchor) spring weight multiplier (`default: 1.0`).
    pub w_anchor: f64,
    /// Tier 1/2 (2-hop anchor) spring weight multiplier (`default: 0.0`).
    pub w_anchor2: f64,
    /// Tier 2 (2-hop / elongated 1-hop false negative) spring weight multiplier (`default: 0.0`).
    pub w_fn: f64,
    /// Tier 3 (>2-hop spatial intruder false positive) weight multiplier (`default: 0.2`).
    pub w_fp: f64,
    /// Target shrinkage factor applied to active false negatives (`default: 0.88`).
    pub fn_shrink: f64,
    /// Multiplicative step-scale decay per outer round (`default: 0.75`).
    pub round_decay: f64,
    /// Per-round multiplicative decay applied to `k_cap` after each active round (`default: 1.0`).
    pub k_cap_decay: f64,
    /// Minimum lower bound for decayed `k_cap` (`default: 1`).
    pub k_cap_min: usize,
    /// Inner `SgdSolver` iterations executed per active round (`default: 20`).
    pub sgd_iterations: usize,
    /// Exponential scheduler minimum learning rate ratio (`default: 0.05`).
    pub eps: f64,
    /// Whether Tier 3 FPs use one-sided hinge repulsion instead of two-sided springs (`default: true`).
    pub hinge_fp: bool,
    /// Opt-in minimum separation threshold as a fraction of `initial_scale` (`default: 0.0`, disabled).
    pub min_sep_ratio: f64,
    /// Opt-in short-range separation hinge weight multiplier (`default: 0.0`, disabled).
    pub w_sep: f64,
    /// Explicit deterministic seed for jittering and SGD shuffling (`default: 42`).
    pub seed: u64,
    /// Maximum conditioned pair weight ratio passed to `SgdPairBuffer::condition_weights` (`>= 1.0`, `default: 8100.0`).
    pub max_weight_ratio: f64,
    /// Explicit 2-hop neighborhood strategy (`default: TwoHopRefinerStrategy::ExactNonHubCsr { non_hub_degree_threshold: Some(64) }`).
    pub two_hop_strategy: TwoHopRefinerStrategy,
}

impl Default for SpatialRefinerConfig {
    fn default() -> Self {
        Self {
            iterations: 4,
            k_cap: 32,
            margin_scale: 1.2,
            w_anchor: 1.0,
            w_anchor2: 0.0,
            w_fn: 0.0,
            w_fp: 0.2,
            fn_shrink: 0.88,
            round_decay: 0.75,
            k_cap_decay: 1.0,
            k_cap_min: 1,
            sgd_iterations: 20,
            eps: 0.05,
            hinge_fp: true,
            min_sep_ratio: 0.0,
            w_sep: 0.0,
            seed: 42,
            max_weight_ratio: 8100.0,
            two_hop_strategy: TwoHopRefinerStrategy::default(),
        }
    }
}

impl SpatialRefinerConfig {
    /// Creates a new [`SpatialRefinerConfig`] initialized to [`Self::default`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the maximum number of outer active-set refinement `iterations`.
    #[inline]
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Sets the per-node spatial $k$-NN cap `k_cap`.
    #[inline]
    pub fn with_k_cap(mut self, k_cap: usize) -> Self {
        self.k_cap = k_cap;
        self
    }

    /// Sets the repulsive hinge target multiplier `margin_scale`.
    #[inline]
    pub fn with_margin_scale(mut self, margin_scale: f64) -> Self {
        self.margin_scale = margin_scale;
        self
    }

    /// Sets the Tier 1 (1-hop anchor) spring weight multiplier `w_anchor`.
    #[inline]
    pub fn with_w_anchor(mut self, w_anchor: f64) -> Self {
        self.w_anchor = w_anchor;
        self
    }

    /// Sets the Tier 1/2 (2-hop anchor) spring weight multiplier `w_anchor2`.
    #[inline]
    pub fn with_w_anchor2(mut self, w_anchor2: f64) -> Self {
        self.w_anchor2 = w_anchor2;
        self
    }

    /// Sets the Tier 2 (false negative) spring weight multiplier `w_fn`.
    #[inline]
    pub fn with_w_fn(mut self, w_fn: f64) -> Self {
        self.w_fn = w_fn;
        self
    }

    /// Sets the Tier 3 (>2-hop spatial false positive) weight multiplier `w_fp`.
    #[inline]
    pub fn with_w_fp(mut self, w_fp: f64) -> Self {
        self.w_fp = w_fp;
        self
    }

    /// Sets the target shrinkage factor `fn_shrink` applied to active false negatives.
    #[inline]
    pub fn with_fn_shrink(mut self, fn_shrink: f64) -> Self {
        self.fn_shrink = fn_shrink;
        self
    }

    /// Sets the multiplicative step-scale decay `round_decay` per outer round.
    #[inline]
    pub fn with_round_decay(mut self, round_decay: f64) -> Self {
        self.round_decay = round_decay;
        self
    }

    /// Sets the per-round multiplicative decay `k_cap_decay` applied to `k_cap`.
    #[inline]
    pub fn with_k_cap_decay(mut self, k_cap_decay: f64) -> Self {
        self.k_cap_decay = k_cap_decay;
        self
    }

    /// Sets the minimum lower bound `k_cap_min` for decayed `k_cap`.
    #[inline]
    pub fn with_k_cap_min(mut self, k_cap_min: usize) -> Self {
        self.k_cap_min = k_cap_min;
        self
    }

    /// Sets the inner `SgdSolver` iterations `sgd_iterations` per active round.
    #[inline]
    pub fn with_sgd_iterations(mut self, sgd_iterations: usize) -> Self {
        self.sgd_iterations = sgd_iterations;
        self
    }

    /// Sets the exponential scheduler minimum learning rate ratio `eps`.
    #[inline]
    pub fn with_eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Sets whether Tier 3 FPs use one-sided hinge repulsion (`hinge_fp`).
    #[inline]
    pub fn with_hinge_fp(mut self, hinge_fp: bool) -> Self {
        self.hinge_fp = hinge_fp;
        self
    }

    /// Sets the opt-in minimum separation threshold `min_sep_ratio`.
    #[inline]
    pub fn with_min_sep_ratio(mut self, min_sep_ratio: f64) -> Self {
        self.min_sep_ratio = min_sep_ratio;
        self
    }

    /// Sets the opt-in short-range separation hinge weight multiplier `w_sep`.
    #[inline]
    pub fn with_w_sep(mut self, w_sep: f64) -> Self {
        self.w_sep = w_sep;
        self
    }

    /// Sets the explicit deterministic PRNG `seed`.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the maximum conditioned pair weight ratio `max_weight_ratio >= 1.0`.
    #[inline]
    pub fn with_max_weight_ratio(mut self, max_weight_ratio: f64) -> Self {
        self.max_weight_ratio = max_weight_ratio;
        self
    }

    /// Sets the explicit 2-hop neighborhood strategy `two_hop_strategy`.
    #[inline]
    pub fn with_two_hop_strategy(mut self, two_hop_strategy: TwoHopRefinerStrategy) -> Self {
        self.two_hop_strategy = two_hop_strategy;
        self
    }

    /// Validates all refinement hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.k_cap == 0 {
            return Err(CoreError::invalid_input("k_cap must be >= 1"));
        }
        if !self.margin_scale.is_finite() {
            return Err(CoreError::non_finite("SpatialRefinerConfig::margin_scale"));
        }
        if self.margin_scale <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "margin_scale must be > 0.0, got {}",
                self.margin_scale
            )));
        }
        for (name, ctx, val) in [
            ("w_anchor", "SpatialRefinerConfig::w_anchor", self.w_anchor),
            (
                "w_anchor2",
                "SpatialRefinerConfig::w_anchor2",
                self.w_anchor2,
            ),
            ("w_fn", "SpatialRefinerConfig::w_fn", self.w_fn),
            ("w_fp", "SpatialRefinerConfig::w_fp", self.w_fp),
            (
                "min_sep_ratio",
                "SpatialRefinerConfig::min_sep_ratio",
                self.min_sep_ratio,
            ),
            ("w_sep", "SpatialRefinerConfig::w_sep", self.w_sep),
        ] {
            if !val.is_finite() {
                return Err(CoreError::non_finite(ctx));
            }
            if val < 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "{name} must be >= 0.0, got {val}"
                )));
            }
        }
        for (name, ctx, val) in [
            (
                "fn_shrink",
                "SpatialRefinerConfig::fn_shrink",
                self.fn_shrink,
            ),
            (
                "round_decay",
                "SpatialRefinerConfig::round_decay",
                self.round_decay,
            ),
            (
                "k_cap_decay",
                "SpatialRefinerConfig::k_cap_decay",
                self.k_cap_decay,
            ),
        ] {
            if !val.is_finite() {
                return Err(CoreError::non_finite(ctx));
            }
            if val <= 0.0 || val > 1.0 {
                return Err(CoreError::invalid_input(format!(
                    "{name} must be in (0.0, 1.0], got {val}"
                )));
            }
        }
        if self.k_cap_min == 0 {
            return Err(CoreError::invalid_input("k_cap_min must be >= 1"));
        }
        if !self.eps.is_finite() {
            return Err(CoreError::non_finite("SpatialRefinerConfig::eps"));
        }
        if self.eps <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "eps must be > 0.0, got {}",
                self.eps
            )));
        }
        if !self.max_weight_ratio.is_finite() {
            return Err(CoreError::non_finite(
                "SpatialRefinerConfig::max_weight_ratio",
            ));
        }
        if self.max_weight_ratio < 1.0 {
            return Err(CoreError::invalid_input(format!(
                "max_weight_ratio must be >= 1.0, got {}",
                self.max_weight_ratio
            )));
        }
        self.two_hop_strategy.validate()?;
        Ok(())
    }
}
