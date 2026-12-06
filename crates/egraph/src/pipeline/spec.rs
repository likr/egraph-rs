//! Declarative pluggable pipeline specifications and inspectable topology-regime recipes.

use egraph_core::{CoreError, CoreResult};
use egraph_layout_constraints::TwinDeclutterConfig;
use egraph_layout_multilevel::CoarseBackboneConfig;
use egraph_layout_neighbor::{
    LinearFft, MetricAnchorWeighting, TsNetBackend2d, TsNetConfig, l_tsnet_knn_params,
};
use egraph_layout_refine::{ScreenedPoissonRefinerConfig, SpatialRefinerConfig};
use egraph_linalg_mds::{HdeConfig, KorenSpectralConfig, LayoutNormalization, PivotMdsConfig};
use egraph_neighborhood::{
    ChebyshevDogReweightConfig, Hop2Budget, RowNormalized12HopConfig, RowNormalized123HopConfig,
};

/// Explicit initial 2D layout generation stage.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum InitialLayoutStage {
    /// Deterministic uniform random initialization in `[-scale, scale]^2`.
    Random {
        /// Explicit deterministic PRNG seed.
        seed: u64,
        /// Coordinate half-range (`> 0.0`).
        scale: f64,
    },
    /// PivotMDS initialization with optional degree-penalty edge reweighting (`exponent > 0.0`).
    PivotMds {
        /// PivotMDS configuration.
        config: PivotMdsConfig,
        /// Non-negative degree-penalty edge-reweighting exponent (`0.0` leaves edges unweighted).
        degree_penalty_exponent: f64,
    },
    /// High-Dimensional Embedding (`HDE`) initialization.
    Hde {
        /// HDE configuration.
        config: HdeConfig,
    },
    /// Koren spectral eigenvector initialization.
    KorenSpectral {
        /// Koren spectral configuration.
        config: KorenSpectralConfig,
    },
    /// Multilevel Louvain area-reserved coarse backbone initialization.
    CoarseBackbone {
        /// Coarse backbone configuration.
        config: CoarseBackboneConfig,
    },
}

impl Default for InitialLayoutStage {
    fn default() -> Self {
        Self::PivotMds {
            config: PivotMdsConfig::default(),
            degree_penalty_exponent: 0.0,
        }
    }
}

impl InitialLayoutStage {
    /// Validates stage configuration fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        match self {
            Self::Random { scale, .. } => {
                if !scale.is_finite() {
                    return Err(CoreError::non_finite("InitialLayoutStage::Random::scale"));
                }
                if *scale <= 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "InitialLayoutStage::Random scale must be > 0.0, got {scale}"
                    )));
                }
                Ok(())
            }
            Self::PivotMds {
                config,
                degree_penalty_exponent,
            } => {
                config.validate()?;
                if !degree_penalty_exponent.is_finite() {
                    return Err(CoreError::non_finite(
                        "InitialLayoutStage::PivotMds::degree_penalty_exponent",
                    ));
                }
                if *degree_penalty_exponent < 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "degree_penalty_exponent must be >= 0.0, got {degree_penalty_exponent}"
                    )));
                }
                Ok(())
            }
            Self::Hde { config } => {
                if config.dimensions == 0 {
                    return Err(CoreError::invalid_input(
                        "HdeConfig dimensions must be >= 1",
                    ));
                }
                if !config.tol.is_finite() || config.tol <= 0.0 {
                    return Err(CoreError::invalid_input("HdeConfig tol must be > 0.0"));
                }
                Ok(())
            }
            Self::KorenSpectral { config } => {
                if !config.tol.is_finite() || config.tol <= 0.0 {
                    return Err(CoreError::invalid_input(
                        "KorenSpectralConfig tol must be > 0.0",
                    ));
                }
                if config.max_iters == 0 {
                    return Err(CoreError::invalid_input(
                        "KorenSpectralConfig max_iters must be >= 1",
                    ));
                }
                Ok(())
            }
            Self::CoarseBackbone { config } => config.validate(),
        }
    }
}

/// Explicit graph-affinity construction stage for `TsNetSolver`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum AffinityStage {
    /// Direct row-normalized 1+2-hop affinities with explicit weighting, scoring, sampling, and
    /// [`Hop2Budget`] policy.
    RowNormalized12Hop {
        /// Explicit 1+2-hop affinity configuration.
        config: RowNormalized12HopConfig,
    },
    /// Row-normalized 1+2+3-hop affinities (materialized CSR).
    RowNormalized123Hop {
        /// Explicit 1+2+3-hop affinity configuration.
        config: RowNormalized123HopConfig,
    },
    /// Pure 1+2-hop exact neighborhood k-NN with node-wise adaptive perplexity.
    Pure2HopPerplexity,
    /// Partial-BFS $k$-NN with explicit `k >= 1` and uniform perplexity `> 0.0` (used by `L-tsNET`).
    PartialBfsPerplexity {
        /// Explicit neighborhood size `k >= 1`.
        k: usize,
        /// Explicit positive uniform perplexity `> 0.0`.
        uniform_perplexity: f64,
    },
}

impl Default for AffinityStage {
    fn default() -> Self {
        Self::RowNormalized12Hop {
            config: RowNormalized12HopConfig::default(),
        }
    }
}

impl AffinityStage {
    /// Validates stage configuration fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        match self {
            Self::RowNormalized12Hop { config } => config.validate(),
            Self::RowNormalized123Hop { config } => config.validate(),
            Self::Pure2HopPerplexity => Ok(()),
            Self::PartialBfsPerplexity {
                k,
                uniform_perplexity,
            } => {
                if *k == 0 {
                    return Err(CoreError::invalid_input(
                        "AffinityStage::PartialBfsPerplexity k must be >= 1",
                    ));
                }
                if !uniform_perplexity.is_finite() {
                    return Err(CoreError::non_finite(
                        "AffinityStage::PartialBfsPerplexity::uniform_perplexity",
                    ));
                }
                if *uniform_perplexity <= 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "uniform_perplexity must be > 0.0, got {uniform_perplexity}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Optional persistent metric-skeleton anchor stage attached to `TsNetSolver`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum MetricAnchorStage {
    /// MaxMin shortest-path hop-distance pivots + optional 1-hop edge-tether weights.
    HopPivots {
        /// Number of MaxMin BFS pivots to select (`>= 1`).
        num_pivots: usize,
        /// Number of active anchor pivots (`1..=num_pivots`).
        num_anchor_pivots: usize,
        /// Pairwise weight schedule applied to pivot hop distances.
        weighting: MetricAnchorWeighting,
        /// Positive minimum distance clamp (`> 0.0`).
        min_dist_clamp: f64,
        /// Explicit deterministic pivot selection seed.
        seed: u64,
        /// Degree exponent for 1-hop tether weights (`>= 0.0`; `0.0` gives uniform `1.0` on 1-hop edges).
        edge_tether_degree_exp: f64,
    },
}

impl MetricAnchorStage {
    /// Validates stage configuration fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        match self {
            Self::HopPivots {
                num_pivots,
                num_anchor_pivots,
                min_dist_clamp,
                edge_tether_degree_exp,
                ..
            } => {
                if *num_pivots == 0 {
                    return Err(CoreError::invalid_input(
                        "MetricAnchorStage::HopPivots num_pivots must be >= 1",
                    ));
                }
                if *num_anchor_pivots == 0 || *num_anchor_pivots > *num_pivots {
                    return Err(CoreError::invalid_input(format!(
                        "num_anchor_pivots must be in 1..={num_pivots}, got {num_anchor_pivots}"
                    )));
                }
                if !min_dist_clamp.is_finite() {
                    return Err(CoreError::non_finite(
                        "MetricAnchorStage::HopPivots::min_dist_clamp",
                    ));
                }
                if *min_dist_clamp <= 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "min_dist_clamp must be > 0.0, got {min_dist_clamp}"
                    )));
                }
                if !edge_tether_degree_exp.is_finite() {
                    return Err(CoreError::non_finite(
                        "MetricAnchorStage::HopPivots::edge_tether_degree_exp",
                    ));
                }
                if *edge_tether_degree_exp < 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "edge_tether_degree_exp must be >= 0.0, got {edge_tether_degree_exp}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Explicit post-layout refinement / decluttering / normalization stage.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum PostTransformStage {
    /// Explicit coordinate normalization transform.
    Normalize(LayoutNormalization),
    /// 2D spatial intruder refiner (`SpatialIntruderRefiner`).
    SpatialIntruderRefine(SpatialRefinerConfig),
    /// Exact-duplicate / near-twin Vogel spiral declutterer (`TwinDeclutterer`).
    TwinDeclutter(TwinDeclutterConfig),
    /// Screened-Poisson density-field refiner (`ScreenedPoissonRefiner`).
    ScreenedPoissonRefine(ScreenedPoissonRefinerConfig),
}

impl PostTransformStage {
    /// Validates post-transform configuration fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        match self {
            Self::Normalize(norm) => norm.validate(),
            Self::SpatialIntruderRefine(cfg) => cfg.validate(),
            Self::TwinDeclutter(cfg) => cfg.validate(),
            Self::ScreenedPoissonRefine(cfg) => cfg.validate(),
        }
    }
}

/// Complete, declarative, zero-fallback pluggable 2D `tsNET` pipeline specification.
///
/// All stage choices and hyperparameters are plain public fields that applications and tuners can
/// freely inspect, serialize/override, and recombine for each graph topology.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TsNetPipelineSpec {
    /// Initial layout generation stage.
    pub init: InitialLayoutStage,
    /// Initial layout normalization applied immediately after `init`.
    pub init_norm: LayoutNormalization,
    /// Graph-to-affinity stage.
    pub affinity: AffinityStage,
    /// Optional Chebyshev DoG spectral affinity reweighting applied on materialized CSR affinities.
    pub dog_reweight: Option<ChebyshevDogReweightConfig>,
    /// Optional persistent metric-skeleton anchor + 1-hop tether stage.
    pub metric_anchor: Option<MetricAnchorStage>,
    /// Explicit `tsNET` iterative solver configuration.
    pub solver: TsNetConfig,
    /// Explicit 2D repulsion backend (`Exact`, `BarnesHut`, `FitFft`, or `LinearFft`).
    pub backend: TsNetBackend2d,
    /// Ordered post-layout transforms applied after the iterative solver finishes.
    pub post_transforms: Vec<PostTransformStage>,
}

impl TsNetPipelineSpec {
    /// Creates a baseline `RN-tsNET` pipeline spec for `num_nodes` vertices:
    /// PivotMDS -> RobustQuantile(0.95, 1.0) -> RowNormalized12Hop(w2=0.5, max_2hop=256) ->
    /// `TsNetConfig::rn_tsnet(num_nodes)` on `LinearFft`.
    pub fn rn_tsnet(num_nodes: usize) -> Self {
        Self {
            init: InitialLayoutStage::default(),
            init_norm: LayoutNormalization::RobustQuantile {
                quantile: 0.95,
                target_std: 1.0,
            },
            affinity: AffinityStage::RowNormalized12Hop {
                config: RowNormalized12HopConfig::new()
                    .with_w2(0.5)
                    .with_max_2hop_per_node(Some(256)),
            },
            dog_reweight: None,
            metric_anchor: None,
            solver: TsNetConfig::rn_tsnet(num_nodes),
            backend: TsNetBackend2d::LinearFft(LinearFft::new()),
            post_transforms: Vec::new(),
        }
    }

    /// Creates a fast coarse-to-fine `RN-tsNET` pipeline spec for `num_nodes` vertices.
    pub fn rn_tsnet_fast(num_nodes: usize) -> Self {
        Self::rn_tsnet(num_nodes).with_solver(TsNetConfig::rn_tsnet_fast(num_nodes))
    }

    /// Creates a balanced (`NP1`/`NP2`/`dRNG`) `RN-tsNET` pipeline spec (`c12_cap_a075_b060_s075`)
    /// for `num_nodes` vertices: 4 stages `(250, 250, 425, 75)`, `w2 = 0.50`, base
    /// `Hop2Budget::Capped { alpha: 0.75 }` tightening to `Hop2Budget::Capped { alpha: 0.60 }` in
    /// Stage 3.
    pub fn rn_tsnet_balanced(num_nodes: usize) -> Self {
        Self::rn_tsnet(num_nodes)
            .with_affinity(AffinityStage::RowNormalized12Hop {
                config: RowNormalized12HopConfig::new()
                    .with_w2(0.5)
                    .with_max_2hop_per_node(Some(256))
                    .with_hop2_budget(Hop2Budget::Capped { alpha: 0.75 }),
            })
            .with_solver(TsNetConfig::rn_tsnet_balanced(num_nodes))
    }

    /// Creates a `dRNG`-oriented `RN-tsNET` pipeline spec (`c1_cap_a050`) for `num_nodes` vertices:
    /// 3 canonical stages `(250, 250, 500)` with `w2 = 0.50` and `Hop2Budget::Capped { alpha: 0.50 }`.
    pub fn rn_tsnet_drng(num_nodes: usize) -> Self {
        Self::rn_tsnet(num_nodes)
            .with_affinity(AffinityStage::RowNormalized12Hop {
                config: RowNormalized12HopConfig::new()
                    .with_w2(0.5)
                    .with_max_2hop_per_node(Some(256))
                    .with_hop2_budget(Hop2Budget::Capped { alpha: 0.50 }),
            })
            .with_solver(TsNetConfig::rn_tsnet_drng(num_nodes))
    }

    /// Creates a 1-hop `graph t-SNE` ($w_2 = 0$) pipeline spec for `num_nodes` vertices.
    pub fn graph_tsne(num_nodes: usize) -> Self {
        Self::rn_tsnet(num_nodes)
            .with_affinity(AffinityStage::RowNormalized12Hop {
                config: RowNormalized12HopConfig::new()
                    .with_w2(0.0)
                    .with_max_2hop_per_node(Some(0)),
            })
            .with_solver(TsNetConfig::graph_tsne(num_nodes))
    }

    /// Creates an explicit `L-tsNET` pipeline spec for `num_nodes` vertices with explicit
    /// `(k, uniform_perplexity)` pre-populated from [`l_tsnet_knn_params`].
    pub fn l_tsnet(num_nodes: usize) -> CoreResult<Self> {
        let (k, uniform_perplexity) = if num_nodes <= 1 {
            (1, 1.0)
        } else {
            l_tsnet_knn_params(num_nodes)?
        };
        Ok(Self {
            init: InitialLayoutStage::default(),
            init_norm: LayoutNormalization::RobustQuantile {
                quantile: 0.95,
                target_std: 1.0,
            },
            affinity: AffinityStage::PartialBfsPerplexity {
                k,
                uniform_perplexity,
            },
            dog_reweight: None,
            metric_anchor: None,
            solver: TsNetConfig::l_tsnet(),
            backend: TsNetBackend2d::LinearFft(LinearFft::new()),
            post_transforms: Vec::new(),
        })
    }

    /// Creates a conformal $\gamma$-Cauchy + persistent metric-anchor pipeline spec for `num_nodes`
    /// vertices.
    pub fn conformal_gamma(
        num_nodes: usize,
        gamma: f64,
        coercive_1hop: f64,
        lambda_metric: f64,
    ) -> Self {
        Self::rn_tsnet(num_nodes)
            .with_metric_anchor(Some(MetricAnchorStage::HopPivots {
                num_pivots: 32,
                num_anchor_pivots: 16,
                weighting: MetricAnchorWeighting::BalancedInvD2,
                min_dist_clamp: 0.05,
                seed: 42,
                edge_tether_degree_exp: 0.0,
            }))
            .with_solver(TsNetConfig::conformal_gamma_preset(
                num_nodes,
                gamma,
                coercive_1hop,
                lambda_metric,
            ))
    }

    /// Sets the initial layout generation stage.
    pub fn with_init(mut self, init: InitialLayoutStage) -> Self {
        self.init = init;
        self
    }

    /// Sets the initial layout normalization stage.
    pub fn with_init_norm(mut self, init_norm: LayoutNormalization) -> Self {
        self.init_norm = init_norm;
        self
    }

    /// Sets the graph-affinity construction stage.
    pub fn with_affinity(mut self, affinity: AffinityStage) -> Self {
        self.affinity = affinity;
        self
    }

    /// Sets the optional Chebyshev DoG spectral affinity reweighting stage.
    pub fn with_dog_reweight(mut self, dog_reweight: Option<ChebyshevDogReweightConfig>) -> Self {
        self.dog_reweight = dog_reweight;
        self
    }

    /// Sets the optional persistent metric-anchor stage.
    pub fn with_metric_anchor(mut self, metric_anchor: Option<MetricAnchorStage>) -> Self {
        self.metric_anchor = metric_anchor;
        self
    }

    /// Sets the iterative `tsNET` solver configuration.
    pub fn with_solver(mut self, solver: TsNetConfig) -> Self {
        self.solver = solver;
        self
    }

    /// Sets the explicit 2D repulsion backend.
    pub fn with_backend(mut self, backend: TsNetBackend2d) -> Self {
        self.backend = backend;
        self
    }

    /// Replaces the ordered list of post-layout transforms.
    pub fn with_post_transforms(mut self, post_transforms: Vec<PostTransformStage>) -> Self {
        self.post_transforms = post_transforms;
        self
    }

    /// Appends a single post-layout transform stage.
    pub fn push_post_transform(mut self, stage: PostTransformStage) -> Self {
        self.post_transforms.push(stage);
        self
    }

    /// Validates every stage of the specification fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        self.init.validate()?;
        self.init_norm.validate()?;
        self.affinity.validate()?;
        if let Some(ref dog) = self.dog_reweight {
            dog.validate()?;
        }
        if let Some(ref anchor) = self.metric_anchor {
            anchor.validate()?;
        }
        self.solver.validate()?;
        self.backend.validate()?;
        for post in &self.post_transforms {
            post.validate()?;
        }
        Ok(())
    }
}
