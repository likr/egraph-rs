//! Unified pluggable 1-hop weighting ([`OneHopWeightingMode`]), 2-hop structural scoring
//! ([`TwoHopScoringMode`]), and row-normalized 1+2-hop configuration ([`RowNormalized12HopConfig`]).

use egraph_core::{CoreError, CoreResult};

use crate::knn::{ExactFirstProbePolicy, TwoHopEarlyStopPolicy, TwoHopSamplingMode};

use super::bridge_comp::BridgeCompConfig;
use super::hop_budget::{Hop2Budget, TwoHopWeightingMode};

/// Weighting rule applied to 1-hop edges prior to joint 1+2-hop row normalization.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum OneHopWeightingMode {
    /// Uniform 1-hop edge priority (default).
    #[default]
    Uniform,
    /// Symmetric endpoint degree attenuation `((1 + deg(i)) * (1 + deg(j)))^(-0.5 * exp)`.
    EndpointSymNorm {
        /// Non-negative symmetric endpoint degree exponent (`>= 0.0`).
        exp: f64,
    },
}

impl OneHopWeightingMode {
    /// Validates mode parameters fail-fast.
    pub fn validate(self) -> CoreResult<()> {
        match self {
            Self::Uniform => Ok(()),
            Self::EndpointSymNorm { exp } => {
                if !exp.is_finite() {
                    return Err(CoreError::non_finite(
                        "OneHopWeightingMode::EndpointSymNorm::exp",
                    ));
                }
                if exp < 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "OneHopWeightingMode::EndpointSymNorm exp must be >= 0.0, got {exp}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Structural candidate scoring mode used during scored 1+2-hop neighborhood extraction.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TwoHopScoringMode {
    /// Unnormalized intermediate-degree sum `sum_m 1 / max(ln(1 + deg(m)), 1)` (default).
    #[default]
    UnnormalizedLogDegree,
    /// Symmetric endpoint-normalized Adamic-Adar score:
    /// `sum_m (1 / ln(max(deg(m), 2))) / sqrt(deg(u) * deg(v))`.
    AdamicAdar,
    /// Hub-subsampling-safe Jaccard similarity in `[0.0, 1.0]`:
    /// `c_uv / max(deg(u) + deg(v) - c_uv, c_uv, 1)`.
    Jaccard,
}

/// Pluggable configuration for row-normalized 1+2-hop neighborhood affinity construction.
///
/// Unifies factorized `RN-tsNET` affinities (`TwoStepRandomWalk` / `DegreeOrderedHubSuppressed`,
/// `TwoHopWeightingMode`, `Hop2Budget`, coarse-to-fine 2-hop partitioning) and scored `ConformalEVR`
/// affinities (`OneHopWeightingMode`, `TwoHopScoringMode`, `use_2hop_path_scores`, `deg_decay`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RowNormalized12HopConfig {
    /// Relative 2-hop weight $w_2 \ge 0.0$ (`default: 0.5`).
    pub w2: f64,
    /// Optional per-vertex 2-hop neighbor cap (`Some(256)` by default; `None` = exact uncapped).
    pub max_2hop_per_node: Option<usize>,
    /// Optional coarse-stage per-vertex 2-hop cap for factorized coarse-to-fine schedules (`None`).
    pub coarse_max_2hop_per_node: Option<usize>,
    /// 2-hop pair sampling strategy for factorized extraction (`TwoStepRandomWalk`).
    pub sampling_mode: TwoHopSamplingMode,
    /// Exact-first probe budget policy for `TwoStepRandomWalk` (`Unbounded`).
    pub exact_first_probe_policy: ExactFirstProbePolicy,
    /// Optional distribution-free early-stopping policy for `TwoStepRandomWalk` (`None`).
    pub two_hop_early_stop_policy: TwoHopEarlyStopPolicy,
    /// 2-hop pair weighting rule (`Uniform` = zero-allocation uniform weights; default).
    pub twohop_weighting: TwoHopWeightingMode,
    /// Optional explicit upper bound on intermediate bridge vertex degree (`None` = unbounded).
    pub max_bridge_degree: Option<usize>,
    /// Symmetric endpoint degree-decay exponent `(max(deg_1(u), 1) * max(deg_1(v), 1))^-beta` (`0.0`).
    pub degree_beta: f64,
    /// Asymmetric target-endpoint degree-decay exponent `(1 + deg(j))^-deg_decay` for scored
    /// row normalization (`0.0`).
    pub deg_decay: f64,
    /// Per-vertex 2-hop conditional mass budget (`Uncapped`, `Capped { alpha }`, or `Pure { alpha }`).
    pub hop2_budget: Hop2Budget,
    /// 1-hop edge weighting rule prior to row normalization (`Uniform`).
    pub onehop_weighting: OneHopWeightingMode,
    /// 2-hop candidate structural scoring mode (`UnnormalizedLogDegree`).
    pub twohop_scoring: TwoHopScoringMode,
    /// Whether to multiply each 2-hop weight by `score / max_row_score` (`false`).
    pub use_2hop_path_scores: bool,
    /// Maximum 1-hop neighbors walked per source vertex in scored extraction (`128`).
    pub max_1hop_walk: usize,
    /// Intermediate hub degree threshold above which scored extraction strided-samples (`256`).
    pub max_mid_degree: usize,
    /// Deterministic strided sample count for intermediate hubs in scored extraction (`64`).
    pub mid_hub_sample: usize,
    /// Optional escape-number-gated Tarjan bridge affinity compensation (`None` by default).
    pub bridge_comp: Option<BridgeCompConfig>,
    /// Deterministic explicit PRNG seed (`42`).
    pub seed: u64,
}

impl Default for RowNormalized12HopConfig {
    fn default() -> Self {
        Self {
            w2: 0.5,
            max_2hop_per_node: Some(256),
            coarse_max_2hop_per_node: None,
            sampling_mode: TwoHopSamplingMode::TwoStepRandomWalk,
            exact_first_probe_policy: ExactFirstProbePolicy::Unbounded,
            two_hop_early_stop_policy: TwoHopEarlyStopPolicy::None,
            twohop_weighting: TwoHopWeightingMode::Uniform,
            max_bridge_degree: None,
            degree_beta: 0.0,
            deg_decay: 0.0,
            hop2_budget: Hop2Budget::Uncapped,
            onehop_weighting: OneHopWeightingMode::Uniform,
            twohop_scoring: TwoHopScoringMode::UnnormalizedLogDegree,
            use_2hop_path_scores: false,
            max_1hop_walk: 128,
            max_mid_degree: 256,
            mid_hub_sample: 64,
            bridge_comp: None,
            seed: 42,
        }
    }
}

impl RowNormalized12HopConfig {
    /// Creates a new [`RowNormalized12HopConfig`] initialized with canonical `RN-tsNET` defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Preset matching the `cand4` balanced scored configuration (`k2=16`, `w2=0.35`, `AdamicAdar`,
    /// `use_2hop_path_scores=true`, `OneHopWeightingMode::Uniform`, `deg_decay=0.0`).
    pub fn adamic_adar_scored() -> Self {
        Self {
            w2: 0.35,
            max_2hop_per_node: Some(16),
            twohop_scoring: TwoHopScoringMode::AdamicAdar,
            use_2hop_path_scores: true,
            ..Self::default()
        }
    }

    /// Sets `w2`.
    pub fn with_w2(mut self, w2: f64) -> Self {
        self.w2 = w2;
        self
    }

    /// Sets `max_2hop_per_node`.
    pub fn with_max_2hop_per_node(mut self, cap: Option<usize>) -> Self {
        self.max_2hop_per_node = cap;
        self
    }

    /// Sets `coarse_max_2hop_per_node`.
    pub fn with_coarse_max_2hop_per_node(mut self, cap: Option<usize>) -> Self {
        self.coarse_max_2hop_per_node = cap;
        self
    }

    /// Sets `sampling_mode`.
    pub fn with_sampling_mode(mut self, mode: TwoHopSamplingMode) -> Self {
        self.sampling_mode = mode;
        self
    }

    /// Returns `exact_first_probe_policy`.
    #[inline]
    pub fn exact_first_probe_policy(&self) -> ExactFirstProbePolicy {
        self.exact_first_probe_policy
    }

    /// Sets [`ExactFirstProbePolicy`].
    pub fn with_exact_first_probe_policy(mut self, policy: ExactFirstProbePolicy) -> Self {
        self.exact_first_probe_policy = policy;
        self
    }

    /// Returns `two_hop_early_stop_policy`.
    #[inline]
    pub fn two_hop_early_stop_policy(&self) -> TwoHopEarlyStopPolicy {
        self.two_hop_early_stop_policy
    }

    /// Sets [`TwoHopEarlyStopPolicy`].
    pub fn with_two_hop_early_stop_policy(mut self, policy: TwoHopEarlyStopPolicy) -> Self {
        self.two_hop_early_stop_policy = policy;
        self
    }

    /// Sets [`TwoHopWeightingMode`].
    pub fn with_twohop_weighting(mut self, mode: TwoHopWeightingMode) -> Self {
        self.twohop_weighting = mode;
        self
    }

    /// Sets `max_bridge_degree`.
    pub fn with_max_bridge_degree(mut self, cap: Option<usize>) -> Self {
        self.max_bridge_degree = cap;
        self
    }

    /// Sets symmetric `degree_beta`.
    pub fn with_degree_beta(mut self, degree_beta: f64) -> Self {
        self.degree_beta = degree_beta;
        self
    }

    /// Sets target-endpoint `deg_decay`.
    pub fn with_deg_decay(mut self, deg_decay: f64) -> Self {
        self.deg_decay = deg_decay;
        self
    }

    /// Sets [`Hop2Budget`].
    pub fn with_hop2_budget(mut self, hop2_budget: Hop2Budget) -> Self {
        self.hop2_budget = hop2_budget;
        self
    }

    /// Sets [`OneHopWeightingMode`].
    pub fn with_onehop_weighting(mut self, mode: OneHopWeightingMode) -> Self {
        self.onehop_weighting = mode;
        self
    }

    /// Sets [`TwoHopScoringMode`].
    pub fn with_twohop_scoring(mut self, mode: TwoHopScoringMode) -> Self {
        self.twohop_scoring = mode;
        self
    }

    /// Sets `use_2hop_path_scores`.
    pub fn with_use_2hop_path_scores(mut self, enable: bool) -> Self {
        self.use_2hop_path_scores = enable;
        self
    }

    /// Sets `max_1hop_walk`.
    pub fn with_max_1hop_walk(mut self, limit: usize) -> Self {
        self.max_1hop_walk = limit;
        self
    }

    /// Sets `max_mid_degree`.
    pub fn with_max_mid_degree(mut self, limit: usize) -> Self {
        self.max_mid_degree = limit;
        self
    }

    /// Sets `mid_hub_sample`.
    pub fn with_mid_hub_sample(mut self, count: usize) -> Self {
        self.mid_hub_sample = count;
        self
    }

    /// Returns `bridge_comp`.
    #[inline]
    pub fn bridge_comp(&self) -> Option<BridgeCompConfig> {
        self.bridge_comp
    }

    /// Sets optional [`BridgeCompConfig`].
    pub fn with_bridge_comp(mut self, bridge_comp: Option<BridgeCompConfig>) -> Self {
        self.bridge_comp = bridge_comp;
        self
    }

    /// Sets deterministic `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Returns `true` when this configuration can be represented losslessly as factorized
    /// undirected half-storage ([`super::RowNormalized12HopAffinities`]).
    #[inline]
    pub fn is_factorizable(&self) -> bool {
        self.deg_decay == 0.0
            && self.onehop_weighting == OneHopWeightingMode::Uniform
            && self.twohop_scoring == TwoHopScoringMode::UnnormalizedLogDegree
            && !self.use_2hop_path_scores
    }

    /// Validates all configuration parameters fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.w2.is_finite() {
            return Err(CoreError::non_finite("RowNormalized12HopConfig::w2"));
        }
        if self.w2 < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "w2 must be >= 0.0, got {}",
                self.w2
            )));
        }
        if !self.degree_beta.is_finite() {
            return Err(CoreError::non_finite(
                "RowNormalized12HopConfig::degree_beta",
            ));
        }
        if self.degree_beta < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "degree_beta must be >= 0.0, got {}",
                self.degree_beta
            )));
        }
        if !self.deg_decay.is_finite() {
            return Err(CoreError::non_finite("RowNormalized12HopConfig::deg_decay"));
        }
        if self.deg_decay < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "deg_decay must be >= 0.0, got {}",
                self.deg_decay
            )));
        }
        if self.max_1hop_walk == 0 {
            return Err(CoreError::invalid_input("max_1hop_walk must be >= 1"));
        }
        if self.mid_hub_sample == 0 {
            return Err(CoreError::invalid_input("mid_hub_sample must be >= 1"));
        }
        self.sampling_mode.validate()?;
        if self.twohop_weighting == TwoHopWeightingMode::EmpiricalRandomWalk
            && self.sampling_mode != TwoHopSamplingMode::TwoStepRandomWalk
            && self.max_2hop_per_node.is_some()
        {
            return Err(CoreError::invalid_input(
                "TwoHopWeightingMode::EmpiricalRandomWalk requires TwoHopSamplingMode::TwoStepRandomWalk when max_2hop_per_node is Some(...)",
            ));
        }
        self.exact_first_probe_policy.validate()?;
        self.two_hop_early_stop_policy.validate()?;
        if self.sampling_mode != TwoHopSamplingMode::TwoStepRandomWalk
            && self.max_2hop_per_node.is_some()
        {
            if self.sampling_mode == TwoHopSamplingMode::DegreeOrderedHubSuppressed
                && self.exact_first_probe_policy != ExactFirstProbePolicy::Unbounded
            {
                return Err(CoreError::invalid_input(
                    "ExactFirstProbePolicy requires TwoHopSamplingMode::TwoStepRandomWalk or BlockStratifiedScan when max_2hop_per_node is Some(...)",
                ));
            }
            if self.two_hop_early_stop_policy != TwoHopEarlyStopPolicy::None {
                return Err(CoreError::invalid_input(
                    "TwoHopEarlyStopPolicy requires TwoHopSamplingMode::TwoStepRandomWalk when max_2hop_per_node is Some(...)",
                ));
            }
        }
        self.hop2_budget.validate()?;
        self.onehop_weighting.validate()?;
        if let Some(ref bc) = self.bridge_comp {
            bc.validate()?;
        }
        Ok(())
    }
}
