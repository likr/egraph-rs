use super::config::TwoHopRefinerStrategy;

/// Per-round diagnostic counters emitted by [`SpatialIntruderRefiner`](super::SpatialIntruderRefiner).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SpatialRefinerRoundStats {
    /// 1-indexed refinement round number.
    pub round: usize,
    /// Number of active Tier 1 1-hop anchor pairs.
    pub n_anchors: usize,
    /// Number of active Tier 2 false-negative pairs (including missing 1-hop boosts).
    pub n_fn: usize,
    /// Number of active Tier 3 spatial false-positive intruder pairs.
    pub n_fp: usize,
    /// Number of active short-range separation hinge pairs.
    pub n_sep: usize,
    /// Total active pairs supplied to the inner `SgdSolver`.
    pub n_pairs_total: usize,
    /// `true` when zero active intruders/stragglers were found and SGD was skipped.
    pub skipped: bool,
}

impl SpatialRefinerRoundStats {
    /// Constructs a [`SpatialRefinerRoundStats`] record for an executed or skipped round.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn new(
        round: usize,
        n_anchors: usize,
        n_fn: usize,
        n_fp: usize,
        n_sep: usize,
        n_pairs_total: usize,
        skipped: bool,
    ) -> Self {
        Self {
            round,
            n_anchors,
            n_fn,
            n_fp,
            n_sep,
            n_pairs_total,
            skipped,
        }
    }

    /// Constructs a [`SpatialRefinerRoundStats`] record for an early-stopped skipped round.
    #[inline]
    pub fn skipped(round: usize) -> Self {
        Self {
            round,
            skipped: true,
            ..Self::default()
        }
    }
}

/// Cumulative diagnostic summary across rounds of [`SpatialIntruderRefiner`](super::SpatialIntruderRefiner).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpatialRefinerStats {
    /// Number of active SGD refinement rounds executed.
    pub rounds_executed: usize,
    /// Cumulative number of active Tier 1/2 anchor pairs across rounds.
    pub n_anchors_total: usize,
    /// Cumulative number of active Tier 2 false-negative pairs across rounds.
    pub n_fn_total: usize,
    /// Cumulative number of active Tier 3 spatial false-positive intruder pairs across rounds.
    pub n_fp_total: usize,
    /// Cumulative number of active short-range separation hinge pairs across rounds.
    pub n_sep_total: usize,
    /// Cumulative total active pairs supplied to inner `SgdSolver` instances across rounds.
    pub n_pairs_total: usize,
    /// Initial layout scale (median 1-hop edge length, or coordinate std fallback).
    pub initial_scale: f64,
    /// Final layout scale after executed refinement rounds.
    pub final_scale: f64,
    /// Minimum positive target distance floor derived from `initial_scale`.
    pub d_floor: f64,
    /// Ratio of final coordinate standard deviation to initial coordinate standard deviation.
    pub scale_ratio: f64,
    /// Explicit 2-hop strategy configured on the refiner.
    pub two_hop_strategy: TwoHopRefinerStrategy,
    /// Whether Tier 3 FPs were configured as one-sided hinges.
    pub hinge_fp: bool,
    /// Per-round diagnostic records in execution order.
    pub round_stats: Vec<SpatialRefinerRoundStats>,
}
