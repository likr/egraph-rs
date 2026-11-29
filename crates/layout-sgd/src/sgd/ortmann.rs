use egraph_core::{CoreError, CoreResult, EdgeWeight, Graph, Scalar, VisitStamp};
use egraph_linalg::{BfsWorkspace, select_maxmin_sp_pivots};

use super::config::{SgdScheduleConfig, SgdScheduleKind};
use super::graph_helpers::{
    build_positive_canonical_csr, compute_mssp_dists, extract_positive_canonical_edges,
};
use super::ortmann_build::{
    HopDistance, ProblemPairSink, build_ortmann_from_pivots_f64, build_ortmann_from_pivots_hop,
};
use super::ortmann_pivots::{
    select_kmeans_sp_pivots, select_maxmin_random_sp_pivots, select_weighted_maxmin_sp_pivots,
};
use super::pair_buffer::SgdPairRecord;
use super::pairs::{
    DirectedPairAccumulator, MAX_PACKED_NODES, PairStorage, validate_graph_weights,
    validate_pair_endpoints,
};
use super::variant_config::{OrtmannPivotStrategy, OrtmannSparseStressConfig};

pub(super) fn select_ortmann_pivots_and_dists(
    graph: &Graph<f64>,
    target_k: usize,
    strategy: OrtmannPivotStrategy,
    seed: u64,
) -> CoreResult<(Vec<u32>, Vec<f64>)> {
    match strategy {
        OrtmannPivotStrategy::MaxMinSp => {
            let pivots = if graph.is_weighted() {
                select_weighted_maxmin_sp_pivots(graph, target_k, seed, 2)?
            } else {
                select_maxmin_sp_pivots(graph, target_k, seed, 2)?
            };
            let piv_dists = compute_mssp_dists(graph, &pivots)?;
            Ok((pivots, piv_dists))
        }
        OrtmannPivotStrategy::MaxMinRandomSp => {
            select_maxmin_random_sp_pivots(graph, target_k, seed)
        }
        OrtmannPivotStrategy::KMeansSp => select_kmeans_sp_pivots(graph, target_k, seed),
    }
}

/// Decoupled Problem IR for Ortmann et al. (2016) Sparse Stress SGD.
///
/// Separates read-only pivot-to-non-pivot pairs (`one_sided`, with `w_uv == 0`) from symmetric or
/// mutually weighted `two_sided` pairs (1-hop edges and merged non-edge pivot-pivot pairs).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct OrtmannSparseProblem<S: Scalar = f64> {
    /// Expected number of vertices in the layout.
    pub num_nodes: usize,
    /// Selected shortest-path pivot vertex indices.
    pub pivots: Vec<u32>,
    /// One-sided pivot-to-non-pivot spring pairs (`u` in `pivots`, `v` non-pivot, `w_uv == 0`).
    pub one_sided: Vec<SgdPairRecord<S>>,
    /// Two-sided spring pairs (canonical 1-hop edges and merged non-edge pivot-pivot pairs `u < v`).
    pub two_sided: Vec<SgdPairRecord<S>>,
    /// Minimum positive stored weight across `one_sided` and `two_sided` (`0.0` if empty).
    pub w_min: f64,
    /// Maximum positive stored weight across `one_sided` and `two_sided` (`0.0` if empty).
    pub w_max: f64,
    /// Derived SGD learning rate schedule configuration.
    pub schedule_cfg: SgdScheduleConfig,
}

pub(super) fn validate_pivots_and_slice_len<W: EdgeWeight>(
    graph: &Graph<W>,
    pivots: &[u32],
    dist_len: usize,
    config: &OrtmannSparseStressConfig,
    ctx: &'static str,
) -> CoreResult<()> {
    config.validate()?;
    validate_graph_weights(graph, ctx)?;

    let n = graph.num_nodes();
    if n > MAX_PACKED_NODES {
        return Err(CoreError::invalid_input(format!(
            "num_nodes ({n}) exceeds packed u32 index limit {MAX_PACKED_NODES}"
        )));
    }

    let mut seen = VisitStamp::new(n);
    for &p in pivots {
        let pi = p as usize;
        if pi >= n {
            return Err(CoreError::index_out_of_bounds(pi, n, ctx));
        }
        if !seen.visit(pi) {
            return Err(CoreError::invalid_input(format!(
                "{ctx}: duplicate pivot vertex {p}"
            )));
        }
    }

    let expected_len = pivots
        .len()
        .checked_mul(n)
        .ok_or_else(|| CoreError::invalid_input(format!("{ctx} distance buffer overflow")))?;
    if dist_len != expected_len {
        return Err(CoreError::dimension_mismatch(expected_len, dist_len, ctx));
    }
    Ok(())
}

impl<S: Scalar> OrtmannSparseProblem<S> {
    fn from_pivots_hop_impl<W: EdgeWeight, D: HopDistance>(
        graph: &Graph<W>,
        pivots: &[u32],
        pivot_distances_kn: &[D],
        config: OrtmannSparseStressConfig,
        ctx: &'static str,
    ) -> CoreResult<Self> {
        validate_pivots_and_slice_len(graph, pivots, pivot_distances_kn.len(), &config, ctx)?;
        let n = graph.num_nodes();
        let schedule_cfg = SgdScheduleConfig::new(config.iterations)
            .with_eps(config.eps)
            .with_kind(SgdScheduleKind::Exponential)
            .with_step_scale(1.0);
        let positive_edges = extract_positive_canonical_edges(graph);
        if n <= 1 || positive_edges.is_empty() {
            return Ok(Self {
                num_nodes: n,
                pivots: pivots.to_vec(),
                one_sided: Vec::new(),
                two_sided: Vec::new(),
                w_min: 0.0,
                w_max: 0.0,
                schedule_cfg,
            });
        }
        let out = build_ortmann_from_pivots_hop::<S, D, ProblemPairSink<S>>(
            n,
            &positive_edges,
            pivots,
            pivot_distances_kn,
        )?;
        Ok(Self {
            num_nodes: n,
            pivots: pivots.to_vec(),
            one_sided: out.sink.one_sided,
            two_sided: out.sink.two_sided,
            w_min: out.w_min,
            w_max: out.w_max,
            schedule_cfg,
        })
    }

    /// Builds a decoupled [`OrtmannSparseProblem`] from preselected `pivots` and a precomputed
    /// row-major `(pivots.len(), num_nodes)` pivot-to-all-nodes distance slice
    /// (`pivot_distances_kn[k * num_nodes + j]`).
    ///
    /// Validates unique in-bounds `pivots`, exact slice length `pivots.len() * num_nodes`, and
    /// non-NaN non-negative distances (`+f64::INFINITY` denotes unreachable pairs).
    pub fn from_pivots<W: EdgeWeight>(
        graph: &Graph<W>,
        pivots: &[u32],
        pivot_distances_kn: &[f64],
        config: OrtmannSparseStressConfig,
    ) -> CoreResult<Self> {
        validate_pivots_and_slice_len(
            graph,
            pivots,
            pivot_distances_kn.len(),
            &config,
            "OrtmannSparseProblem::from_pivots",
        )?;
        for &d in pivot_distances_kn {
            if d.is_nan() {
                return Err(CoreError::non_finite(
                    "OrtmannSparseProblem::from_pivots::pivot_distances_kn",
                ));
            }
            if d < 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "OrtmannSparseProblem::from_pivots: pivot distances must be >= 0.0 (or +inf), got {d}"
                )));
            }
        }

        let n = graph.num_nodes();
        let schedule_cfg = SgdScheduleConfig::new(config.iterations)
            .with_eps(config.eps)
            .with_kind(SgdScheduleKind::Exponential)
            .with_step_scale(1.0);
        let positive_edges = extract_positive_canonical_edges(graph);
        if n <= 1 || positive_edges.is_empty() {
            return Ok(Self {
                num_nodes: n,
                pivots: pivots.to_vec(),
                one_sided: Vec::new(),
                two_sided: Vec::new(),
                w_min: 0.0,
                w_max: 0.0,
                schedule_cfg,
            });
        }

        let out = build_ortmann_from_pivots_f64::<S, ProblemPairSink<S>>(
            n,
            &positive_edges,
            pivots,
            pivot_distances_kn,
        )?;
        Ok(Self {
            num_nodes: n,
            pivots: pivots.to_vec(),
            one_sided: out.sink.one_sided,
            two_sided: out.sink.two_sided,
            w_min: out.w_min,
            w_max: out.w_max,
            schedule_cfg,
        })
    }

    /// Builds a decoupled [`OrtmannSparseProblem`] from preselected `pivots` and a precomputed
    /// pivot-major `(pivots.len(), num_nodes)` `u32` hop-distance slice (`u32::MAX` denotes
    /// unreachable pairs), avoiding `f64` table expansion from CPU/GPU MS-BFS outputs.
    pub fn from_pivots_u32<W: EdgeWeight>(
        graph: &Graph<W>,
        pivots: &[u32],
        pivot_distances_kn: &[u32],
        config: OrtmannSparseStressConfig,
    ) -> CoreResult<Self> {
        Self::from_pivots_hop_impl(
            graph,
            pivots,
            pivot_distances_kn,
            config,
            "OrtmannSparseProblem::from_pivots_u32",
        )
    }

    /// Builds a decoupled [`OrtmannSparseProblem`] from preselected `pivots` and a precomputed
    /// pivot-major `(pivots.len(), num_nodes)` `u16` hop-distance slice (`u16::MAX` denotes
    /// unreachable pairs).
    pub fn from_pivots_u16<W: EdgeWeight>(
        graph: &Graph<W>,
        pivots: &[u32],
        pivot_distances_kn: &[u16],
        config: OrtmannSparseStressConfig,
    ) -> CoreResult<Self> {
        Self::from_pivots_hop_impl(
            graph,
            pivots,
            pivot_distances_kn,
            config,
            "OrtmannSparseProblem::from_pivots_u16",
        )
    }

    /// Builds a decoupled [`OrtmannSparseProblem`] from preselected `pivots` and a precomputed
    /// pivot-major `(pivots.len(), num_nodes)` `u8` hop-distance slice (`u8::MAX` denotes
    /// unreachable pairs).
    pub fn from_pivots_u8<W: EdgeWeight>(
        graph: &Graph<W>,
        pivots: &[u32],
        pivot_distances_kn: &[u8],
        config: OrtmannSparseStressConfig,
    ) -> CoreResult<Self> {
        Self::from_pivots_hop_impl(
            graph,
            pivots,
            pivot_distances_kn,
            config,
            "OrtmannSparseProblem::from_pivots_u8",
        )
    }
}

/// Builds the decoupled [`OrtmannSparseProblem`] Problem IR for Ortmann et al. (2016) Sparse Stress.
///
/// Separates read-only pivot-to-non-pivot pairs (`one_sided`) from 1-hop edges and merged
/// non-edge pivot-pivot pairs (`two_sided`), preserving 1-hop edge precedence and Voronoi region
/// weights $w'_{ip} = |\{j \in R(p) : 2 d_{jp} \le d_{ip}\}| / d_{ip}^2$.
pub fn build_ortmann_sparse_problem<W: EdgeWeight, S: Scalar>(
    graph: &Graph<W>,
    config: OrtmannSparseStressConfig,
) -> CoreResult<OrtmannSparseProblem<S>> {
    config.validate()?;
    validate_graph_weights(graph, "build_ortmann_sparse_problem")?;

    let n = graph.num_nodes();
    if n > MAX_PACKED_NODES {
        return Err(CoreError::invalid_input(format!(
            "num_nodes ({n}) exceeds packed u32 index limit {MAX_PACKED_NODES}"
        )));
    }

    let schedule_cfg = SgdScheduleConfig::new(config.iterations)
        .with_eps(config.eps)
        .with_kind(SgdScheduleKind::Exponential)
        .with_step_scale(1.0);
    if n <= 1 {
        return Ok(OrtmannSparseProblem {
            num_nodes: n,
            pivots: Vec::new(),
            one_sided: Vec::new(),
            two_sided: Vec::new(),
            w_min: 0.0,
            w_max: 0.0,
            schedule_cfg,
        });
    }

    let (sym_graph, positive_edges) = build_positive_canonical_csr(graph)?;
    if positive_edges.is_empty() {
        return Ok(OrtmannSparseProblem {
            num_nodes: n,
            pivots: Vec::new(),
            one_sided: Vec::new(),
            two_sided: Vec::new(),
            w_min: 0.0,
            w_max: 0.0,
            schedule_cfg,
        });
    }

    let target_k = config.num_pivots.min(n);
    if !sym_graph.is_weighted() && config.pivot_strategy == OrtmannPivotStrategy::MaxMinSp {
        let pivots = select_maxmin_sp_pivots(&sym_graph, target_k, config.seed, 2)?;
        let h = pivots.len();
        let mut piv_dists_u32 = vec![u32::MAX; h * n];
        let mut bfs = BfsWorkspace::new(n);
        for (k, &p) in pivots.iter().enumerate() {
            bfs.bfs_from_u32(
                &sym_graph,
                p as usize,
                &mut piv_dists_u32[k * n..(k + 1) * n],
            )?;
        }
        let out = build_ortmann_from_pivots_hop::<S, u32, ProblemPairSink<S>>(
            n,
            &positive_edges,
            &pivots,
            &piv_dists_u32,
        )?;
        return Ok(OrtmannSparseProblem {
            num_nodes: n,
            pivots,
            one_sided: out.sink.one_sided,
            two_sided: out.sink.two_sided,
            w_min: out.w_min,
            w_max: out.w_max,
            schedule_cfg,
        });
    }

    let (pivots, piv_dists) =
        select_ortmann_pivots_and_dists(&sym_graph, target_k, config.pivot_strategy, config.seed)?;
    let out = build_ortmann_from_pivots_f64::<S, ProblemPairSink<S>>(
        n,
        &positive_edges,
        &pivots,
        &piv_dists,
    )?;
    Ok(OrtmannSparseProblem {
        num_nodes: n,
        pivots,
        one_sided: out.sink.one_sided,
        two_sided: out.sink.two_sided,
        w_min: out.w_min,
        w_max: out.w_max,
        schedule_cfg,
    })
}

pub(super) fn ortmann_problem_into_storage<S: Scalar>(
    problem: &OrtmannSparseProblem<S>,
) -> CoreResult<PairStorage<S>> {
    if problem.num_nodes > MAX_PACKED_NODES {
        return Err(CoreError::invalid_input(format!(
            "num_nodes ({}) exceeds packed u32 index limit {MAX_PACKED_NODES}",
            problem.num_nodes
        )));
    }
    let mut acc = DirectedPairAccumulator::<S>::with_capacity(
        problem.two_sided.len() + problem.one_sided.len(),
    );
    for (idx, rec) in problem
        .two_sided
        .iter()
        .chain(problem.one_sided.iter())
        .enumerate()
    {
        validate_pair_endpoints(
            rec.u as usize,
            rec.v as usize,
            problem.num_nodes,
            idx,
            "ortmann_problem_into_storage",
        )?;
        acc.push_s(rec.u, rec.v, rec.d_uv, rec.d_vu, rec.w_uv, rec.w_vu)?;
    }
    Ok(acc.into_storage())
}
