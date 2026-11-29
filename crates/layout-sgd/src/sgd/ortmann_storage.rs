use egraph_core::{CoreError, CoreResult, EdgeWeight, Graph, Scalar};
use egraph_linalg::{BfsWorkspace, select_maxmin_sp_pivots};

use super::config::{SgdScheduleConfig, SgdScheduleKind};
use super::graph_helpers::{build_positive_canonical_csr, extract_positive_canonical_edges};
use super::ortmann::{select_ortmann_pivots_and_dists, validate_pivots_and_slice_len};
use super::ortmann_build::{
    HopDistance, StoragePairSink, build_ortmann_from_pivots_f64, build_ortmann_from_pivots_hop,
};
use super::pairs::{MAX_PACKED_NODES, PairStorage, validate_graph_weights};
use super::variant_config::{OrtmannPivotStrategy, OrtmannSparseStressConfig};

pub(super) struct OrtmannBuiltStorage<S: Scalar> {
    pub(super) num_nodes: usize,
    pub(super) pairs: PairStorage<S>,
    pub(super) schedule_cfg: SgdScheduleConfig,
}

fn empty_ortmann_storage<S: Scalar>(
    n: usize,
    schedule_cfg: SgdScheduleConfig,
) -> OrtmannBuiltStorage<S> {
    OrtmannBuiltStorage {
        num_nodes: n,
        pairs: PairStorage::Symmetric(Vec::new()),
        schedule_cfg,
    }
}

pub(super) fn build_ortmann_storage<W: EdgeWeight, S: Scalar>(
    graph: &Graph<W>,
    config: &OrtmannSparseStressConfig,
) -> CoreResult<OrtmannBuiltStorage<S>> {
    config.validate()?;
    validate_graph_weights(graph, "SgdSolver::ortmann_sparse_stress")?;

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
        return Ok(empty_ortmann_storage(n, schedule_cfg));
    }

    let (sym_graph, positive_edges) = build_positive_canonical_csr(graph)?;
    if positive_edges.is_empty() {
        return Ok(empty_ortmann_storage(n, schedule_cfg));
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
        let out = build_ortmann_from_pivots_hop::<S, u32, StoragePairSink<S>>(
            n,
            &positive_edges,
            &pivots,
            &piv_dists_u32,
        )?;
        return Ok(OrtmannBuiltStorage {
            num_nodes: n,
            pairs: out.sink.into_storage(),
            schedule_cfg,
        });
    }

    let (pivots, piv_dists) =
        select_ortmann_pivots_and_dists(&sym_graph, target_k, config.pivot_strategy, config.seed)?;
    let out = build_ortmann_from_pivots_f64::<S, StoragePairSink<S>>(
        n,
        &positive_edges,
        &pivots,
        &piv_dists,
    )?;
    Ok(OrtmannBuiltStorage {
        num_nodes: n,
        pairs: out.sink.into_storage(),
        schedule_cfg,
    })
}

pub(super) fn build_ortmann_storage_from_pivots_f64<W: EdgeWeight, S: Scalar>(
    graph: &Graph<W>,
    pivots: &[u32],
    pivot_distances_kn: &[f64],
    config: &OrtmannSparseStressConfig,
) -> CoreResult<OrtmannBuiltStorage<S>> {
    validate_pivots_and_slice_len(
        graph,
        pivots,
        pivot_distances_kn.len(),
        config,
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
        return Ok(empty_ortmann_storage(n, schedule_cfg));
    }
    let out = build_ortmann_from_pivots_f64::<S, StoragePairSink<S>>(
        n,
        &positive_edges,
        pivots,
        pivot_distances_kn,
    )?;
    Ok(OrtmannBuiltStorage {
        num_nodes: n,
        pairs: out.sink.into_storage(),
        schedule_cfg,
    })
}

pub(super) fn build_ortmann_storage_from_pivots_hop<W: EdgeWeight, S: Scalar, D: HopDistance>(
    graph: &Graph<W>,
    pivots: &[u32],
    pivot_distances_kn: &[D],
    config: &OrtmannSparseStressConfig,
    ctx: &'static str,
) -> CoreResult<OrtmannBuiltStorage<S>> {
    validate_pivots_and_slice_len(graph, pivots, pivot_distances_kn.len(), config, ctx)?;
    let n = graph.num_nodes();
    let schedule_cfg = SgdScheduleConfig::new(config.iterations)
        .with_eps(config.eps)
        .with_kind(SgdScheduleKind::Exponential)
        .with_step_scale(1.0);
    let positive_edges = extract_positive_canonical_edges(graph);
    if n <= 1 || positive_edges.is_empty() {
        return Ok(empty_ortmann_storage(n, schedule_cfg));
    }
    let out = build_ortmann_from_pivots_hop::<S, D, StoragePairSink<S>>(
        n,
        &positive_edges,
        pivots,
        pivot_distances_kn,
    )?;
    Ok(OrtmannBuiltStorage {
        num_nodes: n,
        pairs: out.sink.into_storage(),
        schedule_cfg,
    })
}
