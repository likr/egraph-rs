//! Argument structs, macros, and lifecycle helpers backing `PySgdSolver`.

use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{
    PyBarrierSymmetry, PyOrtmannPivotStrategy, PySgdScheduleKind, PySolverStatus, PyTargetKind,
};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::solver_common::format_optional_usize;

use super::layout_dispatch::{
    DualTargetSolver, SolverAction, check_target_space, execute_target_action,
};
use super::sgd::PySgdSolver;
use super::sgd_baselines::{
    build_ortmann_sparse_stress_from_pivots_solver, build_ortmann_sparse_stress_solver,
};
use super::sgd_core::{
    SgdInner, build_from_pairs, build_from_pairs_with_hinges, build_full, build_omega,
    build_random_pair, build_streaming_negatives,
};
use super::sgd_dispatch::{
    build_from_packed_symmetric, execute_reset_schedule, execute_schedule_window,
};

impl PySgdSolver {
    pub(super) fn from_inner(inner: SgdInner) -> Self {
        Self {
            inner,
            locked_manifold: None,
            barrier_stats: None,
            dog_stats: None,
        }
    }

    pub(super) fn with_stats(
        inner: SgdInner,
        barrier_stats: Option<egraph::layout::SparseBarrierStats>,
        dog_stats: Option<egraph::neighborhood::DogVaradhanStats>,
    ) -> Self {
        Self {
            inner,
            locked_manifold: None,
            barrier_stats,
            dog_stats,
        }
    }
}

pub(super) struct SgdSchedArgs {
    pub target: PyTargetKind,
    pub iterations: StrictUsize,
    pub eps: StrictF64,
    pub schedule: PySgdScheduleKind,
    pub step_scale: StrictF64,
    pub max_mu: Option<StrictF64>,
    pub seed: StrictU64,
    pub dtype: ScalarDtype,
}

pub(super) struct SgdBarrierArgs {
    pub max_2hop_per_node: StrictUsize,
    pub hinge_repulsion: bool,
    pub delta_rel: StrictF64,
    pub barrier_sym: PyBarrierSymmetry,
    pub omega_1: StrictF64,
    pub omega_2: StrictF64,
    pub gamma_non2: StrictF64,
    pub ht_repulsion: bool,
    pub min_ratio: StrictF64,
    pub eps_dist: StrictF64,
    pub neg_per_node: Option<StrictUsize>,
    pub num_pivots: StrictUsize,
    pub core_pivots: bool,
    pub degree_weight_beta: StrictF64,
}

pub(super) struct SgdDogArgs {
    pub degree: StrictUsize,
    pub coarse_degree: StrictUsize,
    pub num_landmarks: StrictUsize,
    pub degree_normalize: bool,
    pub p_exp: StrictF64,
    pub eps_psd: StrictF64,
    pub t_coarse: StrictF64,
    pub t1: StrictF64,
    pub t2: StrictF64,
    pub alpha: StrictF64,
    pub beta_floor: StrictF64,
    pub min_degree: StrictUsize,
    pub jl_dim: StrictUsize,
}

macro_rules! sgd_sched_args {
    ($target:expr, $iterations:expr, $eps:expr, $schedule:expr, $step_scale:expr, $max_mu:expr, $seed:expr, $dtype:expr) => {
        super::sgd_builders::SgdSchedArgs {
            target: $target.unwrap_or(PyTargetKind::Layout2d),
            iterations: $iterations,
            eps: $eps,
            schedule: $schedule.unwrap_or(PySgdScheduleKind::Exponential),
            step_scale: $step_scale,
            max_mu: $max_mu,
            seed: $seed,
            dtype: $dtype.unwrap_or(ScalarDtype::F64),
        }
    };
}

macro_rules! sgd_barrier_args {
    ($m2:expr, $hr:expr, $dr:expr, $bs:expr, $o1:expr, $o2:expr, $gn:expr, $ht:expr, $mr:expr, $ed:expr, $np:expr, $npiv:expr, $cp:expr, $dwb:expr) => {
        super::sgd_builders::SgdBarrierArgs {
            max_2hop_per_node: $m2,
            hinge_repulsion: $hr,
            delta_rel: $dr,
            barrier_sym: $bs.unwrap_or(PyBarrierSymmetry::SymMax),
            omega_1: $o1,
            omega_2: $o2,
            gamma_non2: $gn,
            ht_repulsion: $ht,
            min_ratio: $mr,
            eps_dist: $ed,
            neg_per_node: $np,
            num_pivots: $npiv,
            core_pivots: $cp,
            degree_weight_beta: $dwb,
        }
    };
}

macro_rules! sgd_dog_args {
    ($deg:expr, $cdeg:expr, $nl:expr, $dn:expr, $pe:expr, $ep:expr, $tc:expr, $t1:expr, $t2:expr, $al:expr, $bf:expr, $md:expr, $jd:expr) => {
        super::sgd_builders::SgdDogArgs {
            degree: $deg,
            coarse_degree: $cdeg,
            num_landmarks: $nl,
            degree_normalize: $dn,
            p_exp: $pe,
            eps_psd: $ep,
            t_coarse: $tc,
            t1: $t1,
            t2: $t2,
            alpha: $al,
            beta_floor: $bf,
            min_degree: $md,
            jl_dim: $jd,
        }
    };
}

macro_rules! sgd_call {
    ($fn_name:ident $(, $arg:expr)* $(,)?) => {
        $fn_name($($arg),*)
    };
}

pub(super) fn build_full_py(
    py: Python<'_>,
    graph: &PyGraph,
    s: SgdSchedArgs,
) -> PyResult<PySgdSolver> {
    build_full(
        py,
        graph,
        s.target,
        s.iterations,
        s.eps,
        s.schedule,
        s.step_scale,
        s.max_mu,
        s.seed,
        s.dtype,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_from_pairs_py(
    py: Python<'_>,
    num_nodes: StrictUsize,
    src: &Bound<'_, PyAny>,
    tgt: &Bound<'_, PyAny>,
    dij: &Bound<'_, PyAny>,
    dji: Option<&Bound<'_, PyAny>>,
    wij: Option<&Bound<'_, PyAny>>,
    wji: Option<&Bound<'_, PyAny>>,
    s: SgdSchedArgs,
) -> PyResult<PySgdSolver> {
    build_from_pairs(
        py,
        num_nodes,
        src,
        tgt,
        dij,
        dji,
        wij,
        wji,
        s.target,
        s.iterations,
        s.eps,
        s.schedule,
        s.step_scale,
        s.max_mu,
        s.seed,
        s.dtype,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_from_pairs_with_hinges_py(
    py: Python<'_>,
    num_nodes: StrictUsize,
    spring_src: &Bound<'_, PyAny>,
    spring_tgt: &Bound<'_, PyAny>,
    spring_dij: &Bound<'_, PyAny>,
    spring_dji: Option<&Bound<'_, PyAny>>,
    spring_wij: Option<&Bound<'_, PyAny>>,
    spring_wji: Option<&Bound<'_, PyAny>>,
    hinge_src: &Bound<'_, PyAny>,
    hinge_tgt: &Bound<'_, PyAny>,
    hinge_dij: &Bound<'_, PyAny>,
    hinge_dji: Option<&Bound<'_, PyAny>>,
    hinge_wij: Option<&Bound<'_, PyAny>>,
    hinge_wji: Option<&Bound<'_, PyAny>>,
    s: SgdSchedArgs,
) -> PyResult<PySgdSolver> {
    build_from_pairs_with_hinges(
        py,
        num_nodes,
        spring_src,
        spring_tgt,
        spring_dij,
        spring_dji,
        spring_wij,
        spring_wji,
        hinge_src,
        hinge_tgt,
        hinge_dij,
        hinge_dji,
        hinge_wij,
        hinge_wji,
        s.target,
        s.iterations,
        s.eps,
        s.schedule,
        s.step_scale,
        s.max_mu,
        s.seed,
        s.dtype,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_from_packed_symmetric_py(
    py: Python<'_>,
    num_nodes: StrictUsize,
    src: &Bound<'_, PyAny>,
    tgt: &Bound<'_, PyAny>,
    dists: &Bound<'_, PyAny>,
    weights: &Bound<'_, PyAny>,
    is_hinge: &Bound<'_, PyAny>,
    s: SgdSchedArgs,
) -> PyResult<PySgdSolver> {
    build_from_packed_symmetric(
        py,
        num_nodes,
        src,
        tgt,
        dists,
        weights,
        is_hinge,
        s.target,
        s.iterations,
        s.eps,
        s.schedule,
        s.step_scale,
        s.max_mu,
        s.seed,
        s.dtype,
    )
}

pub(super) fn build_random_pair_py(
    py: Python<'_>,
    graph: &PyGraph,
    pairs_per_node: StrictUsize,
    s: SgdSchedArgs,
) -> PyResult<PySgdSolver> {
    build_random_pair(
        py,
        graph,
        pairs_per_node,
        s.target,
        s.iterations,
        s.eps,
        s.schedule,
        s.step_scale,
        s.max_mu,
        s.seed,
        s.dtype,
    )
}

pub(super) fn build_omega_py(
    py: Python<'_>,
    graph: &PyGraph,
    embedding: &Bound<'_, PyAny>,
    k: StrictUsize,
    min_dist: StrictF64,
    s: SgdSchedArgs,
) -> PyResult<PySgdSolver> {
    build_omega(
        py,
        graph,
        embedding,
        k,
        min_dist,
        s.target,
        s.iterations,
        s.eps,
        s.schedule,
        s.step_scale,
        s.max_mu,
        s.seed,
        s.dtype,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_streaming_negatives_py(
    py: Python<'_>,
    graph: &PyGraph,
    negatives_per_node: StrictUsize,
    target_distance: StrictF64,
    weight: StrictF64,
    hinge_only: bool,
    s: SgdSchedArgs,
) -> PyResult<PySgdSolver> {
    build_streaming_negatives(
        py,
        graph,
        s.target,
        negatives_per_node,
        target_distance,
        weight,
        hinge_only,
        s.iterations,
        s.eps,
        s.schedule,
        s.step_scale,
        s.max_mu,
        s.seed,
        s.dtype,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_ortmann_py(
    py: Python<'_>,
    graph: &PyGraph,
    target: Option<PyTargetKind>,
    num_pivots: StrictUsize,
    pivot_strategy: Option<PyOrtmannPivotStrategy>,
    iterations: StrictUsize,
    eta_max: Option<StrictF64>,
    eta_min: Option<StrictF64>,
    eps: StrictF64,
    seed: StrictU64,
    dtype: Option<ScalarDtype>,
) -> PyResult<PySgdSolver> {
    build_ortmann_sparse_stress_solver(
        py,
        graph,
        target.unwrap_or(PyTargetKind::Layout2d),
        num_pivots,
        pivot_strategy.unwrap_or(PyOrtmannPivotStrategy::KmeansSp),
        iterations,
        eta_max,
        eta_min,
        eps,
        seed,
        dtype.unwrap_or(ScalarDtype::F64),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_ortmann_from_pivots_py(
    py: Python<'_>,
    graph: &PyGraph,
    pivots: &Bound<'_, PyAny>,
    pivot_distances: &Bound<'_, PyAny>,
    target: Option<PyTargetKind>,
    iterations: StrictUsize,
    eta_max: Option<StrictF64>,
    eta_min: Option<StrictF64>,
    eps: StrictF64,
    seed: StrictU64,
    dtype: Option<ScalarDtype>,
) -> PyResult<PySgdSolver> {
    build_ortmann_sparse_stress_from_pivots_solver(
        py,
        graph,
        pivots,
        pivot_distances,
        target.unwrap_or(PyTargetKind::Layout2d),
        iterations,
        eta_max,
        eta_min,
        eps,
        seed,
        dtype.unwrap_or(ScalarDtype::F64),
    )
}

pub(super) fn validate_sgd_target(
    solver: &PySgdSolver,
    py: Python<'_>,
    layout: &Bound<'_, PyAny>,
) -> PyResult<()> {
    check_target_space(&solver.inner, solver.locked_manifold, py, layout)
}

pub(super) fn exec_sgd_action(
    solver: &mut PySgdSolver,
    py: Python<'_>,
    layout: &Bound<'_, PyAny>,
    action: SolverAction,
) -> PyResult<PySolverStatus> {
    execute_target_action(
        &mut solver.inner,
        &mut solver.locked_manifold,
        py,
        layout,
        action,
    )
}

pub(super) fn reset_schedule_py(
    solver: &mut PySgdSolver,
    iterations: StrictUsize,
    eps: StrictF64,
    schedule: Option<PySgdScheduleKind>,
    step_scale: StrictF64,
    max_mu: Option<StrictF64>,
    seed: StrictU64,
) -> PyResult<()> {
    execute_reset_schedule(
        &mut solver.inner,
        iterations,
        eps,
        schedule.unwrap_or(PySgdScheduleKind::Exponential),
        step_scale,
        max_mu,
        seed,
    )
}

pub(super) fn schedule_window_py(
    solver: &mut PySgdSolver,
    py: Python<'_>,
    layout: &Bound<'_, PyAny>,
    start_iter: StrictUsize,
    count: StrictUsize,
) -> PyResult<PySolverStatus> {
    execute_schedule_window(
        &mut solver.inner,
        &mut solver.locked_manifold,
        py,
        layout,
        start_iter,
        count,
    )
}

pub(super) fn repr_sgd_solver(solver: &PySgdSolver) -> String {
    format!(
        "SgdSolver(num_nodes={}, target={}, springs={}, hinges={}, status={}, iteration={}/{}, dtype={})",
        solver.inner.num_nodes(),
        solver.inner.target_kind().repr_str(),
        solver.inner.num_springs(),
        solver.inner.num_hinges(),
        PySolverStatus::from_core(solver.inner.solver_status()).repr_str(),
        solver.inner.solver_iteration(),
        format_optional_usize(solver.inner.solver_total_iterations()),
        solver.inner.dtype().to_py().repr_str()
    )
}
