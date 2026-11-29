//! Internal `ForceAtlas2Inner` dispatch and builder helpers for `ForceAtlas2Solver`.

use egraph::core::{
    CoreError, CoreResult, IterativeSolver, Layout2d, Layout3d, LayoutNd, SolverStatus,
};
use egraph::layout::force::Exact as ForceExact;
use egraph::layout::{ForceAtlas2Config, ForceAtlas2Solver, ForceBackend};
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyForceBackend, PyTargetKind};
use crate::errors::core_error_to_py;
use crate::ffi_convert::ScalarDtype;

use super::force_classic::{ResolvedForceBackend, resolve_force_backend};
use super::layout_dispatch::{DualTargetSolver, TargetLayout};

pub(super) enum ForceAtlas2Inner {
    L2F64(ForceAtlas2Solver<Layout2d<f64>, ForceBackend>),
    L2F32(ForceAtlas2Solver<Layout2d<f32>, ForceBackend>),
    L3F64(ForceAtlas2Solver<Layout3d<f64>, ForceBackend>),
    L3F32(ForceAtlas2Solver<Layout3d<f32>, ForceBackend>),
    NdF64(ForceAtlas2Solver<LayoutNd<f64>, ForceExact>),
    NdF32(ForceAtlas2Solver<LayoutNd<f32>, ForceExact>),
}

impl DualTargetSolver for ForceAtlas2Inner {
    fn target_kind(&self) -> PyTargetKind {
        match self {
            Self::L2F64(_) | Self::L2F32(_) => PyTargetKind::Layout2d,
            Self::L3F64(_) | Self::L3F32(_) => PyTargetKind::Layout3d,
            Self::NdF64(_) | Self::NdF32(_) => PyTargetKind::LayoutNd,
        }
    }
    fn dtype(&self) -> ScalarDtype {
        match self {
            Self::L2F64(_) | Self::L3F64(_) | Self::NdF64(_) => ScalarDtype::F64,
            Self::L2F32(_) | Self::L3F32(_) | Self::NdF32(_) => ScalarDtype::F32,
        }
    }
    fn solver_status(&self) -> SolverStatus {
        match self {
            Self::L2F64(s) => IterativeSolver::status(s),
            Self::L2F32(s) => IterativeSolver::status(s),
            Self::L3F64(s) => IterativeSolver::status(s),
            Self::L3F32(s) => IterativeSolver::status(s),
            Self::NdF64(s) => IterativeSolver::status(s),
            Self::NdF32(s) => IterativeSolver::status(s),
        }
    }
    fn solver_iteration(&self) -> usize {
        match self {
            Self::L2F64(s) => IterativeSolver::iteration(s),
            Self::L2F32(s) => IterativeSolver::iteration(s),
            Self::L3F64(s) => IterativeSolver::iteration(s),
            Self::L3F32(s) => IterativeSolver::iteration(s),
            Self::NdF64(s) => IterativeSolver::iteration(s),
            Self::NdF32(s) => IterativeSolver::iteration(s),
        }
    }
    fn solver_total_iterations(&self) -> Option<usize> {
        match self {
            Self::L2F64(s) => IterativeSolver::total_iterations(s),
            Self::L2F32(s) => IterativeSolver::total_iterations(s),
            Self::L3F64(s) => IterativeSolver::total_iterations(s),
            Self::L3F32(s) => IterativeSolver::total_iterations(s),
            Self::NdF64(s) => IterativeSolver::total_iterations(s),
            Self::NdF32(s) => IterativeSolver::total_iterations(s),
        }
    }
    fn validate_raw(&self, layout: &TargetLayout) -> CoreResult<()> {
        match (self, layout) {
            (Self::L2F64(s), TargetLayout::L2F64(l)) => IterativeSolver::validate_target(s, l),
            (Self::L2F32(s), TargetLayout::L2F32(l)) => IterativeSolver::validate_target(s, l),
            (Self::L3F64(s), TargetLayout::L3F64(l)) => IterativeSolver::validate_target(s, l),
            (Self::L3F32(s), TargetLayout::L3F32(l)) => IterativeSolver::validate_target(s, l),
            (Self::NdF64(s), TargetLayout::NdF64(l)) => IterativeSolver::validate_target(s, l),
            (Self::NdF32(s), TargetLayout::NdF32(l)) => IterativeSolver::validate_target(s, l),
            _ => Err(CoreError::invalid_input(
                "internal solver target/dtype mismatch",
            )),
        }
    }
    fn step_raw(&mut self, layout: &mut TargetLayout) -> CoreResult<SolverStatus> {
        match (self, layout) {
            (Self::L2F64(s), TargetLayout::L2F64(l)) => IterativeSolver::step(s, l),
            (Self::L2F32(s), TargetLayout::L2F32(l)) => IterativeSolver::step(s, l),
            (Self::L3F64(s), TargetLayout::L3F64(l)) => IterativeSolver::step(s, l),
            (Self::L3F32(s), TargetLayout::L3F32(l)) => IterativeSolver::step(s, l),
            (Self::NdF64(s), TargetLayout::NdF64(l)) => IterativeSolver::step(s, l),
            (Self::NdF32(s), TargetLayout::NdF32(l)) => IterativeSolver::step(s, l),
            _ => Err(CoreError::invalid_input(
                "internal solver target/dtype mismatch",
            )),
        }
    }
    fn run_steps_raw(
        &mut self,
        layout: &mut TargetLayout,
        steps: usize,
    ) -> CoreResult<SolverStatus> {
        match (self, layout) {
            (Self::L2F64(s), TargetLayout::L2F64(l)) => IterativeSolver::run_steps(s, l, steps),
            (Self::L2F32(s), TargetLayout::L2F32(l)) => IterativeSolver::run_steps(s, l, steps),
            (Self::L3F64(s), TargetLayout::L3F64(l)) => IterativeSolver::run_steps(s, l, steps),
            (Self::L3F32(s), TargetLayout::L3F32(l)) => IterativeSolver::run_steps(s, l, steps),
            (Self::NdF64(s), TargetLayout::NdF64(l)) => IterativeSolver::run_steps(s, l, steps),
            (Self::NdF32(s), TargetLayout::NdF32(l)) => IterativeSolver::run_steps(s, l, steps),
            _ => Err(CoreError::invalid_input(
                "internal solver target/dtype mismatch",
            )),
        }
    }
    fn run_raw(&mut self, layout: &mut TargetLayout) -> CoreResult<SolverStatus> {
        match (self, layout) {
            (Self::L2F64(s), TargetLayout::L2F64(l)) => IterativeSolver::run(s, l),
            (Self::L2F32(s), TargetLayout::L2F32(l)) => IterativeSolver::run(s, l),
            (Self::L3F64(s), TargetLayout::L3F64(l)) => IterativeSolver::run(s, l),
            (Self::L3F32(s), TargetLayout::L3F32(l)) => IterativeSolver::run(s, l),
            (Self::NdF64(s), TargetLayout::NdF64(l)) => IterativeSolver::run(s, l),
            (Self::NdF32(s), TargetLayout::NdF32(l)) => IterativeSolver::run(s, l),
            _ => Err(CoreError::invalid_input(
                "internal solver target/dtype mismatch",
            )),
        }
    }
}

impl ForceAtlas2Inner {
    pub(super) fn config(&self) -> &ForceAtlas2Config {
        match self {
            Self::L2F64(s) => s.config(),
            Self::L2F32(s) => s.config(),
            Self::L3F64(s) => s.config(),
            Self::L3F32(s) => s.config(),
            Self::NdF64(s) => s.config(),
            Self::NdF32(s) => s.config(),
        }
    }

    pub(super) fn num_nodes(&self) -> usize {
        match self {
            Self::L2F64(s) => s.num_nodes(),
            Self::L2F32(s) => s.num_nodes(),
            Self::L3F64(s) => s.num_nodes(),
            Self::L3F32(s) => s.num_nodes(),
            Self::NdF64(s) => s.num_nodes(),
            Self::NdF32(s) => s.num_nodes(),
        }
    }

    pub(super) fn node_radii(&self) -> &[f64] {
        match self {
            Self::L2F64(s) => s.node_radii(),
            Self::L2F32(s) => s.node_radii(),
            Self::L3F64(s) => s.node_radii(),
            Self::L3F32(s) => s.node_radii(),
            Self::NdF64(s) => s.node_radii(),
            Self::NdF32(s) => s.node_radii(),
        }
    }

    pub(super) fn backend_theta(&self) -> f64 {
        match self {
            Self::L2F64(s) => match s.backend() {
                ForceBackend::BarnesHut(bh) => bh.theta(),
                _ => 0.0,
            },
            Self::L2F32(s) => match s.backend() {
                ForceBackend::BarnesHut(bh) => bh.theta(),
                _ => 0.0,
            },
            Self::L3F64(s) => match s.backend() {
                ForceBackend::BarnesHut(bh) => bh.theta(),
                _ => 0.0,
            },
            Self::L3F32(s) => match s.backend() {
                ForceBackend::BarnesHut(bh) => bh.theta(),
                _ => 0.0,
            },
            Self::NdF64(_) | Self::NdF32(_) => 0.0,
        }
    }

    pub(super) fn uses_barnes_hut(&self) -> bool {
        match self {
            Self::L2F64(s) => matches!(s.backend(), ForceBackend::BarnesHut(_)),
            Self::L2F32(s) => matches!(s.backend(), ForceBackend::BarnesHut(_)),
            Self::L3F64(s) => matches!(s.backend(), ForceBackend::BarnesHut(_)),
            Self::L3F32(s) => matches!(s.backend(), ForceBackend::BarnesHut(_)),
            Self::NdF64(_) | Self::NdF32(_) => false,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_force_atlas2(
    py: Python<'_>,
    graph: &PyGraph,
    target: PyTargetKind,
    backend: PyForceBackend,
    use_barnes_hut: Option<bool>,
    theta: f64,
    dtype: ScalarDtype,
    cfg: ForceAtlas2Config,
    radii_vec: Option<Vec<f64>>,
) -> PyResult<ForceAtlas2Inner> {
    let resolved_backend = resolve_force_backend(target, backend, use_barnes_hut, theta)?;
    cfg.validate().map_err(core_error_to_py)?;
    let g = graph.inner();
    py.detach(|| match (resolved_backend, dtype, radii_vec.as_deref()) {
        (ResolvedForceBackend::Euclid23(b), ScalarDtype::F64, Some(r)) => match target {
            PyTargetKind::Layout2d => {
                ForceAtlas2Solver::<Layout2d<f64>, ForceBackend>::with_node_radii_and_backend(
                    &*g, cfg, r, b,
                )
                .map(ForceAtlas2Inner::L2F64)
            }
            PyTargetKind::Layout3d => {
                ForceAtlas2Solver::<Layout3d<f64>, ForceBackend>::with_node_radii_and_backend(
                    &*g, cfg, r, b,
                )
                .map(ForceAtlas2Inner::L3F64)
            }
            _ => unreachable!(),
        },
        (ResolvedForceBackend::Euclid23(b), ScalarDtype::F32, Some(r)) => match target {
            PyTargetKind::Layout2d => {
                ForceAtlas2Solver::<Layout2d<f32>, ForceBackend>::with_node_radii_and_backend(
                    &*g, cfg, r, b,
                )
                .map(ForceAtlas2Inner::L2F32)
            }
            PyTargetKind::Layout3d => {
                ForceAtlas2Solver::<Layout3d<f32>, ForceBackend>::with_node_radii_and_backend(
                    &*g, cfg, r, b,
                )
                .map(ForceAtlas2Inner::L3F32)
            }
            _ => unreachable!(),
        },
        (ResolvedForceBackend::NdExact(b), ScalarDtype::F64, Some(r)) => {
            ForceAtlas2Solver::<LayoutNd<f64>, ForceExact>::with_node_radii_and_backend(
                &*g, cfg, r, b,
            )
            .map(ForceAtlas2Inner::NdF64)
        }
        (ResolvedForceBackend::NdExact(b), ScalarDtype::F32, Some(r)) => {
            ForceAtlas2Solver::<LayoutNd<f32>, ForceExact>::with_node_radii_and_backend(
                &*g, cfg, r, b,
            )
            .map(ForceAtlas2Inner::NdF32)
        }
        (ResolvedForceBackend::Euclid23(b), ScalarDtype::F64, None) => match target {
            PyTargetKind::Layout2d => {
                ForceAtlas2Solver::<Layout2d<f64>, ForceBackend>::with_backend(&*g, cfg, b)
                    .map(ForceAtlas2Inner::L2F64)
            }
            PyTargetKind::Layout3d => {
                ForceAtlas2Solver::<Layout3d<f64>, ForceBackend>::with_backend(&*g, cfg, b)
                    .map(ForceAtlas2Inner::L3F64)
            }
            _ => unreachable!(),
        },
        (ResolvedForceBackend::Euclid23(b), ScalarDtype::F32, None) => match target {
            PyTargetKind::Layout2d => {
                ForceAtlas2Solver::<Layout2d<f32>, ForceBackend>::with_backend(&*g, cfg, b)
                    .map(ForceAtlas2Inner::L2F32)
            }
            PyTargetKind::Layout3d => {
                ForceAtlas2Solver::<Layout3d<f32>, ForceBackend>::with_backend(&*g, cfg, b)
                    .map(ForceAtlas2Inner::L3F32)
            }
            _ => unreachable!(),
        },
        (ResolvedForceBackend::NdExact(b), ScalarDtype::F64, None) => {
            ForceAtlas2Solver::<LayoutNd<f64>, ForceExact>::with_backend(&*g, cfg, b)
                .map(ForceAtlas2Inner::NdF64)
        }
        (ResolvedForceBackend::NdExact(b), ScalarDtype::F32, None) => {
            ForceAtlas2Solver::<LayoutNd<f32>, ForceExact>::with_backend(&*g, cfg, b)
                .map(ForceAtlas2Inner::NdF32)
        }
    })
    .map_err(core_error_to_py)
}
