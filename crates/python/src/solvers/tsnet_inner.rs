//! Dual-target `TsNetInner` dispatch wrapper backing `PyTsNetSolver`.

use egraph::core::{
    CoreError, CoreResult, IterativeSolver, Layout2d, Layout3d, LayoutNd, ManifoldLayout2d,
    SolverStatus,
};
use egraph::layout::neighbor::Exact as NeighborExact;
use egraph::layout::{TsNetBackend2d, TsNetBackend3d, TsNetSolver};
use egraph::neighborhood::SparseProbabilities;
use egraph::spatial::EntropyKernel;

use crate::enums::{PyEntropyKernel, PyTargetKind, PyTsNetBackend};
use crate::ffi_convert::ScalarDtype;

use super::fit_field_stats::PyFitFieldStats;
use super::layout_dispatch::{DualTargetSolver, TargetLayout};

pub(crate) enum TsNetInner {
    L2F64(TsNetSolver<Layout2d<f64>, TsNetBackend2d>),
    L2F32(TsNetSolver<Layout2d<f32>, TsNetBackend2d>),
    L3F64(TsNetSolver<Layout3d<f64>, TsNetBackend3d>),
    L3F32(TsNetSolver<Layout3d<f32>, TsNetBackend3d>),
    NdF64(TsNetSolver<LayoutNd<f64>, NeighborExact>),
    NdF32(TsNetSolver<LayoutNd<f32>, NeighborExact>),
    M2F64(TsNetSolver<ManifoldLayout2d<f64>, NeighborExact>),
    M2F32(TsNetSolver<ManifoldLayout2d<f32>, NeighborExact>),
}

macro_rules! tsnet_dispatch_ref {
    ($self:expr, $s:ident => $body:expr) => {
        match $self {
            Self::L2F64($s) => $body,
            Self::L2F32($s) => $body,
            Self::L3F64($s) => $body,
            Self::L3F32($s) => $body,
            Self::NdF64($s) => $body,
            Self::NdF32($s) => $body,
            Self::M2F64($s) => $body,
            Self::M2F32($s) => $body,
        }
    };
}

impl DualTargetSolver for TsNetInner {
    fn target_kind(&self) -> PyTargetKind {
        match self {
            Self::L2F64(_) | Self::L2F32(_) => PyTargetKind::Layout2d,
            Self::L3F64(_) | Self::L3F32(_) => PyTargetKind::Layout3d,
            Self::NdF64(_) | Self::NdF32(_) => PyTargetKind::LayoutNd,
            Self::M2F64(_) | Self::M2F32(_) => PyTargetKind::Manifold2d,
        }
    }
    fn dtype(&self) -> ScalarDtype {
        match self {
            Self::L2F64(_) | Self::L3F64(_) | Self::NdF64(_) | Self::M2F64(_) => ScalarDtype::F64,
            Self::L2F32(_) | Self::L3F32(_) | Self::NdF32(_) | Self::M2F32(_) => ScalarDtype::F32,
        }
    }
    fn solver_status(&self) -> SolverStatus {
        tsnet_dispatch_ref!(self, s => IterativeSolver::status(s))
    }
    fn solver_iteration(&self) -> usize {
        tsnet_dispatch_ref!(self, s => IterativeSolver::iteration(s))
    }
    fn solver_total_iterations(&self) -> Option<usize> {
        tsnet_dispatch_ref!(self, s => IterativeSolver::total_iterations(s))
    }
    fn validate_raw(&self, layout: &TargetLayout) -> CoreResult<()> {
        match (self, layout) {
            (Self::L2F64(s), TargetLayout::L2F64(l)) => IterativeSolver::validate_target(s, l),
            (Self::L2F32(s), TargetLayout::L2F32(l)) => IterativeSolver::validate_target(s, l),
            (Self::L3F64(s), TargetLayout::L3F64(l)) => IterativeSolver::validate_target(s, l),
            (Self::L3F32(s), TargetLayout::L3F32(l)) => IterativeSolver::validate_target(s, l),
            (Self::NdF64(s), TargetLayout::NdF64(l)) => IterativeSolver::validate_target(s, l),
            (Self::NdF32(s), TargetLayout::NdF32(l)) => IterativeSolver::validate_target(s, l),
            (Self::M2F64(s), TargetLayout::M2F64(l)) => IterativeSolver::validate_target(s, l),
            (Self::M2F32(s), TargetLayout::M2F32(l)) => IterativeSolver::validate_target(s, l),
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
            (Self::M2F64(s), TargetLayout::M2F64(l)) => IterativeSolver::step(s, l),
            (Self::M2F32(s), TargetLayout::M2F32(l)) => IterativeSolver::step(s, l),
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
            (Self::M2F64(s), TargetLayout::M2F64(l)) => IterativeSolver::run_steps(s, l, steps),
            (Self::M2F32(s), TargetLayout::M2F32(l)) => IterativeSolver::run_steps(s, l, steps),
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
            (Self::M2F64(s), TargetLayout::M2F64(l)) => IterativeSolver::run(s, l),
            (Self::M2F32(s), TargetLayout::M2F32(l)) => IterativeSolver::run(s, l),
            _ => Err(CoreError::invalid_input(
                "internal solver target/dtype mismatch",
            )),
        }
    }
}

impl TsNetInner {
    pub(super) fn total_fft_2d_calls(&self) -> u64 {
        match self {
            Self::L2F64(s) => s.total_fft_2d_calls(),
            Self::L2F32(s) => s.total_fft_2d_calls(),
            _ => 0,
        }
    }
    pub(super) fn num_nodes(&self) -> usize {
        tsnet_dispatch_ref!(self, s => s.num_nodes())
    }
    pub(super) fn num_edges(&self) -> usize {
        tsnet_dispatch_ref!(self, s => s.num_edges())
    }
    pub(super) fn num_undirected_edges(&self) -> usize {
        tsnet_dispatch_ref!(self, s => s.num_undirected_edges())
    }
    pub(super) fn stage_index(&self) -> usize {
        tsnet_dispatch_ref!(self, s => s.stage_index())
    }
    pub(super) fn current_stage_lr(&self) -> f64 {
        tsnet_dispatch_ref!(self, s => s.current_stage_lr())
    }
    pub(super) fn current_effective_lr(&self) -> f64 {
        tsnet_dispatch_ref!(self, s => s.current_effective_lr())
    }
    pub(super) fn adaptive_gains(&self) -> bool {
        tsnet_dispatch_ref!(self, s => s.config().adaptive_gains())
    }
    pub(super) fn entropy_kernel(&self) -> PyEntropyKernel {
        let ek: EntropyKernel = tsnet_dispatch_ref!(self, s => s.config().entropy_kernel());
        PyEntropyKernel::from_core(ek)
    }
    pub(super) fn kernel_cache_tolerance(&self) -> Option<f64> {
        match self {
            Self::L2F64(s) => match s.backend() {
                TsNetBackend2d::FitFft(f) => Some(f.kernel_cache_tolerance()),
                TsNetBackend2d::LinearFft(f) => Some(f.kernel_cache_tolerance()),
                _ => None,
            },
            Self::L2F32(s) => match s.backend() {
                TsNetBackend2d::FitFft(f) => Some(f.kernel_cache_tolerance()),
                TsNetBackend2d::LinearFft(f) => Some(f.kernel_cache_tolerance()),
                _ => None,
            },
            _ => None,
        }
    }
    pub(super) fn kernel_compensation(
        &self,
    ) -> Option<crate::pluggable_policies::PyKernelCompensationPolicy> {
        let kc = match self {
            Self::L2F64(s) => match s.backend() {
                TsNetBackend2d::FitFft(f) => Some(f.kernel_compensation()),
                TsNetBackend2d::LinearFft(f) => Some(f.kernel_compensation()),
                _ => None,
            },
            Self::L2F32(s) => match s.backend() {
                TsNetBackend2d::FitFft(f) => Some(f.kernel_compensation()),
                TsNetBackend2d::LinearFft(f) => Some(f.kernel_compensation()),
                _ => None,
            },
            _ => None,
        };
        kc.map(|inner| crate::pluggable_policies::PyKernelCompensationPolicy { inner })
    }
    pub(super) fn continuous_exag_cosine(&self) -> bool {
        tsnet_dispatch_ref!(self, s => s.config().continuous_exag_cosine())
    }
    pub(super) fn stage3_decay_tether_to_zero(&self) -> bool {
        tsnet_dispatch_ref!(self, s => s.config().stage3_decay_tether_to_zero())
    }
    pub(super) fn coarse_max_2hop_per_node(&self) -> Option<usize> {
        tsnet_dispatch_ref!(self, s => s.config().coarse_max_2hop_per_node())
    }
    pub(super) fn amari_alpha(&self) -> Option<f64> {
        tsnet_dispatch_ref!(self, s => s.config().amari_alpha())
    }
    pub(super) fn exaggeration_schedule(&self) -> super::tsnet_exag::PyExaggerationSchedulePolicy {
        let inner = tsnet_dispatch_ref!(self, s => s.config().exaggeration_schedule());
        super::tsnet_exag::PyExaggerationSchedulePolicy { inner }
    }
    pub(super) fn release_damping(&self) -> super::tsnet_exag::PyExaggerationReleasePolicy {
        let inner = tsnet_dispatch_ref!(self, s => s.config().release_damping());
        super::tsnet_exag::PyExaggerationReleasePolicy { inner }
    }
    pub(super) fn probabilities_csr(&self) -> Option<(&[u32], &[u32], &[f64])> {
        tsnet_dispatch_ref!(self, s => s.probabilities_csr())
    }
    pub(super) fn to_sparse_probabilities(&self) -> CoreResult<SparseProbabilities> {
        tsnet_dispatch_ref!(self, s => s.to_sparse_probabilities())
    }
    pub(super) fn to_stage_sparse_probabilities(
        &self,
        stage_idx: usize,
    ) -> CoreResult<SparseProbabilities> {
        tsnet_dispatch_ref!(self, s => s.to_stage_sparse_probabilities(stage_idx))
    }
    pub(super) fn resolved_backend(&self) -> PyTsNetBackend {
        match self {
            Self::L2F64(s) => match s.backend() {
                TsNetBackend2d::Exact(_) => PyTsNetBackend::Exact,
                TsNetBackend2d::BarnesHut(_) => PyTsNetBackend::BarnesHut,
                TsNetBackend2d::FitFft(_) => PyTsNetBackend::FitFft,
                TsNetBackend2d::LinearFft(_) => PyTsNetBackend::LinearFft,
                _ => PyTsNetBackend::Exact,
            },
            Self::L2F32(s) => match s.backend() {
                TsNetBackend2d::Exact(_) => PyTsNetBackend::Exact,
                TsNetBackend2d::BarnesHut(_) => PyTsNetBackend::BarnesHut,
                TsNetBackend2d::FitFft(_) => PyTsNetBackend::FitFft,
                TsNetBackend2d::LinearFft(_) => PyTsNetBackend::LinearFft,
                _ => PyTsNetBackend::Exact,
            },
            Self::L3F64(s) => match s.backend() {
                TsNetBackend3d::Exact(_) => PyTsNetBackend::Exact,
                TsNetBackend3d::BarnesHut(_) => PyTsNetBackend::BarnesHut,
                _ => PyTsNetBackend::Exact,
            },
            Self::L3F32(s) => match s.backend() {
                TsNetBackend3d::Exact(_) => PyTsNetBackend::Exact,
                TsNetBackend3d::BarnesHut(_) => PyTsNetBackend::BarnesHut,
                _ => PyTsNetBackend::Exact,
            },
            Self::NdF64(_) | Self::NdF32(_) | Self::M2F64(_) | Self::M2F32(_) => {
                PyTsNetBackend::Exact
            }
        }
    }
    pub(super) fn last_fft_stats(&self) -> Option<PyFitFieldStats> {
        match self {
            Self::L2F64(s) => s.last_fft_stats().map(PyFitFieldStats::from_fit),
            Self::L2F32(s) => s.last_fft_stats().map(PyFitFieldStats::from_fit),
            _ => None,
        }
    }
    pub(super) fn arn_restarts(&self) -> usize {
        tsnet_dispatch_ref!(self, s => s.arn_restarts())
    }
    pub(super) fn last_virial_scale(&self) -> f64 {
        tsnet_dispatch_ref!(self, s => s.last_virial_scale())
    }
}
