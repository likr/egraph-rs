//! Sparse Barrier SGD constructors and config builders.

use egraph::layout::{SgdSolver, SparseBarrierConfig};
use egraph::neighborhood::DogVaradhanConfig;
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::PyTargetKind;
use crate::errors::core_error_to_py;
use crate::ffi_convert::{ScalarDtype, extract_u32_1d};
use crate::neighborhood::PyDogVaradhanLandmarks;

use super::sgd::PySgdSolver;
use super::sgd_builders::{SgdBarrierArgs, SgdDogArgs, SgdSchedArgs};
use super::sgd_core::{SgdInner, build_schedule_config};

pub(super) fn build_sparse_barrier_from_landmarks(
    py: Python<'_>,
    graph: &PyGraph,
    landmarks: &PyDogVaradhanLandmarks,
    pivots: Option<&Bound<'_, PyAny>>,
    b: SgdBarrierArgs,
    s: SgdSchedArgs,
) -> PyResult<PySgdSolver> {
    let sched = build_schedule_config(
        s.iterations.0,
        s.eps.0,
        s.schedule,
        s.step_scale.0,
        s.max_mu.map(|v| v.0),
    )?;
    let pivots_vec = match pivots {
        Some(obj) if !obj.is_none() => Some(extract_u32_1d(obj, "pivots")?),
        _ => None,
    };
    let cfg = SparseBarrierConfig::new()
        .with_max_2hop_per_node(b.max_2hop_per_node.0)
        .with_hinge_repulsion(b.hinge_repulsion)
        .with_delta_rel(b.delta_rel.0)
        .with_barrier_sym(b.barrier_sym.to_core())
        .with_omega_1(b.omega_1.0)
        .with_omega_2(b.omega_2.0)
        .with_gamma_non2(b.gamma_non2.0)
        .with_ht_repulsion(b.ht_repulsion)
        .with_min_ratio(b.min_ratio.0)
        .with_eps_dist(b.eps_dist.0)
        .with_neg_per_node(b.neg_per_node.map(|v| v.0))
        .with_num_pivots(b.num_pivots.0)
        .with_core_pivots(b.core_pivots)
        .with_degree_weight_beta(b.degree_weight_beta.0)
        .with_schedule(sched)
        .with_seed(s.seed.0);
    let g = graph.inner();
    let lm = landmarks.inner();
    let (inner, b_stats) = py
        .detach(|| {
            let piv = pivots_vec.as_deref();
            match (s.target, s.dtype) {
                (PyTargetKind::Layout2d, ScalarDtype::F64) => {
                    SgdSolver::sparse_barrier_from_landmarks(&*g, lm, piv, &cfg)
                        .map(|(s, st)| (SgdInner::L2F64(s), st))
                }
                (PyTargetKind::Layout2d, ScalarDtype::F32) => {
                    SgdSolver::sparse_barrier_from_landmarks(&*g, lm, piv, &cfg)
                        .map(|(s, st)| (SgdInner::L2F32(s), st))
                }
                (PyTargetKind::Layout3d, ScalarDtype::F64) => {
                    SgdSolver::sparse_barrier_from_landmarks(&*g, lm, piv, &cfg)
                        .map(|(s, st)| (SgdInner::L3F64(s), st))
                }
                (PyTargetKind::Layout3d, ScalarDtype::F32) => {
                    SgdSolver::sparse_barrier_from_landmarks(&*g, lm, piv, &cfg)
                        .map(|(s, st)| (SgdInner::L3F32(s), st))
                }
                (PyTargetKind::LayoutNd, ScalarDtype::F64) => {
                    SgdSolver::sparse_barrier_from_landmarks(&*g, lm, piv, &cfg)
                        .map(|(s, st)| (SgdInner::NdF64(s), st))
                }
                (PyTargetKind::LayoutNd, ScalarDtype::F32) => {
                    SgdSolver::sparse_barrier_from_landmarks(&*g, lm, piv, &cfg)
                        .map(|(s, st)| (SgdInner::NdF32(s), st))
                }
                (PyTargetKind::Manifold2d, ScalarDtype::F64) => {
                    SgdSolver::sparse_barrier_from_landmarks(&*g, lm, piv, &cfg)
                        .map(|(s, st)| (SgdInner::M2F64(s), st))
                }
                (PyTargetKind::Manifold2d, ScalarDtype::F32) => {
                    SgdSolver::sparse_barrier_from_landmarks(&*g, lm, piv, &cfg)
                        .map(|(s, st)| (SgdInner::M2F32(s), st))
                }
            }
        })
        .map_err(core_error_to_py)?;
    Ok(PySgdSolver::with_stats(inner, Some(b_stats), None))
}

pub(super) fn build_sparse_barrier_dog(
    py: Python<'_>,
    graph: &PyGraph,
    d: SgdDogArgs,
    b: SgdBarrierArgs,
    s: SgdSchedArgs,
) -> PyResult<PySgdSolver> {
    let sched = build_schedule_config(
        s.iterations.0,
        s.eps.0,
        s.schedule,
        s.step_scale.0,
        s.max_mu.map(|v| v.0),
    )?;
    let dog_cfg = DogVaradhanConfig::new()
        .with_t1(d.t1.map(|v| v.0))
        .with_t2(d.t2.map(|v| v.0))
        .with_alpha(d.alpha.map(|v| v.0))
        .with_beta_floor(d.beta_floor.map(|v| v.0))
        .with_degree(d.degree.map(|v| v.0))
        .with_n_landmarks(d.num_landmarks.0)
        .with_min_degree(d.min_degree.0)
        .with_jl_dim(d.jl_dim.0)
        .with_eps_psd(d.eps_psd.0)
        .with_degree_normalize(d.degree_normalize)
        .with_p_exp(d.p_exp.0)
        .with_t_coarse(d.t_coarse.0)
        .with_seed(s.seed.0);
    let barrier_cfg = SparseBarrierConfig::new()
        .with_max_2hop_per_node(b.max_2hop_per_node.0)
        .with_hinge_repulsion(b.hinge_repulsion)
        .with_delta_rel(b.delta_rel.0)
        .with_barrier_sym(b.barrier_sym.to_core())
        .with_omega_1(b.omega_1.0)
        .with_omega_2(b.omega_2.0)
        .with_gamma_non2(b.gamma_non2.0)
        .with_ht_repulsion(b.ht_repulsion)
        .with_min_ratio(b.min_ratio.0)
        .with_eps_dist(b.eps_dist.0)
        .with_neg_per_node(b.neg_per_node.map(|v| v.0))
        .with_num_pivots(b.num_pivots.0)
        .with_core_pivots(b.core_pivots)
        .with_degree_weight_beta(b.degree_weight_beta.0)
        .with_schedule(sched)
        .with_seed(s.seed.0);
    let g = graph.inner();
    let (inner, b_stats, d_stats) = py
        .detach(|| match (s.target, s.dtype) {
            (PyTargetKind::Layout2d, ScalarDtype::F64) => {
                SgdSolver::sparse_barrier_dog(&*g, &dog_cfg, &barrier_cfg)
                    .map(|(s, b, d)| (SgdInner::L2F64(s), b, d))
            }
            (PyTargetKind::Layout2d, ScalarDtype::F32) => {
                SgdSolver::sparse_barrier_dog(&*g, &dog_cfg, &barrier_cfg)
                    .map(|(s, b, d)| (SgdInner::L2F32(s), b, d))
            }
            (PyTargetKind::Layout3d, ScalarDtype::F64) => {
                SgdSolver::sparse_barrier_dog(&*g, &dog_cfg, &barrier_cfg)
                    .map(|(s, b, d)| (SgdInner::L3F64(s), b, d))
            }
            (PyTargetKind::Layout3d, ScalarDtype::F32) => {
                SgdSolver::sparse_barrier_dog(&*g, &dog_cfg, &barrier_cfg)
                    .map(|(s, b, d)| (SgdInner::L3F32(s), b, d))
            }
            (PyTargetKind::LayoutNd, ScalarDtype::F64) => {
                SgdSolver::sparse_barrier_dog(&*g, &dog_cfg, &barrier_cfg)
                    .map(|(s, b, d)| (SgdInner::NdF64(s), b, d))
            }
            (PyTargetKind::LayoutNd, ScalarDtype::F32) => {
                SgdSolver::sparse_barrier_dog(&*g, &dog_cfg, &barrier_cfg)
                    .map(|(s, b, d)| (SgdInner::NdF32(s), b, d))
            }
            (PyTargetKind::Manifold2d, ScalarDtype::F64) => {
                SgdSolver::sparse_barrier_dog(&*g, &dog_cfg, &barrier_cfg)
                    .map(|(s, b, d)| (SgdInner::M2F64(s), b, d))
            }
            (PyTargetKind::Manifold2d, ScalarDtype::F32) => {
                SgdSolver::sparse_barrier_dog(&*g, &dog_cfg, &barrier_cfg)
                    .map(|(s, b, d)| (SgdInner::M2F32(s), b, d))
            }
        })
        .map_err(core_error_to_py)?;
    Ok(PySgdSolver::with_stats(inner, Some(b_stats), Some(d_stats)))
}
