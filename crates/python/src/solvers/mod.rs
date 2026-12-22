//! Cooperative layout solver, density refiner, overlap removal, and edge bundling bindings.

mod backbone;
mod cluster_refine;
mod coarse_backbone;
mod coarse_backbone_types;
mod compound;
mod cose;
mod distance_extract;
mod drgraph;
mod edge_bundling;
mod fcose;
mod fcose_constraints;
mod fcose_types;
mod fit_field_stats;
mod force_baselines;
mod force_classic;
mod force_fr;
mod force_multilevel;
mod force_multilevel_inner;
mod graph_cne;
mod group_in_a_box;
mod gumap;
mod gumap_builders;
#[macro_use]
mod ib_umap_damping;
mod ib_umap;
mod ib_umap_builders;
mod largevis;
pub(crate) mod layout_dispatch;
mod overlap_prism_pfs;
mod overlap_tree_forbid;
mod pacmap_graph;
mod screened_poisson_field;
mod screened_poisson_refiner;
mod screened_poisson_stats;
mod sfc;
#[macro_use]
mod sgd_builders;
mod sgd;
mod sgd2;
mod sgd_barrier;
mod sgd_baselines;
mod sgd_core;
mod sgd_dispatch;
mod sgd_stats;
mod snap_t_fdp;
mod spatial_refiner;
mod spatial_refiner_stats;
mod stress_grip;
mod stress_kamada;
mod stress_majorization;
mod stress_majorization_inner;
mod stress_multilevel;
mod stress_sparsification;
mod t_fdp;
mod t_fdp_builders;
mod target_layout;
#[macro_use]
mod tsnet_builders;
#[macro_use]
mod tsnet_presets;
mod tsnet;
mod tsnet_config;
mod tsnet_conformal;
mod tsnet_exag;
mod tsnet_inner;
mod tsnet_methods;
mod tsnet_precond;
mod tsnet_row_normalized;
mod yifan_hu;

#[cfg(test)]
mod tests;

use pyo3::prelude::*;

use drgraph::PyDrGraphSolver;
use edge_bundling::PyFdebSolver;
use force_baselines::{PyGemSolver, PySelLayoutSolver};
use force_classic::PyLinLogSolver;
use force_fr::PyFruchtermanReingoldSolver;
use force_multilevel::PyForceAtlas2Solver;
use graph_cne::PyGraphCneSolver;
use gumap::PyGuMapSolver;
use ib_umap::PyIbUmapSolver;
use largevis::PyLargeVisSolver;
use overlap_prism_pfs::{PyPfsPrimeOverlapRemoval, PyPrismOverlapRemoval};
use overlap_tree_forbid::{PyForbidOverlapRemoval, PyGTreeOverlapRemoval};
use pacmap_graph::PyPacmapGraphSolver;
use screened_poisson_field::PyScreenedPoissonField2d;
use screened_poisson_refiner::PyScreenedPoissonRefiner;
use screened_poisson_stats::{PyScreenedPoissonOutput, PyScreenedPoissonStats};
use sfc::PySfcLayout;
use sgd::PySgdSolver;
use sgd2::PySgd2Solver;
use snap_t_fdp::PySnapTFdpSolver;
use stress_grip::PyGripSolver;
use stress_kamada::PyKamadaKawaiSolver;
use stress_majorization::PyStressMajorizationSolver;
use stress_multilevel::PyMaxentStressSolver;
use t_fdp::PyTFdpSolver;
use tsnet::PyTsNetSolver;
use yifan_hu::PyYifanHuSolver;

/// Register cooperative layout solver, overlap removal, and edge bundling bindings on `egraph._core`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTsNetSolver>()?;
    tsnet_presets::register(m)?;
    fit_field_stats::register(m)?;
    tsnet_conformal::register(m)?;
    tsnet_exag::register(m)?;
    tsnet_precond::register(m)?;
    stress_sparsification::register(m)?;
    m.add_class::<PySgdSolver>()?;
    m.add_class::<PySgd2Solver>()?;
    m.add_class::<PyPacmapGraphSolver>()?;
    m.add_class::<PyLargeVisSolver>()?;
    m.add_class::<PyDrGraphSolver>()?;
    m.add_class::<PyGraphCneSolver>()?;
    m.add_class::<PySnapTFdpSolver>()?;
    sgd_stats::register(m)?;
    m.add_class::<PyGuMapSolver>()?;
    spatial_refiner::register(m)?;
    m.add_class::<PyStressMajorizationSolver>()?;
    m.add_class::<PyKamadaKawaiSolver>()?;
    m.add_class::<PyTFdpSolver>()?;
    m.add_class::<PyIbUmapSolver>()?;
    ib_umap_damping::register(m)?;
    m.add_class::<PyForceAtlas2Solver>()?;
    m.add_class::<PyYifanHuSolver>()?;
    m.add_class::<PyPrismOverlapRemoval>()?;
    m.add_class::<PyFdebSolver>()?;
    m.add_class::<PyScreenedPoissonStats>()?;
    m.add_class::<PyScreenedPoissonOutput>()?;
    m.add_class::<PyScreenedPoissonField2d>()?;
    m.add_class::<PyScreenedPoissonRefiner>()?;
    m.add_class::<PyLinLogSolver>()?;
    m.add_class::<PyFruchtermanReingoldSolver>()?;
    backbone::register(m)?;
    cluster_refine::register(m)?;
    compound::register(m)?;
    cose::register(m)?;
    fcose::register(m)?;
    group_in_a_box::register(m)?;
    m.add_class::<PyGTreeOverlapRemoval>()?;
    m.add_class::<PyForbidOverlapRemoval>()?;
    m.add_class::<PyMaxentStressSolver>()?;
    m.add_class::<PyGripSolver>()?;
    m.add_class::<PyGemSolver>()?;
    m.add_class::<PySelLayoutSolver>()?;
    m.add_class::<PyPfsPrimeOverlapRemoval>()?;
    m.add_class::<PySfcLayout>()?;
    coarse_backbone::register(m)?;
    Ok(())
}
