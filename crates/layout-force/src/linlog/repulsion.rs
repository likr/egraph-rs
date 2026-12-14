use std::fmt;

use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, EuclideanStorageRef, ForceBufferMut, LayoutStorage,
    Scalar,
};
use egraph_spatial_trees::{ArenaOctree3d, ArenaQuadtree2d};

use crate::backend::Exact;

use super::quadtree::GenRepulsionQuadtree;

/// Open repulsion backend trait for [`LinLogSolver`](super::LinLogSolver).
///
/// Implementations are provided for:
/// - [`Exact`] across all [`EuclideanLayout`] targets ([`Layout2d`](egraph_core::Layout2d), [`Layout3d`](egraph_core::Layout3d), [`LayoutNd`](egraph_core::LayoutNd)).
/// - [`BarnesHut`](crate::BarnesHut) and [`ForceBackend`](crate::ForceBackend) strictly on [`Layout2d`](egraph_core::Layout2d) and [`Layout3d`](egraph_core::Layout3d)
///   (passing [`BarnesHut`](crate::BarnesHut) or [`ForceBackend`](crate::ForceBackend) with [`LayoutNd`](egraph_core::LayoutNd) is
///   rejected at compile time).
///
/// External crates (such as `egraph-surface`) may implement this trait for custom spaces and
/// geodesic repulsion backends without modifying `egraph-layout-force`.
pub trait LinLogRepulsionBackend<L: LayoutStorage + ?Sized> {
    /// Backend-owned scratch state (e.g. spatial trees; `()` for [`Exact`]).
    type State: fmt::Debug;

    /// Validates backend configuration before constructing a solver.
    fn validate(&self) -> CoreResult<()>;

    /// Initializes backend-specific scratch state for `num_nodes` vertices.
    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State>;

    /// Configures spatial tree depth and coincidence distance parameters on backend state.
    fn configure_quadtree(
        &self,
        _state: &mut Self::State,
        _max_depth: usize,
        _coincident_dist_sq: f64,
    ) -> CoreResult<()> {
        Ok(())
    }

    /// Accumulates repulsive forces into `forces` (native SoA or row-major interleaved view).
    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &L,
        masses: &[f64],
        repulsion_exponent: f64,
        eps_sq: f64,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()>;
}

/// Scratch state for 2D [`BarnesHut`](crate::BarnesHut) repulsion in [`LinLogSolver`](super::LinLogSolver).
#[derive(Debug, Clone)]
pub struct LinLogBarnesHut2dState {
    pub(super) quadtree: ArenaQuadtree2d<f64>,
    pub(super) gen_quadtree: GenRepulsionQuadtree,
    pub(super) x_buf: Vec<f64>,
    pub(super) y_buf: Vec<f64>,
}

/// Scratch state for 3D [`BarnesHut`](crate::BarnesHut) repulsion in [`LinLogSolver`](super::LinLogSolver).
#[derive(Debug, Clone)]
pub struct LinLogBarnesHut3dState {
    pub(super) octree: ArenaOctree3d<f64>,
    pub(super) x_buf: Vec<f64>,
    pub(super) y_buf: Vec<f64>,
    pub(super) z_buf: Vec<f64>,
}

/// Scratch state for [`ForceBackend`](crate::ForceBackend) in 2D [`LinLogSolver`](super::LinLogSolver).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum LinLogDynamic2dState {
    Exact,
    BarnesHut(Box<LinLogBarnesHut2dState>),
}

/// Scratch state for [`ForceBackend`](crate::ForceBackend) in 3D [`LinLogSolver`](super::LinLogSolver).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum LinLogDynamic3dState {
    Exact,
    BarnesHut(Box<LinLogBarnesHut3dState>),
}

impl<L: EuclideanLayout> LinLogRepulsionBackend<L> for Exact {
    type State = ();

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    #[inline]
    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(())
    }

    fn accumulate_repulsion(
        &self,
        _state: &mut Self::State,
        layout: &L,
        masses: &[f64],
        repulsion_exponent: f64,
        eps_sq: f64,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.dims();
        forces.validate_shape(
            n,
            dims,
            "LinLogRepulsionBackend<Exact>::accumulate_repulsion",
        )?;
        if n < 2 {
            return Ok(());
        }

        let is_coulomb = (repulsion_exponent - (-1.0)).abs() <= 1e-12;
        let pow_exp = 0.5 * (repulsion_exponent - 1.0);

        match (layout.as_euclidean_storage(), forces) {
            (EuclideanStorageRef::Soa2d { x, y }, ForceBufferMut::Soa2d { x: fx, y: fy }) => {
                for i in 0..n {
                    let xi = x[i].to_f64();
                    let yi = y[i].to_f64();
                    let mi = masses[i];
                    let mut acc_x = 0.0_f64;
                    let mut acc_y = 0.0_f64;
                    for j in (i + 1)..n {
                        let dx = xi - x[j].to_f64();
                        let dy = yi - y[j].to_f64();
                        let d_sq_reg = dx * dx + dy * dy + eps_sq;
                        let mult = if is_coulomb {
                            (mi * masses[j]) / d_sq_reg
                        } else {
                            (mi * masses[j]) * d_sq_reg.powf(pow_exp)
                        };
                        let fx_ij = mult * dx;
                        let fy_ij = mult * dy;
                        acc_x += fx_ij;
                        acc_y += fy_ij;
                        fx[j] -= fx_ij;
                        fy[j] -= fy_ij;
                    }
                    fx[i] += acc_x;
                    fy[i] += acc_y;
                }
            }
            (
                EuclideanStorageRef::Soa2d { x, y },
                ForceBufferMut::Interleaved { values: forces, .. },
            ) => {
                for i in 0..n {
                    let xi = x[i].to_f64();
                    let yi = y[i].to_f64();
                    let mi = masses[i];
                    let mut acc_x = 0.0_f64;
                    let mut acc_y = 0.0_f64;
                    for j in (i + 1)..n {
                        let dx = xi - x[j].to_f64();
                        let dy = yi - y[j].to_f64();
                        let d_sq_reg = dx * dx + dy * dy + eps_sq;
                        let mult = if is_coulomb {
                            (mi * masses[j]) / d_sq_reg
                        } else {
                            (mi * masses[j]) * d_sq_reg.powf(pow_exp)
                        };
                        let fx_ij = mult * dx;
                        let fy_ij = mult * dy;
                        acc_x += fx_ij;
                        acc_y += fy_ij;
                        forces[2 * j] -= fx_ij;
                        forces[2 * j + 1] -= fy_ij;
                    }
                    forces[2 * i] += acc_x;
                    forces[2 * i + 1] += acc_y;
                }
            }
            (
                EuclideanStorageRef::Soa3d { x, y, z },
                ForceBufferMut::Soa3d {
                    x: fx,
                    y: fy,
                    z: fz,
                },
            ) => {
                for i in 0..n {
                    let xi = x[i].to_f64();
                    let yi = y[i].to_f64();
                    let zi = z[i].to_f64();
                    let mi = masses[i];
                    let mut acc_x = 0.0_f64;
                    let mut acc_y = 0.0_f64;
                    let mut acc_z = 0.0_f64;
                    for j in (i + 1)..n {
                        let dx = xi - x[j].to_f64();
                        let dy = yi - y[j].to_f64();
                        let dz = zi - z[j].to_f64();
                        let d_sq_reg = dx * dx + dy * dy + dz * dz + eps_sq;
                        let mult = if is_coulomb {
                            (mi * masses[j]) / d_sq_reg
                        } else {
                            (mi * masses[j]) * d_sq_reg.powf(pow_exp)
                        };
                        let fx_ij = mult * dx;
                        let fy_ij = mult * dy;
                        let fz_ij = mult * dz;
                        acc_x += fx_ij;
                        acc_y += fy_ij;
                        acc_z += fz_ij;
                        fx[j] -= fx_ij;
                        fy[j] -= fy_ij;
                        fz[j] -= fz_ij;
                    }
                    fx[i] += acc_x;
                    fy[i] += acc_y;
                    fz[i] += acc_z;
                }
            }
            (
                EuclideanStorageRef::Soa3d { x, y, z },
                ForceBufferMut::Interleaved { values: forces, .. },
            ) => {
                for i in 0..n {
                    let xi = x[i].to_f64();
                    let yi = y[i].to_f64();
                    let zi = z[i].to_f64();
                    let mi = masses[i];
                    let mut acc_x = 0.0_f64;
                    let mut acc_y = 0.0_f64;
                    let mut acc_z = 0.0_f64;
                    for j in (i + 1)..n {
                        let dx = xi - x[j].to_f64();
                        let dy = yi - y[j].to_f64();
                        let dz = zi - z[j].to_f64();
                        let d_sq_reg = dx * dx + dy * dy + dz * dz + eps_sq;
                        let mult = if is_coulomb {
                            (mi * masses[j]) / d_sq_reg
                        } else {
                            (mi * masses[j]) * d_sq_reg.powf(pow_exp)
                        };
                        let fx_ij = mult * dx;
                        let fy_ij = mult * dy;
                        let fz_ij = mult * dz;
                        acc_x += fx_ij;
                        acc_y += fy_ij;
                        acc_z += fz_ij;
                        forces[3 * j] -= fx_ij;
                        forces[3 * j + 1] -= fy_ij;
                        forces[3 * j + 2] -= fz_ij;
                    }
                    forces[3 * i] += acc_x;
                    forces[3 * i + 1] += acc_y;
                    forces[3 * i + 2] += acc_z;
                }
            }
            (
                EuclideanStorageRef::FlatNd { coords, dims, .. },
                ForceBufferMut::Interleaved { values: forces, .. },
            ) => {
                for i in 0..n {
                    let base_i = i * dims;
                    let mi = masses[i];
                    for (j, &mj) in masses.iter().enumerate().take(n).skip(i + 1) {
                        let base_j = j * dims;
                        let mut d_sq = 0.0_f64;
                        for axis in 0..dims {
                            let delta =
                                coords[base_i + axis].to_f64() - coords[base_j + axis].to_f64();
                            d_sq += delta * delta;
                        }
                        let d_sq_reg = d_sq + eps_sq;
                        let mult = if is_coulomb {
                            (mi * mj) / d_sq_reg
                        } else {
                            (mi * mj) * d_sq_reg.powf(pow_exp)
                        };
                        for axis in 0..dims {
                            let f = mult
                                * (coords[base_i + axis].to_f64() - coords[base_j + axis].to_f64());
                            forces[base_i + axis] += f;
                            forces[base_j + axis] -= f;
                        }
                    }
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "LinLogRepulsionBackend<Exact> buffer layout mismatch",
                ));
            }
        }
        Ok(())
    }
}
