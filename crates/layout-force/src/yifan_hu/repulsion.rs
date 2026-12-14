use std::fmt;

use egraph_core::{CoreError, CoreResult, EuclideanLayout, ForceBufferMut, LayoutStorage};
use egraph_spatial_trees::{ArenaOctree3d, ArenaQuadtree2d};

use crate::backend::Exact;

/// Active-level coordinate view passed to [`YifanHuRepulsion::accumulate_level_repulsion`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub enum YifanHuLevelCoords<'a> {
    /// Active 2D SoA level coordinates of length `ln`.
    Soa2d { x: &'a [f64], y: &'a [f64] },
    /// Active 3D SoA level coordinates of length `ln`.
    Soa3d {
        x: &'a [f64],
        y: &'a [f64],
        z: &'a [f64],
    },
    /// Active row-major N-D level coordinates of length `num_active * dims`.
    FlatNd {
        coords: &'a [f64],
        num_active: usize,
        dims: usize,
    },
}

/// Open repulsion backend trait for multilevel [`YifanHuSolver`](super::YifanHuSolver).
///
/// Implementations are provided for:
/// - [`Exact`] across all [`EuclideanLayout`] targets ([`Layout2d`](egraph_core::Layout2d), [`Layout3d`](egraph_core::Layout3d), [`LayoutNd`](egraph_core::LayoutNd)).
/// - [`BarnesHut`](crate::BarnesHut) and [`ForceBackend`](crate::ForceBackend) strictly on [`Layout2d`](egraph_core::Layout2d) and [`Layout3d`](egraph_core::Layout3d)
///   (passing [`BarnesHut`](crate::BarnesHut) or [`ForceBackend`](crate::ForceBackend) with [`LayoutNd`](egraph_core::LayoutNd) is
///   rejected at compile time).
///
/// External crates may implement this trait for custom spaces and geodesic repulsion backends
/// without modifying `egraph-layout-force`.
pub trait YifanHuRepulsion<L: LayoutStorage + ?Sized> {
    /// Backend-owned scratch state (e.g. spatial trees; `()` for [`Exact`]).
    type State: fmt::Debug;

    /// Validates backend configuration before constructing a solver.
    fn validate(&self) -> CoreResult<()>;

    /// Initializes backend-specific scratch state for `num_nodes` finest-level vertices.
    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State>;

    /// Accumulates active-level repulsive forces scaled by `rep_scale` into `forces`.
    fn accumulate_level_repulsion(
        &self,
        state: &mut Self::State,
        coords: &YifanHuLevelCoords<'_>,
        eps_sq: f64,
        rep_scale: f64,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()>;
}

/// Scratch state for 2D [`BarnesHut`](crate::BarnesHut) repulsion in [`YifanHuSolver`](super::YifanHuSolver).
#[derive(Debug, Clone)]
pub struct YhBarnesHut2dState {
    pub(super) quadtree: ArenaQuadtree2d<f64>,
    pub(super) unit_masses: Vec<f64>,
}

/// Scratch state for 3D [`BarnesHut`](crate::BarnesHut) repulsion in [`YifanHuSolver`](super::YifanHuSolver).
#[derive(Debug, Clone)]
pub struct YhBarnesHut3dState {
    pub(super) octree: ArenaOctree3d<f64>,
    pub(super) unit_masses: Vec<f64>,
}

/// Scratch state for [`ForceBackend`](crate::ForceBackend) in 2D [`YifanHuSolver`](super::YifanHuSolver).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum YhDynamic2dState {
    Exact,
    BarnesHut(Box<YhBarnesHut2dState>),
}

/// Scratch state for [`ForceBackend`](crate::ForceBackend) in 3D [`YifanHuSolver`](super::YifanHuSolver).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum YhDynamic3dState {
    Exact,
    BarnesHut(Box<YhBarnesHut3dState>),
}

impl<L: EuclideanLayout> YifanHuRepulsion<L> for Exact {
    type State = ();

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    #[inline]
    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(())
    }

    fn accumulate_level_repulsion(
        &self,
        _state: &mut Self::State,
        coords: &YifanHuLevelCoords<'_>,
        eps_sq: f64,
        rep_scale: f64,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        match (*coords, forces) {
            (YifanHuLevelCoords::Soa2d { x, y }, ForceBufferMut::Soa2d { x: fx, y: fy }) => {
                let ln = x.len();
                if fx.len() != ln || fy.len() != ln {
                    return Err(CoreError::dimension_mismatch(
                        ln,
                        fx.len().min(fy.len()),
                        "YifanHuRepulsion<Exact>::accumulate_level_repulsion",
                    ));
                }
                for i in 0..ln {
                    let xi = x[i];
                    let yi = y[i];
                    let mut acc_x = 0.0_f64;
                    let mut acc_y = 0.0_f64;
                    for j in (i + 1)..ln {
                        let dx = xi - x[j];
                        let dy = yi - y[j];
                        let mult = rep_scale / (dx * dx + dy * dy + eps_sq);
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
                YifanHuLevelCoords::Soa2d { x, y },
                ForceBufferMut::Interleaved {
                    values: forces,
                    num_nodes,
                    dims,
                },
            ) => {
                let ln = x.len();
                if dims != 2 || num_nodes != ln || forces.len() != ln * 2 {
                    return Err(CoreError::dimension_mismatch(
                        ln * 2,
                        forces.len(),
                        "YifanHuRepulsion<Exact>::accumulate_level_repulsion",
                    ));
                }
                for i in 0..ln {
                    let xi = x[i];
                    let yi = y[i];
                    let mut acc_x = 0.0_f64;
                    let mut acc_y = 0.0_f64;
                    for j in (i + 1)..ln {
                        let dx = xi - x[j];
                        let dy = yi - y[j];
                        let mult = rep_scale / (dx * dx + dy * dy + eps_sq);
                        let fx = mult * dx;
                        let fy = mult * dy;
                        acc_x += fx;
                        acc_y += fy;
                        forces[2 * j] -= fx;
                        forces[2 * j + 1] -= fy;
                    }
                    forces[2 * i] += acc_x;
                    forces[2 * i + 1] += acc_y;
                }
            }
            (
                YifanHuLevelCoords::Soa3d { x, y, z },
                ForceBufferMut::Soa3d {
                    x: fx,
                    y: fy,
                    z: fz,
                },
            ) => {
                let ln = x.len();
                if fx.len() != ln || fy.len() != ln || fz.len() != ln {
                    return Err(CoreError::dimension_mismatch(
                        ln,
                        fx.len().min(fy.len()).min(fz.len()),
                        "YifanHuRepulsion<Exact>::accumulate_level_repulsion",
                    ));
                }
                for i in 0..ln {
                    let xi = x[i];
                    let yi = y[i];
                    let zi = z[i];
                    let mut acc_x = 0.0_f64;
                    let mut acc_y = 0.0_f64;
                    let mut acc_z = 0.0_f64;
                    for j in (i + 1)..ln {
                        let dx = xi - x[j];
                        let dy = yi - y[j];
                        let dz = zi - z[j];
                        let mult = rep_scale / (dx * dx + dy * dy + dz * dz + eps_sq);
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
                YifanHuLevelCoords::Soa3d { x, y, z },
                ForceBufferMut::Interleaved {
                    values: forces,
                    num_nodes,
                    dims,
                },
            ) => {
                let ln = x.len();
                if dims != 3 || num_nodes != ln || forces.len() != ln * 3 {
                    return Err(CoreError::dimension_mismatch(
                        ln * 3,
                        forces.len(),
                        "YifanHuRepulsion<Exact>::accumulate_level_repulsion",
                    ));
                }
                for i in 0..ln {
                    let xi = x[i];
                    let yi = y[i];
                    let zi = z[i];
                    let mut acc_x = 0.0_f64;
                    let mut acc_y = 0.0_f64;
                    let mut acc_z = 0.0_f64;
                    for j in (i + 1)..ln {
                        let dx = xi - x[j];
                        let dy = yi - y[j];
                        let dz = zi - z[j];
                        let mult = rep_scale / (dx * dx + dy * dy + dz * dz + eps_sq);
                        let fx = mult * dx;
                        let fy = mult * dy;
                        let fz = mult * dz;
                        acc_x += fx;
                        acc_y += fy;
                        acc_z += fz;
                        forces[3 * j] -= fx;
                        forces[3 * j + 1] -= fy;
                        forces[3 * j + 2] -= fz;
                    }
                    forces[3 * i] += acc_x;
                    forces[3 * i + 1] += acc_y;
                    forces[3 * i + 2] += acc_z;
                }
            }
            (
                YifanHuLevelCoords::FlatNd {
                    coords: c,
                    num_active,
                    dims,
                },
                ForceBufferMut::Interleaved {
                    values: forces,
                    num_nodes,
                    dims: buf_dims,
                },
            ) => {
                let expected = num_active * dims;
                if num_nodes != num_active || buf_dims != dims || forces.len() != expected {
                    return Err(CoreError::dimension_mismatch(
                        expected,
                        forces.len(),
                        "YifanHuRepulsion<Exact>::accumulate_level_repulsion",
                    ));
                }
                for i in 0..num_active {
                    let base_i = i * dims;
                    for j in (i + 1)..num_active {
                        let base_j = j * dims;
                        let mut dist_sq = 0.0_f64;
                        for axis in 0..dims {
                            let delta = c[base_i + axis] - c[base_j + axis];
                            dist_sq += delta * delta;
                        }
                        let mult = rep_scale / (dist_sq + eps_sq);
                        for axis in 0..dims {
                            let f = mult * (c[base_i + axis] - c[base_j + axis]);
                            forces[base_i + axis] += f;
                            forces[base_j + axis] -= f;
                        }
                    }
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "YifanHuRepulsion<Exact> buffer layout mismatch",
                ));
            }
        }
        Ok(())
    }
}
