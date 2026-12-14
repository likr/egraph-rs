use std::fmt;

use egraph_core::{CoreError, CoreResult, DeterministicRng, ForceBufferMut, RiemannianLayout};

use crate::backend::Exact;

use super::barnes_hut::{FrBarnesHut2dState, FrBarnesHut3dState};
use super::grid::{FrGrid2dState, FrGrid3dState};

/// Open repulsion backend trait for [`FruchtermanReingoldSolver`](super::FruchtermanReingoldSolver).
///
/// Implementations are provided for:
/// - [`Exact`] across all [`RiemannianLayout`] targets ([`Layout2d`](egraph_core::Layout2d), [`Layout3d`](egraph_core::Layout3d), [`LayoutNd`](egraph_core::LayoutNd),
///   [`ManifoldLayout2d`](egraph_core::ManifoldLayout2d), and external spaces such as `SurfaceLayout`).
/// - [`BarnesHut`](crate::BarnesHut), [`Grid`](crate::Grid), and [`FrBackend`](crate::FrBackend) strictly on [`Layout2d`](egraph_core::Layout2d) and [`Layout3d`](egraph_core::Layout3d)
///   (passing [`BarnesHut`](crate::BarnesHut), [`Grid`](crate::Grid), or [`FrBackend`](crate::FrBackend) with [`LayoutNd`](egraph_core::LayoutNd)
///   or [`ManifoldLayout2d`](egraph_core::ManifoldLayout2d) is rejected at compile time).
///
/// External crates (such as `egraph-surface`) may implement this trait for custom spaces and
/// geodesic repulsion backends without modifying `egraph-layout-force`.
pub trait FrRepulsion<L: RiemannianLayout + ?Sized> {
    /// Backend-owned scratch state (e.g. spatial trees or grid buffers; no unused tree fields in
    /// [`Exact`]).
    type State: fmt::Debug;

    /// Validates backend configuration before constructing a solver.
    fn validate(&self) -> CoreResult<()>;

    /// Initializes backend-specific scratch state for `num_nodes` vertices.
    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State>;

    /// Configures numerical coincidence and softening thresholds on backend state.
    fn configure_numerics(
        &self,
        _state: &mut Self::State,
        _coincident_dist_sq: f64,
        _coincident_perturb_dist: f64,
        _bh_eps_sq: f64,
    ) -> CoreResult<()> {
        Ok(())
    }

    /// Accumulates repulsive forces into `disp` (native SoA or row-major interleaved view).
    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &L,
        k: f64,
        iter: usize,
        rng: &mut DeterministicRng,
        disp: ForceBufferMut<'_>,
    ) -> CoreResult<()>;
}

/// Scratch state for [`Exact`] repulsion in [`FruchtermanReingoldSolver`](super::FruchtermanReingoldSolver).
#[derive(Debug, Clone)]
pub struct FrExactState {
    coincident_dist_sq: f64,
    coincident_perturb_dist: f64,
    log_ij: Vec<f64>,
    log_ji: Vec<f64>,
    delta_buf: Vec<f64>,
}

impl Default for FrExactState {
    fn default() -> Self {
        Self {
            coincident_dist_sq: 1e-24,
            coincident_perturb_dist: 1e-6,
            log_ij: Vec::new(),
            log_ji: Vec::new(),
            delta_buf: Vec::new(),
        }
    }
}

/// Scratch state for [`FrBackend`](crate::FrBackend) in 2D [`FruchtermanReingoldSolver`](super::FruchtermanReingoldSolver).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum FrDynamic2dState {
    Exact(FrExactState),
    BarnesHut(FrBarnesHut2dState),
    Grid(FrGrid2dState),
}

/// Scratch state for [`FrBackend`](crate::FrBackend) in 3D [`FruchtermanReingoldSolver`](super::FruchtermanReingoldSolver).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum FrDynamic3dState {
    Exact(FrExactState),
    BarnesHut(Box<FrBarnesHut3dState>),
    Grid(FrGrid3dState),
}

impl<L: RiemannianLayout> FrRepulsion<L> for Exact {
    type State = FrExactState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    #[inline]
    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(FrExactState::default())
    }

    fn configure_numerics(
        &self,
        state: &mut Self::State,
        coincident_dist_sq: f64,
        coincident_perturb_dist: f64,
        _bh_eps_sq: f64,
    ) -> CoreResult<()> {
        state.coincident_dist_sq = coincident_dist_sq;
        state.coincident_perturb_dist = coincident_perturb_dist;
        Ok(())
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &L,
        k: f64,
        _iter: usize,
        rng: &mut DeterministicRng,
        disp: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.tangent_dim();
        disp.validate_shape(n, dims, "FrRepulsion<Exact>::accumulate_repulsion")?;
        if n < 2 {
            return Ok(());
        }

        let k_sq = k * k;
        let coincident_dist_sq = state.coincident_dist_sq;
        let coincident_perturb_dist = state.coincident_perturb_dist;

        match disp {
            ForceBufferMut::Soa2d {
                x: disp_x,
                y: disp_y,
            } => {
                let mut log_ij = [0.0_f64; 2];
                let mut log_ji = [0.0_f64; 2];
                for i in 0..n {
                    for j in (i + 1)..n {
                        layout.log_map_into(i, j, &mut log_ij)?;
                        layout.log_map_into(j, i, &mut log_ji)?;
                        let d_sq = log_ij[0] * log_ij[0] + log_ij[1] * log_ij[1];
                        if d_sq > coincident_dist_sq {
                            let mult = k_sq / d_sq;
                            disp_x[i] -= mult * log_ij[0];
                            disp_y[i] -= mult * log_ij[1];
                            disp_x[j] -= mult * log_ji[0];
                            disp_y[j] -= mult * log_ji[1];
                        } else {
                            let c0 = rng.next_f64() - 0.5;
                            let c1 = rng.next_f64() - 0.5;
                            let norm = (c0 * c0 + c1 * c1).sqrt();
                            let mag = k_sq / coincident_perturb_dist;
                            if norm > 1e-12 {
                                let scale = mag / norm;
                                let fx = scale * c0;
                                let fy = scale * c1;
                                disp_x[i] += fx;
                                disp_y[i] += fy;
                                disp_x[j] -= fx;
                                disp_y[j] -= fy;
                            } else {
                                disp_x[i] += mag;
                                disp_x[j] -= mag;
                            }
                        }
                    }
                }
            }
            ForceBufferMut::Soa3d {
                x: disp_x,
                y: disp_y,
                z: disp_z,
            } => {
                let mut log_ij = [0.0_f64; 3];
                let mut log_ji = [0.0_f64; 3];
                for i in 0..n {
                    for j in (i + 1)..n {
                        layout.log_map_into(i, j, &mut log_ij)?;
                        layout.log_map_into(j, i, &mut log_ji)?;
                        let d_sq =
                            log_ij[0] * log_ij[0] + log_ij[1] * log_ij[1] + log_ij[2] * log_ij[2];
                        if d_sq > coincident_dist_sq {
                            let mult = k_sq / d_sq;
                            disp_x[i] -= mult * log_ij[0];
                            disp_y[i] -= mult * log_ij[1];
                            disp_z[i] -= mult * log_ij[2];
                            disp_x[j] -= mult * log_ji[0];
                            disp_y[j] -= mult * log_ji[1];
                            disp_z[j] -= mult * log_ji[2];
                        } else {
                            let c0 = rng.next_f64() - 0.5;
                            let c1 = rng.next_f64() - 0.5;
                            let c2 = rng.next_f64() - 0.5;
                            let norm = (c0 * c0 + c1 * c1 + c2 * c2).sqrt();
                            let mag = k_sq / coincident_perturb_dist;
                            if norm > 1e-12 {
                                let scale = mag / norm;
                                let fx = scale * c0;
                                let fy = scale * c1;
                                let fz = scale * c2;
                                disp_x[i] += fx;
                                disp_y[i] += fy;
                                disp_z[i] += fz;
                                disp_x[j] -= fx;
                                disp_y[j] -= fy;
                                disp_z[j] -= fz;
                            } else {
                                disp_x[i] += mag;
                                disp_x[j] -= mag;
                            }
                        }
                    }
                }
            }
            ForceBufferMut::Interleaved { values: disp, .. } => {
                state.log_ij.resize(dims, 0.0);
                state.log_ji.resize(dims, 0.0);
                state.delta_buf.resize(dims, 0.0);
                for i in 0..n {
                    let base_i = i * dims;
                    for j in (i + 1)..n {
                        let base_j = j * dims;
                        layout.log_map_into(i, j, &mut state.log_ij)?;
                        layout.log_map_into(j, i, &mut state.log_ji)?;
                        let mut d_sq = 0.0_f64;
                        for &v in &state.log_ij {
                            d_sq += v * v;
                        }
                        if d_sq > coincident_dist_sq {
                            let mult = k_sq / d_sq;
                            for d in 0..dims {
                                disp[base_i + d] -= mult * state.log_ij[d];
                                disp[base_j + d] -= mult * state.log_ji[d];
                            }
                        } else {
                            let mut norm_sq = 0.0_f64;
                            for slot in &mut state.delta_buf {
                                let c = rng.next_f64() - 0.5;
                                *slot = c;
                                norm_sq += c * c;
                            }
                            let norm = norm_sq.sqrt();
                            let mag = k_sq / coincident_perturb_dist;
                            if norm > 1e-12 {
                                let scale = mag / norm;
                                for d in 0..dims {
                                    let f = scale * state.delta_buf[d];
                                    disp[base_i + d] += f;
                                    disp[base_j + d] -= f;
                                }
                            } else {
                                disp[base_i] += mag;
                                disp[base_j] -= mag;
                            }
                        }
                    }
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "FrRepulsion<Exact> buffer layout mismatch",
                ));
            }
        }
        Ok(())
    }
}
