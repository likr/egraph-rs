use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, EuclideanStorageMut, EuclideanStorageRef, Scalar,
};

use super::coincident::{
    coincident_pair_dir_2d, coincident_pair_dir_3d, coincident_pair_dir_nd_into,
};
use super::config::StressMajorizationConfig;
use super::pcg::PcgWorkspace;
use super::strategy::{EuclideanPcg, StressMajorizationStrategy};
use super::stress_helpers::{compute_stress_euclidean, euclid_norm_diff_axis_major, norm3_f64};

/// Internal workspace state for [`EuclideanPcg`].
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct EuclideanPcgState {
    l_w: Vec<f64>,
    rhs_x: Vec<f64>,
    rhs_y: Vec<f64>,
    sol_x: Vec<f64>,
    sol_y: Vec<f64>,
    nd_rhs: Vec<f64>,
    nd_sol: Vec<f64>,
    escape_dir: Vec<f64>,
    pcg: PcgWorkspace,
    locked_dim: Option<usize>,
}

impl<L: EuclideanLayout> StressMajorizationStrategy<L> for EuclideanPcg {
    type State = EuclideanPcgState;

    fn init_state(&self, num_nodes: usize, weights: &[f64]) -> CoreResult<Self::State> {
        let expected = num_nodes
            .checked_mul(num_nodes)
            .ok_or_else(|| CoreError::invalid_input("Laplacian matrix dimension overflow"))?;
        if weights.len() != expected {
            return Err(CoreError::dimension_mismatch(
                expected,
                weights.len(),
                "EuclideanPcg::init_state",
            ));
        }
        let mut l_w = vec![0.0_f64; expected];
        for i in 0..num_nodes {
            let row = i * num_nodes;
            for j in (i + 1)..num_nodes {
                let w = weights[row + j];
                if w > 0.0 {
                    l_w[row + j] = -w;
                    l_w[j * num_nodes + i] = -w;
                    l_w[row + i] += w;
                    l_w[j * num_nodes + j] += w;
                }
            }
        }
        Ok(EuclideanPcgState {
            l_w,
            rhs_x: Vec::new(),
            rhs_y: Vec::new(),
            sol_x: Vec::new(),
            sol_y: Vec::new(),
            nd_rhs: Vec::new(),
            nd_sol: Vec::new(),
            escape_dir: Vec::new(),
            pcg: PcgWorkspace::new(num_nodes),
            locked_dim: None,
        })
    }

    fn validate_target(&self, state: &Self::State, num_nodes: usize, target: &L) -> CoreResult<()> {
        if target.len() != num_nodes {
            return Err(CoreError::dimension_mismatch(
                num_nodes,
                target.len(),
                "StressMajorizationSolver::validate_target",
            ));
        }
        let dims = target.dims();
        if dims == 0 {
            return Err(CoreError::invalid_input("Layout dims must be >= 1"));
        }
        if let Some(prev) = state.locked_dim
            && prev != dims
        {
            return Err(CoreError::dimension_mismatch(
                prev,
                dims,
                "StressMajorizationSolver::validate_target::dims",
            ));
        }
        target.validate_finite()
    }

    fn compute_stress(
        &self,
        _state: &Self::State,
        num_nodes: usize,
        dists: &[f64],
        weights: &[f64],
        layout: &L,
    ) -> CoreResult<f64> {
        compute_stress_euclidean(num_nodes, dists, weights, layout)
    }

    fn step(
        &self,
        state: &mut Self::State,
        num_nodes: usize,
        dists: &[f64],
        weights: &[f64],
        config: &StressMajorizationConfig,
        _prev_stress: f64,
        layout: &mut L,
    ) -> CoreResult<Option<f64>> {
        let d = layout.dims();
        if state.locked_dim.is_none() {
            state.locked_dim = Some(d);
        }
        let n = num_nodes;
        if n <= 1 {
            return Ok(None);
        }

        let pcg_max = config.pcg_max_iterations.unwrap_or((2 * n).max(16));
        let min_norm = config.min_norm;

        match layout.as_euclidean_storage() {
            EuclideanStorageRef::Soa2d { x, y } => {
                if state.rhs_x.len() != n {
                    state.rhs_x.resize(n, 0.0);
                    state.rhs_y.resize(n, 0.0);
                    state.sol_x.resize(n, 0.0);
                    state.sol_y.resize(n, 0.0);
                }
                state.rhs_x.fill(0.0);
                state.rhs_y.fill(0.0);
                for i in 0..n {
                    state.sol_x[i] = x[i].to_f64();
                    state.sol_y[i] = y[i].to_f64();
                }
                for i in 0..n {
                    let xi = state.sol_x[i];
                    let yi = state.sol_y[i];
                    let row_off = i * n;
                    for j in (i + 1)..n {
                        let w = weights[row_off + j];
                        if w <= 0.0 {
                            continue;
                        }
                        let d_target = dists[row_off + j];
                        let dx = xi - state.sol_x[j];
                        let dy = yi - state.sol_y[j];
                        let norm = dx.hypot(dy);
                        if norm >= min_norm && norm.is_finite() {
                            let f = w * d_target / norm;
                            let fx = f * dx;
                            let fy = f * dy;
                            state.rhs_x[i] += fx;
                            state.rhs_x[j] -= fx;
                            state.rhs_y[i] += fy;
                            state.rhs_y[j] -= fy;
                        } else if config.coincident_escape && norm.is_finite() && d_target > 0.0 {
                            let (ux, uy) = coincident_pair_dir_2d(i, j);
                            let f = w * d_target;
                            let fx = f * ux;
                            let fy = f * uy;
                            state.rhs_x[i] += fx;
                            state.rhs_x[j] -= fx;
                            state.rhs_y[i] += fy;
                            state.rhs_y[j] -= fy;
                        }
                    }
                }
                state.pcg.solve_dense_symmetric(
                    &state.l_w,
                    &state.rhs_x,
                    &mut state.sol_x,
                    config.pcg_tolerance,
                    pcg_max,
                )?;
                state.pcg.solve_dense_symmetric(
                    &state.l_w,
                    &state.rhs_y,
                    &mut state.sol_y,
                    config.pcg_tolerance,
                    pcg_max,
                )?;
                if let EuclideanStorageMut::Soa2d { x: xm, y: ym } =
                    layout.as_euclidean_storage_mut()
                {
                    for i in 0..n {
                        let nx = L::Scalar::from_f64(state.sol_x[i]);
                        let ny = L::Scalar::from_f64(state.sol_y[i]);
                        if nx.is_finite() {
                            xm[i] = nx;
                        }
                        if ny.is_finite() {
                            ym[i] = ny;
                        }
                    }
                }
            }
            EuclideanStorageRef::Soa3d { x, y, z } => {
                let needed = n
                    .checked_mul(3)
                    .ok_or_else(|| CoreError::invalid_input("Layout3d buffer size overflow"))?;
                if state.nd_rhs.len() != needed {
                    state.nd_rhs.resize(needed, 0.0);
                    state.nd_sol.resize(needed, 0.0);
                }
                state.nd_rhs.fill(0.0);
                for i in 0..n {
                    state.nd_sol[i] = x[i].to_f64();
                    state.nd_sol[n + i] = y[i].to_f64();
                    state.nd_sol[2 * n + i] = z[i].to_f64();
                }
                for i in 0..n {
                    let row_off = i * n;
                    for j in (i + 1)..n {
                        let w = weights[row_off + j];
                        if w <= 0.0 {
                            continue;
                        }
                        let d_target = dists[row_off + j];
                        let dx = state.nd_sol[i] - state.nd_sol[j];
                        let dy = state.nd_sol[n + i] - state.nd_sol[n + j];
                        let dz = state.nd_sol[2 * n + i] - state.nd_sol[2 * n + j];
                        let norm = norm3_f64(dx, dy, dz);
                        if norm >= min_norm && norm.is_finite() {
                            let f = w * d_target / norm;
                            let fx = f * dx;
                            let fy = f * dy;
                            let fz = f * dz;
                            state.nd_rhs[i] += fx;
                            state.nd_rhs[j] -= fx;
                            state.nd_rhs[n + i] += fy;
                            state.nd_rhs[n + j] -= fy;
                            state.nd_rhs[2 * n + i] += fz;
                            state.nd_rhs[2 * n + j] -= fz;
                        } else if config.coincident_escape && norm.is_finite() && d_target > 0.0 {
                            let (ux, uy, uz) = coincident_pair_dir_3d(i, j);
                            let f = w * d_target;
                            let fx = f * ux;
                            let fy = f * uy;
                            let fz = f * uz;
                            state.nd_rhs[i] += fx;
                            state.nd_rhs[j] -= fx;
                            state.nd_rhs[n + i] += fy;
                            state.nd_rhs[n + j] -= fy;
                            state.nd_rhs[2 * n + i] += fz;
                            state.nd_rhs[2 * n + j] -= fz;
                        }
                    }
                }
                for a in 0..3 {
                    let off = a * n;
                    state.pcg.solve_dense_symmetric(
                        &state.l_w,
                        &state.nd_rhs[off..off + n],
                        &mut state.nd_sol[off..off + n],
                        config.pcg_tolerance,
                        pcg_max,
                    )?;
                }
                if let EuclideanStorageMut::Soa3d {
                    x: xm,
                    y: ym,
                    z: zm,
                } = layout.as_euclidean_storage_mut()
                {
                    for i in 0..n {
                        let nx = L::Scalar::from_f64(state.nd_sol[i]);
                        let ny = L::Scalar::from_f64(state.nd_sol[n + i]);
                        let nz = L::Scalar::from_f64(state.nd_sol[2 * n + i]);
                        if nx.is_finite() {
                            xm[i] = nx;
                        }
                        if ny.is_finite() {
                            ym[i] = ny;
                        }
                        if nz.is_finite() {
                            zm[i] = nz;
                        }
                    }
                }
            }
            EuclideanStorageRef::FlatNd { coords, dims, .. } => {
                let needed = n
                    .checked_mul(dims)
                    .ok_or_else(|| CoreError::invalid_input("LayoutNd buffer size overflow"))?;
                if state.nd_rhs.len() != needed {
                    state.nd_rhs.resize(needed, 0.0);
                    state.nd_sol.resize(needed, 0.0);
                }
                if config.coincident_escape && state.escape_dir.len() != dims {
                    state.escape_dir.resize(dims, 0.0);
                }
                state.nd_rhs.fill(0.0);
                for i in 0..n {
                    let base = i * dims;
                    for a in 0..dims {
                        state.nd_sol[a * n + i] = coords[base + a].to_f64();
                    }
                }
                for i in 0..n {
                    let row_off = i * n;
                    for j in (i + 1)..n {
                        let w = weights[row_off + j];
                        if w <= 0.0 {
                            continue;
                        }
                        let d_target = dists[row_off + j];
                        let norm = euclid_norm_diff_axis_major(&state.nd_sol, n, dims, i, j);
                        if norm >= min_norm && norm.is_finite() {
                            let f = w * d_target / norm;
                            for a in 0..dims {
                                let off = a * n;
                                let fa = f * (state.nd_sol[off + i] - state.nd_sol[off + j]);
                                state.nd_rhs[off + i] += fa;
                                state.nd_rhs[off + j] -= fa;
                            }
                        } else if config.coincident_escape && norm.is_finite() && d_target > 0.0 {
                            coincident_pair_dir_nd_into(i, j, &mut state.escape_dir[..dims]);
                            let f = w * d_target;
                            for a in 0..dims {
                                let off = a * n;
                                let fa = f * state.escape_dir[a];
                                state.nd_rhs[off + i] += fa;
                                state.nd_rhs[off + j] -= fa;
                            }
                        }
                    }
                }
                for a in 0..dims {
                    let off = a * n;
                    state.pcg.solve_dense_symmetric(
                        &state.l_w,
                        &state.nd_rhs[off..off + n],
                        &mut state.nd_sol[off..off + n],
                        config.pcg_tolerance,
                        pcg_max,
                    )?;
                }
                if let EuclideanStorageMut::FlatNd { coords: cm, .. } =
                    layout.as_euclidean_storage_mut()
                {
                    for i in 0..n {
                        let base = i * dims;
                        for a in 0..dims {
                            let nv = L::Scalar::from_f64(state.nd_sol[a * n + i]);
                            if nv.is_finite() {
                                cm[base + a] = nv;
                            }
                        }
                    }
                }
            }
        }

        let new_stress = compute_stress_euclidean(n, dists, weights, layout)?;
        Ok(Some(new_stress))
    }
}
