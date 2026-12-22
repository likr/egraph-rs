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
    active_pairs: Option<Vec<(u32, u32)>>,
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

#[inline]
fn for_each_active_pair<F: FnMut(usize, usize, f64)>(
    n: usize,
    weights: &[f64],
    active_pairs: Option<&[(u32, u32)]>,
    mut f: F,
) {
    if let Some(pairs) = active_pairs {
        for &(i32, j32) in pairs {
            let (i, j) = (i32 as usize, j32 as usize);
            f(i, j, weights[i * n + j]);
        }
    } else {
        for i in 0..n {
            let row_off = i * n;
            for j in (i + 1)..n {
                let w = weights[row_off + j];
                if w > 0.0 {
                    f(i, j, w);
                }
            }
        }
    }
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
        let mut nnz_upper = 0usize;
        for i in 0..num_nodes {
            let row = i * num_nodes;
            for j in (i + 1)..num_nodes {
                let w = weights[row + j];
                if w > 0.0 {
                    l_w[row + j] = -w;
                    l_w[j * num_nodes + i] = -w;
                    l_w[row + i] += w;
                    l_w[j * num_nodes + j] += w;
                    nnz_upper += 1;
                }
            }
        }
        let total_upper = num_nodes.saturating_mul(num_nodes.saturating_sub(1)) / 2;
        let active_pairs = if nnz_upper < total_upper && u32::try_from(num_nodes).is_ok() {
            let mut pairs = Vec::with_capacity(nnz_upper);
            for i in 0..num_nodes {
                let row = i * num_nodes;
                for j in (i + 1)..num_nodes {
                    if weights[row + j] > 0.0 {
                        pairs.push((i as u32, j as u32));
                    }
                }
            }
            Some(pairs)
        } else {
            None
        };
        Ok(EuclideanPcgState {
            l_w,
            active_pairs,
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
        let coincident_escape = config.coincident_escape;
        let active_pairs = state.active_pairs.as_deref();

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
                let sol_x = &state.sol_x;
                let sol_y = &state.sol_y;
                let rhs_x = &mut state.rhs_x;
                let rhs_y = &mut state.rhs_y;
                for_each_active_pair(n, weights, active_pairs, |i, j, w| {
                    let d_target = dists[i * n + j];
                    let dx = sol_x[i] - sol_x[j];
                    let dy = sol_y[i] - sol_y[j];
                    let norm = dx.hypot(dy);
                    if norm >= min_norm && norm.is_finite() {
                        let f = w * d_target / norm;
                        let fx = f * dx;
                        let fy = f * dy;
                        rhs_x[i] += fx;
                        rhs_x[j] -= fx;
                        rhs_y[i] += fy;
                        rhs_y[j] -= fy;
                    } else if coincident_escape && norm.is_finite() && d_target > 0.0 {
                        let (ux, uy) = coincident_pair_dir_2d(i, j);
                        let f = w * d_target;
                        let fx = f * ux;
                        let fy = f * uy;
                        rhs_x[i] += fx;
                        rhs_x[j] -= fx;
                        rhs_y[i] += fy;
                        rhs_y[j] -= fy;
                    }
                });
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
                let nd_sol = &state.nd_sol;
                let nd_rhs = &mut state.nd_rhs;
                for_each_active_pair(n, weights, active_pairs, |i, j, w| {
                    let d_target = dists[i * n + j];
                    let dx = nd_sol[i] - nd_sol[j];
                    let dy = nd_sol[n + i] - nd_sol[n + j];
                    let dz = nd_sol[2 * n + i] - nd_sol[2 * n + j];
                    let norm = norm3_f64(dx, dy, dz);
                    if norm >= min_norm && norm.is_finite() {
                        let f = w * d_target / norm;
                        let fx = f * dx;
                        let fy = f * dy;
                        let fz = f * dz;
                        nd_rhs[i] += fx;
                        nd_rhs[j] -= fx;
                        nd_rhs[n + i] += fy;
                        nd_rhs[n + j] -= fy;
                        nd_rhs[2 * n + i] += fz;
                        nd_rhs[2 * n + j] -= fz;
                    } else if coincident_escape && norm.is_finite() && d_target > 0.0 {
                        let (ux, uy, uz) = coincident_pair_dir_3d(i, j);
                        let f = w * d_target;
                        let fx = f * ux;
                        let fy = f * uy;
                        let fz = f * uz;
                        nd_rhs[i] += fx;
                        nd_rhs[j] -= fx;
                        nd_rhs[n + i] += fy;
                        nd_rhs[n + j] -= fy;
                        nd_rhs[2 * n + i] += fz;
                        nd_rhs[2 * n + j] -= fz;
                    }
                });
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
                if coincident_escape && state.escape_dir.len() != dims {
                    state.escape_dir.resize(dims, 0.0);
                }
                state.nd_rhs.fill(0.0);
                for i in 0..n {
                    let base = i * dims;
                    for a in 0..dims {
                        state.nd_sol[a * n + i] = coords[base + a].to_f64();
                    }
                }
                let nd_sol = &state.nd_sol;
                let nd_rhs = &mut state.nd_rhs;
                let escape_dir = &mut state.escape_dir;
                for_each_active_pair(n, weights, active_pairs, |i, j, w| {
                    let d_target = dists[i * n + j];
                    let norm = euclid_norm_diff_axis_major(nd_sol, n, dims, i, j);
                    if norm >= min_norm && norm.is_finite() {
                        let f = w * d_target / norm;
                        for a in 0..dims {
                            let off = a * n;
                            let fa = f * (nd_sol[off + i] - nd_sol[off + j]);
                            nd_rhs[off + i] += fa;
                            nd_rhs[off + j] -= fa;
                        }
                    } else if coincident_escape && norm.is_finite() && d_target > 0.0 {
                        coincident_pair_dir_nd_into(i, j, &mut escape_dir[..dims]);
                        let f = w * d_target;
                        for (a, &dir_a) in escape_dir[..dims].iter().enumerate() {
                            let off = a * n;
                            let fa = f * dir_a;
                            nd_rhs[off + i] += fa;
                            nd_rhs[off + j] -= fa;
                        }
                    }
                });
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
