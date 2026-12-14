use std::fmt;

use egraph_core::{
    CoreError, CoreResult, ForceBufferMut, ForceBufferRef, LayoutStorage, RiemannianLayout,
};

/// Parameters passed to [`FrStepKernels::compute_attraction_and_gravity`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct FrAttractionParams<'a> {
    /// Canonical undirected edge source indices.
    pub edges_u: &'a [u32],
    /// Canonical undirected edge target indices.
    pub edges_v: &'a [u32],
    /// Canonical undirected edge weights.
    pub edges_w: &'a [f64],
    /// Optimal pairwise distance $k$.
    pub k: f64,
    /// Barycentric gravity coefficient.
    pub gravity: f64,
    /// Maximum number of anchor vertices sampled for $O(N)$ Riemannian gravity.
    pub gravity_anchor_limit: usize,
}

impl<'a> FrAttractionParams<'a> {
    /// Creates a new [`FrAttractionParams`].
    #[inline]
    pub fn new(
        edges_u: &'a [u32],
        edges_v: &'a [u32],
        edges_w: &'a [f64],
        k: f64,
        gravity: f64,
        gravity_anchor_limit: usize,
    ) -> Self {
        Self {
            edges_u,
            edges_v,
            edges_w,
            k,
            gravity,
            gravity_anchor_limit,
        }
    }
}

/// Open attraction, gravity, and temperature-clamped update kernel trait for
/// [`FruchtermanReingoldSolver`](super::FruchtermanReingoldSolver).
pub trait FrStepKernels<L: LayoutStorage + ?Sized> {
    /// Kernel-owned scratch state.
    type State: fmt::Debug;

    /// Validates kernel configuration before constructing a solver.
    fn validate(&self) -> CoreResult<()>;

    /// Initializes kernel-specific scratch state for `num_nodes` vertices.
    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State>;

    /// Accumulates attractive edge forces and gravity into `disp`.
    fn compute_attraction_and_gravity(
        &self,
        state: &mut Self::State,
        layout: &L,
        params: &FrAttractionParams<'_>,
        disp: ForceBufferMut<'_>,
    ) -> CoreResult<()>;

    /// Applies temperature-clamped displacement updates to `layout` using `disp`.
    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut L,
        disp: ForceBufferRef<'_>,
        temp: f64,
    ) -> CoreResult<()>;
}

/// Scratch state for [`BasicFrKernels`].
#[derive(Debug, Clone, Default)]
pub struct BasicFrKernelsState {
    log_ij: Vec<f64>,
    log_ji: Vec<f64>,
    delta_buf: Vec<f64>,
}

/// Default pure-Rust Fruchterman–Reingold attraction, gravity, and exponential-map update kernels.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BasicFrKernels;

impl BasicFrKernels {
    /// Creates a new [`BasicFrKernels`].
    #[inline]
    pub fn new() -> Self {
        Self
    }
}

#[inline]
fn map_exp_error(err: CoreError) -> CoreError {
    match err {
        CoreError::NonFiniteValue { context } => CoreError::numerical_breakdown(format!(
            "FruchtermanReingoldSolver coordinates became non-finite ({context})"
        )),
        other => other,
    }
}

impl<L: RiemannianLayout> FrStepKernels<L> for BasicFrKernels {
    type State = BasicFrKernelsState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    #[inline]
    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(BasicFrKernelsState::default())
    }

    fn compute_attraction_and_gravity(
        &self,
        state: &mut Self::State,
        layout: &L,
        params: &FrAttractionParams<'_>,
        disp: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.tangent_dim();
        disp.validate_shape(n, dims, "BasicFrKernels::compute_attraction_and_gravity")?;
        if n == 0 {
            return Ok(());
        }

        let inv_k = 1.0 / params.k;
        match disp {
            ForceBufferMut::Soa2d {
                x: disp_x,
                y: disp_y,
            } => {
                let mut log_ij = [0.0_f64; 2];
                let mut log_ji = [0.0_f64; 2];
                for idx in 0..params.edges_u.len() {
                    let u = params.edges_u[idx] as usize;
                    let v = params.edges_v[idx] as usize;
                    let w = params.edges_w[idx];
                    if w == 0.0 {
                        continue;
                    }
                    layout.log_map_into(u, v, &mut log_ij)?;
                    layout.log_map_into(v, u, &mut log_ji)?;
                    let d_sq = log_ij[0] * log_ij[0] + log_ij[1] * log_ij[1];
                    let factor = w * d_sq.sqrt() * inv_k;
                    disp_x[u] += factor * log_ij[0];
                    disp_y[u] += factor * log_ij[1];
                    disp_x[v] += factor * log_ji[0];
                    disp_y[v] += factor * log_ji[1];
                }
                if params.gravity > 0.0 {
                    let anchors = n.min(params.gravity_anchor_limit);
                    let scale_g = params.gravity / (anchors as f64);
                    for i in 0..n {
                        for m in 0..anchors {
                            let anchor = (m * n) / anchors;
                            if anchor == i {
                                continue;
                            }
                            layout.log_map_into(i, anchor, &mut log_ij)?;
                            disp_x[i] += scale_g * log_ij[0];
                            disp_y[i] += scale_g * log_ij[1];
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
                for idx in 0..params.edges_u.len() {
                    let u = params.edges_u[idx] as usize;
                    let v = params.edges_v[idx] as usize;
                    let w = params.edges_w[idx];
                    if w == 0.0 {
                        continue;
                    }
                    layout.log_map_into(u, v, &mut log_ij)?;
                    layout.log_map_into(v, u, &mut log_ji)?;
                    let d_sq =
                        log_ij[0] * log_ij[0] + log_ij[1] * log_ij[1] + log_ij[2] * log_ij[2];
                    let factor = w * d_sq.sqrt() * inv_k;
                    disp_x[u] += factor * log_ij[0];
                    disp_y[u] += factor * log_ij[1];
                    disp_z[u] += factor * log_ij[2];
                    disp_x[v] += factor * log_ji[0];
                    disp_y[v] += factor * log_ji[1];
                    disp_z[v] += factor * log_ji[2];
                }
                if params.gravity > 0.0 {
                    let anchors = n.min(params.gravity_anchor_limit);
                    let scale_g = params.gravity / (anchors as f64);
                    for i in 0..n {
                        for m in 0..anchors {
                            let anchor = (m * n) / anchors;
                            if anchor == i {
                                continue;
                            }
                            layout.log_map_into(i, anchor, &mut log_ij)?;
                            disp_x[i] += scale_g * log_ij[0];
                            disp_y[i] += scale_g * log_ij[1];
                            disp_z[i] += scale_g * log_ij[2];
                        }
                    }
                }
            }
            ForceBufferMut::Interleaved { values, .. } => {
                state.log_ij.resize(dims, 0.0);
                state.log_ji.resize(dims, 0.0);
                for idx in 0..params.edges_u.len() {
                    let u = params.edges_u[idx] as usize;
                    let v = params.edges_v[idx] as usize;
                    let w = params.edges_w[idx];
                    if w == 0.0 {
                        continue;
                    }
                    layout.log_map_into(u, v, &mut state.log_ij)?;
                    layout.log_map_into(v, u, &mut state.log_ji)?;
                    let mut d_sq = 0.0_f64;
                    for &val in &state.log_ij {
                        d_sq += val * val;
                    }
                    let factor = w * d_sq.sqrt() * inv_k;
                    let base_u = u * dims;
                    let base_v = v * dims;
                    for d in 0..dims {
                        values[base_u + d] += factor * state.log_ij[d];
                        values[base_v + d] += factor * state.log_ji[d];
                    }
                }
                if params.gravity > 0.0 {
                    let anchors = n.min(params.gravity_anchor_limit);
                    let scale_g = params.gravity / (anchors as f64);
                    for i in 0..n {
                        let base_i = i * dims;
                        for m in 0..anchors {
                            let anchor = (m * n) / anchors;
                            if anchor == i {
                                continue;
                            }
                            layout.log_map_into(i, anchor, &mut state.log_ij)?;
                            for d in 0..dims {
                                values[base_i + d] += scale_g * state.log_ij[d];
                            }
                        }
                    }
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "BasicFrKernels attraction buffer layout mismatch",
                ));
            }
        }
        Ok(())
    }

    fn apply_update(
        &self,
        state: &mut Self::State,
        layout: &mut L,
        disp: ForceBufferRef<'_>,
        temp: f64,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.tangent_dim();
        disp.validate_shape(n, dims, "BasicFrKernels::apply_update")?;
        if n == 0 {
            return Ok(());
        }

        match disp {
            ForceBufferRef::Soa2d {
                x: disp_x,
                y: disp_y,
            } => {
                let mut delta = [0.0_f64; 2];
                for i in 0..n {
                    let fx = disp_x[i];
                    let fy = disp_y[i];
                    let len = (fx * fx + fy * fy).sqrt();
                    if len > 1e-24 && temp > 0.0 {
                        let scale = len.min(temp) / len;
                        delta[0] = fx * scale;
                        delta[1] = fy * scale;
                        layout.exp_map(i, &delta).map_err(map_exp_error)?;
                    }
                }
            }
            ForceBufferRef::Soa3d {
                x: disp_x,
                y: disp_y,
                z: disp_z,
            } => {
                let mut delta = [0.0_f64; 3];
                for i in 0..n {
                    let fx = disp_x[i];
                    let fy = disp_y[i];
                    let fz = disp_z[i];
                    let len = (fx * fx + fy * fy + fz * fz).sqrt();
                    if len > 1e-24 && temp > 0.0 {
                        let scale = len.min(temp) / len;
                        delta[0] = fx * scale;
                        delta[1] = fy * scale;
                        delta[2] = fz * scale;
                        layout.exp_map(i, &delta).map_err(map_exp_error)?;
                    }
                }
            }
            ForceBufferRef::Interleaved { values, .. } => {
                state.delta_buf.resize(dims, 0.0);
                for i in 0..n {
                    let base = i * dims;
                    let mut len_sq = 0.0_f64;
                    for d in 0..dims {
                        let v = values[base + d];
                        len_sq += v * v;
                    }
                    let len = len_sq.sqrt();
                    if len > 1e-24 && temp > 0.0 {
                        let scale = len.min(temp) / len;
                        for d in 0..dims {
                            state.delta_buf[d] = values[base + d] * scale;
                        }
                        layout.exp_map(i, &state.delta_buf).map_err(map_exp_error)?;
                    }
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "BasicFrKernels update buffer layout mismatch",
                ));
            }
        }
        Ok(())
    }
}
