use egraph_core::{CoreError, CoreResult, ForceBufferMut, ForceBufferRef, Graph, LayoutStorage};

use super::kernels::{
    BasicYifanHuKernels, BasicYifanHuKernelsState, YifanHuAttractionParams,
    YifanHuLevelStepOutcome, YifanHuLevelStepParams, YifanHuStepKernels,
};
use super::kernels_step::{step_2d_soa, step_3d_soa_coords, step_nd_interleaved};
use super::repulsion::YifanHuLevelCoords;

fn attraction_2d_soa(
    x: &[f64],
    y: &[f64],
    level_graph: &Graph<f64>,
    use_weights: bool,
    k_level: f64,
    fx: &mut [f64],
    fy: &mut [f64],
) {
    for u in 0..x.len() {
        let ux = x[u];
        let uy = y[u];
        let nbrs = level_graph.neighbors(u);
        let weights = level_graph.neighbor_weights(u);
        let mut ax = 0.0_f64;
        let mut ay = 0.0_f64;
        for (pos, &v_u32) in nbrs.iter().enumerate() {
            let v = v_u32 as usize;
            let w = if use_weights {
                weights.map_or(1.0, |ws| ws[pos])
            } else {
                1.0
            };
            if w == 0.0 {
                continue;
            }
            let dx = x[v] - ux;
            let dy = y[v] - uy;
            let mult = w * (dx.hypot(dy) / k_level);
            ax += mult * dx;
            ay += mult * dy;
        }
        fx[u] += ax;
        fy[u] += ay;
    }
}

fn attraction_2d_interleaved(
    x: &[f64],
    y: &[f64],
    level_graph: &Graph<f64>,
    use_weights: bool,
    k_level: f64,
    values: &mut [f64],
) {
    for u in 0..x.len() {
        let ux = x[u];
        let uy = y[u];
        let nbrs = level_graph.neighbors(u);
        let weights = level_graph.neighbor_weights(u);
        let mut ax = 0.0_f64;
        let mut ay = 0.0_f64;
        for (pos, &v_u32) in nbrs.iter().enumerate() {
            let v = v_u32 as usize;
            let w = if use_weights {
                weights.map_or(1.0, |ws| ws[pos])
            } else {
                1.0
            };
            if w == 0.0 {
                continue;
            }
            let dx = x[v] - ux;
            let dy = y[v] - uy;
            let mult = w * (dx.hypot(dy) / k_level);
            ax += mult * dx;
            ay += mult * dy;
        }
        values[2 * u] += ax;
        values[2 * u + 1] += ay;
    }
}

fn attraction_3d_interleaved(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    level_graph: &Graph<f64>,
    use_weights: bool,
    k_level: f64,
    forces: &mut [f64],
) {
    for u in 0..x.len() {
        let ux = x[u];
        let uy = y[u];
        let uz = z[u];
        let nbrs = level_graph.neighbors(u);
        let weights = level_graph.neighbor_weights(u);
        let mut ax = 0.0_f64;
        let mut ay = 0.0_f64;
        let mut az = 0.0_f64;
        for (pos, &v_u32) in nbrs.iter().enumerate() {
            let v = v_u32 as usize;
            let w = if use_weights {
                weights.map_or(1.0, |ws| ws[pos])
            } else {
                1.0
            };
            if w == 0.0 {
                continue;
            }
            let dx = x[v] - ux;
            let dy = y[v] - uy;
            let dz = z[v] - uz;
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            let mult = w * (d / k_level);
            ax += mult * dx;
            ay += mult * dy;
            az += mult * dz;
        }
        forces[3 * u] += ax;
        forces[3 * u + 1] += ay;
        forces[3 * u + 2] += az;
    }
}

#[allow(clippy::too_many_arguments)]
fn attraction_3d_soa(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    level_graph: &Graph<f64>,
    use_weights: bool,
    k_level: f64,
    fx: &mut [f64],
    fy: &mut [f64],
    fz: &mut [f64],
) {
    for u in 0..x.len() {
        let ux = x[u];
        let uy = y[u];
        let uz = z[u];
        let nbrs = level_graph.neighbors(u);
        let weights = level_graph.neighbor_weights(u);
        let mut ax = 0.0_f64;
        let mut ay = 0.0_f64;
        let mut az = 0.0_f64;
        for (pos, &v_u32) in nbrs.iter().enumerate() {
            let v = v_u32 as usize;
            let w = if use_weights {
                weights.map_or(1.0, |ws| ws[pos])
            } else {
                1.0
            };
            if w == 0.0 {
                continue;
            }
            let dx = x[v] - ux;
            let dy = y[v] - uy;
            let dz = z[v] - uz;
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            let mult = w * (d / k_level);
            ax += mult * dx;
            ay += mult * dy;
            az += mult * dz;
        }
        fx[u] += ax;
        fy[u] += ay;
        fz[u] += az;
    }
}

fn attraction_nd(
    coords: &[f64],
    ln: usize,
    dims: usize,
    level_graph: &Graph<f64>,
    use_weights: bool,
    k_level: f64,
    forces: &mut [f64],
) {
    for u in 0..ln {
        let base_u = u * dims;
        let nbrs = level_graph.neighbors(u);
        let weights = level_graph.neighbor_weights(u);
        for (pos, &v_u32) in nbrs.iter().enumerate() {
            let v = v_u32 as usize;
            let w = if use_weights {
                weights.map_or(1.0, |ws| ws[pos])
            } else {
                1.0
            };
            if w == 0.0 {
                continue;
            }
            let base_v = v * dims;
            let mut dist_sq = 0.0_f64;
            for axis in 0..dims {
                let delta = coords[base_v + axis] - coords[base_u + axis];
                dist_sq += delta * delta;
            }
            let mult = w * (dist_sq.sqrt() / k_level);
            for axis in 0..dims {
                let delta = coords[base_v + axis] - coords[base_u + axis];
                forces[base_u + axis] += mult * delta;
            }
        }
    }
}

impl<L: LayoutStorage + ?Sized> YifanHuStepKernels<L> for BasicYifanHuKernels {
    type State = BasicYifanHuKernelsState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    #[inline]
    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(BasicYifanHuKernelsState::default())
    }

    fn compute_level_attraction(
        &self,
        _state: &mut Self::State,
        params: &YifanHuAttractionParams<'_>,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        match (params.coords, forces) {
            (YifanHuLevelCoords::Soa2d { x, y }, ForceBufferMut::Soa2d { x: fx, y: fy }) => {
                let ln = x.len();
                if fx.len() != ln || fy.len() != ln {
                    return Err(CoreError::dimension_mismatch(
                        ln,
                        fx.len().min(fy.len()),
                        "BasicYifanHuKernels::compute_level_attraction",
                    ));
                }
                attraction_2d_soa(
                    x,
                    y,
                    params.level_graph,
                    params.use_weights,
                    params.optimal_distance,
                    fx,
                    fy,
                );
                Ok(())
            }
            (
                YifanHuLevelCoords::Soa2d { x, y },
                ForceBufferMut::Interleaved {
                    values,
                    num_nodes,
                    dims,
                },
            ) => {
                let ln = x.len();
                if dims != 2 || num_nodes != ln || values.len() != ln * 2 {
                    return Err(CoreError::dimension_mismatch(
                        ln * 2,
                        values.len(),
                        "BasicYifanHuKernels::compute_level_attraction",
                    ));
                }
                attraction_2d_interleaved(
                    x,
                    y,
                    params.level_graph,
                    params.use_weights,
                    params.optimal_distance,
                    values,
                );
                Ok(())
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
                        "BasicYifanHuKernels::compute_level_attraction",
                    ));
                }
                attraction_3d_soa(
                    x,
                    y,
                    z,
                    params.level_graph,
                    params.use_weights,
                    params.optimal_distance,
                    fx,
                    fy,
                    fz,
                );
                Ok(())
            }
            (
                YifanHuLevelCoords::Soa3d { x, y, z },
                ForceBufferMut::Interleaved {
                    values,
                    num_nodes,
                    dims,
                },
            ) => {
                let ln = x.len();
                if dims != 3 || num_nodes != ln || values.len() != ln * 3 {
                    return Err(CoreError::dimension_mismatch(
                        ln * 3,
                        values.len(),
                        "BasicYifanHuKernels::compute_level_attraction",
                    ));
                }
                attraction_3d_interleaved(
                    x,
                    y,
                    z,
                    params.level_graph,
                    params.use_weights,
                    params.optimal_distance,
                    values,
                );
                Ok(())
            }
            (
                YifanHuLevelCoords::FlatNd {
                    coords,
                    num_active,
                    dims,
                },
                ForceBufferMut::Interleaved {
                    values,
                    num_nodes,
                    dims: buf_dims,
                },
            ) => {
                if num_nodes != num_active || buf_dims != dims || values.len() != num_active * dims
                {
                    return Err(CoreError::dimension_mismatch(
                        num_active * dims,
                        values.len(),
                        "BasicYifanHuKernels::compute_level_attraction",
                    ));
                }
                attraction_nd(
                    coords,
                    num_active,
                    dims,
                    params.level_graph,
                    params.use_weights,
                    params.optimal_distance,
                    values,
                );
                Ok(())
            }
            _ => Err(CoreError::invalid_input(
                "BasicYifanHuKernels attraction buffer layout mismatch",
            )),
        }
    }

    fn apply_level_step(
        &self,
        state: &mut Self::State,
        active_coords: ForceBufferMut<'_>,
        prev_energy: &mut f64,
        level_progress: &mut usize,
        level_step_len: &mut f64,
        params: &YifanHuLevelStepParams<'_>,
    ) -> CoreResult<YifanHuLevelStepOutcome> {
        let ln = active_coords.len();
        let dims = active_coords.dims();
        active_coords.validate_shape(ln, dims, "BasicYifanHuKernels::apply_level_step::coords")?;
        params
            .forces
            .validate_shape(ln, dims, "BasicYifanHuKernels::apply_level_step::forces")?;

        match (active_coords, params.forces) {
            (ForceBufferMut::Soa2d { x: ax, y: ay }, ForceBufferRef::Soa2d { x: fx, y: fy }) => {
                step_2d_soa(
                    ax,
                    ay,
                    fx,
                    fy,
                    prev_energy,
                    level_progress,
                    level_step_len,
                    params,
                )
            }
            (
                ForceBufferMut::Soa3d {
                    x: ax,
                    y: ay,
                    z: az,
                },
                ForceBufferRef::Interleaved { values: forces, .. },
            ) => step_3d_soa_coords(
                ax,
                ay,
                az,
                forces,
                prev_energy,
                level_progress,
                level_step_len,
                params,
            ),
            (
                ForceBufferMut::Interleaved { values: active, .. },
                ForceBufferRef::Interleaved { values: forces, .. },
            ) => step_nd_interleaved(
                state,
                active,
                ln,
                dims,
                forces,
                prev_energy,
                level_progress,
                level_step_len,
                params,
            ),
            _ => Err(CoreError::invalid_input(
                "BasicYifanHuKernels step update buffer layout mismatch",
            )),
        }
    }
}
