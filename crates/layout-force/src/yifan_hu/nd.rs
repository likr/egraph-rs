use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, EuclideanStorageMut, ForceBufferMut, ForceBufferRef,
    Scalar, SolverStatus,
};

use super::kernels::{YifanHuAttractionParams, YifanHuLevelStepParams, YifanHuStepKernels};
use super::repulsion::{YifanHuLevelCoords, YifanHuRepulsion};
use super::solver::YifanHuState;

#[derive(Debug, Clone)]
pub(super) struct YifanHuNdScratch {
    pub(super) dims: usize,
    active: Vec<f64>,
    prev_active: Vec<f64>,
    forces: Vec<f64>,
    prev_forces: Vec<f64>,
    damp: Vec<f64>,
    counts: Vec<f64>,
    min_axis: Vec<f64>,
    max_axis: Vec<f64>,
    dir_buf: Vec<f64>,
}

impl YifanHuNdScratch {
    pub(super) fn new(num_nodes: usize, dims: usize) -> CoreResult<Self> {
        let total = num_nodes
            .checked_mul(dims)
            .ok_or_else(|| CoreError::invalid_input("YifanHu N-D buffer size overflow"))?;
        Ok(Self {
            dims,
            active: vec![0.0; total],
            prev_active: vec![0.0; total],
            forces: vec![0.0; total],
            prev_forces: vec![0.0; total],
            damp: vec![1.0; num_nodes],
            counts: vec![0.0; num_nodes],
            min_axis: vec![0.0; dims],
            max_axis: vec![0.0; dims],
            dir_buf: vec![0.0; dims],
        })
    }
}

fn initialize_coarsest_coords_nd<S: Scalar>(
    state: &mut YifanHuState,
    src: &[S],
    scratch: &mut YifanHuNdScratch,
) {
    let n = state.num_nodes;
    let d = scratch.dims;
    scratch.min_axis.fill(f64::INFINITY);
    scratch.max_axis.fill(f64::NEG_INFINITY);

    for i in 0..n {
        let base = i * d;
        for axis in 0..d {
            let v = src[base + axis].to_f64();
            scratch.active[base + axis] = v;
            scratch.min_axis[axis] = scratch.min_axis[axis].min(v);
            scratch.max_axis[axis] = scratch.max_axis[axis].max(v);
        }
    }

    let coarsest = state.levels.len() - 1;
    let coarse_n = state.levels[coarsest].graph.num_nodes();
    if (0..d).all(|axis| (scratch.max_axis[axis] - scratch.min_axis[axis]) < 1e-12) {
        let k_coarse = state.levels[coarsest].optimal_distance;
        let spread = k_coarse * (coarse_n as f64).sqrt().max(1.0);
        for v in &mut scratch.active[..(coarse_n * d)] {
            *v = spread * (state.rng.next_f64() - 0.5);
        }
    } else if coarsest > 0 {
        let map = &state.fine_to_level[coarsest];
        scratch.forces[..(coarse_n * d)].fill(0.0);
        scratch.counts[..coarse_n].fill(0.0);
        for (u, &c_u32) in map.iter().enumerate().take(n) {
            let c = c_u32 as usize;
            let dst_base = c * d;
            let src_base = u * d;
            for axis in 0..d {
                scratch.forces[dst_base + axis] += scratch.active[src_base + axis];
            }
            scratch.counts[c] += 1.0;
        }
        for c in 0..coarse_n {
            let cnt = scratch.counts[c].max(1.0);
            let base = c * d;
            for axis in 0..d {
                scratch.active[base + axis] = scratch.forces[base + axis] / cnt;
            }
        }
    }
    scratch.prev_forces[..(coarse_n * d)].fill(0.0);
    scratch.damp[..coarse_n].fill(1.0);
    state.initialized_coords = true;
}

fn prolongate_to_finer_level_nd(state: &mut YifanHuState, scratch: &mut YifanHuNdScratch) {
    let finer = state.current_level - 1;
    let fine_n = state.levels[finer].graph.num_nodes();
    let k_fine = state.levels[finer].optimal_distance;
    let d = scratch.dims;
    let Some(coarse_of) = state.levels[finer].coarse_of_finer.as_ref() else {
        return;
    };
    let Some(counts) = state.levels[finer].cluster_counts_of_finer.as_ref() else {
        return;
    };

    for (u, &c_u32) in coarse_of.iter().enumerate().take(fine_n) {
        let c = c_u32 as usize;
        let dst_base = u * d;
        let src_base = c * d;
        if counts[c] <= 1 {
            scratch.forces[dst_base..dst_base + d]
                .copy_from_slice(&scratch.active[src_base..src_base + d]);
        } else {
            let mut norm_sq = 0.0_f64;
            for slot in scratch.dir_buf.iter_mut().take(d) {
                let comp = state.rng.next_f64() - 0.5;
                *slot = comp;
                norm_sq += comp * comp;
            }
            let norm = norm_sq.sqrt();
            let radius = state.config.prolongation_jitter_factor
                * k_fine
                * (0.25 + 0.75 * state.rng.next_f64());
            if norm > 1e-12 {
                let scale = radius / norm;
                for axis in 0..d {
                    scratch.forces[dst_base + axis] =
                        scratch.active[src_base + axis] + scale * scratch.dir_buf[axis];
                }
            } else {
                for axis in 0..d {
                    let jitter = if axis == 0 { radius } else { 0.0 };
                    scratch.forces[dst_base + axis] = scratch.active[src_base + axis] + jitter;
                }
            }
        }
    }
    let len = fine_n * d;
    scratch.active[..len].copy_from_slice(&scratch.forces[..len]);
    scratch.prev_forces[..len].fill(0.0);
    scratch.damp[..fine_n].fill(1.0);

    state.current_level = finer;
    state.level_iter = 0;
    state.level_step_len = state.config.step_size * k_fine;
    state.level_progress = 0;
    state.prev_energy = f64::INFINITY;
}

fn write_active_coords_to_layout_nd<S: Scalar>(
    state: &YifanHuState,
    coords_mut: &mut [S],
    scratch: &YifanHuNdScratch,
) -> CoreResult<()> {
    let d = scratch.dims;
    if state.current_level == 0 {
        for (dst, &val) in coords_mut.iter_mut().zip(scratch.active.iter()) {
            let converted = S::from_f64(val);
            if !converted.is_finite() {
                return Err(CoreError::numerical_breakdown(
                    "YifanHuSolver N-D coordinates became non-finite",
                ));
            }
            *dst = converted;
        }
    } else {
        let map = &state.fine_to_level[state.current_level];
        for (u, &c) in map.iter().enumerate() {
            let src_base = (c as usize) * d;
            let dst_base = u * d;
            for axis in 0..d {
                let converted = S::from_f64(scratch.active[src_base + axis]);
                if !converted.is_finite() {
                    return Err(CoreError::numerical_breakdown(
                        "YifanHuSolver N-D coarse coordinates became non-finite",
                    ));
                }
                coords_mut[dst_base + axis] = converted;
            }
        }
    }
    Ok(())
}

pub(super) fn step_nd<L: EuclideanLayout, R: YifanHuRepulsion<L>, K: YifanHuStepKernels<L>>(
    state: &mut YifanHuState,
    scratch: &mut YifanHuNdScratch,
    backend: &R,
    rep_state: &mut R::State,
    kernels: &K,
    kernel_state: &mut K::State,
    layout: &mut L,
) -> CoreResult<SolverStatus> {
    let dims = scratch.dims;
    {
        let EuclideanStorageMut::FlatNd { coords, .. } = layout.as_euclidean_storage_mut() else {
            return Err(CoreError::numerical_breakdown(
                "YifanHuSolver N-D storage mismatch",
            ));
        };
        if !state.initialized_coords {
            initialize_coarsest_coords_nd(state, coords, scratch);
        } else if state.current_level == 0 {
            for (dst, &v) in scratch.active.iter_mut().zip(coords.iter()) {
                *dst = v.to_f64();
            }
        }
    }

    let ln = state.levels[state.current_level].graph.num_nodes();
    let k_level = state.levels[state.current_level].optimal_distance;

    if ln <= 1 {
        state.level_iter += 1;
        state.total_iter_executed += 1;
        if state.current_level > 0 {
            prolongate_to_finer_level_nd(state, scratch);
            state.status = SolverStatus::Running;
        } else {
            state.status = SolverStatus::Converged;
        }
        let EuclideanStorageMut::FlatNd { coords, .. } = layout.as_euclidean_storage_mut() else {
            return Err(CoreError::numerical_breakdown(
                "YifanHuSolver N-D storage mismatch",
            ));
        };
        write_active_coords_to_layout_nd(state, coords, scratch)?;
        return Ok(state.status);
    }

    let eps_sq = (1e-8 * k_level * k_level).max(1e-24);
    let rep_scale = state.config.relative_strength * k_level * k_level;
    let active_len = ln * dims;
    scratch.forces[..active_len].fill(0.0);
    let coords_view = YifanHuLevelCoords::FlatNd {
        coords: &scratch.active[..active_len],
        num_active: ln,
        dims,
    };
    backend.accumulate_level_repulsion(
        rep_state,
        &coords_view,
        eps_sq,
        rep_scale,
        ForceBufferMut::Interleaved {
            values: &mut scratch.forces[..active_len],
            num_nodes: ln,
            dims,
        },
    )?;

    let level_graph = &state.levels[state.current_level].graph;
    let use_weights = state.current_level == 0 && state.has_explicit_weights;
    let attr_params = YifanHuAttractionParams::new(coords_view, level_graph, use_weights, k_level);
    kernels.compute_level_attraction(
        kernel_state,
        &attr_params,
        ForceBufferMut::Interleaved {
            values: &mut scratch.forces[..active_len],
            num_nodes: ln,
            dims,
        },
    )?;

    scratch.prev_active[..active_len].copy_from_slice(&scratch.active[..active_len]);
    let step_params = YifanHuLevelStepParams::new(
        ForceBufferRef::Interleaved {
            values: &scratch.forces[..active_len],
            num_nodes: ln,
            dims,
        },
        k_level,
        state.config.step_ratio,
        state.level_iter,
    );
    let outcome = kernels.apply_level_step(
        kernel_state,
        ForceBufferMut::Interleaved {
            values: &mut scratch.active[..active_len],
            num_nodes: ln,
            dims,
        },
        &mut state.prev_energy,
        &mut state.level_progress,
        &mut state.level_step_len,
        &step_params,
    )?;

    for i in 0..ln {
        let base = i * dims;
        if state.level_iter > 0 {
            let mut dot = 0.0_f64;
            for axis in 0..dims {
                let fa = scratch.forces[base + axis];
                let f_clean = if fa.is_finite() { fa } else { 0.0 };
                dot += f_clean * scratch.prev_forces[base + axis];
            }
            if dot < 0.0 {
                scratch.damp[i] = (scratch.damp[i] * 0.5).max(1e-6);
            } else if dot > 0.0 {
                scratch.damp[i] = (scratch.damp[i] * 1.1).min(1.0);
            }
            let d = scratch.damp[i];
            if d < 1.0 {
                for axis in 0..dims {
                    let prev_x = scratch.prev_active[base + axis];
                    scratch.active[base + axis] =
                        prev_x + d * (scratch.active[base + axis] - prev_x);
                }
            }
        }
        for axis in 0..dims {
            let fa = scratch.forces[base + axis];
            scratch.prev_forces[base + axis] = if fa.is_finite() { fa } else { 0.0 };
        }
    }

    state.level_iter += 1;
    state.total_iter_executed += 1;

    let level_converged = outcome.max_displacement <= state.config.convergence_tolerance * k_level
        || outcome.max_force <= 1e-12;
    let level_exhausted = state.level_iter >= state.config.max_iterations_per_level;

    if level_converged || level_exhausted {
        if state.current_level > 0 {
            prolongate_to_finer_level_nd(state, scratch);
            state.status = SolverStatus::Running;
        } else {
            state.status = if level_converged {
                SolverStatus::Converged
            } else {
                SolverStatus::Completed
            };
        }
    } else {
        state.status = SolverStatus::Running;
    }

    let EuclideanStorageMut::FlatNd { coords, .. } = layout.as_euclidean_storage_mut() else {
        return Err(CoreError::numerical_breakdown(
            "YifanHuSolver N-D storage mismatch",
        ));
    };
    write_active_coords_to_layout_nd(state, coords, scratch)?;
    Ok(state.status)
}

#[cfg(test)]
mod tests {
    use super::super::{YifanHuConfig, YifanHuSolver};
    use egraph_core::{Graph, IterativeSolver, LayoutNd};

    #[test]
    fn test_t38_yifan_hu_nd_mitigates_step_freeze_on_hub_plus_distant_tail() {
        let n_leaves = 24usize;
        let n = n_leaves + 2;
        let dims = 4usize;
        let mut edges: Vec<(u32, u32)> = (1..=n_leaves as u32).map(|v| (0, v)).collect();
        edges.push((0, (n_leaves + 1) as u32));
        let g = Graph::<f64>::from_edges(n, &edges, None, false, false).unwrap();

        let mut coords = vec![0.0_f64; n * dims];
        for i in 1..=n_leaves {
            let ang = std::f64::consts::TAU * ((i - 1) as f64) / (n_leaves as f64);
            coords[i * dims] = ang.cos();
            coords[i * dims + 1] = ang.sin();
            coords[i * dims + 2] = 0.2 * (2.0 * ang).cos();
            coords[i * dims + 3] = 0.2 * (2.0 * ang).sin();
        }
        coords[0] = 0.0137;
        coords[(n - 1) * dims] = 35.0;

        let mut layout = LayoutNd::from_flat_vec(n, dims, coords).unwrap();
        let cfg = YifanHuConfig::new()
            .with_min_coarsen_size(100)
            .with_max_iterations_per_level(100)
            .with_step_size(1.0)
            .with_step_ratio(0.9);
        let mut solver = YifanHuSolver::<LayoutNd<f64>>::new(&g, cfg).unwrap();
        solver.run(&mut layout).unwrap();

        let hub = layout.node(0).unwrap();
        let tail = layout.node(n - 1).unwrap();
        let dist_tail: f64 = hub
            .iter()
            .zip(tail.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        assert!(
            dist_tail < 12.0,
            "expected N-D distant tail to travel past 20.0 freeze bound toward hub (dist={dist_tail})"
        );
    }
}
