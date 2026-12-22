use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, EuclideanStorageMut, ForceBufferMut, ForceBufferRef,
    Scalar, SolverStatus,
};

use super::kernels::{YifanHuAttractionParams, YifanHuLevelStepParams, YifanHuStepKernels};
use super::repulsion::{YifanHuLevelCoords, YifanHuRepulsion};
use super::solver::YifanHuState;

#[derive(Debug, Clone)]
pub(super) struct YhBuf2d {
    active_x: Vec<f64>,
    active_y: Vec<f64>,
    tmp_x: Vec<f64>,
    tmp_y: Vec<f64>,
    counts: Vec<f64>,
    fx: Vec<f64>,
    fy: Vec<f64>,
    prev_fx: Vec<f64>,
    prev_fy: Vec<f64>,
    damp: Vec<f64>,
}

impl YhBuf2d {
    pub(super) fn new(num_nodes: usize) -> Self {
        Self {
            active_x: vec![0.0; num_nodes],
            active_y: vec![0.0; num_nodes],
            tmp_x: vec![0.0; num_nodes],
            tmp_y: vec![0.0; num_nodes],
            counts: vec![0.0; num_nodes],
            fx: vec![0.0; num_nodes],
            fy: vec![0.0; num_nodes],
            prev_fx: vec![0.0; num_nodes],
            prev_fy: vec![0.0; num_nodes],
            damp: vec![1.0; num_nodes],
        }
    }
}

fn initialize_coarsest_coords_2d<S: Scalar>(
    state: &mut YifanHuState,
    buf: &mut YhBuf2d,
    xs: &[S],
    ys: &[S],
) {
    let n = state.num_nodes;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for i in 0..n {
        let x = xs[i].to_f64();
        let y = ys[i].to_f64();
        buf.active_x[i] = x;
        buf.active_y[i] = y;
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }

    let coarsest = state.levels.len() - 1;
    let coarse_n = state.levels[coarsest].graph.num_nodes();
    if (max_x - min_x) < 1e-12 && (max_y - min_y) < 1e-12 {
        let k_coarse = state.levels[coarsest].optimal_distance;
        let spread = k_coarse * (coarse_n as f64).sqrt().max(1.0);
        for i in 0..coarse_n {
            buf.active_x[i] = spread * (state.rng.next_f64() - 0.5);
            buf.active_y[i] = spread * (state.rng.next_f64() - 0.5);
        }
    } else if coarsest > 0 {
        let map = &state.fine_to_level[coarsest];
        buf.tmp_x[..coarse_n].fill(0.0);
        buf.tmp_y[..coarse_n].fill(0.0);
        buf.counts[..coarse_n].fill(0.0);
        for u in 0..n {
            let c = map[u] as usize;
            buf.tmp_x[c] += buf.active_x[u];
            buf.tmp_y[c] += buf.active_y[u];
            buf.counts[c] += 1.0;
        }
        for c in 0..coarse_n {
            let cnt = buf.counts[c].max(1.0);
            buf.active_x[c] = buf.tmp_x[c] / cnt;
            buf.active_y[c] = buf.tmp_y[c] / cnt;
        }
    }
    buf.prev_fx[..coarse_n].fill(0.0);
    buf.prev_fy[..coarse_n].fill(0.0);
    buf.damp[..coarse_n].fill(1.0);
    state.initialized_coords = true;
}

fn prolongate_to_finer_level_2d(state: &mut YifanHuState, buf: &mut YhBuf2d) {
    let finer = state.current_level - 1;
    let fine_n = state.levels[finer].graph.num_nodes();
    let k_fine = state.levels[finer].optimal_distance;
    let Some(coarse_of) = state.levels[finer].coarse_of_finer.as_ref() else {
        return;
    };
    let Some(counts) = state.levels[finer].cluster_counts_of_finer.as_ref() else {
        return;
    };

    for u in 0..fine_n {
        let c = coarse_of[u] as usize;
        let cx = buf.active_x[c];
        let cy = buf.active_y[c];
        if counts[c] <= 1 {
            buf.tmp_x[u] = cx;
            buf.tmp_y[u] = cy;
        } else {
            let angle = std::f64::consts::TAU * state.rng.next_f64();
            let radius = state.config.prolongation_jitter_factor
                * k_fine
                * (0.25 + 0.75 * state.rng.next_f64());
            let (s, cs) = angle.sin_cos();
            buf.tmp_x[u] = cx + radius * cs;
            buf.tmp_y[u] = cy + radius * s;
        }
    }
    buf.active_x[..fine_n].copy_from_slice(&buf.tmp_x[..fine_n]);
    buf.active_y[..fine_n].copy_from_slice(&buf.tmp_y[..fine_n]);
    buf.prev_fx[..fine_n].fill(0.0);
    buf.prev_fy[..fine_n].fill(0.0);
    buf.damp[..fine_n].fill(1.0);

    state.current_level = finer;
    state.level_iter = 0;
    state.level_step_len = state.config.step_size * k_fine;
    state.level_progress = 0;
    state.prev_energy = f64::INFINITY;
}

fn write_active_coords_to_layout_2d<S: Scalar>(
    state: &YifanHuState,
    buf: &YhBuf2d,
    xs_mut: &mut [S],
    ys_mut: &mut [S],
) -> CoreResult<()> {
    if state.current_level == 0 {
        for i in 0..state.num_nodes {
            let nx = S::from_f64(buf.active_x[i]);
            let ny = S::from_f64(buf.active_y[i]);
            if !nx.is_finite() || !ny.is_finite() {
                return Err(CoreError::numerical_breakdown(
                    "YifanHuSolver 2D coordinates became non-finite",
                ));
            }
            xs_mut[i] = nx;
            ys_mut[i] = ny;
        }
    } else {
        let map = &state.fine_to_level[state.current_level];
        for (u, &c) in map.iter().enumerate() {
            let nx = S::from_f64(buf.active_x[c as usize]);
            let ny = S::from_f64(buf.active_y[c as usize]);
            if !nx.is_finite() || !ny.is_finite() {
                return Err(CoreError::numerical_breakdown(
                    "YifanHuSolver 2D coarse coordinates became non-finite",
                ));
            }
            xs_mut[u] = nx;
            ys_mut[u] = ny;
        }
    }
    Ok(())
}

pub(super) fn step_2d<L: EuclideanLayout, R: YifanHuRepulsion<L>, K: YifanHuStepKernels<L>>(
    state: &mut YifanHuState,
    buf: &mut YhBuf2d,
    backend: &R,
    rep_state: &mut R::State,
    kernels: &K,
    kernel_state: &mut K::State,
    layout: &mut L,
) -> CoreResult<SolverStatus> {
    let n = state.num_nodes;
    {
        let EuclideanStorageMut::Soa2d { x: xs, y: ys } = layout.as_euclidean_storage_mut() else {
            return Err(CoreError::numerical_breakdown(
                "YifanHuSolver 2D storage mismatch",
            ));
        };
        if !state.initialized_coords {
            initialize_coarsest_coords_2d(state, buf, xs, ys);
        } else if state.current_level == 0 {
            for i in 0..n {
                buf.active_x[i] = xs[i].to_f64();
                buf.active_y[i] = ys[i].to_f64();
            }
        }
    }

    let ln = state.levels[state.current_level].graph.num_nodes();
    let k_level = state.levels[state.current_level].optimal_distance;

    if ln <= 1 {
        state.level_iter += 1;
        state.total_iter_executed += 1;
        if state.current_level > 0 {
            prolongate_to_finer_level_2d(state, buf);
            state.status = SolverStatus::Running;
        } else {
            state.status = SolverStatus::Converged;
        }
        let EuclideanStorageMut::Soa2d { x, y } = layout.as_euclidean_storage_mut() else {
            return Err(CoreError::numerical_breakdown(
                "YifanHuSolver 2D storage mismatch",
            ));
        };
        write_active_coords_to_layout_2d(state, buf, x, y)?;
        return Ok(state.status);
    }

    let eps_sq = (1e-8 * k_level * k_level).max(1e-24);
    let rep_scale = state.config.relative_strength * k_level * k_level;
    buf.fx[..ln].fill(0.0);
    buf.fy[..ln].fill(0.0);
    let coords_view = YifanHuLevelCoords::Soa2d {
        x: &buf.active_x[..ln],
        y: &buf.active_y[..ln],
    };
    backend.accumulate_level_repulsion(
        rep_state,
        &coords_view,
        eps_sq,
        rep_scale,
        ForceBufferMut::Soa2d {
            x: &mut buf.fx[..ln],
            y: &mut buf.fy[..ln],
        },
    )?;

    let level_graph = &state.levels[state.current_level].graph;
    let use_weights = state.current_level == 0 && state.has_explicit_weights;
    let attr_params = YifanHuAttractionParams::new(coords_view, level_graph, use_weights, k_level);
    kernels.compute_level_attraction(
        kernel_state,
        &attr_params,
        ForceBufferMut::Soa2d {
            x: &mut buf.fx[..ln],
            y: &mut buf.fy[..ln],
        },
    )?;

    buf.tmp_x[..ln].copy_from_slice(&buf.active_x[..ln]);
    buf.tmp_y[..ln].copy_from_slice(&buf.active_y[..ln]);
    let step_params = YifanHuLevelStepParams::new(
        ForceBufferRef::Soa2d {
            x: &buf.fx[..ln],
            y: &buf.fy[..ln],
        },
        k_level,
        state.config.step_ratio,
        state.level_iter,
    );
    let outcome = kernels.apply_level_step(
        kernel_state,
        ForceBufferMut::Soa2d {
            x: &mut buf.active_x[..ln],
            y: &mut buf.active_y[..ln],
        },
        &mut state.prev_energy,
        &mut state.level_progress,
        &mut state.level_step_len,
        &step_params,
    )?;

    for i in 0..ln {
        let fxi = if buf.fx[i].is_finite() {
            buf.fx[i]
        } else {
            0.0
        };
        let fyi = if buf.fy[i].is_finite() {
            buf.fy[i]
        } else {
            0.0
        };
        if state.level_iter > 0 {
            let dot = fxi * buf.prev_fx[i] + fyi * buf.prev_fy[i];
            if dot < 0.0 {
                buf.damp[i] = (buf.damp[i] * 0.5).max(1e-6);
            } else if dot > 0.0 {
                buf.damp[i] = (buf.damp[i] * 1.1).min(1.0);
            }
            let d = buf.damp[i];
            if d < 1.0 {
                buf.active_x[i] = buf.tmp_x[i] + d * (buf.active_x[i] - buf.tmp_x[i]);
                buf.active_y[i] = buf.tmp_y[i] + d * (buf.active_y[i] - buf.tmp_y[i]);
            }
        }
        buf.prev_fx[i] = fxi;
        buf.prev_fy[i] = fyi;
    }

    state.level_iter += 1;
    state.total_iter_executed += 1;

    let level_converged = outcome.max_displacement <= state.config.convergence_tolerance * k_level
        || outcome.max_force <= 1e-12;
    let level_exhausted = state.level_iter >= state.config.max_iterations_per_level;

    if level_converged || level_exhausted {
        if state.current_level > 0 {
            prolongate_to_finer_level_2d(state, buf);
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

    let EuclideanStorageMut::Soa2d { x, y } = layout.as_euclidean_storage_mut() else {
        return Err(CoreError::numerical_breakdown(
            "YifanHuSolver 2D storage mismatch",
        ));
    };
    write_active_coords_to_layout_2d(state, buf, x, y)?;
    Ok(state.status)
}

#[cfg(test)]
mod tests {
    use super::super::{YifanHuConfig, YifanHuSolver};
    use egraph_core::{Graph, IterativeSolver, Layout2d};

    #[test]
    fn test_t38_yifan_hu_mitigates_step_freeze_on_hub_plus_distant_tail() {
        // Star hub (center 0 with 24 leaves) plus a distant peripheral tail node (node 25)
        // placed at x = 35.0 > 2 * s0 / (1 - r) = 20.0 (for s0 = 1.0, r = 0.9).
        // Without reversal damping, stiff hub oscillations trap step_len under 2*s0/(1-r) = 20.0;
        // with T38 reversal damping, the tail travels > 25.0 toward the hub.
        let n_leaves = 24usize;
        let n = n_leaves + 2;
        let mut edges: Vec<(u32, u32)> = (1..=n_leaves as u32).map(|v| (0, v)).collect();
        edges.push((0, (n_leaves + 1) as u32));
        let g = Graph::<f64>::from_edges(n, &edges, None, false, false).unwrap();

        let mut xs = vec![0.0_f64; n];
        let mut ys = vec![0.0_f64; n];
        for i in 1..=n_leaves {
            let ang = std::f64::consts::TAU * ((i - 1) as f64) / (n_leaves as f64);
            xs[i] = ang.cos();
            ys[i] = ang.sin();
        }
        xs[0] = 0.0137; // slightly off-center stiff hub
        xs[n - 1] = 35.0; // distant peripheral node beyond 2*s0/(1-r) = 20.0

        let mut layout = Layout2d::from_xy(xs, ys).unwrap();
        let cfg = YifanHuConfig::new()
            .with_min_coarsen_size(100)
            .with_max_iterations_per_level(100)
            .with_step_size(1.0)
            .with_step_ratio(0.9);
        let mut solver = YifanHuSolver::<Layout2d<f64>>::new(&g, cfg).unwrap();
        solver.run(&mut layout).unwrap();

        let dist_tail =
            (layout.x()[n - 1] - layout.x()[0]).hypot(layout.y()[n - 1] - layout.y()[0]);
        assert!(
            dist_tail < 12.0,
            "expected distant tail to travel past 20.0 freeze bound toward hub (dist={dist_tail})"
        );
    }
}
