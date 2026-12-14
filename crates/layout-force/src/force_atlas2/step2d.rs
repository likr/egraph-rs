use egraph_core::{
    CoreError, CoreResult, DeterministicRng, EuclideanLayout, EuclideanStorageMut,
    EuclideanStorageRef, ForceBufferMut, ForceBufferRef, Scalar,
};

use super::kernels::{
    ForceAtlas2AttractionParams, ForceAtlas2StepKernels, ForceAtlas2UpdateParams,
};
use super::repulsion::{ForceRepulsion, ForceRepulsionParams};
use super::solver::ForceAtlas2State;

#[derive(Debug, Clone)]
pub(super) struct Fa2Buf2d {
    fx: Vec<f64>,
    fy: Vec<f64>,
    prev_fx: Vec<f64>,
    prev_fy: Vec<f64>,
}

impl Fa2Buf2d {
    pub(super) fn new(num_nodes: usize) -> Self {
        Self {
            fx: vec![0.0; num_nodes],
            fy: vec![0.0; num_nodes],
            prev_fx: vec![0.0; num_nodes],
            prev_fy: vec![0.0; num_nodes],
        }
    }
}

pub(super) fn step_2d<L: EuclideanLayout, R: ForceRepulsion<L>, K: ForceAtlas2StepKernels<L>>(
    state: &mut ForceAtlas2State,
    buf: &mut Fa2Buf2d,
    backend: &R,
    rep_state: &mut R::State,
    kernels: &K,
    kernel_state: &mut K::State,
    layout: &mut L,
) -> CoreResult<()> {
    let n = state.num_nodes;
    let mut staged: Option<L> = None;
    if state.iter == 0
        && let EuclideanStorageRef::Soa2d { x, y } = layout.as_euclidean_storage()
    {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..n {
            let xf = x[i].to_f64();
            let yf = y[i].to_f64();
            min_x = min_x.min(xf);
            max_x = max_x.max(xf);
            min_y = min_y.min(yf);
            max_y = max_y.max(yf);
        }
        if (max_x - min_x) < 1e-12 && (max_y - min_y) < 1e-12 {
            let mut copy = layout.zeros_like(n)?;
            let mut rng = DeterministicRng::from_seed_u64(state.config.seed);
            if let EuclideanStorageMut::Soa2d { x: sx, y: sy } = copy.as_euclidean_storage_mut() {
                for i in 0..n {
                    let nx = L::Scalar::from_f64(x[i].to_f64() + 1e-4 * (rng.next_f64() - 0.5));
                    let ny = L::Scalar::from_f64(y[i].to_f64() + 1e-4 * (rng.next_f64() - 0.5));
                    if !nx.is_finite() || !ny.is_finite() {
                        return Err(CoreError::numerical_breakdown(
                            "ForceAtlas2Solver 2D scatter coordinates became non-finite",
                        ));
                    }
                    sx[i] = nx;
                    sy[i] = ny;
                }
            }
            staged = Some(copy);
        }
    }

    buf.fx.fill(0.0);
    buf.fy.fill(0.0);
    let rep_params = ForceRepulsionParams::new(
        &state.masses,
        &state.node_radii,
        state.config.scaling_ratio,
        state.config.coulomb_eps_sq,
        state.config.prevent_overlap,
        state.config.seed,
        state.iter,
    )
    .with_overlap_dprime_min(state.config.overlap_dprime_min)
    .with_overlap_repulsion_k(state.config.overlap_repulsion_k)
    .with_overlap_quadtree_max_depth(state.config.overlap_quadtree_max_depth)
    .with_overlap_quadtree_coincident_sq(state.config.overlap_quadtree_coincident_sq);
    backend.accumulate_repulsion(
        rep_state,
        staged.as_ref().unwrap_or(layout),
        &rep_params,
        ForceBufferMut::Soa2d {
            x: &mut buf.fx,
            y: &mut buf.fy,
        },
    )?;

    let dest_layout = staged.as_mut().unwrap_or(layout);
    let attr_params = ForceAtlas2AttractionParams::new(
        &state.edges_u,
        &state.edges_v,
        &state.edges_w,
        &state.masses,
        &state.node_radii,
        state.config.prevent_overlap,
        state.config.linlog_mode,
        state.config.gravity,
        state.config.strong_gravity,
    );
    kernels.compute_attraction_and_gravity(
        kernel_state,
        dest_layout,
        &attr_params,
        ForceBufferMut::Soa2d {
            x: &mut buf.fx,
            y: &mut buf.fy,
        },
    )?;

    let mut update_params = ForceAtlas2UpdateParams::new(
        &state.masses,
        ForceBufferRef::Soa2d {
            x: &buf.fx,
            y: &buf.fy,
        },
        ForceBufferMut::Soa2d {
            x: &mut buf.prev_fx,
            y: &mut buf.prev_fy,
        },
        state.config.prevent_overlap,
        state.config.jitter_tolerance,
        state.config.min_speed,
        state.max_displacement,
        state.iter,
    );
    kernels.apply_update(
        kernel_state,
        dest_layout,
        &mut state.swing_buf,
        &mut state.global_speed,
        &mut update_params,
    )?;

    if let Some(copy) = staged
        && let (
            EuclideanStorageRef::Soa2d { x: sx, y: sy },
            EuclideanStorageMut::Soa2d { x: dx, y: dy },
        ) = (
            copy.as_euclidean_storage(),
            layout.as_euclidean_storage_mut(),
        )
    {
        dx.copy_from_slice(sx);
        dy.copy_from_slice(sy);
    }

    Ok(())
}
