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
pub(super) struct ForceAtlas2NdScratch {
    pub(super) dims: usize,
    forces: Vec<f64>,
    prev_forces: Vec<f64>,
    min_axis: Vec<f64>,
    max_axis: Vec<f64>,
}

impl ForceAtlas2NdScratch {
    pub(super) fn new(num_nodes: usize, dims: usize) -> CoreResult<Self> {
        let total = num_nodes
            .checked_mul(dims)
            .ok_or_else(|| CoreError::invalid_input("ForceAtlas2 N-D buffer size overflow"))?;
        Ok(Self {
            dims,
            forces: vec![0.0; total],
            prev_forces: vec![0.0; total],
            min_axis: vec![0.0; dims],
            max_axis: vec![0.0; dims],
        })
    }
}

pub(super) fn step_nd<L: EuclideanLayout, R: ForceRepulsion<L>, K: ForceAtlas2StepKernels<L>>(
    state: &mut ForceAtlas2State,
    scratch: &mut ForceAtlas2NdScratch,
    backend: &R,
    rep_state: &mut R::State,
    kernels: &K,
    kernel_state: &mut K::State,
    layout: &mut L,
) -> CoreResult<()> {
    let n = state.num_nodes;
    let dims = scratch.dims;
    let mut staged: Option<L> = None;

    if state.iter == 0
        && let EuclideanStorageRef::FlatNd { coords, .. } = layout.as_euclidean_storage()
    {
        scratch.min_axis.fill(f64::INFINITY);
        scratch.max_axis.fill(f64::NEG_INFINITY);
        for i in 0..n {
            let base = i * dims;
            for axis in 0..dims {
                let v = coords[base + axis].to_f64();
                scratch.min_axis[axis] = scratch.min_axis[axis].min(v);
                scratch.max_axis[axis] = scratch.max_axis[axis].max(v);
            }
        }
        if (0..dims).all(|a| (scratch.max_axis[a] - scratch.min_axis[a]) < 1e-12) {
            let mut copy = layout.zeros_like(n)?;
            let mut rng = DeterministicRng::from_seed_u64(state.config.seed);
            if let EuclideanStorageMut::FlatNd {
                coords: staged_coords,
                ..
            } = copy.as_euclidean_storage_mut()
            {
                for (dst, &src) in staged_coords.iter_mut().zip(coords.iter()) {
                    let next = L::Scalar::from_f64(src.to_f64() + 1e-4 * (rng.next_f64() - 0.5));
                    if !next.is_finite() {
                        return Err(CoreError::numerical_breakdown(
                            "ForceAtlas2Solver N-D scatter coordinates became non-finite",
                        ));
                    }
                    *dst = next;
                }
            }
            staged = Some(copy);
        }
    }

    scratch.forces.fill(0.0);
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
        ForceBufferMut::Interleaved {
            values: &mut scratch.forces,
            num_nodes: n,
            dims,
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
        ForceBufferMut::Interleaved {
            values: &mut scratch.forces,
            num_nodes: n,
            dims,
        },
    )?;

    let mut update_params = ForceAtlas2UpdateParams::new(
        &state.masses,
        ForceBufferRef::Interleaved {
            values: &scratch.forces,
            num_nodes: n,
            dims,
        },
        ForceBufferMut::Interleaved {
            values: &mut scratch.prev_forces,
            num_nodes: n,
            dims,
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
            EuclideanStorageRef::FlatNd { coords: sc, .. },
            EuclideanStorageMut::FlatNd { coords: dc, .. },
        ) = (
            copy.as_euclidean_storage(),
            layout.as_euclidean_storage_mut(),
        )
    {
        dc.copy_from_slice(sc);
    }

    Ok(())
}
