use egraph_core::{
    CoreError, CoreResult, DeterministicRng, EuclideanLayout, EuclideanStorageMut,
    EuclideanStorageRef, ForceBufferMut, ForceBufferRef, Scalar,
};

use super::kernels::{LinLogAttractionParams, LinLogStepKernels, LinLogUpdateParams};
use super::repulsion::LinLogRepulsionBackend;
use super::solver::LinLogState;

#[derive(Debug, Clone)]
pub(super) struct LinLogBuf3d {
    forces: Vec<f64>,
    prev_forces: Vec<f64>,
    att_hess: Vec<f64>,
}

impl LinLogBuf3d {
    pub(super) fn new(num_nodes: usize) -> Self {
        let len = num_nodes * 3;
        Self {
            forces: vec![0.0; len],
            prev_forces: vec![0.0; len],
            att_hess: vec![0.0; num_nodes],
        }
    }
}

pub(super) fn step_3d<L: EuclideanLayout, R: LinLogRepulsionBackend<L>, K: LinLogStepKernels<L>>(
    state: &mut LinLogState,
    buf: &mut LinLogBuf3d,
    backend: &R,
    rep_state: &mut R::State,
    kernels: &K,
    kernel_state: &mut K::State,
    layout: &mut L,
) -> CoreResult<()> {
    let n = state.num_nodes;
    let mut staged: Option<L> = None;
    if state.iter == 0
        && let EuclideanStorageRef::Soa3d { x, y, z } = layout.as_euclidean_storage()
    {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for i in 0..n {
            let xf = x[i].to_f64();
            let yf = y[i].to_f64();
            let zf = z[i].to_f64();
            min_x = min_x.min(xf);
            max_x = max_x.max(xf);
            min_y = min_y.min(yf);
            max_y = max_y.max(yf);
            min_z = min_z.min(zf);
            max_z = max_z.max(zf);
        }
        if (max_x - min_x) < 1e-12 && (max_y - min_y) < 1e-12 && (max_z - min_z) < 1e-12 {
            let mut copy = layout.zeros_like(n)?;
            let mut rng = DeterministicRng::from_seed_u64(state.config.seed);
            if let EuclideanStorageMut::Soa3d {
                x: sx,
                y: sy,
                z: sz,
            } = copy.as_euclidean_storage_mut()
            {
                for i in 0..n {
                    let nx = L::Scalar::from_f64(x[i].to_f64() + 1e-4 * (rng.next_f64() - 0.5));
                    let ny = L::Scalar::from_f64(y[i].to_f64() + 1e-4 * (rng.next_f64() - 0.5));
                    let nz = L::Scalar::from_f64(z[i].to_f64() + 1e-4 * (rng.next_f64() - 0.5));
                    if !nx.is_finite() || !ny.is_finite() || !nz.is_finite() {
                        return Err(CoreError::numerical_breakdown(
                            "LinLogSolver 3D scatter coordinates became non-finite",
                        ));
                    }
                    sx[i] = nx;
                    sy[i] = ny;
                    sz[i] = nz;
                }
            }
            staged = Some(copy);
        }
    }

    buf.forces.fill(0.0);
    backend.accumulate_repulsion(
        rep_state,
        staged.as_ref().unwrap_or(layout),
        &state.masses,
        state.config.repulsion_exponent,
        state.config.coulomb_eps_sq,
        ForceBufferMut::Interleaved {
            values: &mut buf.forces,
            num_nodes: n,
            dims: 3,
        },
    )?;

    let dest_layout = staged.as_mut().unwrap_or(layout);
    let attr_params = LinLogAttractionParams::new(
        &state.edges_u,
        &state.edges_v,
        &state.edges_w,
        &state.masses,
        state.total_mass,
        state.config.attraction_exponent,
        state.config.gravity,
    );
    kernels.compute_attraction_and_gravity(
        kernel_state,
        dest_layout,
        &attr_params,
        ForceBufferMut::Interleaved {
            values: &mut buf.forces,
            num_nodes: n,
            dims: 3,
        },
        &mut buf.att_hess,
    )?;

    let mut update_params = LinLogUpdateParams::new(
        &state.masses,
        ForceBufferRef::Interleaved {
            values: &buf.forces,
            num_nodes: n,
            dims: 3,
        },
        ForceBufferMut::Interleaved {
            values: &mut buf.prev_forces,
            num_nodes: n,
            dims: 3,
        },
        &buf.att_hess,
        state.config.min_speed,
        state.config.max_speed,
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
            EuclideanStorageRef::Soa3d {
                x: sx,
                y: sy,
                z: sz,
            },
            EuclideanStorageMut::Soa3d {
                x: dx,
                y: dy,
                z: dz,
            },
        ) = (
            copy.as_euclidean_storage(),
            layout.as_euclidean_storage_mut(),
        )
    {
        dx.copy_from_slice(sx);
        dy.copy_from_slice(sy);
        dz.copy_from_slice(sz);
    }

    Ok(())
}
