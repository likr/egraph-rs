use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, EuclideanStorageMut, EuclideanStorageRef,
    ForceBufferMut, ForceBufferRef,
};

use super::kernels::{
    BasicLinLogKernels, BasicLinLogKernelsState, LinLogAttractionParams, LinLogStepKernels,
    LinLogUpdateParams,
};
use super::kernels_attraction::{
    attraction_2d_interleaved, attraction_2d_soa, attraction_3d, attraction_nd,
};
use super::kernels_update::{update_2d, update_3d, update_nd};

impl<L: EuclideanLayout> LinLogStepKernels<L> for BasicLinLogKernels {
    type State = BasicLinLogKernelsState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    #[inline]
    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(BasicLinLogKernelsState::default())
    }

    fn compute_attraction_and_gravity(
        &self,
        state: &mut Self::State,
        layout: &L,
        params: &LinLogAttractionParams<'_>,
        forces: ForceBufferMut<'_>,
        att_hess: &mut [f64],
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.dims();
        forces.validate_shape(
            n,
            dims,
            "BasicLinLogKernels::compute_attraction_and_gravity",
        )?;
        if att_hess.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                att_hess.len(),
                "BasicLinLogKernels::compute_attraction_and_gravity::att_hess",
            ));
        }

        match (layout.as_euclidean_storage(), forces) {
            (EuclideanStorageRef::Soa2d { x, y }, ForceBufferMut::Soa2d { x: fx, y: fy }) => {
                attraction_2d_soa(x, y, params, fx, fy, att_hess);
                Ok(())
            }
            (EuclideanStorageRef::Soa2d { x, y }, ForceBufferMut::Interleaved { values, .. }) => {
                attraction_2d_interleaved(x, y, params, values, att_hess);
                Ok(())
            }
            (
                EuclideanStorageRef::Soa3d { x, y, z },
                ForceBufferMut::Interleaved { values, .. },
            ) => {
                attraction_3d(x, y, z, params, values, att_hess);
                Ok(())
            }
            (
                EuclideanStorageRef::FlatNd { coords, dims, .. },
                ForceBufferMut::Interleaved { values, .. },
            ) => {
                attraction_nd(
                    coords,
                    n,
                    dims,
                    params,
                    &mut state.barycenter,
                    values,
                    att_hess,
                );
                Ok(())
            }
            _ => Err(CoreError::invalid_input(
                "BasicLinLogKernels force buffer layout mismatch",
            )),
        }
    }

    fn apply_update(
        &self,
        _state: &mut Self::State,
        layout: &mut L,
        swing_buf: &mut [f64],
        global_speed: &mut f64,
        params: &mut LinLogUpdateParams<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.dims();
        params
            .forces
            .validate_shape(n, dims, "BasicLinLogKernels::apply_update::forces")?;
        params.prev_forces.validate_shape(
            n,
            dims,
            "BasicLinLogKernels::apply_update::prev_forces",
        )?;
        if swing_buf.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                swing_buf.len(),
                "BasicLinLogKernels::apply_update::swing_buf",
            ));
        }
        if params.att_hess.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                params.att_hess.len(),
                "BasicLinLogKernels::apply_update::att_hess",
            ));
        }

        let masses = params.masses;
        let att_hess = params.att_hess;
        let min_speed = params.min_speed;
        let max_speed = params.max_speed;
        let max_displacement = params.max_displacement;
        let iter = params.iter;

        match (
            layout.as_euclidean_storage_mut(),
            params.forces,
            params.prev_forces.reborrow(),
        ) {
            (
                EuclideanStorageMut::Soa2d { x: xs, y: ys },
                ForceBufferRef::Soa2d { x: fx, y: fy },
                ForceBufferMut::Soa2d {
                    x: prev_fx,
                    y: prev_fy,
                },
            ) => update_2d(
                xs,
                ys,
                fx,
                fy,
                prev_fx,
                prev_fy,
                masses,
                att_hess,
                swing_buf,
                global_speed,
                min_speed,
                max_speed,
                max_displacement,
                iter,
            ),
            (
                EuclideanStorageMut::Soa3d {
                    x: xs,
                    y: ys,
                    z: zs,
                },
                ForceBufferRef::Interleaved { values: forces, .. },
                ForceBufferMut::Interleaved {
                    values: prev_forces,
                    ..
                },
            ) => update_3d(
                xs,
                ys,
                zs,
                forces,
                prev_forces,
                masses,
                att_hess,
                swing_buf,
                global_speed,
                min_speed,
                max_speed,
                max_displacement,
                iter,
            ),
            (
                EuclideanStorageMut::FlatNd { coords, dims, .. },
                ForceBufferRef::Interleaved { values: forces, .. },
                ForceBufferMut::Interleaved {
                    values: prev_forces,
                    ..
                },
            ) => update_nd(
                coords,
                n,
                dims,
                forces,
                prev_forces,
                masses,
                att_hess,
                swing_buf,
                global_speed,
                min_speed,
                max_speed,
                max_displacement,
                iter,
            ),
            _ => Err(CoreError::invalid_input(
                "BasicLinLogKernels update buffer layout mismatch",
            )),
        }
    }
}
