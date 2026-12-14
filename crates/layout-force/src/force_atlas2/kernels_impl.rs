use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, EuclideanStorageMut, EuclideanStorageRef,
    ForceBufferMut, ForceBufferRef,
};

use super::kernels::{
    BasicForceAtlas2Kernels, ForceAtlas2AttractionParams, ForceAtlas2StepKernels,
    ForceAtlas2UpdateParams,
};
use super::kernels_attraction::{
    attraction_2d, attraction_2d_interleaved, attraction_3d, attraction_3d_soa, attraction_nd,
};
use super::kernels_update::{update_2d, update_3d, update_nd};

impl<L: EuclideanLayout> ForceAtlas2StepKernels<L> for BasicForceAtlas2Kernels {
    type State = ();

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    #[inline]
    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(())
    }

    fn compute_attraction_and_gravity(
        &self,
        _state: &mut Self::State,
        layout: &L,
        params: &ForceAtlas2AttractionParams<'_>,
        attr_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.dims();
        attr_out.validate_shape(
            n,
            dims,
            "BasicForceAtlas2Kernels::compute_attraction_and_gravity",
        )?;
        match (layout.as_euclidean_storage(), attr_out) {
            (EuclideanStorageRef::Soa2d { x, y }, ForceBufferMut::Soa2d { x: fx, y: fy }) => {
                attraction_2d(x, y, params, fx, fy);
                Ok(())
            }
            (EuclideanStorageRef::Soa2d { x, y }, ForceBufferMut::Interleaved { values, .. }) => {
                attraction_2d_interleaved(x, y, params, values);
                Ok(())
            }
            (
                EuclideanStorageRef::Soa3d { x, y, z },
                ForceBufferMut::Soa3d {
                    x: fx,
                    y: fy,
                    z: fz,
                },
            ) => {
                attraction_3d_soa(x, y, z, params, fx, fy, fz);
                Ok(())
            }
            (
                EuclideanStorageRef::Soa3d { x, y, z },
                ForceBufferMut::Interleaved { values, .. },
            ) => {
                attraction_3d(x, y, z, params, values);
                Ok(())
            }
            (
                EuclideanStorageRef::FlatNd { coords, dims, .. },
                ForceBufferMut::Interleaved { values, .. },
            ) => {
                attraction_nd(coords, n, dims, params, values);
                Ok(())
            }
            _ => Err(CoreError::invalid_input(
                "BasicForceAtlas2Kernels force buffer layout mismatch",
            )),
        }
    }

    fn apply_update(
        &self,
        _state: &mut Self::State,
        layout: &mut L,
        swing_buf: &mut [f64],
        global_speed: &mut f64,
        params: &mut ForceAtlas2UpdateParams<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.dims();
        params
            .forces
            .validate_shape(n, dims, "BasicForceAtlas2Kernels::apply_update::forces")?;
        params.prev_forces.validate_shape(
            n,
            dims,
            "BasicForceAtlas2Kernels::apply_update::prev_forces",
        )?;
        if swing_buf.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                swing_buf.len(),
                "BasicForceAtlas2Kernels::apply_update::swing_buf",
            ));
        }

        let masses = params.masses;
        let prevent_overlap = params.prevent_overlap;
        let jitter_tolerance = params.jitter_tolerance;
        let min_speed = params.min_speed;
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
                swing_buf,
                global_speed,
                prevent_overlap,
                jitter_tolerance,
                min_speed,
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
                swing_buf,
                global_speed,
                prevent_overlap,
                jitter_tolerance,
                min_speed,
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
                swing_buf,
                global_speed,
                prevent_overlap,
                jitter_tolerance,
                min_speed,
                max_displacement,
                iter,
            ),
            _ => Err(CoreError::invalid_input(
                "BasicForceAtlas2Kernels update buffer layout mismatch",
            )),
        }
    }
}
