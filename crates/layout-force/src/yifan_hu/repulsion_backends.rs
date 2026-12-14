use egraph_core::{CoreError, CoreResult, ForceBufferMut, Layout2d, Layout3d, Scalar};
use egraph_spatial_trees::{ArenaOctree3d, ArenaQuadtree2d};

use crate::backend::{BarnesHut, Exact, ForceBackend};

use super::repulsion::{
    YhBarnesHut2dState, YhBarnesHut3dState, YhDynamic2dState, YhDynamic3dState, YifanHuLevelCoords,
    YifanHuRepulsion,
};

impl<S: Scalar> YifanHuRepulsion<Layout2d<S>> for BarnesHut {
    type State = YhBarnesHut2dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        BarnesHut::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(YhBarnesHut2dState {
            quadtree: ArenaQuadtree2d::new(),
            unit_masses: vec![1.0; num_nodes],
        })
    }

    fn accumulate_level_repulsion(
        &self,
        state: &mut Self::State,
        coords: &YifanHuLevelCoords<'_>,
        eps_sq: f64,
        rep_scale: f64,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let YifanHuLevelCoords::Soa2d { x, y } = *coords else {
            return Err(CoreError::invalid_input(
                "BarnesHut<Layout2d> expects 2D level coordinates",
            ));
        };
        let ln = x.len();
        forces.validate_shape(
            ln,
            2,
            "YifanHuRepulsion<BarnesHut, Layout2d>::accumulate_level_repulsion",
        )?;
        if ln < 2 {
            return Ok(());
        }
        state.unit_masses.resize(ln, 1.0);
        state
            .quadtree
            .build_weighted_xy(x, y, &state.unit_masses[..ln])?;
        let theta_sq = self.theta() * self.theta();
        match forces {
            ForceBufferMut::Soa2d {
                x: out_fx,
                y: out_fy,
            } => {
                for i in 0..ln {
                    let (fx, fy) = state.quadtree.eval_point_coulomb_raw(i, theta_sq, eps_sq)?;
                    out_fx[i] += rep_scale * fx;
                    out_fy[i] += rep_scale * fy;
                }
            }
            ForceBufferMut::Interleaved { values, .. } => {
                for i in 0..ln {
                    let (fx, fy) = state.quadtree.eval_point_coulomb_raw(i, theta_sq, eps_sq)?;
                    values[2 * i] += rep_scale * fx;
                    values[2 * i + 1] += rep_scale * fy;
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "YifanHuRepulsion<BarnesHut, Layout2d> buffer layout mismatch",
                ));
            }
        }
        Ok(())
    }
}

impl<S: Scalar> YifanHuRepulsion<Layout3d<S>> for BarnesHut {
    type State = YhBarnesHut3dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        BarnesHut::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(YhBarnesHut3dState {
            octree: ArenaOctree3d::new(),
            unit_masses: vec![1.0; num_nodes],
        })
    }

    fn accumulate_level_repulsion(
        &self,
        state: &mut Self::State,
        coords: &YifanHuLevelCoords<'_>,
        eps_sq: f64,
        rep_scale: f64,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let YifanHuLevelCoords::Soa3d { x, y, z } = *coords else {
            return Err(CoreError::invalid_input(
                "BarnesHut<Layout3d> expects 3D level coordinates",
            ));
        };
        let ln = x.len();
        forces.validate_shape(
            ln,
            3,
            "YifanHuRepulsion<BarnesHut, Layout3d>::accumulate_level_repulsion",
        )?;
        if ln < 2 {
            return Ok(());
        }
        state.unit_masses.resize(ln, 1.0);
        state
            .octree
            .build_weighted_xyz(x, y, z, &state.unit_masses[..ln])?;
        let theta_sq = self.theta() * self.theta();
        match forces {
            ForceBufferMut::Soa3d {
                x: out_fx,
                y: out_fy,
                z: out_fz,
            } => {
                for i in 0..ln {
                    let (fx, fy, fz) = state.octree.eval_point_coulomb_raw(i, theta_sq, eps_sq)?;
                    out_fx[i] += rep_scale * fx;
                    out_fy[i] += rep_scale * fy;
                    out_fz[i] += rep_scale * fz;
                }
            }
            ForceBufferMut::Interleaved { values, .. } => {
                for i in 0..ln {
                    let (fx, fy, fz) = state.octree.eval_point_coulomb_raw(i, theta_sq, eps_sq)?;
                    values[3 * i] += rep_scale * fx;
                    values[3 * i + 1] += rep_scale * fy;
                    values[3 * i + 2] += rep_scale * fz;
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "YifanHuRepulsion<BarnesHut, Layout3d> buffer layout mismatch",
                ));
            }
        }
        Ok(())
    }
}

impl<S: Scalar> YifanHuRepulsion<Layout2d<S>> for ForceBackend {
    type State = YhDynamic2dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        ForceBackend::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        match self {
            Self::Exact(ex) => {
                <Exact as YifanHuRepulsion<Layout2d<S>>>::init_state(ex, num_nodes)?;
                Ok(YhDynamic2dState::Exact)
            }
            Self::BarnesHut(bh) => Ok(YhDynamic2dState::BarnesHut(Box::new(
                <BarnesHut as YifanHuRepulsion<Layout2d<S>>>::init_state(bh, num_nodes)?,
            ))),
        }
    }

    fn accumulate_level_repulsion(
        &self,
        state: &mut Self::State,
        coords: &YifanHuLevelCoords<'_>,
        eps_sq: f64,
        rep_scale: f64,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        match (self, state) {
            (Self::Exact(ex), YhDynamic2dState::Exact) => {
                <Exact as YifanHuRepulsion<Layout2d<S>>>::accumulate_level_repulsion(
                    ex,
                    &mut (),
                    coords,
                    eps_sq,
                    rep_scale,
                    forces,
                )
            }
            (Self::BarnesHut(bh), YhDynamic2dState::BarnesHut(st)) => {
                <BarnesHut as YifanHuRepulsion<Layout2d<S>>>::accumulate_level_repulsion(
                    bh,
                    st.as_mut(),
                    coords,
                    eps_sq,
                    rep_scale,
                    forces,
                )
            }
            _ => Err(CoreError::invalid_input(
                "ForceBackend state mismatch in YifanHu 2D",
            )),
        }
    }
}

impl<S: Scalar> YifanHuRepulsion<Layout3d<S>> for ForceBackend {
    type State = YhDynamic3dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        ForceBackend::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        match self {
            Self::Exact(ex) => {
                <Exact as YifanHuRepulsion<Layout3d<S>>>::init_state(ex, num_nodes)?;
                Ok(YhDynamic3dState::Exact)
            }
            Self::BarnesHut(bh) => Ok(YhDynamic3dState::BarnesHut(Box::new(
                <BarnesHut as YifanHuRepulsion<Layout3d<S>>>::init_state(bh, num_nodes)?,
            ))),
        }
    }

    fn accumulate_level_repulsion(
        &self,
        state: &mut Self::State,
        coords: &YifanHuLevelCoords<'_>,
        eps_sq: f64,
        rep_scale: f64,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        match (self, state) {
            (Self::Exact(ex), YhDynamic3dState::Exact) => {
                <Exact as YifanHuRepulsion<Layout3d<S>>>::accumulate_level_repulsion(
                    ex,
                    &mut (),
                    coords,
                    eps_sq,
                    rep_scale,
                    forces,
                )
            }
            (Self::BarnesHut(bh), YhDynamic3dState::BarnesHut(st)) => {
                <BarnesHut as YifanHuRepulsion<Layout3d<S>>>::accumulate_level_repulsion(
                    bh,
                    st.as_mut(),
                    coords,
                    eps_sq,
                    rep_scale,
                    forces,
                )
            }
            _ => Err(CoreError::invalid_input(
                "ForceBackend state mismatch in YifanHu 3D",
            )),
        }
    }
}
