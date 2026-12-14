use egraph_core::{CoreError, CoreResult, ForceBufferMut, Layout2d, Layout3d, Scalar};
use egraph_spatial_trees::{ArenaOctree3d, ArenaQuadtree2d};

use crate::backend::{BarnesHut, Exact, ForceBackend};

use super::exact::{exact_3d, exact_3d_soa};
use super::overlap_quadtree::OverlapQuadtree;
use super::repulsion::{
    Fa2BarnesHut2dState, Fa2BarnesHut3dState, Fa2Dynamic2dState, Fa2Dynamic3dState, ForceRepulsion,
    ForceRepulsionParams,
};

impl<S: Scalar> ForceRepulsion<Layout2d<S>> for BarnesHut {
    type State = Fa2BarnesHut2dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        BarnesHut::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(Fa2BarnesHut2dState {
            quadtree: ArenaQuadtree2d::new(),
            overlap_tree: OverlapQuadtree::default(),
            x_buf: vec![0.0; num_nodes],
            y_buf: vec![0.0; num_nodes],
        })
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        params: &ForceRepulsionParams<'_>,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        forces.validate_shape(
            n,
            2,
            "ForceRepulsion<BarnesHut, Layout2d>::accumulate_repulsion",
        )?;
        if n < 2 {
            return Ok(());
        }

        let xs = layout.x();
        let ys = layout.y();
        state.x_buf.resize(n, 0.0);
        state.y_buf.resize(n, 0.0);
        for i in 0..n {
            state.x_buf[i] = xs[i].to_f64();
            state.y_buf[i] = ys[i].to_f64();
        }

        if params.prevent_overlap {
            state
                .overlap_tree
                .set_max_depth(params.overlap_quadtree_max_depth)?;
            state
                .overlap_tree
                .set_coincident_dist_sq(params.overlap_quadtree_coincident_sq)?;
            state
                .overlap_tree
                .set_dprime_min(params.overlap_dprime_min)?;
            state
                .overlap_tree
                .set_repulsion_k(params.overlap_repulsion_k)?;
            state
                .overlap_tree
                .build(&state.x_buf, &state.y_buf, params.masses, params.node_radii);
            state.overlap_tree.accumulate_repulsion(
                &state.x_buf,
                &state.y_buf,
                params.masses,
                params.node_radii,
                self.theta(),
                params.scaling_ratio,
                params.seed,
                params.iter,
                forces,
            )?;
        } else {
            state
                .quadtree
                .build_weighted_xy(&state.x_buf, &state.y_buf, params.masses)?;
            let theta_sq = self.theta() * self.theta();
            let sr = params.scaling_ratio;
            match forces {
                ForceBufferMut::Soa2d {
                    x: out_fx,
                    y: out_fy,
                } => {
                    for i in 0..n {
                        let (fx, fy) =
                            state
                                .quadtree
                                .eval_point_coulomb_raw(i, theta_sq, params.eps_sq)?;
                        let scale = sr * params.masses[i];
                        out_fx[i] += scale * fx;
                        out_fy[i] += scale * fy;
                    }
                }
                ForceBufferMut::Interleaved { values, .. } => {
                    for i in 0..n {
                        let (fx, fy) =
                            state
                                .quadtree
                                .eval_point_coulomb_raw(i, theta_sq, params.eps_sq)?;
                        let scale = sr * params.masses[i];
                        values[2 * i] += scale * fx;
                        values[2 * i + 1] += scale * fy;
                    }
                }
                _ => {
                    return Err(CoreError::invalid_input(
                        "ForceRepulsion<BarnesHut, Layout2d> buffer layout mismatch",
                    ));
                }
            }
        }
        Ok(())
    }
}

impl<S: Scalar> ForceRepulsion<Layout3d<S>> for BarnesHut {
    type State = Fa2BarnesHut3dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        BarnesHut::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(Fa2BarnesHut3dState {
            octree: ArenaOctree3d::new(),
            x_buf: vec![0.0; num_nodes],
            y_buf: vec![0.0; num_nodes],
            z_buf: vec![0.0; num_nodes],
        })
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        params: &ForceRepulsionParams<'_>,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        forces.validate_shape(
            n,
            3,
            "ForceRepulsion<BarnesHut, Layout3d>::accumulate_repulsion",
        )?;
        if n < 2 {
            return Ok(());
        }

        if params.prevent_overlap {
            match forces {
                ForceBufferMut::Soa3d {
                    x: out_fx,
                    y: out_fy,
                    z: out_fz,
                } => {
                    exact_3d_soa(
                        layout.x(),
                        layout.y(),
                        layout.z(),
                        params,
                        out_fx,
                        out_fy,
                        out_fz,
                    );
                }
                ForceBufferMut::Interleaved { values, .. } => {
                    exact_3d(layout.x(), layout.y(), layout.z(), params, values);
                }
                _ => {
                    return Err(CoreError::invalid_input(
                        "ForceRepulsion<BarnesHut, Layout3d> buffer layout mismatch",
                    ));
                }
            }
            return Ok(());
        }

        let xs = layout.x();
        let ys = layout.y();
        let zs = layout.z();
        state.x_buf.resize(n, 0.0);
        state.y_buf.resize(n, 0.0);
        state.z_buf.resize(n, 0.0);
        for i in 0..n {
            state.x_buf[i] = xs[i].to_f64();
            state.y_buf[i] = ys[i].to_f64();
            state.z_buf[i] = zs[i].to_f64();
        }

        state
            .octree
            .build_weighted_xyz(&state.x_buf, &state.y_buf, &state.z_buf, params.masses)?;
        let theta_sq = self.theta() * self.theta();
        let sr = params.scaling_ratio;
        match forces {
            ForceBufferMut::Soa3d {
                x: out_fx,
                y: out_fy,
                z: out_fz,
            } => {
                for i in 0..n {
                    let (fx, fy, fz) =
                        state
                            .octree
                            .eval_point_coulomb_raw(i, theta_sq, params.eps_sq)?;
                    let scale = sr * params.masses[i];
                    out_fx[i] += scale * fx;
                    out_fy[i] += scale * fy;
                    out_fz[i] += scale * fz;
                }
            }
            ForceBufferMut::Interleaved { values, .. } => {
                for i in 0..n {
                    let (fx, fy, fz) =
                        state
                            .octree
                            .eval_point_coulomb_raw(i, theta_sq, params.eps_sq)?;
                    let scale = sr * params.masses[i];
                    values[3 * i] += scale * fx;
                    values[3 * i + 1] += scale * fy;
                    values[3 * i + 2] += scale * fz;
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "ForceRepulsion<BarnesHut, Layout3d> buffer layout mismatch",
                ));
            }
        }
        Ok(())
    }
}

impl<S: Scalar> ForceRepulsion<Layout2d<S>> for ForceBackend {
    type State = Fa2Dynamic2dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        ForceBackend::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        match self {
            Self::Exact(ex) => {
                <Exact as ForceRepulsion<Layout2d<S>>>::init_state(ex, num_nodes)?;
                Ok(Fa2Dynamic2dState::Exact)
            }
            Self::BarnesHut(bh) => Ok(Fa2Dynamic2dState::BarnesHut(Box::new(
                <BarnesHut as ForceRepulsion<Layout2d<S>>>::init_state(bh, num_nodes)?,
            ))),
        }
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        params: &ForceRepulsionParams<'_>,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        match (self, state) {
            (Self::Exact(ex), Fa2Dynamic2dState::Exact) => {
                ex.accumulate_repulsion(&mut (), layout, params, forces)
            }
            (Self::BarnesHut(bh), Fa2Dynamic2dState::BarnesHut(st)) => {
                bh.accumulate_repulsion(st.as_mut(), layout, params, forces)
            }
            _ => Err(CoreError::invalid_input(
                "ForceBackend state mismatch in ForceAtlas2 2D",
            )),
        }
    }
}

impl<S: Scalar> ForceRepulsion<Layout3d<S>> for ForceBackend {
    type State = Fa2Dynamic3dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        ForceBackend::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        match self {
            Self::Exact(ex) => {
                <Exact as ForceRepulsion<Layout3d<S>>>::init_state(ex, num_nodes)?;
                Ok(Fa2Dynamic3dState::Exact)
            }
            Self::BarnesHut(bh) => Ok(Fa2Dynamic3dState::BarnesHut(Box::new(
                <BarnesHut as ForceRepulsion<Layout3d<S>>>::init_state(bh, num_nodes)?,
            ))),
        }
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        params: &ForceRepulsionParams<'_>,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        match (self, state) {
            (Self::Exact(ex), Fa2Dynamic3dState::Exact) => {
                ex.accumulate_repulsion(&mut (), layout, params, forces)
            }
            (Self::BarnesHut(bh), Fa2Dynamic3dState::BarnesHut(st)) => {
                bh.accumulate_repulsion(st.as_mut(), layout, params, forces)
            }
            _ => Err(CoreError::invalid_input(
                "ForceBackend state mismatch in ForceAtlas2 3D",
            )),
        }
    }
}
