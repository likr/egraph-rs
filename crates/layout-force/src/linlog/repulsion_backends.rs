use egraph_core::{CoreError, CoreResult, ForceBufferMut, Layout2d, Layout3d, Scalar};
use egraph_spatial_trees::{ArenaOctree3d, ArenaQuadtree2d};

use crate::backend::{BarnesHut, Exact, ForceBackend};

use super::quadtree::GenRepulsionQuadtree;
use super::repulsion::{
    LinLogBarnesHut2dState, LinLogBarnesHut3dState, LinLogDynamic2dState, LinLogDynamic3dState,
    LinLogRepulsionBackend,
};

impl<S: Scalar> LinLogRepulsionBackend<Layout2d<S>> for BarnesHut {
    type State = LinLogBarnesHut2dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        BarnesHut::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(LinLogBarnesHut2dState {
            quadtree: ArenaQuadtree2d::new(),
            gen_quadtree: GenRepulsionQuadtree::default(),
            x_buf: vec![0.0; num_nodes],
            y_buf: vec![0.0; num_nodes],
        })
    }

    fn configure_quadtree(
        &self,
        state: &mut Self::State,
        max_depth: usize,
        coincident_dist_sq: f64,
    ) -> CoreResult<()> {
        state.quadtree.set_max_depth(max_depth)?;
        state.quadtree.set_coincident_dist_sq(coincident_dist_sq)?;
        state.gen_quadtree.set_max_depth(max_depth)?;
        state
            .gen_quadtree
            .set_coincident_dist_sq(coincident_dist_sq)?;
        Ok(())
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        masses: &[f64],
        repulsion_exponent: f64,
        eps_sq: f64,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        forces.validate_shape(
            n,
            2,
            "LinLogRepulsionBackend<BarnesHut, Layout2d>::accumulate_repulsion",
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

        let is_coulomb = (repulsion_exponent - (-1.0)).abs() <= 1e-12;
        if is_coulomb {
            state
                .quadtree
                .build_weighted_xy(&state.x_buf, &state.y_buf, masses)?;
            let theta_sq = self.theta() * self.theta();
            match forces {
                ForceBufferMut::Soa2d {
                    x: out_fx,
                    y: out_fy,
                } => {
                    for i in 0..n {
                        let (fx, fy) =
                            state.quadtree.eval_point_coulomb_raw(i, theta_sq, eps_sq)?;
                        let mi = masses[i];
                        out_fx[i] += mi * fx;
                        out_fy[i] += mi * fy;
                    }
                }
                ForceBufferMut::Interleaved { values, .. } => {
                    for i in 0..n {
                        let (fx, fy) =
                            state.quadtree.eval_point_coulomb_raw(i, theta_sq, eps_sq)?;
                        let mi = masses[i];
                        values[2 * i] += mi * fx;
                        values[2 * i + 1] += mi * fy;
                    }
                }
                _ => {
                    return Err(CoreError::invalid_input(
                        "LinLogRepulsionBackend<BarnesHut, Layout2d> buffer layout mismatch",
                    ));
                }
            }
        } else {
            state.gen_quadtree.build(&state.x_buf, &state.y_buf, masses);
            state.gen_quadtree.accumulate_general_repulsion_weighted(
                &state.x_buf,
                &state.y_buf,
                masses,
                self.theta(),
                repulsion_exponent,
                eps_sq,
                forces,
            )?;
        }
        Ok(())
    }
}

impl<S: Scalar> LinLogRepulsionBackend<Layout3d<S>> for BarnesHut {
    type State = LinLogBarnesHut3dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        BarnesHut::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(LinLogBarnesHut3dState {
            octree: ArenaOctree3d::new(),
            x_buf: vec![0.0; num_nodes],
            y_buf: vec![0.0; num_nodes],
            z_buf: vec![0.0; num_nodes],
        })
    }

    fn configure_quadtree(
        &self,
        state: &mut Self::State,
        max_depth: usize,
        coincident_dist_sq: f64,
    ) -> CoreResult<()> {
        state.octree.set_max_depth(max_depth)?;
        state.octree.set_coincident_dist_sq(coincident_dist_sq)?;
        Ok(())
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        masses: &[f64],
        repulsion_exponent: f64,
        eps_sq: f64,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        forces.validate_shape(
            n,
            3,
            "LinLogRepulsionBackend<BarnesHut, Layout3d>::accumulate_repulsion",
        )?;
        if n < 2 {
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
            .build_weighted_xyz(&state.x_buf, &state.y_buf, &state.z_buf, masses)?;
        let theta_sq = self.theta() * self.theta();
        match forces {
            ForceBufferMut::Soa3d {
                x: out_fx,
                y: out_fy,
                z: out_fz,
            } => {
                for (i, &mi) in masses.iter().enumerate().take(n) {
                    let (fx, fy, fz) = state.octree.eval_point_power_raw(
                        i,
                        theta_sq,
                        repulsion_exponent,
                        eps_sq,
                    )?;
                    out_fx[i] += mi * fx;
                    out_fy[i] += mi * fy;
                    out_fz[i] += mi * fz;
                }
            }
            ForceBufferMut::Interleaved { values, .. } => {
                for (i, &mi) in masses.iter().enumerate().take(n) {
                    let (fx, fy, fz) = state.octree.eval_point_power_raw(
                        i,
                        theta_sq,
                        repulsion_exponent,
                        eps_sq,
                    )?;
                    let base = i * 3;
                    values[base] += mi * fx;
                    values[base + 1] += mi * fy;
                    values[base + 2] += mi * fz;
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "LinLogRepulsionBackend<BarnesHut, Layout3d> buffer layout mismatch",
                ));
            }
        }
        Ok(())
    }
}

impl<S: Scalar> LinLogRepulsionBackend<Layout2d<S>> for ForceBackend {
    type State = LinLogDynamic2dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        ForceBackend::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        match self {
            Self::Exact(ex) => {
                <Exact as LinLogRepulsionBackend<Layout2d<S>>>::init_state(ex, num_nodes)?;
                Ok(LinLogDynamic2dState::Exact)
            }
            Self::BarnesHut(bh) => Ok(LinLogDynamic2dState::BarnesHut(Box::new(
                <BarnesHut as LinLogRepulsionBackend<Layout2d<S>>>::init_state(bh, num_nodes)?,
            ))),
        }
    }

    fn configure_quadtree(
        &self,
        state: &mut Self::State,
        max_depth: usize,
        coincident_dist_sq: f64,
    ) -> CoreResult<()> {
        match (self, state) {
            (Self::Exact(_), LinLogDynamic2dState::Exact) => Ok(()),
            (Self::BarnesHut(bh), LinLogDynamic2dState::BarnesHut(st)) => {
                <BarnesHut as LinLogRepulsionBackend<Layout2d<S>>>::configure_quadtree(
                    bh,
                    st.as_mut(),
                    max_depth,
                    coincident_dist_sq,
                )
            }
            _ => Err(CoreError::invalid_input(
                "ForceBackend state mismatch in LinLog 2D",
            )),
        }
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        masses: &[f64],
        repulsion_exponent: f64,
        eps_sq: f64,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        match (self, state) {
            (Self::Exact(ex), LinLogDynamic2dState::Exact) => {
                ex.accumulate_repulsion(&mut (), layout, masses, repulsion_exponent, eps_sq, forces)
            }
            (Self::BarnesHut(bh), LinLogDynamic2dState::BarnesHut(st)) => bh.accumulate_repulsion(
                st.as_mut(),
                layout,
                masses,
                repulsion_exponent,
                eps_sq,
                forces,
            ),
            _ => Err(CoreError::invalid_input(
                "ForceBackend state mismatch in LinLog 2D",
            )),
        }
    }
}

impl<S: Scalar> LinLogRepulsionBackend<Layout3d<S>> for ForceBackend {
    type State = LinLogDynamic3dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        ForceBackend::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        match self {
            Self::Exact(ex) => {
                <Exact as LinLogRepulsionBackend<Layout3d<S>>>::init_state(ex, num_nodes)?;
                Ok(LinLogDynamic3dState::Exact)
            }
            Self::BarnesHut(bh) => Ok(LinLogDynamic3dState::BarnesHut(Box::new(
                <BarnesHut as LinLogRepulsionBackend<Layout3d<S>>>::init_state(bh, num_nodes)?,
            ))),
        }
    }

    fn configure_quadtree(
        &self,
        state: &mut Self::State,
        max_depth: usize,
        coincident_dist_sq: f64,
    ) -> CoreResult<()> {
        match (self, state) {
            (Self::Exact(_), LinLogDynamic3dState::Exact) => Ok(()),
            (Self::BarnesHut(bh), LinLogDynamic3dState::BarnesHut(st)) => {
                <BarnesHut as LinLogRepulsionBackend<Layout3d<S>>>::configure_quadtree(
                    bh,
                    st.as_mut(),
                    max_depth,
                    coincident_dist_sq,
                )
            }
            _ => Err(CoreError::invalid_input(
                "ForceBackend state mismatch in LinLog 3D",
            )),
        }
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        masses: &[f64],
        repulsion_exponent: f64,
        eps_sq: f64,
        forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        match (self, state) {
            (Self::Exact(ex), LinLogDynamic3dState::Exact) => {
                ex.accumulate_repulsion(&mut (), layout, masses, repulsion_exponent, eps_sq, forces)
            }
            (Self::BarnesHut(bh), LinLogDynamic3dState::BarnesHut(st)) => bh.accumulate_repulsion(
                st.as_mut(),
                layout,
                masses,
                repulsion_exponent,
                eps_sq,
                forces,
            ),
            _ => Err(CoreError::invalid_input(
                "ForceBackend state mismatch in LinLog 3D",
            )),
        }
    }
}
