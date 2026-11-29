use egraph_core::{CoreError, CoreResult, Layout2d, Layout3d, Scalar};
use egraph_spatial_trees::{ArenaOctree3d, ArenaQuadtree2d};

use crate::backend::{BarnesHut, Exact, ForceBackend};

use super::exact::exact_3d;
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
            rep_x: vec![0.0; num_nodes],
            rep_y: vec![0.0; num_nodes],
        })
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        params: &ForceRepulsionParams<'_>,
        forces: &mut [f64],
    ) -> CoreResult<()> {
        let n = layout.len();
        let expected = n
            .checked_mul(2)
            .ok_or_else(|| CoreError::invalid_input("ForceAtlas2 2D buffer overflow"))?;
        if forces.len() != expected {
            return Err(CoreError::dimension_mismatch(
                expected,
                forces.len(),
                "ForceRepulsion<BarnesHut, Layout2d>::accumulate_repulsion",
            ));
        }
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
        state.rep_x.resize(n, 0.0);
        state.rep_y.resize(n, 0.0);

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
            state.overlap_tree.compute_repulsion(
                &state.x_buf,
                &state.y_buf,
                params.masses,
                params.node_radii,
                self.theta(),
                params.scaling_ratio,
                params.seed,
                params.iter,
                &mut state.rep_x,
                &mut state.rep_y,
            )?;
            for i in 0..n {
                forces[2 * i] += state.rep_x[i];
                forces[2 * i + 1] += state.rep_y[i];
            }
        } else {
            state
                .quadtree
                .build_weighted_xy(&state.x_buf, &state.y_buf, params.masses)?;
            state.quadtree.compute_coulomb_repulsion(
                self.theta(),
                params.eps_sq,
                &mut state.rep_x,
                &mut state.rep_y,
            )?;
            let sr = params.scaling_ratio;
            for i in 0..n {
                let scale = sr * params.masses[i];
                forces[2 * i] += scale * state.rep_x[i];
                forces[2 * i + 1] += scale * state.rep_y[i];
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
            rep_x: vec![0.0; num_nodes],
            rep_y: vec![0.0; num_nodes],
            rep_z: vec![0.0; num_nodes],
        })
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        params: &ForceRepulsionParams<'_>,
        forces: &mut [f64],
    ) -> CoreResult<()> {
        let n = layout.len();
        let expected = n
            .checked_mul(3)
            .ok_or_else(|| CoreError::invalid_input("ForceAtlas2 3D buffer overflow"))?;
        if forces.len() != expected {
            return Err(CoreError::dimension_mismatch(
                expected,
                forces.len(),
                "ForceRepulsion<BarnesHut, Layout3d>::accumulate_repulsion",
            ));
        }
        if n < 2 {
            return Ok(());
        }

        if params.prevent_overlap {
            exact_3d(layout.x(), layout.y(), layout.z(), params, forces);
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
        state.rep_x.resize(n, 0.0);
        state.rep_y.resize(n, 0.0);
        state.rep_z.resize(n, 0.0);

        state
            .octree
            .build_weighted_xyz(&state.x_buf, &state.y_buf, &state.z_buf, params.masses)?;
        state.octree.compute_coulomb_repulsion(
            self.theta(),
            params.eps_sq,
            &mut state.rep_x,
            &mut state.rep_y,
            &mut state.rep_z,
        )?;
        let sr = params.scaling_ratio;
        for i in 0..n {
            let scale = sr * params.masses[i];
            forces[3 * i] += scale * state.rep_x[i];
            forces[3 * i + 1] += scale * state.rep_y[i];
            forces[3 * i + 2] += scale * state.rep_z[i];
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
        forces: &mut [f64],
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
        forces: &mut [f64],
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
