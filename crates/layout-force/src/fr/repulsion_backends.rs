use egraph_core::{CoreError, CoreResult, DeterministicRng, Layout2d, Layout3d, Scalar};

use crate::backend::{BarnesHut, Exact, FrBackend, Grid};

use super::grid::{
    FrGrid2dState, FrGrid3dState, compute_grid_repulsion_2d, compute_grid_repulsion_3d,
};
use super::repulsion::{FrDynamic2dState, FrDynamic3dState, FrRepulsion};

impl<S: Scalar> FrRepulsion<Layout2d<S>> for Grid {
    type State = FrGrid2dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(FrGrid2dState::new(num_nodes))
    }

    fn configure_numerics(
        &self,
        state: &mut Self::State,
        coincident_dist_sq: f64,
        coincident_perturb_dist: f64,
        _bh_eps_sq: f64,
    ) -> CoreResult<()> {
        state.coincident_dist_sq = coincident_dist_sq;
        state.coincident_perturb_dist = coincident_perturb_dist;
        Ok(())
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        k: f64,
        iter: usize,
        rng: &mut DeterministicRng,
        disp: &mut [f64],
    ) -> CoreResult<()> {
        let n = layout.len();
        let expected = n
            .checked_mul(2)
            .ok_or_else(|| CoreError::invalid_input("FR 2D grid buffer size overflow"))?;
        if disp.len() != expected {
            return Err(CoreError::dimension_mismatch(
                expected,
                disp.len(),
                "FrRepulsion<Grid, Layout2d>::accumulate_repulsion",
            ));
        }
        if n < 2 {
            return Ok(());
        }

        let xs = layout.x();
        let ys = layout.y();
        state.x_buf.resize(n, 0.0);
        state.y_buf.resize(n, 0.0);
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..n {
            let x = xs[i].to_f64();
            let y = ys[i].to_f64();
            state.x_buf[i] = x;
            state.y_buf[i] = y;
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        if iter == 0 && (max_x - min_x) < 1e-12 && (max_y - min_y) < 1e-12 {
            let spread = 0.5 * k;
            min_x = f64::INFINITY;
            min_y = f64::INFINITY;
            for i in 0..n {
                state.x_buf[i] += spread * (rng.next_f64() - 0.5);
                state.y_buf[i] += spread * (rng.next_f64() - 0.5);
                min_x = min_x.min(state.x_buf[i]);
                min_y = min_y.min(state.y_buf[i]);
            }
        }
        compute_grid_repulsion_2d(state, min_x, min_y, k, rng, disp);
        Ok(())
    }
}

impl<S: Scalar> FrRepulsion<Layout3d<S>> for Grid {
    type State = FrGrid3dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(FrGrid3dState::new(num_nodes))
    }

    fn configure_numerics(
        &self,
        state: &mut Self::State,
        coincident_dist_sq: f64,
        coincident_perturb_dist: f64,
        _bh_eps_sq: f64,
    ) -> CoreResult<()> {
        state.coincident_dist_sq = coincident_dist_sq;
        state.coincident_perturb_dist = coincident_perturb_dist;
        Ok(())
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        k: f64,
        iter: usize,
        rng: &mut DeterministicRng,
        disp: &mut [f64],
    ) -> CoreResult<()> {
        let n = layout.len();
        let expected = n
            .checked_mul(3)
            .ok_or_else(|| CoreError::invalid_input("FR 3D grid buffer size overflow"))?;
        if disp.len() != expected {
            return Err(CoreError::dimension_mismatch(
                expected,
                disp.len(),
                "FrRepulsion<Grid, Layout3d>::accumulate_repulsion",
            ));
        }
        if n < 2 {
            return Ok(());
        }

        let xs = layout.x();
        let ys = layout.y();
        let zs = layout.z();
        state.x_buf.resize(n, 0.0);
        state.y_buf.resize(n, 0.0);
        state.z_buf.resize(n, 0.0);
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for i in 0..n {
            let x = xs[i].to_f64();
            let y = ys[i].to_f64();
            let z = zs[i].to_f64();
            state.x_buf[i] = x;
            state.y_buf[i] = y;
            state.z_buf[i] = z;
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            min_z = min_z.min(z);
            max_z = max_z.max(z);
        }
        if iter == 0
            && (max_x - min_x) < 1e-12
            && (max_y - min_y) < 1e-12
            && (max_z - min_z) < 1e-12
        {
            let spread = 0.5 * k;
            min_x = f64::INFINITY;
            min_y = f64::INFINITY;
            min_z = f64::INFINITY;
            for i in 0..n {
                state.x_buf[i] += spread * (rng.next_f64() - 0.5);
                state.y_buf[i] += spread * (rng.next_f64() - 0.5);
                state.z_buf[i] += spread * (rng.next_f64() - 0.5);
                min_x = min_x.min(state.x_buf[i]);
                min_y = min_y.min(state.y_buf[i]);
                min_z = min_z.min(state.z_buf[i]);
            }
        }
        compute_grid_repulsion_3d(state, min_x, min_y, min_z, k, rng, disp);
        Ok(())
    }
}

impl<S: Scalar> FrRepulsion<Layout2d<S>> for FrBackend {
    type State = FrDynamic2dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        FrBackend::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        match self {
            Self::Exact(ex) => Ok(FrDynamic2dState::Exact(<Exact as FrRepulsion<
                Layout2d<S>,
            >>::init_state(
                ex, num_nodes
            )?)),
            Self::BarnesHut(bh) => Ok(FrDynamic2dState::BarnesHut(<BarnesHut as FrRepulsion<
                Layout2d<S>,
            >>::init_state(
                bh, num_nodes
            )?)),
            Self::Grid(gr) => Ok(FrDynamic2dState::Grid(<Grid as FrRepulsion<
                Layout2d<S>,
            >>::init_state(
                gr, num_nodes
            )?)),
        }
    }

    fn configure_numerics(
        &self,
        state: &mut Self::State,
        coincident_dist_sq: f64,
        coincident_perturb_dist: f64,
        bh_eps_sq: f64,
    ) -> CoreResult<()> {
        match (self, state) {
            (Self::Exact(ex), FrDynamic2dState::Exact(st)) => {
                <Exact as FrRepulsion<Layout2d<S>>>::configure_numerics(
                    ex,
                    st,
                    coincident_dist_sq,
                    coincident_perturb_dist,
                    bh_eps_sq,
                )
            }
            (Self::BarnesHut(bh), FrDynamic2dState::BarnesHut(st)) => {
                <BarnesHut as FrRepulsion<Layout2d<S>>>::configure_numerics(
                    bh,
                    st,
                    coincident_dist_sq,
                    coincident_perturb_dist,
                    bh_eps_sq,
                )
            }
            (Self::Grid(gr), FrDynamic2dState::Grid(st)) => {
                <Grid as FrRepulsion<Layout2d<S>>>::configure_numerics(
                    gr,
                    st,
                    coincident_dist_sq,
                    coincident_perturb_dist,
                    bh_eps_sq,
                )
            }
            _ => Err(CoreError::invalid_input(
                "FrBackend state mismatch in Fruchterman-Reingold 2D",
            )),
        }
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        k: f64,
        iter: usize,
        rng: &mut DeterministicRng,
        disp: &mut [f64],
    ) -> CoreResult<()> {
        match (self, state) {
            (Self::Exact(ex), FrDynamic2dState::Exact(st)) => {
                ex.accumulate_repulsion(st, layout, k, iter, rng, disp)
            }
            (Self::BarnesHut(bh), FrDynamic2dState::BarnesHut(st)) => {
                bh.accumulate_repulsion(st, layout, k, iter, rng, disp)
            }
            (Self::Grid(gr), FrDynamic2dState::Grid(st)) => {
                gr.accumulate_repulsion(st, layout, k, iter, rng, disp)
            }
            _ => Err(CoreError::invalid_input(
                "FrBackend state mismatch in Fruchterman-Reingold 2D",
            )),
        }
    }
}

impl<S: Scalar> FrRepulsion<Layout3d<S>> for FrBackend {
    type State = FrDynamic3dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        FrBackend::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        match self {
            Self::Exact(ex) => Ok(FrDynamic3dState::Exact(<Exact as FrRepulsion<
                Layout3d<S>,
            >>::init_state(
                ex, num_nodes
            )?)),
            Self::BarnesHut(bh) => Ok(FrDynamic3dState::BarnesHut(Box::new(
                <BarnesHut as FrRepulsion<Layout3d<S>>>::init_state(bh, num_nodes)?,
            ))),
            Self::Grid(gr) => Ok(FrDynamic3dState::Grid(<Grid as FrRepulsion<
                Layout3d<S>,
            >>::init_state(
                gr, num_nodes
            )?)),
        }
    }

    fn configure_numerics(
        &self,
        state: &mut Self::State,
        coincident_dist_sq: f64,
        coincident_perturb_dist: f64,
        bh_eps_sq: f64,
    ) -> CoreResult<()> {
        match (self, state) {
            (Self::Exact(ex), FrDynamic3dState::Exact(st)) => {
                <Exact as FrRepulsion<Layout3d<S>>>::configure_numerics(
                    ex,
                    st,
                    coincident_dist_sq,
                    coincident_perturb_dist,
                    bh_eps_sq,
                )
            }
            (Self::BarnesHut(bh), FrDynamic3dState::BarnesHut(st)) => {
                <BarnesHut as FrRepulsion<Layout3d<S>>>::configure_numerics(
                    bh,
                    st.as_mut(),
                    coincident_dist_sq,
                    coincident_perturb_dist,
                    bh_eps_sq,
                )
            }
            (Self::Grid(gr), FrDynamic3dState::Grid(st)) => {
                <Grid as FrRepulsion<Layout3d<S>>>::configure_numerics(
                    gr,
                    st,
                    coincident_dist_sq,
                    coincident_perturb_dist,
                    bh_eps_sq,
                )
            }
            _ => Err(CoreError::invalid_input(
                "FrBackend state mismatch in Fruchterman-Reingold 3D",
            )),
        }
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        k: f64,
        iter: usize,
        rng: &mut DeterministicRng,
        disp: &mut [f64],
    ) -> CoreResult<()> {
        match (self, state) {
            (Self::Exact(ex), FrDynamic3dState::Exact(st)) => {
                ex.accumulate_repulsion(st, layout, k, iter, rng, disp)
            }
            (Self::BarnesHut(bh), FrDynamic3dState::BarnesHut(st)) => {
                bh.accumulate_repulsion(st.as_mut(), layout, k, iter, rng, disp)
            }
            (Self::Grid(gr), FrDynamic3dState::Grid(st)) => {
                gr.accumulate_repulsion(st, layout, k, iter, rng, disp)
            }
            _ => Err(CoreError::invalid_input(
                "FrBackend state mismatch in Fruchterman-Reingold 3D",
            )),
        }
    }
}
