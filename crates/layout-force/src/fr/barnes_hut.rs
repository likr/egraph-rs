use egraph_core::{
    CoreError, CoreResult, DeterministicRng, ForceBufferMut, Layout2d, Layout3d, Scalar,
};
use egraph_spatial_trees::{ArenaOctree3d, ArenaQuadtree2d};

use crate::backend::BarnesHut;

use super::repulsion::FrRepulsion;

/// Scratch state for 2D [`BarnesHut`] repulsion in [`FruchtermanReingoldSolver`](super::FruchtermanReingoldSolver).
#[derive(Debug, Clone)]
pub struct FrBarnesHut2dState {
    bh_eps_sq: f64,
    quadtree: ArenaQuadtree2d<f64>,
    x_buf: Vec<f64>,
    y_buf: Vec<f64>,
}

/// Scratch state for 3D [`BarnesHut`] repulsion in [`FruchtermanReingoldSolver`](super::FruchtermanReingoldSolver).
#[derive(Debug, Clone)]
pub struct FrBarnesHut3dState {
    bh_eps_sq: f64,
    octree: ArenaOctree3d<f64>,
    x_buf: Vec<f64>,
    y_buf: Vec<f64>,
    z_buf: Vec<f64>,
}

impl<S: Scalar> FrRepulsion<Layout2d<S>> for BarnesHut {
    type State = FrBarnesHut2dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        BarnesHut::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(FrBarnesHut2dState {
            bh_eps_sq: 1e-12,
            quadtree: ArenaQuadtree2d::new(),
            x_buf: vec![0.0; num_nodes],
            y_buf: vec![0.0; num_nodes],
        })
    }

    fn configure_numerics(
        &self,
        state: &mut Self::State,
        _coincident_dist_sq: f64,
        _coincident_perturb_dist: f64,
        bh_eps_sq: f64,
    ) -> CoreResult<()> {
        state.bh_eps_sq = bh_eps_sq;
        Ok(())
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        k: f64,
        iter: usize,
        rng: &mut DeterministicRng,
        disp: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        disp.validate_shape(
            n,
            2,
            "FrRepulsion<BarnesHut, Layout2d>::accumulate_repulsion",
        )?;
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
            for i in 0..n {
                state.x_buf[i] += spread * (rng.next_f64() - 0.5);
                state.y_buf[i] += spread * (rng.next_f64() - 0.5);
            }
        }

        state.quadtree.build_xy(&state.x_buf, &state.y_buf)?;
        let theta_sq = self.theta() * self.theta();
        let k_sq = k * k;
        match disp {
            ForceBufferMut::Soa2d {
                x: disp_x,
                y: disp_y,
            } => {
                for i in 0..n {
                    let (fx, fy) =
                        state
                            .quadtree
                            .eval_point_coulomb_raw(i, theta_sq, state.bh_eps_sq)?;
                    disp_x[i] += k_sq * fx;
                    disp_y[i] += k_sq * fy;
                }
            }
            ForceBufferMut::Interleaved { values, .. } => {
                for i in 0..n {
                    let (fx, fy) =
                        state
                            .quadtree
                            .eval_point_coulomb_raw(i, theta_sq, state.bh_eps_sq)?;
                    values[2 * i] += k_sq * fx;
                    values[2 * i + 1] += k_sq * fy;
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "FrRepulsion<BarnesHut, Layout2d> buffer layout mismatch",
                ));
            }
        }
        Ok(())
    }
}

impl<S: Scalar> FrRepulsion<Layout3d<S>> for BarnesHut {
    type State = FrBarnesHut3dState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        BarnesHut::validate(self)
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(FrBarnesHut3dState {
            bh_eps_sq: 1e-12,
            octree: ArenaOctree3d::new(),
            x_buf: vec![0.0; num_nodes],
            y_buf: vec![0.0; num_nodes],
            z_buf: vec![0.0; num_nodes],
        })
    }

    fn configure_numerics(
        &self,
        state: &mut Self::State,
        _coincident_dist_sq: f64,
        _coincident_perturb_dist: f64,
        bh_eps_sq: f64,
    ) -> CoreResult<()> {
        state.bh_eps_sq = bh_eps_sq;
        Ok(())
    }

    fn accumulate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        k: f64,
        iter: usize,
        rng: &mut DeterministicRng,
        disp: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        disp.validate_shape(
            n,
            3,
            "FrRepulsion<BarnesHut, Layout3d>::accumulate_repulsion",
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
            for i in 0..n {
                state.x_buf[i] += spread * (rng.next_f64() - 0.5);
                state.y_buf[i] += spread * (rng.next_f64() - 0.5);
                state.z_buf[i] += spread * (rng.next_f64() - 0.5);
            }
        }

        state
            .octree
            .build_xyz(&state.x_buf, &state.y_buf, &state.z_buf)?;
        let theta_sq = self.theta() * self.theta();
        let k_sq = k * k;
        match disp {
            ForceBufferMut::Soa3d {
                x: disp_x,
                y: disp_y,
                z: disp_z,
            } => {
                for i in 0..n {
                    let (fx, fy, fz) =
                        state
                            .octree
                            .eval_point_coulomb_raw(i, theta_sq, state.bh_eps_sq)?;
                    disp_x[i] += k_sq * fx;
                    disp_y[i] += k_sq * fy;
                    disp_z[i] += k_sq * fz;
                }
            }
            ForceBufferMut::Interleaved { values, .. } => {
                for i in 0..n {
                    let (fx, fy, fz) =
                        state
                            .octree
                            .eval_point_coulomb_raw(i, theta_sq, state.bh_eps_sq)?;
                    values[3 * i] += k_sq * fx;
                    values[3 * i + 1] += k_sq * fy;
                    values[3 * i + 2] += k_sq * fz;
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "FrRepulsion<BarnesHut, Layout3d> buffer layout mismatch",
                ));
            }
        }
        Ok(())
    }
}
