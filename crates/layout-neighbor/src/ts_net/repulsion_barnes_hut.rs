use std::any::Any;

use egraph_core::{CoreError, CoreResult, Layout2d, Layout3d, Scalar};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};
use egraph_spatial_trees::{ArenaOctree3d, ArenaQuadtree2d};

use crate::backends::BarnesHut;

use super::repulsion::{TsNetRepulsion, TsNetRepulsion2dView};
use super::repulsion_impls::check_force_slices;

/// Workspace state for 2D [`BarnesHut`] repulsion in [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct BarnesHut2dState<S: Scalar> {
    quadtree: ArenaQuadtree2d<S>,
    rep_x: Vec<S>,
    rep_y: Vec<S>,
    ent_x: Vec<S>,
    ent_y: Vec<S>,
    rep_x_f64: Vec<f64>,
    rep_y_f64: Vec<f64>,
    ent_x_f64: Vec<f64>,
    ent_y_f64: Vec<f64>,
}

/// Workspace state for 3D [`BarnesHut`] repulsion in [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct BarnesHut3dState<S: Scalar> {
    octree: ArenaOctree3d<S>,
    rep_x: Vec<S>,
    rep_y: Vec<S>,
    rep_z: Vec<S>,
    ent_x: Vec<S>,
    ent_y: Vec<S>,
    ent_z: Vec<S>,
}

fn validate_bh_kernels(
    kernel: FieldRepulsionKernel,
    entropy_kernel: EntropyKernel,
    compute_entropy: bool,
) -> CoreResult<()> {
    if !matches!(kernel, FieldRepulsionKernel::Cauchy) {
        return Err(CoreError::unsupported(format!(
            "BarnesHut does not support repulsion kernel {kernel:?}"
        )));
    }
    if compute_entropy
        && !matches!(
            entropy_kernel,
            EntropyKernel::InverseDistanceLinear | EntropyKernel::InverseSquaredSoftened
        )
    {
        return Err(CoreError::unsupported(format!(
            "BarnesHut does not support entropy_kernel {entropy_kernel:?}"
        )));
    }
    Ok(())
}

fn eval_bh_2d_core<S: Scalar>(
    bh: &BarnesHut,
    state: &mut BarnesHut2dState<S>,
    layout: &Layout2d<S>,
    entropy_kernel: EntropyKernel,
    epsilon_r: f64,
    compute_entropy: bool,
) -> CoreResult<()> {
    let n = layout.len();
    if state.rep_x.len() != n {
        state.rep_x.resize(n, S::ZERO);
        state.rep_y.resize(n, S::ZERO);
    }
    if compute_entropy && state.ent_x.len() != n {
        state.ent_x.resize(n, S::ZERO);
        state.ent_y.resize(n, S::ZERO);
    }

    state.quadtree.build(layout)?;
    let theta_s = S::from_f64(bh.theta);
    state
        .quadtree
        .compute_kl_repulsion(theta_s, &mut state.rep_x, &mut state.rep_y)?;
    if compute_entropy {
        if !epsilon_r.is_finite() || epsilon_r <= 0.0 {
            return Err(CoreError::invalid_input(
                "epsilon_r must be finite and > 0.0",
            ));
        }
        let eps_s = S::from_f64(epsilon_r).max(S::MIN_POSITIVE);
        match entropy_kernel {
            EntropyKernel::InverseDistanceLinear => state.quadtree.compute_entropy_repulsion(
                theta_s,
                eps_s,
                &mut state.ent_x,
                &mut state.ent_y,
            )?,
            EntropyKernel::InverseSquaredSoftened => {
                state.quadtree.compute_entropy_repulsion_inverse_sq(
                    theta_s,
                    eps_s,
                    &mut state.ent_x,
                    &mut state.ent_y,
                )?
            }
            _ => {
                return Err(CoreError::unsupported(format!(
                    "BarnesHut does not support entropy_kernel {entropy_kernel:?}"
                )));
            }
        }
    }
    Ok(())
}

impl<S: Scalar> TsNetRepulsion<Layout2d<S>> for BarnesHut {
    type State = BarnesHut2dState<S>;

    fn validate_config(&self) -> CoreResult<()> {
        self.validate()
    }

    fn init_state(
        &self,
        num_nodes: usize,
        _epsilon_r: f64,
        any_entropy: bool,
        _init_entropy: bool,
    ) -> CoreResult<Self::State> {
        let ent_len = if any_entropy { num_nodes } else { 0 };
        let mut quadtree = ArenaQuadtree2d::new();
        quadtree.set_max_depth(self.quadtree_max_depth)?;
        quadtree.set_coincident_dist_sq(self.coincident_dist_sq)?;
        Ok(BarnesHut2dState {
            quadtree,
            rep_x: vec![S::ZERO; num_nodes],
            rep_y: vec![S::ZERO; num_nodes],
            ent_x: vec![S::ZERO; ent_len],
            ent_y: vec![S::ZERO; ent_len],
            rep_x_f64: Vec::new(),
            rep_y_f64: Vec::new(),
            ent_x_f64: Vec::new(),
            ent_y_f64: Vec::new(),
        })
    }

    #[inline]
    fn has_builtin_step_kernels(&self) -> bool {
        true
    }

    #[inline]
    fn default_entropy_kernel_for_state(&self, _state: &Self::State) -> EntropyKernel {
        EntropyKernel::InverseDistanceLinear
    }

    #[inline]
    fn supports_entropy_kernel(&self, _kernel: EntropyKernel) -> bool {
        true
    }

    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        self.compute_repulsion_with_kernels(
            state,
            layout,
            FieldRepulsionKernel::Cauchy,
            EntropyKernel::InverseDistanceLinear,
            epsilon_r,
            compute_entropy,
            rep_forces,
            ent_forces,
        )
    }

    fn compute_repulsion_with_kernels(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        validate_bh_kernels(kernel, entropy_kernel, compute_entropy)?;
        let n = layout.len();
        check_force_slices(
            n,
            2,
            compute_entropy,
            rep_forces,
            ent_forces,
            "BarnesHut::compute_repulsion(2d)",
        )?;
        if n < 2 {
            rep_forces.fill(0.0);
            if compute_entropy {
                ent_forces.fill(0.0);
            }
            return Ok(());
        }

        eval_bh_2d_core(
            self,
            state,
            layout,
            entropy_kernel,
            epsilon_r,
            compute_entropy,
        )?;
        for i in 0..n {
            rep_forces[2 * i] = state.rep_x[i].to_f64();
            rep_forces[2 * i + 1] = state.rep_y[i].to_f64();
        }
        if compute_entropy {
            for i in 0..n {
                ent_forces[2 * i] = state.ent_x[i].to_f64();
                ent_forces[2 * i + 1] = state.ent_y[i].to_f64();
            }
        }
        Ok(())
    }

    fn try_compute_repulsion_2d_soa<'a>(
        &self,
        state: &'a mut Self::State,
        layout: &Layout2d<S>,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
    ) -> Option<CoreResult<TsNetRepulsion2dView<'a>>> {
        if let Err(err) = validate_bh_kernels(kernel, entropy_kernel, compute_entropy) {
            return Some(Err(err));
        }
        let n = layout.len();
        if n < 2 {
            state.rep_x_f64.resize(n, 0.0);
            state.rep_x_f64.fill(0.0);
            state.rep_y_f64.resize(n, 0.0);
            state.rep_y_f64.fill(0.0);
            if compute_entropy {
                state.ent_x_f64.resize(n, 0.0);
                state.ent_x_f64.fill(0.0);
                state.ent_y_f64.resize(n, 0.0);
                state.ent_y_f64.fill(0.0);
                return Some(Ok(TsNetRepulsion2dView::new(
                    &state.rep_x_f64,
                    &state.rep_y_f64,
                    &state.ent_x_f64,
                    &state.ent_y_f64,
                )));
            }
            return Some(Ok(TsNetRepulsion2dView::new(
                &state.rep_x_f64,
                &state.rep_y_f64,
                &[],
                &[],
            )));
        }

        if let Err(err) = eval_bh_2d_core(
            self,
            state,
            layout,
            entropy_kernel,
            epsilon_r,
            compute_entropy,
        ) {
            return Some(Err(err));
        }

        if let (Some(rx), Some(ry)) = (
            (&state.rep_x as &dyn Any).downcast_ref::<Vec<f64>>(),
            (&state.rep_y as &dyn Any).downcast_ref::<Vec<f64>>(),
        ) {
            let (ex, ey) = if compute_entropy {
                let ex = (&state.ent_x as &dyn Any)
                    .downcast_ref::<Vec<f64>>()
                    .expect("S == f64")
                    .as_slice();
                let ey = (&state.ent_y as &dyn Any)
                    .downcast_ref::<Vec<f64>>()
                    .expect("S == f64")
                    .as_slice();
                (ex, ey)
            } else {
                (&[][..], &[][..])
            };
            return Some(Ok(TsNetRepulsion2dView::new(rx, ry, ex, ey)));
        }

        state.rep_x_f64.resize(n, 0.0);
        state.rep_y_f64.resize(n, 0.0);
        for i in 0..n {
            state.rep_x_f64[i] = state.rep_x[i].to_f64();
            state.rep_y_f64[i] = state.rep_y[i].to_f64();
        }
        if compute_entropy {
            state.ent_x_f64.resize(n, 0.0);
            state.ent_y_f64.resize(n, 0.0);
            for i in 0..n {
                state.ent_x_f64[i] = state.ent_x[i].to_f64();
                state.ent_y_f64[i] = state.ent_y[i].to_f64();
            }
            Some(Ok(TsNetRepulsion2dView::new(
                &state.rep_x_f64,
                &state.rep_y_f64,
                &state.ent_x_f64,
                &state.ent_y_f64,
            )))
        } else {
            Some(Ok(TsNetRepulsion2dView::new(
                &state.rep_x_f64,
                &state.rep_y_f64,
                &[],
                &[],
            )))
        }
    }
}

impl<S: Scalar> TsNetRepulsion<Layout3d<S>> for BarnesHut {
    type State = BarnesHut3dState<S>;

    fn validate_config(&self) -> CoreResult<()> {
        self.validate()
    }

    fn init_state(
        &self,
        num_nodes: usize,
        _epsilon_r: f64,
        any_entropy: bool,
        _init_entropy: bool,
    ) -> CoreResult<Self::State> {
        let ent_len = if any_entropy { num_nodes } else { 0 };
        let mut octree = ArenaOctree3d::new();
        octree.set_max_depth(self.quadtree_max_depth)?;
        octree.set_coincident_dist_sq(self.coincident_dist_sq)?;
        Ok(BarnesHut3dState {
            octree,
            rep_x: vec![S::ZERO; num_nodes],
            rep_y: vec![S::ZERO; num_nodes],
            rep_z: vec![S::ZERO; num_nodes],
            ent_x: vec![S::ZERO; ent_len],
            ent_y: vec![S::ZERO; ent_len],
            ent_z: vec![S::ZERO; ent_len],
        })
    }

    #[inline]
    fn has_builtin_step_kernels(&self) -> bool {
        true
    }

    #[inline]
    fn default_entropy_kernel_for_state(&self, _state: &Self::State) -> EntropyKernel {
        EntropyKernel::InverseDistanceLinear
    }

    #[inline]
    fn supports_entropy_kernel(&self, _kernel: EntropyKernel) -> bool {
        true
    }

    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        self.compute_repulsion_with_kernels(
            state,
            layout,
            FieldRepulsionKernel::Cauchy,
            EntropyKernel::InverseDistanceLinear,
            epsilon_r,
            compute_entropy,
            rep_forces,
            ent_forces,
        )
    }

    fn compute_repulsion_with_kernels(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        rep_forces: &mut [f64],
        ent_forces: &mut [f64],
    ) -> CoreResult<()> {
        validate_bh_kernels(kernel, entropy_kernel, compute_entropy)?;
        let n = layout.len();
        check_force_slices(
            n,
            3,
            compute_entropy,
            rep_forces,
            ent_forces,
            "BarnesHut::compute_repulsion(3d)",
        )?;
        if n < 2 {
            rep_forces.fill(0.0);
            if compute_entropy {
                ent_forces.fill(0.0);
            }
            return Ok(());
        }
        if state.rep_x.len() != n {
            state.rep_x.resize(n, S::ZERO);
            state.rep_y.resize(n, S::ZERO);
            state.rep_z.resize(n, S::ZERO);
        }
        if compute_entropy && state.ent_x.len() != n {
            state.ent_x.resize(n, S::ZERO);
            state.ent_y.resize(n, S::ZERO);
            state.ent_z.resize(n, S::ZERO);
        }

        state.octree.build_3d(layout)?;
        let theta_s = S::from_f64(self.theta);
        state.octree.compute_kl_repulsion(
            theta_s,
            &mut state.rep_x,
            &mut state.rep_y,
            &mut state.rep_z,
        )?;
        for i in 0..n {
            rep_forces[3 * i] = state.rep_x[i].to_f64();
            rep_forces[3 * i + 1] = state.rep_y[i].to_f64();
            rep_forces[3 * i + 2] = state.rep_z[i].to_f64();
        }
        if compute_entropy {
            if !epsilon_r.is_finite() || epsilon_r <= 0.0 {
                return Err(CoreError::invalid_input(
                    "epsilon_r must be finite and > 0.0",
                ));
            }
            let eps_s = S::from_f64(epsilon_r).max(S::MIN_POSITIVE);
            match entropy_kernel {
                EntropyKernel::InverseDistanceLinear => state.octree.compute_entropy_repulsion(
                    theta_s,
                    eps_s,
                    &mut state.ent_x,
                    &mut state.ent_y,
                    &mut state.ent_z,
                )?,
                EntropyKernel::InverseSquaredSoftened => {
                    state.octree.compute_entropy_repulsion_inverse_sq(
                        theta_s,
                        eps_s,
                        &mut state.ent_x,
                        &mut state.ent_y,
                        &mut state.ent_z,
                    )?
                }
                _ => {
                    return Err(CoreError::unsupported(format!(
                        "BarnesHut does not support entropy_kernel {entropy_kernel:?}"
                    )));
                }
            }
            for i in 0..n {
                ent_forces[3 * i] = state.ent_x[i].to_f64();
                ent_forces[3 * i + 1] = state.ent_y[i].to_f64();
                ent_forces[3 * i + 2] = state.ent_z[i].to_f64();
            }
        }
        Ok(())
    }
}
