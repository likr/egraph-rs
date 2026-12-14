use egraph_core::{CoreError, CoreResult, ForceBufferMut, Layout2d, Layout3d, Scalar};
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};
use egraph_spatial_trees::{ArenaOctree3d, ArenaQuadtree2d};

use crate::backends::BarnesHut;

use super::repulsion::TsNetRepulsion;
use super::repulsion_impls::check_force_buffers;

/// Workspace state for 2D [`BarnesHut`] repulsion in [`TsNetSolver`](super::TsNetSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct BarnesHut2dState<S: Scalar> {
    quadtree: ArenaQuadtree2d<S>,
    rep_x: Vec<S>,
    rep_y: Vec<S>,
    ent_x: Vec<S>,
    ent_y: Vec<S>,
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

fn write_2d_forces<S: Scalar>(src_x: &[S], src_y: &[S], out: ForceBufferMut<'_>) -> CoreResult<()> {
    let n = src_x.len();
    match out {
        ForceBufferMut::Soa2d { x, y } => {
            for i in 0..n {
                x[i] = src_x[i].to_f64();
                y[i] = src_y[i].to_f64();
            }
            Ok(())
        }
        ForceBufferMut::Interleaved { values, .. } => {
            for i in 0..n {
                values[2 * i] = src_x[i].to_f64();
                values[2 * i + 1] = src_y[i].to_f64();
            }
            Ok(())
        }
        _ => Err(CoreError::dimension_mismatch(2, 3, "write_2d_forces")),
    }
}

fn write_3d_forces<S: Scalar>(
    src_x: &[S],
    src_y: &[S],
    src_z: &[S],
    out: ForceBufferMut<'_>,
) -> CoreResult<()> {
    let n = src_x.len();
    match out {
        ForceBufferMut::Soa3d { x, y, z } => {
            for i in 0..n {
                x[i] = src_x[i].to_f64();
                y[i] = src_y[i].to_f64();
                z[i] = src_z[i].to_f64();
            }
            Ok(())
        }
        ForceBufferMut::Interleaved { values, .. } => {
            for i in 0..n {
                values[3 * i] = src_x[i].to_f64();
                values[3 * i + 1] = src_y[i].to_f64();
                values[3 * i + 2] = src_z[i].to_f64();
            }
            Ok(())
        }
        _ => Err(CoreError::dimension_mismatch(3, 2, "write_3d_forces")),
    }
}

impl<S: Scalar> TsNetRepulsion<Layout2d<S>> for BarnesHut {
    type State = BarnesHut2dState<S>;

    fn validate(&self) -> CoreResult<()> {
        BarnesHut::validate(self)
    }

    fn init_state(
        &self,
        num_nodes: usize,
        _epsilon_r: f64,
        any_entropy: bool,
        _init_entropy: bool,
        _entropy_kernel: EntropyKernel,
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
        })
    }

    #[inline]
    fn supports_entropy_kernel(&self, _kernel: EntropyKernel) -> bool {
        true
    }

    fn evaluate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        mut rep_out: ForceBufferMut<'_>,
        mut ent_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        validate_bh_kernels(kernel, entropy_kernel, compute_entropy)?;
        let n = layout.len();
        check_force_buffers(
            n,
            2,
            compute_entropy,
            &rep_out,
            &ent_out,
            "BarnesHut::evaluate_repulsion(2d)",
        )?;
        if n < 2 {
            rep_out.zero_fill();
            if compute_entropy {
                ent_out.zero_fill();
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
        write_2d_forces(&state.rep_x, &state.rep_y, rep_out)?;
        if compute_entropy {
            write_2d_forces(&state.ent_x, &state.ent_y, ent_out)?;
        }
        Ok(())
    }
}

impl<S: Scalar> TsNetRepulsion<Layout3d<S>> for BarnesHut {
    type State = BarnesHut3dState<S>;

    fn validate(&self) -> CoreResult<()> {
        BarnesHut::validate(self)
    }

    fn init_state(
        &self,
        num_nodes: usize,
        _epsilon_r: f64,
        any_entropy: bool,
        _init_entropy: bool,
        _entropy_kernel: EntropyKernel,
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
    fn supports_entropy_kernel(&self, _kernel: EntropyKernel) -> bool {
        true
    }

    fn evaluate_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        kernel: FieldRepulsionKernel,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
        compute_entropy: bool,
        mut rep_out: ForceBufferMut<'_>,
        mut ent_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        validate_bh_kernels(kernel, entropy_kernel, compute_entropy)?;
        let n = layout.len();
        check_force_buffers(
            n,
            3,
            compute_entropy,
            &rep_out,
            &ent_out,
            "BarnesHut::evaluate_repulsion(3d)",
        )?;
        if n < 2 {
            rep_out.zero_fill();
            if compute_entropy {
                ent_out.zero_fill();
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
        write_3d_forces(&state.rep_x, &state.rep_y, &state.rep_z, rep_out)?;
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
            write_3d_forces(&state.ent_x, &state.ent_y, &state.ent_z, ent_out)?;
        }
        Ok(())
    }
}
