use egraph_core::{CoreError, CoreResult, ForceBufferMut, Layout2d, Layout3d, Scalar};
use egraph_spatial_fft::{Fft2dWorkspace, IbFft2d, IbFftGridPolicy, KernelSofteningPolicy};
use egraph_spatial_trees::{ArenaOctree3d, ArenaQuadtree2d};

use crate::backends::{BarnesHut, IbFft};

use super::config::FieldFftStats;
use super::repulsion::TFdpRepulsion;

/// Workspace state for [`Exact`] repulsion in [`TFdpSolver`](super::TFdpSolver).
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct ExactTFdpState;

/// Workspace state for 2D [`BarnesHut`] repulsion in [`TFdpSolver`](super::TFdpSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct TFdpBarnesHut2dState<S: Scalar> {
    quadtree: ArenaQuadtree2d<S>,
    rep_x: Vec<S>,
    rep_y: Vec<S>,
}

/// Workspace state for 3D [`BarnesHut`] repulsion in [`TFdpSolver`](super::TFdpSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct TFdpBarnesHut3dState<S: Scalar> {
    octree: ArenaOctree3d<S>,
    rep_x: Vec<S>,
    rep_y: Vec<S>,
    rep_z: Vec<S>,
}

/// Workspace state for [`IbFft`] repulsion in [`TFdpSolver`](super::TFdpSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct TFdpIbFft2dState<S: Scalar> {
    ibfft: IbFft2d<S>,
    fft_ws: Fft2dWorkspace,
    scaled_x: Vec<S>,
    scaled_y: Vec<S>,
    phi_1: Vec<S>,
    rep_x: Vec<S>,
    rep_y: Vec<S>,
    last_fft_stats: Option<FieldFftStats>,
}

fn write_2d_rep_scaled<S: Scalar>(
    src_x: &[S],
    src_y: &[S],
    scale: f64,
    mut rep_out: ForceBufferMut<'_>,
) -> CoreResult<()> {
    let n = src_x.len();
    match rep_out.reborrow() {
        ForceBufferMut::Soa2d { x, y } => {
            for i in 0..n {
                x[i] = src_x[i].to_f64() * scale;
                y[i] = src_y[i].to_f64() * scale;
            }
        }
        ForceBufferMut::Interleaved { values, .. } => {
            for i in 0..n {
                values[2 * i] = src_x[i].to_f64() * scale;
                values[2 * i + 1] = src_y[i].to_f64() * scale;
            }
        }
        _ => {
            return Err(CoreError::invalid_input(
                "TFdpRepulsion 2D requires Soa2d or Interleaved ForceBufferMut",
            ));
        }
    }
    Ok(())
}

fn write_3d_rep_scaled<S: Scalar>(
    src_x: &[S],
    src_y: &[S],
    src_z: &[S],
    scale: f64,
    mut rep_out: ForceBufferMut<'_>,
) -> CoreResult<()> {
    let n = src_x.len();
    match rep_out.reborrow() {
        ForceBufferMut::Soa3d { x, y, z } => {
            for i in 0..n {
                x[i] = src_x[i].to_f64() * scale;
                y[i] = src_y[i].to_f64() * scale;
                z[i] = src_z[i].to_f64() * scale;
            }
        }
        ForceBufferMut::Interleaved { values, .. } => {
            for i in 0..n {
                values[3 * i] = src_x[i].to_f64() * scale;
                values[3 * i + 1] = src_y[i].to_f64() * scale;
                values[3 * i + 2] = src_z[i].to_f64() * scale;
            }
        }
        _ => {
            return Err(CoreError::invalid_input(
                "TFdpRepulsion 3D requires Soa3d or Interleaved ForceBufferMut",
            ));
        }
    }
    Ok(())
}

impl<S: Scalar> TFdpRepulsion<Layout2d<S>> for BarnesHut {
    type State = TFdpBarnesHut2dState<S>;

    fn validate(&self) -> CoreResult<()> {
        self.validate()
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        let mut quadtree = ArenaQuadtree2d::new();
        quadtree.set_max_depth(self.quadtree_max_depth)?;
        quadtree.set_coincident_dist_sq(self.coincident_dist_sq)?;
        Ok(TFdpBarnesHut2dState {
            quadtree,
            rep_x: vec![S::ZERO; num_nodes],
            rep_y: vec![S::ZERO; num_nodes],
        })
    }

    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        gamma: f64,
        mut rep_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        rep_out.validate_shape(n, 2, "BarnesHut::compute_repulsion(TFdp 2d)")?;
        if n < 2 {
            rep_out.zero_fill();
            return Ok(());
        }
        if state.rep_x.len() != n {
            state.rep_x.resize(n, S::ZERO);
            state.rep_y.resize(n, S::ZERO);
        }
        state.quadtree.build(layout)?;
        let theta_s = S::from_f64(self.theta);
        let scale = if (gamma - 1.0).abs() <= 1e-12 {
            state.quadtree.compute_coulomb_repulsion(
                theta_s,
                S::ONE,
                &mut state.rep_x,
                &mut state.rep_y,
            )?;
            1.0
        } else if (gamma - 2.0).abs() <= 1e-12 {
            let total_z =
                state
                    .quadtree
                    .compute_kl_repulsion(theta_s, &mut state.rep_x, &mut state.rep_y)?;
            total_z.to_f64()
        } else {
            let q = 2.0 * gamma - 2.0;
            state.quadtree.compute_maxent_repulsion(
                theta_s,
                q,
                S::ONE,
                &mut state.rep_x,
                &mut state.rep_y,
            )?;
            1.0
        };
        write_2d_rep_scaled(&state.rep_x, &state.rep_y, scale, rep_out)
    }
}

impl<S: Scalar> TFdpRepulsion<Layout3d<S>> for BarnesHut {
    type State = TFdpBarnesHut3dState<S>;

    fn validate(&self) -> CoreResult<()> {
        self.validate()
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        let mut octree = ArenaOctree3d::new();
        octree.set_max_depth(self.quadtree_max_depth)?;
        octree.set_coincident_dist_sq(self.coincident_dist_sq)?;
        Ok(TFdpBarnesHut3dState {
            octree,
            rep_x: vec![S::ZERO; num_nodes],
            rep_y: vec![S::ZERO; num_nodes],
            rep_z: vec![S::ZERO; num_nodes],
        })
    }

    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout3d<S>,
        gamma: f64,
        mut rep_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        rep_out.validate_shape(n, 3, "BarnesHut::compute_repulsion(TFdp 3d)")?;
        if n < 2 {
            rep_out.zero_fill();
            return Ok(());
        }
        if state.rep_x.len() != n {
            state.rep_x.resize(n, S::ZERO);
            state.rep_y.resize(n, S::ZERO);
            state.rep_z.resize(n, S::ZERO);
        }
        state.octree.build_3d(layout)?;
        let theta_s = S::from_f64(self.theta);
        let scale = if (gamma - 1.0).abs() <= 1e-12 {
            state.octree.compute_coulomb_repulsion(
                theta_s,
                S::ONE,
                &mut state.rep_x,
                &mut state.rep_y,
                &mut state.rep_z,
            )?;
            1.0
        } else if (gamma - 2.0).abs() <= 1e-12 {
            let total_z = state.octree.compute_kl_repulsion(
                theta_s,
                &mut state.rep_x,
                &mut state.rep_y,
                &mut state.rep_z,
            )?;
            total_z.to_f64()
        } else {
            let q = 2.0 * gamma - 2.0;
            state.octree.compute_maxent_repulsion(
                theta_s,
                q,
                S::ONE,
                &mut state.rep_x,
                &mut state.rep_y,
                &mut state.rep_z,
            )?;
            1.0
        };
        write_3d_rep_scaled(&state.rep_x, &state.rep_y, &state.rep_z, scale, rep_out)
    }
}

impl<S: Scalar> TFdpRepulsion<Layout2d<S>> for IbFft {
    type State = TFdpIbFft2dState<S>;

    fn validate(&self) -> CoreResult<()> {
        self.validate()
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(TFdpIbFft2dState {
            ibfft: IbFft2d::new(self.ibfft.clone())?,
            fft_ws: Fft2dWorkspace::new(),
            scaled_x: vec![S::ZERO; num_nodes],
            scaled_y: vec![S::ZERO; num_nodes],
            phi_1: vec![S::ZERO; num_nodes],
            rep_x: vec![S::ZERO; num_nodes],
            rep_y: vec![S::ZERO; num_nodes],
            last_fft_stats: None,
        })
    }

    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        gamma: f64,
        mut rep_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        rep_out.validate_shape(n, 2, "IbFft::compute_repulsion(TFdp 2d)")?;
        if n < 2 {
            rep_out.zero_fill();
            return Ok(());
        }
        let xs = layout.x();
        let ys = layout.y();
        let mut min_x = xs[0].to_f64();
        let mut max_x = min_x;
        let mut min_y = ys[0].to_f64();
        let mut max_y = min_y;
        for i in 1..n {
            let x = xs[i].to_f64();
            let y = ys[i].to_f64();
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let max_grid_dim = match state.ibfft.config().grid_policy {
            IbFftGridPolicy::Fixed { nx, ny } => nx.max(ny),
            IbFftGridPolicy::SpanScaled { max_grid_dim, .. } => max_grid_dim,
            _ => 512,
        };
        let span_cap = (max_grid_dim as f64) * 0.4;
        let max_span = (max_x - min_x).max(max_y - min_y);
        let before_calls = state.fft_ws.fft_2d_call_count();
        let particle_fwd;
        let out_scale = if max_span > span_cap && max_span.is_finite() && span_cap > 0.0 {
            let cx = 0.5 * (min_x + max_x);
            let cy = 0.5 * (min_y + max_y);
            let scale = span_cap / max_span;
            let inv_scale = max_span / span_cap;
            let inv_scale_sq = inv_scale * inv_scale;
            for i in 0..n {
                state.scaled_x[i] = S::from_f64((xs[i].to_f64() - cx) * scale);
                state.scaled_y[i] = S::from_f64((ys[i].to_f64() - cy) * scale);
            }
            particle_fwd =
                state
                    .ibfft
                    .prepare_xy(&mut state.fft_ws, &state.scaled_x, &state.scaled_y)?;
            let soft = state
                .ibfft
                .grid_spec()
                .map_or(0.0, |spec| spec.softening_sq);
            let soft_scaled = if matches!(
                state.ibfft.config().softening_policy,
                KernelSofteningPolicy::GridSpacingFloor { .. }
            ) {
                soft * inv_scale_sq
            } else {
                soft
            };
            state.ibfft.evaluate_isotropic_kernel(
                &mut state.fft_ws,
                |d2| 1.0 / (1.0 + soft_scaled + d2 * inv_scale_sq).powf(gamma),
                &mut state.phi_1,
                &mut state.rep_x,
                &mut state.rep_y,
            )?;
            inv_scale
        } else {
            particle_fwd = state.ibfft.prepare_xy(&mut state.fft_ws, xs, ys)?;
            let soft = state
                .ibfft
                .grid_spec()
                .map_or(0.0, |spec| spec.softening_sq);
            state.ibfft.evaluate_isotropic_kernel(
                &mut state.fft_ws,
                |d2| 1.0 / (1.0 + soft + d2).powf(gamma),
                &mut state.phi_1,
                &mut state.rep_x,
                &mut state.rep_y,
            )?;
            1.0
        };
        let total_calls = state
            .fft_ws
            .fft_2d_call_count()
            .saturating_sub(before_calls);
        let spec = state.ibfft.grid_spec();
        state.last_fft_stats = Some(FieldFftStats {
            particle_forward_ffts: particle_fwd,
            kernel_forward_ffts: u64::from(total_calls > particle_fwd),
            inverse_ffts: total_calls.saturating_sub(particle_fwd + 1),
            total_fft_2d_calls: total_calls,
            nx: spec.map_or(0, |s| s.nx),
            ny: spec.map_or(0, |s| s.ny),
        });
        write_2d_rep_scaled(&state.rep_x, &state.rep_y, out_scale, rep_out)
    }

    #[inline]
    fn last_fft_stats<'a>(&self, state: &'a Self::State) -> Option<&'a FieldFftStats> {
        state.last_fft_stats.as_ref()
    }

    #[inline]
    fn total_fft_2d_calls(&self, state: &Self::State) -> u64 {
        state.fft_ws.fft_2d_call_count()
    }
}

#[cfg(test)]
mod tests {
    use egraph_core::ForceBufferMut;
    use egraph_spatial_fft::IbFftConfig;

    use super::*;

    #[test]
    fn t36_tfdp_grid_spacing_floor_scales_with_inv_scale_sq_and_tricritical_threshold() {
        // Large-span coordinates trigger max_span > span_cap rescaling (inv_scale ~ 15.6).
        let xs = [-1000.0_f64, 0.0, 1000.0, -2.0, 2.0, 0.0];
        let ys = [0.0_f64, -1000.0, 0.0, 1.0, -1.0, 1000.0];
        let layout = Layout2d::from_xy(xs.to_vec(), ys.to_vec()).unwrap();
        let backend = IbFft::new().with_ibfft(
            IbFftConfig::default()
                .with_softening_policy(KernelSofteningPolicy::GridSpacingFloor { scale: 1.0 }),
        );
        let mut state = <IbFft as TFdpRepulsion<Layout2d<f64>>>::init_state(&backend, xs.len())
            .expect("init_state");
        let mut rx = vec![0.0_f64; xs.len()];
        let mut ry = vec![0.0_f64; xs.len()];
        let rep_out = ForceBufferMut::Soa2d {
            x: &mut rx,
            y: &mut ry,
        };
        backend
            .compute_repulsion(&mut state, &layout, 2.0, rep_out)
            .expect("compute_repulsion");
        assert!(state.phi_1.iter().all(|&p| p.is_finite() && p > 0.0));
        assert!(rx[0] < 0.0 && rx[2] > 0.0);

        // Verify T36.1 tricritical line alpha_c(gamma) = gamma^(-1/2) for gamma = 2.5.
        let gamma = 2.5_f64;
        let alpha_c = gamma.powf(-0.5);
        let phi = |u: f64, alpha: f64| (1.0 + u).powf(gamma) / (1.0 + u / (alpha * alpha));
        // Subcritical alpha < alpha_c exhibits a dip g_min < 1 (bistable hysteresis window).
        let a_sub = 0.8 * alpha_c;
        let u_star = (1.0 - gamma * a_sub * a_sub) / (gamma - 1.0);
        assert!(u_star > 0.0 && phi(u_star, a_sub) < 1.0);
        // Supercritical alpha >= alpha_c is strictly increasing on u >= 0 (phi >= 1).
        assert!(phi(0.01, alpha_c) > 1.0 && phi(1.0, alpha_c) > phi(0.01, alpha_c));
    }
}
