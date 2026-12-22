use std::f64;

use egraph_core::{CoreError, CoreResult, ForceBufferMut, Layout2d, Scalar};
use egraph_spatial_fft::{Fft2dWorkspace, IbFft2d};

use crate::backends::{BarnesHut, Exact, IbFft, IbUmapBackend2d};

use super::config::FieldFftStats;
use super::ib_umap_repulsion::IbUmapRepulsion;
use super::quadtree::FieldQuadtree;

fn validate_repulsive_eps(repulsive_eps: f64, ctx: &'static str) -> CoreResult<()> {
    if !repulsive_eps.is_finite() {
        return Err(CoreError::non_finite(ctx));
    }
    if repulsive_eps <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "{ctx}: repulsive_eps must be > 0.0, got {repulsive_eps}"
        )));
    }
    Ok(())
}

fn write_2d_repulsion<S: Scalar>(
    src_x: &[S],
    src_y: &[S],
    mut rep_out: ForceBufferMut<'_>,
) -> CoreResult<()> {
    let n = src_x.len();
    match rep_out.reborrow() {
        ForceBufferMut::Soa2d { x, y } => {
            for i in 0..n {
                x[i] = src_x[i].to_f64();
                y[i] = src_y[i].to_f64();
            }
        }
        ForceBufferMut::Interleaved { values, .. } => {
            for i in 0..n {
                values[2 * i] = src_x[i].to_f64();
                values[2 * i + 1] = src_y[i].to_f64();
            }
        }
        _ => {
            return Err(CoreError::invalid_input(
                "IbUmapRepulsion 2D requires Soa2d or Interleaved ForceBufferMut",
            ));
        }
    }
    Ok(())
}

/// Workspace state for [`Exact`] repulsion in [`IbUmapSolver`](super::IbUmapSolver).
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct ExactIbUmapState;

/// Workspace state for 2D [`BarnesHut`] repulsion in [`IbUmapSolver`](super::IbUmapSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct IbUmapBarnesHut2dState<S: Scalar> {
    quadtree: FieldQuadtree,
    rep_x: Vec<S>,
    rep_y: Vec<S>,
}

impl<S: Scalar> IbUmapBarnesHut2dState<S> {
    #[cfg(test)]
    pub(super) fn quadtree_node_capacity(&self) -> usize {
        self.quadtree.nodes.capacity()
    }
}

/// Workspace state for [`IbFft`] repulsion in [`IbUmapSolver`](super::IbUmapSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct IbUmapIbFft2dState<S: Scalar> {
    ibfft: IbFft2d<S>,
    fft_ws: Fft2dWorkspace,
    phi_1: Vec<S>,
    rep_x: Vec<S>,
    rep_y: Vec<S>,
    last_fft_stats: Option<FieldFftStats>,
}

#[derive(Debug, Clone)]
enum IbUmapBackend2dStateInner<S: Scalar> {
    IbFft(Box<IbUmapIbFft2dState<S>>),
    BarnesHut(Box<IbUmapBarnesHut2dState<S>>),
    Exact(ExactIbUmapState),
}

/// Workspace state for [`IbUmapBackend2d`] repulsion in [`IbUmapSolver`](super::IbUmapSolver).
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct IbUmapBackend2dState<S: Scalar>(IbUmapBackend2dStateInner<S>);

impl<S: Scalar> IbUmapRepulsion<Layout2d<S>> for Exact {
    type State = ExactIbUmapState;

    fn validate(&self) -> CoreResult<()> {
        self.validate()
    }

    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(ExactIbUmapState)
    }

    fn compute_repulsion(
        &self,
        _state: &mut Self::State,
        layout: &Layout2d<S>,
        a: f64,
        b: f64,
        c_k: f64,
        repulsive_eps: f64,
        mut rep_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        validate_repulsive_eps(
            repulsive_eps,
            "Exact::compute_repulsion(IbUmap 2d)::repulsive_eps",
        )?;
        let n = layout.len();
        rep_out.validate_shape(n, 2, "Exact::compute_repulsion(IbUmap 2d)")?;
        if n < 2 {
            rep_out.zero_fill();
            return Ok(());
        }
        let two_b_ck = 2.0 * b * c_k;
        let xs = layout.x();
        let ys = layout.y();
        match rep_out {
            ForceBufferMut::Soa2d { x: rx, y: ry } => {
                for i in 0..n {
                    let xi = xs[i].to_f64();
                    let yi = ys[i].to_f64();
                    let mut fx = 0.0_f64;
                    let mut fy = 0.0_f64;
                    for j in 0..n {
                        if j == i {
                            continue;
                        }
                        let dx = xi - xs[j].to_f64();
                        let dy = yi - ys[j].to_f64();
                        let d2 = dx * dx + dy * dy;
                        let k = two_b_ck / ((repulsive_eps + d2) * (1.0 + a * d2.powf(b)));
                        fx += k * dx;
                        fy += k * dy;
                    }
                    rx[i] = S::from_f64(fx).to_f64();
                    ry[i] = S::from_f64(fy).to_f64();
                }
            }
            ForceBufferMut::Interleaved { values, .. } => {
                for i in 0..n {
                    let xi = xs[i].to_f64();
                    let yi = ys[i].to_f64();
                    let mut fx = 0.0_f64;
                    let mut fy = 0.0_f64;
                    for j in 0..n {
                        if j == i {
                            continue;
                        }
                        let dx = xi - xs[j].to_f64();
                        let dy = yi - ys[j].to_f64();
                        let d2 = dx * dx + dy * dy;
                        let k = two_b_ck / ((repulsive_eps + d2) * (1.0 + a * d2.powf(b)));
                        fx += k * dx;
                        fy += k * dy;
                    }
                    values[2 * i] = S::from_f64(fx).to_f64();
                    values[2 * i + 1] = S::from_f64(fy).to_f64();
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "Exact::compute_repulsion(IbUmap 2d) requires Soa2d or Interleaved ForceBufferMut",
                ));
            }
        }
        Ok(())
    }
}

impl<S: Scalar> IbUmapRepulsion<Layout2d<S>> for BarnesHut {
    type State = IbUmapBarnesHut2dState<S>;

    fn validate(&self) -> CoreResult<()> {
        self.validate()
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        let mut quadtree = FieldQuadtree::new();
        quadtree.set_max_depth(self.quadtree_max_depth)?;
        quadtree.set_coincident_dist_sq(self.coincident_dist_sq)?;
        Ok(IbUmapBarnesHut2dState {
            quadtree,
            rep_x: vec![S::ZERO; num_nodes],
            rep_y: vec![S::ZERO; num_nodes],
        })
    }

    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        a: f64,
        b: f64,
        c_k: f64,
        repulsive_eps: f64,
        mut rep_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        validate_repulsive_eps(
            repulsive_eps,
            "BarnesHut::compute_repulsion(IbUmap 2d)::repulsive_eps",
        )?;
        let n = layout.len();
        rep_out.validate_shape(n, 2, "BarnesHut::compute_repulsion(IbUmap 2d)")?;
        if n < 2 {
            rep_out.zero_fill();
            return Ok(());
        }
        if state.rep_x.len() != n {
            state.rep_x.resize(n, S::ZERO);
            state.rep_y.resize(n, S::ZERO);
        }
        let two_b_ck = 2.0 * b * c_k;
        state.quadtree.build_xy(layout.x(), layout.y())?;
        state.quadtree.compute_isotropic_repulsion(
            self.theta,
            |d2| {
                let d2_pos = d2.max(0.0);
                two_b_ck / ((repulsive_eps + d2_pos) * (1.0 + a * d2_pos.powf(b)))
            },
            &mut state.rep_x,
            &mut state.rep_y,
        )?;
        write_2d_repulsion(&state.rep_x, &state.rep_y, rep_out)
    }
}

impl<S: Scalar> IbUmapRepulsion<Layout2d<S>> for IbFft {
    type State = IbUmapIbFft2dState<S>;

    fn validate(&self) -> CoreResult<()> {
        self.validate()
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(IbUmapIbFft2dState {
            ibfft: IbFft2d::new(self.ibfft.clone())?,
            fft_ws: Fft2dWorkspace::new(),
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
        a: f64,
        b: f64,
        c_k: f64,
        repulsive_eps: f64,
        mut rep_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        validate_repulsive_eps(
            repulsive_eps,
            "IbFft::compute_repulsion(IbUmap 2d)::repulsive_eps",
        )?;
        let n = layout.len();
        rep_out.validate_shape(n, 2, "IbFft::compute_repulsion(IbUmap 2d)")?;
        if n < 2 {
            rep_out.zero_fill();
            return Ok(());
        }
        if state.phi_1.len() != n {
            state.phi_1.resize(n, S::ZERO);
            state.rep_x.resize(n, S::ZERO);
            state.rep_y.resize(n, S::ZERO);
        }
        let two_b_ck = 2.0 * b * c_k;
        let before_calls = state.fft_ws.fft_2d_call_count();
        let particle_fwd = state
            .ibfft
            .prepare_xy(&mut state.fft_ws, layout.x(), layout.y())?;
        let soft = state
            .ibfft
            .grid_spec()
            .map_or(0.0, |spec| spec.softening_sq);
        state.ibfft.evaluate_isotropic_kernel(
            &mut state.fft_ws,
            |d2| {
                let d2_soft = d2.max(0.0) + soft;
                two_b_ck / ((repulsive_eps + d2_soft) * (1.0 + a * d2_soft.powf(b)))
            },
            &mut state.phi_1,
            &mut state.rep_x,
            &mut state.rep_y,
        )?;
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
        write_2d_repulsion(&state.rep_x, &state.rep_y, rep_out)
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

impl<S: Scalar> IbUmapRepulsion<Layout2d<S>> for IbUmapBackend2d {
    type State = IbUmapBackend2dState<S>;

    fn validate(&self) -> CoreResult<()> {
        self.validate()
    }

    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(IbUmapBackend2dState(match self {
            Self::IbFft(b) => IbUmapBackend2dStateInner::IbFft(Box::new(b.init_state(num_nodes)?)),
            Self::BarnesHut(b) => {
                IbUmapBackend2dStateInner::BarnesHut(Box::new(<BarnesHut as IbUmapRepulsion<
                    Layout2d<S>,
                >>::init_state(
                    b, num_nodes
                )?))
            }
            Self::Exact(b) => {
                IbUmapBackend2dStateInner::Exact(
                    <Exact as IbUmapRepulsion<Layout2d<S>>>::init_state(b, num_nodes)?,
                )
            }
        }))
    }

    fn compute_repulsion(
        &self,
        state: &mut Self::State,
        layout: &Layout2d<S>,
        a: f64,
        b: f64,
        c_k: f64,
        repulsive_eps: f64,
        rep_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        match (self, &mut state.0) {
            (Self::IbFft(backend), IbUmapBackend2dStateInner::IbFft(st)) => {
                backend.compute_repulsion(st, layout, a, b, c_k, repulsive_eps, rep_out)
            }
            (Self::BarnesHut(backend), IbUmapBackend2dStateInner::BarnesHut(st)) => {
                backend.compute_repulsion(st.as_mut(), layout, a, b, c_k, repulsive_eps, rep_out)
            }
            (Self::Exact(backend), IbUmapBackend2dStateInner::Exact(st)) => {
                backend.compute_repulsion(st, layout, a, b, c_k, repulsive_eps, rep_out)
            }
            _ => Err(CoreError::numerical_breakdown(
                "IbUmapBackend2d variant mismatch",
            )),
        }
    }

    #[inline]
    fn last_fft_stats<'a>(&self, state: &'a Self::State) -> Option<&'a FieldFftStats> {
        match (self, &state.0) {
            (Self::IbFft(backend), IbUmapBackend2dStateInner::IbFft(st)) => {
                backend.last_fft_stats(st)
            }
            _ => None,
        }
    }

    #[inline]
    fn total_fft_2d_calls(&self, state: &Self::State) -> u64 {
        match (self, &state.0) {
            (Self::IbFft(backend), IbUmapBackend2dStateInner::IbFft(st)) => {
                backend.total_fft_2d_calls(st)
            }
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use egraph_core::ForceBufferMut;
    use egraph_spatial_fft::IbFftConfig;

    use super::*;

    #[test]
    fn t31_ib_umap_both_factor_softening_prevents_negative_repulsion_above_h_abs() {
        // h = 2.0 > h_abs = 1.98017 with fixed grid spacing h=2.0 (soft = h^2 / 12 = 1/3).
        let xs = [-16.0_f64, 0.0, 16.0, -4.0, 4.0, 0.0];
        let ys = [0.0_f64, -16.0, 0.0, 4.0, -4.0, 16.0];
        let layout = Layout2d::from_xy(xs.to_vec(), ys.to_vec()).unwrap();
        let backend = IbFft::new().with_ibfft(IbFftConfig::default().with_fixed_grid(32, 32));
        let mut state = <IbFft as IbUmapRepulsion<Layout2d<f64>>>::init_state(&backend, xs.len())
            .expect("init_state");
        let mut rx = vec![0.0_f64; xs.len()];
        let mut ry = vec![0.0_f64; xs.len()];
        let rep_out = ForceBufferMut::Soa2d {
            x: &mut rx,
            y: &mut ry,
        };
        backend
            .compute_repulsion(&mut state, &layout, 1.5, 1.0, 1.0, 1e-3, rep_out)
            .expect("compute_repulsion");
        assert!(state.phi_1.iter().all(|&p| p.is_finite() && p > 0.0));
        // Outermost vertices (-16,0) and (16,0) must experience outward repulsion, not inward flip.
        assert!(
            rx[0] < 0.0,
            "expected outward -x force at (-16,0), got {}",
            rx[0]
        );
        assert!(
            rx[2] > 0.0,
            "expected outward +x force at (+16,0), got {}",
            rx[2]
        );
    }
}
