use egraph_core::{
    CoreResult, ForceBufferMut, Layout2d, Layout3d, LayoutNd, LayoutStorage, ManifoldLayout2d,
    RiemannianLayout,
};
use egraph_layout_neighbor::{
    BasicTsNetKernels, Exact, FieldRepulsionKernel, IbUmapRepulsion, RiemannianTsNetKernels,
    TFdpRepulsion, TsNetAttractionParams, TsNetKernelInit, TsNetMetricAnchorParams, TsNetRepulsion,
    TsNetStepKernels, TsNetUpdateParams,
};
use egraph_spatial_fft::EntropyKernel;

use super::{FlatRiemannian2d, PoisonKernels, PoisonMode, poison_first};

macro_rules! impl_tsnet_poison {
    ($layout:ty, $base:ty, |$l:ident| $poison_layout:expr) => {
        impl TsNetStepKernels<$layout> for PoisonKernels {
            type State = <$base as TsNetStepKernels<$layout>>::State;
            fn validate(&self) -> CoreResult<()> {
                Ok(())
            }
            fn init_state(&self, n: usize, p: &TsNetKernelInit<'_>) -> CoreResult<Self::State> {
                <$base as TsNetStepKernels<$layout>>::init_state(&Default::default(), n, p)
            }
            fn compute_attraction(
                &self,
                s: &mut Self::State,
                l: &$layout,
                p: &TsNetAttractionParams<'_>,
                mut attr: ForceBufferMut<'_>,
            ) -> CoreResult<()> {
                <$base as TsNetStepKernels<$layout>>::compute_attraction(
                    &Default::default(),
                    s,
                    l,
                    p,
                    attr.reborrow(),
                )?;
                if matches!(self.0, PoisonMode::AttrNaN) {
                    poison_first(&mut attr, f64::NAN);
                }
                Ok(())
            }
            fn compute_metric_anchor(
                &self,
                s: &mut Self::State,
                l: &$layout,
                p: &TsNetMetricAnchorParams<'_>,
                met: ForceBufferMut<'_>,
            ) -> CoreResult<()> {
                <$base as TsNetStepKernels<$layout>>::compute_metric_anchor(
                    &Default::default(),
                    s,
                    l,
                    p,
                    met,
                )
            }
            fn apply_update(
                &self,
                s: &mut Self::State,
                $l: &mut $layout,
                mut vel: ForceBufferMut<'_>,
                gains: ForceBufferMut<'_>,
                p: &TsNetUpdateParams<'_>,
            ) -> CoreResult<()> {
                match self.0 {
                    PoisonMode::UpdateLayoutNaN => $poison_layout,
                    PoisonMode::UpdateVelNaN => {
                        poison_first(&mut vel, f64::INFINITY);
                        Ok(())
                    }
                    PoisonMode::AttrNaN => <$base as TsNetStepKernels<$layout>>::apply_update(
                        &Default::default(),
                        s,
                        $l,
                        vel,
                        gains,
                        p,
                    ),
                }
            }
        }
    };
}

impl_tsnet_poison!(Layout2d<f64>, BasicTsNetKernels, |l| {
    l.x_mut()[0] = f64::NAN;
    Ok(())
});
impl_tsnet_poison!(Layout3d<f64>, BasicTsNetKernels, |l| {
    l.z_mut()[0] = f64::NAN;
    Ok(())
});
impl_tsnet_poison!(LayoutNd<f64>, BasicTsNetKernels, |l| {
    l.coords_mut()[0] = f64::NAN;
    Ok(())
});
impl_tsnet_poison!(ManifoldLayout2d<f64>, BasicTsNetKernels, |l| {
    let mut v = [0.0, 0.0];
    l.exp_map_and_transport(0, &[f64::NAN, 0.0], &mut v)
});
impl_tsnet_poison!(FlatRiemannian2d, RiemannianTsNetKernels, |l| {
    l.0[0][0] = f64::NAN;
    Ok(())
});

#[derive(Debug, Clone, Copy)]
pub(super) struct PoisonRepulsion(pub(super) PoisonMode);

impl<L: LayoutStorage + ?Sized> TFdpRepulsion<L> for PoisonRepulsion
where
    Exact: TFdpRepulsion<L>,
{
    type State = <Exact as TFdpRepulsion<L>>::State;
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(&self, n: usize) -> CoreResult<Self::State> {
        TFdpRepulsion::init_state(&Exact::default(), n)
    }
    fn compute_repulsion(
        &self,
        s: &mut Self::State,
        l: &L,
        g: f64,
        rep: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        TFdpRepulsion::compute_repulsion(&Exact::default(), s, l, g, rep)
    }
}

impl<L: LayoutStorage + ?Sized> IbUmapRepulsion<L> for PoisonRepulsion
where
    Exact: IbUmapRepulsion<L>,
{
    type State = <Exact as IbUmapRepulsion<L>>::State;
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(&self, n: usize) -> CoreResult<Self::State> {
        IbUmapRepulsion::init_state(&Exact::default(), n)
    }
    fn compute_repulsion(
        &self,
        s: &mut Self::State,
        l: &L,
        a: f64,
        b: f64,
        rg: f64,
        re: f64,
        rep: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        IbUmapRepulsion::compute_repulsion(&Exact::default(), s, l, a, b, rg, re, rep)
    }
}

impl<L: LayoutStorage + ?Sized> TsNetRepulsion<L> for PoisonRepulsion
where
    Exact: TsNetRepulsion<L>,
{
    type State = <Exact as TsNetRepulsion<L>>::State;
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(
        &self,
        n: usize,
        er: f64,
        ae: bool,
        ie: bool,
        ek: EntropyKernel,
    ) -> CoreResult<Self::State> {
        TsNetRepulsion::init_state(&Exact::default(), n, er, ae, ie, ek)
    }
    fn supports_repulsion_kernel(&self, _: FieldRepulsionKernel) -> bool {
        true
    }
    fn supports_entropy_kernel(&self, _: EntropyKernel) -> bool {
        true
    }
    fn evaluate_repulsion(
        &self,
        s: &mut Self::State,
        l: &L,
        k: FieldRepulsionKernel,
        ek: EntropyKernel,
        er: f64,
        ce: bool,
        rep: ForceBufferMut<'_>,
        ent: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let _ = self.0;
        Exact::default().evaluate_repulsion(s, l, k, ek, er, ce, rep, ent)
    }
}
