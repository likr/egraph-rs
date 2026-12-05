use egraph_core::{CoreError, CoreResult, Layout2d, LayoutStorage, Scalar};
use egraph_spatial_fft::EntropyKernel;

use super::config::TsNetStage;
use super::repulsion::{
    TsNetCore, TsNetForceLayout, TsNetRepulsion, TsNetRepulsion2dView, TsNetUpdateParams,
};
use super::step2d::{TsNet2dWorkspace, apply_2d_update_soa};
use super::step2d_attraction::compute_attractions_2d_soa;

#[derive(Debug, Clone, Default)]
pub(super) struct LegacyInterleaved2d {
    attr: Vec<f64>,
    rep: Vec<f64>,
    ent: Vec<f64>,
    vel: Vec<f64>,
    gains: Vec<f64>,
}

impl LegacyInterleaved2d {
    fn ensure_sizes(&mut self, n: usize, any_entropy: bool) {
        let len = n * 2;
        if self.attr.len() != len {
            self.attr.resize(len, 0.0);
            self.rep.resize(len, 0.0);
            self.vel.resize(len, 0.0);
            self.gains.resize(len, 1.0);
        }
        if any_entropy && self.ent.len() != len {
            self.ent.resize(len, 0.0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_2d_custom<S: Scalar, B: TsNetRepulsion<Layout2d<S>>>(
    layout: &mut Layout2d<S>,
    core: &TsNetCore,
    ws: &mut TsNet2dWorkspace,
    backend: &B,
    backend_state: &mut B::State,
    stage: &TsNetStage,
    compute_entropy: bool,
    use_met: bool,
    eff_ek: EntropyKernel,
) -> CoreResult<()> {
    let n = core.num_nodes;
    let attr_params = core.attraction_params(stage);
    if let Some(res) = backend.try_compute_attraction_2d_soa(
        backend_state,
        layout,
        &attr_params,
        &mut ws.attr_x,
        &mut ws.attr_y,
    ) {
        res?;
        if ws.attr_x.iter().any(|v| !v.is_finite()) || ws.attr_y.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TsNetRepulsion::try_compute_attraction_2d_soa::attr",
            ));
        }
    } else {
        let leg = ws.legacy.get_or_insert_with(LegacyInterleaved2d::default);
        leg.ensure_sizes(n, compute_entropy);
        if let Some(res) =
            backend.try_compute_attraction(backend_state, layout, &attr_params, &mut leg.attr)
        {
            res?;
            if leg.attr.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::non_finite(
                    "TsNetRepulsion::try_compute_attraction::attr_forces",
                ));
            }
            for i in 0..n {
                ws.attr_x[i] = leg.attr[2 * i];
                ws.attr_y[i] = leg.attr[2 * i + 1];
            }
        } else {
            compute_attractions_2d_soa(core, ws, layout.x(), layout.y(), stage);
        }
    }

    if ws.rep_x.len() != n {
        ws.rep_x.resize(n, 0.0);
        ws.rep_y.resize(n, 0.0);
    }
    if compute_entropy && ws.ent_x.len() != n {
        ws.ent_x.resize(n, 0.0);
        ws.ent_y.resize(n, 0.0);
    }

    if let Some(res) = backend.try_compute_repulsion_2d_soa(
        backend_state,
        layout,
        core.config.repulsion_kernel,
        eff_ek,
        core.config.epsilon_r,
        compute_entropy,
    ) {
        let view: TsNetRepulsion2dView<'_> = res?;
        ws.rep_x.copy_from_slice(view.rep_x);
        ws.rep_y.copy_from_slice(view.rep_y);
        if compute_entropy {
            ws.ent_x.copy_from_slice(view.ent_x);
            ws.ent_y.copy_from_slice(view.ent_y);
        }
    } else {
        let leg = ws.legacy.get_or_insert_with(LegacyInterleaved2d::default);
        leg.ensure_sizes(n, compute_entropy);
        backend.compute_repulsion_with_kernels(
            backend_state,
            layout,
            core.config.repulsion_kernel,
            eff_ek,
            core.config.epsilon_r,
            compute_entropy,
            &mut leg.rep,
            &mut leg.ent,
        )?;
        for i in 0..n {
            ws.rep_x[i] = leg.rep[2 * i];
            ws.rep_y[i] = leg.rep[2 * i + 1];
        }
        if compute_entropy {
            for i in 0..n {
                ws.ent_x[i] = leg.ent[2 * i];
                ws.ent_y[i] = leg.ent[2 * i + 1];
            }
        }
    }

    if use_met {
        if ws.met.len() != n * 2 {
            ws.met.resize(n * 2, 0.0);
        }
        if let Some(ref anc) = core.metric_anchor {
            let met_params = TsNetCore::metric_anchor_params(anc, true);
            if let Some(res) =
                backend.try_compute_metric_anchor(backend_state, layout, &met_params, &mut ws.met)
            {
                res?;
                if ws.met.iter().any(|v| !v.is_finite()) {
                    return Err(CoreError::non_finite(
                        "TsNetRepulsion::try_compute_metric_anchor::met_forces",
                    ));
                }
            } else {
                anc.accumulate_forces_2d(layout.x(), layout.y(), &mut ws.met);
            }
        }
    }

    let effective_lr = core.effective_step_lr(stage);
    let momentum = stage.momentum.unwrap_or(core.config.momentum);
    let use_jacobi = core.config.jacobi_precondition;
    let adaptive_gains = core.config.adaptive_gains;
    let ent_x_slice = if compute_entropy {
        ws.ent_x.as_slice()
    } else {
        &[]
    };
    let ent_y_slice = if compute_entropy {
        ws.ent_y.as_slice()
    } else {
        &[]
    };

    let planar_params = TsNetUpdateParams {
        attr_forces: &[],
        rep_forces: &[],
        ent_forces: &[],
        forces: TsNetForceLayout::Planar2d {
            attr_x: &ws.attr_x,
            attr_y: &ws.attr_y,
            rep_x: &ws.rep_x,
            rep_y: &ws.rep_y,
            ent_x: ent_x_slice,
            ent_y: ent_y_slice,
        },
        metric_forces: use_met.then_some(ws.met.as_slice()),
        inv_jacobi: &core.inv_jacobi,
        jacobi_precondition: use_jacobi,
        compute_entropy,
        lambda_kl: stage.lambda_kl,
        lambda_c: stage.lambda_c,
        lambda_r: stage.lambda_r,
        lambda_metric: stage.lambda_metric,
        effective_lr,
        momentum,
        adaptive_gains,
        max_step_norm: core.config.max_step_norm,
    };

    if let Some(res) = backend.try_apply_update_2d_soa(
        backend_state,
        layout,
        &mut ws.vel_x,
        &mut ws.vel_y,
        &mut ws.gains_x,
        &mut ws.gains_y,
        &planar_params,
    ) {
        res?;
        LayoutStorage::validate_finite(layout)?;
        if ws.vel_x.iter().any(|v| !v.is_finite()) || ws.vel_y.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TsNetRepulsion::try_apply_update_2d_soa::vel",
            ));
        }
        if ws.gains_x.iter().any(|v| !v.is_finite()) || ws.gains_y.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TsNetRepulsion::try_apply_update_2d_soa::gains",
            ));
        }
        return Ok(());
    }

    let leg = ws.legacy.get_or_insert_with(LegacyInterleaved2d::default);
    leg.ensure_sizes(n, compute_entropy);
    for i in 0..n {
        leg.attr[2 * i] = ws.attr_x[i];
        leg.attr[2 * i + 1] = ws.attr_y[i];
        leg.rep[2 * i] = ws.rep_x[i];
        leg.rep[2 * i + 1] = ws.rep_y[i];
        leg.vel[2 * i] = ws.vel_x[i];
        leg.vel[2 * i + 1] = ws.vel_y[i];
        leg.gains[2 * i] = ws.gains_x[i];
        leg.gains[2 * i + 1] = ws.gains_y[i];
        if compute_entropy {
            leg.ent[2 * i] = ws.ent_x[i];
            leg.ent[2 * i + 1] = ws.ent_y[i];
        }
    }
    let ent_slice = if compute_entropy {
        leg.ent.as_slice()
    } else {
        &[]
    };
    let interleaved_params = TsNetUpdateParams {
        attr_forces: &leg.attr,
        rep_forces: &leg.rep,
        ent_forces: ent_slice,
        forces: TsNetForceLayout::Interleaved {
            attr_forces: &leg.attr,
            rep_forces: &leg.rep,
            ent_forces: ent_slice,
        },
        metric_forces: use_met.then_some(ws.met.as_slice()),
        inv_jacobi: &core.inv_jacobi,
        jacobi_precondition: use_jacobi,
        compute_entropy,
        lambda_kl: stage.lambda_kl,
        lambda_c: stage.lambda_c,
        lambda_r: stage.lambda_r,
        lambda_metric: stage.lambda_metric,
        effective_lr,
        momentum,
        adaptive_gains,
        max_step_norm: core.config.max_step_norm,
    };

    if let Some(res) = backend.try_apply_update_with_gains(
        backend_state,
        layout,
        &mut leg.vel,
        &mut leg.gains,
        &interleaved_params,
    ) {
        res?;
        LayoutStorage::validate_finite(layout)?;
        if leg.vel.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TsNetRepulsion::try_apply_update::vel",
            ));
        }
        if leg.gains.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::non_finite(
                "TsNetRepulsion::try_apply_update_with_gains::gains",
            ));
        }
        for i in 0..n {
            ws.vel_x[i] = leg.vel[2 * i];
            ws.vel_y[i] = leg.vel[2 * i + 1];
            ws.gains_x[i] = leg.gains[2 * i];
            ws.gains_y[i] = leg.gains[2 * i + 1];
        }
        return Ok(());
    }

    apply_2d_update_soa(
        core,
        &mut ws.attr_x,
        &mut ws.attr_y,
        None,
        &mut ws.vel_x,
        &mut ws.vel_y,
        &mut ws.gains_x,
        &mut ws.gains_y,
        &ws.met,
        layout,
        stage,
        effective_lr,
        use_met,
        &ws.rep_x,
        &ws.rep_y,
        &ws.ent_x,
        &ws.ent_y,
    );
    Ok(())
}
