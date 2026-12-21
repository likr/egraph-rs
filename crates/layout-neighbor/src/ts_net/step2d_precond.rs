//! Preconditioned Adaptive-Restart Nesterov (`CSafe-BCheb-ARN` / `CSafe-PCG-ARN`)
//! integration for 2D [`TsNetSolver`](super::TsNetSolver).

use egraph_core::{CoreResult, ForceBufferMut, Layout2d, LayoutStorage, Scalar};
use egraph_spatial_fft::IbFftConfig;

use super::arn_state::{ArnLookaheadState, LaplacianMajorizerScratch};
use super::repulsion::{TsNetRepulsion, TsNetStepKernels};
use super::secant_precond::{
    DEFAULT_ARN_STEP_SCALE, DEFAULT_ARN_TRUST_MIN, DEFAULT_ARN_TRUST_RMS_FRAC,
    DEFAULT_CSAFE_C_CLUST, DEFAULT_CSAFE_C_MESH, FieldAccelPolicy, apply_arn_trust_region_step_2d,
    compute_cluster_safe_damping, det_sum_slice_f64_seq,
};
use super::secant_precond_assemble::assemble_secant_laplacian_backing_2d;
use super::secant_precond_ops::{apply_bounded_chebyshev_backing_2rhs, solve_lap_pcg_backing_2rhs};
use super::space::TsNetCore;
use super::stage::TsNetStage;
use super::step2d::TsNet2dWorkspace;
use super::virial_scale::{VirialScaleInitConfig, virial_scale_init_backing_2d};

#[allow(clippy::too_many_arguments)]
fn eval_grad_and_lap_2d<
    S: Scalar,
    R: TsNetRepulsion<Layout2d<S>>,
    K: TsNetStepKernels<Layout2d<S>>,
>(
    core: &TsNetCore,
    stage: &TsNetStage,
    ws: &mut TsNet2dWorkspace,
    backend: &R,
    backend_state: &mut R::State,
    kernels: &K,
    kernel_state: &mut K::State,
    eval_x: &[f64],
    eval_y: &[f64],
) -> CoreResult<()> {
    let n = core.num_nodes;
    let nf = n as f64;
    let need_ent = stage.lambda_r > 0.0;
    let use_met = stage.lambda_metric > 0.0 && core.metric_anchor.is_some();
    let lambda_sum =
        (stage.lambda_kl + stage.lambda_c + stage.lambda_r).max(core.config.min_lambda_sum);

    let sc = ws.lap_scratch.as_mut().expect("lap_scratch initialized");
    sc.ensure_len_backing(n, &core.affinity);
    assemble_secant_laplacian_backing_2d(
        core,
        stage,
        eval_x,
        eval_y,
        1.0,
        &mut sc.vtile_cache,
        &mut ws.attr_x,
        &mut ws.attr_y,
        &mut sc.edge_w_lap,
        &mut sc.edge_w_lap_2hop,
        &mut sc.edge_w_lap_bridge,
        &mut sc.diag_lap,
    );

    let eval_layout = Layout2d::from_xy(
        eval_x.iter().map(|&v| S::from_f64(v)).collect(),
        eval_y.iter().map(|&v| S::from_f64(v)).collect(),
    )?;
    LayoutStorage::validate_finite(&eval_layout)?;

    backend.evaluate_repulsion(
        backend_state,
        &eval_layout,
        core.config.repulsion_kernel,
        core.config.entropy_kernel,
        core.config.epsilon_r,
        need_ent,
        ForceBufferMut::Soa2d {
            x: &mut ws.rep_x,
            y: &mut ws.rep_y,
        },
        ForceBufferMut::Soa2d {
            x: &mut ws.ent_x,
            y: &mut ws.ent_y,
        },
    )?;

    if use_met {
        if ws.met_x.len() != n {
            ws.met_x.resize(n, 0.0);
            ws.met_y.resize(n, 0.0);
        }
        if let Some(ref anc) = core.metric_anchor {
            let met_params = TsNetCore::metric_anchor_params(anc, core.active_scale_alpha, true);
            kernels.compute_metric_anchor(
                kernel_state,
                &eval_layout,
                &met_params,
                ForceBufferMut::Soa2d {
                    x: &mut ws.met_x,
                    y: &mut ws.met_y,
                },
            )?;
        }
    }

    let nf_sq = nf * nf;
    for i in 0..n {
        let gkl_x = 4.0 * (ws.attr_x[i] - ws.rep_x[i]);
        let gkl_y = 4.0 * (ws.attr_y[i] - ws.rep_y[i]);
        let gc_x = eval_x[i] / nf;
        let gc_y = eval_y[i] / nf;
        let (gr_x, gr_y) = if need_ent {
            (-ws.ent_x[i] / nf_sq, -ws.ent_y[i] / nf_sq)
        } else {
            (0.0, 0.0)
        };
        let mut rx =
            (stage.lambda_kl * gkl_x + stage.lambda_c * gc_x + stage.lambda_r * gr_x) / lambda_sum;
        let mut ry =
            (stage.lambda_kl * gkl_y + stage.lambda_c * gc_y + stage.lambda_r * gr_y) / lambda_sum;
        if use_met {
            rx += stage.lambda_metric * (4.0 * ws.met_x[i]);
            ry += stage.lambda_metric * (4.0 * ws.met_y[i]);
        }
        ws.vel_x[i] = if rx.is_finite() { rx } else { 0.0 };
        ws.vel_y[i] = if ry.is_finite() { ry } else { 0.0 };
    }
    let mgx = det_sum_slice_f64_seq(&ws.vel_x) / nf;
    let mgy = det_sum_slice_f64_seq(&ws.vel_y) / nf;
    for i in 0..n {
        ws.vel_x[i] -= mgx;
        ws.vel_y[i] -= mgy;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_2d_preconditioned_arn<
    S: Scalar,
    R: TsNetRepulsion<Layout2d<S>>,
    K: TsNetStepKernels<Layout2d<S>>,
>(
    layout: &mut Layout2d<S>,
    core: &mut TsNetCore,
    ws: &mut TsNet2dWorkspace,
    backend: &R,
    backend_state: &mut R::State,
    kernels: &K,
    kernel_state: &mut K::State,
    stage: &TsNetStage,
) -> CoreResult<()> {
    let n = core.num_nodes;
    let nf = n as f64;
    if ws.lap_scratch.is_none() {
        let mut sc = LaplacianMajorizerScratch::default();
        sc.ensure_len_backing(n, &core.affinity);
        ws.lap_scratch = Some(sc);
    }
    if ws.arn_state.is_none() {
        ws.arn_state = Some(ArnLookaheadState::new(n));
    }
    for buf in [
        &mut ws.attr_x,
        &mut ws.attr_y,
        &mut ws.rep_x,
        &mut ws.rep_y,
        &mut ws.precond_x,
        &mut ws.precond_y,
        &mut ws.next_x,
        &mut ws.next_y,
    ] {
        if buf.len() != n {
            buf.resize(n, 0.0);
        }
    }
    if stage.lambda_r > 0.0 && ws.ent_x.len() != n {
        ws.ent_x.resize(n, 0.0);
        ws.ent_y.resize(n, 0.0);
    }

    if core.config.accel_policy.uses_virial_init() {
        let need_v = ws.arn_state.as_ref().is_some_and(|a| !a.virial_done);
        if need_v {
            let exag = core.effective_exaggeration(stage).max(1e-6);
            let vcfg = VirialScaleInitConfig::default().with_exag(exag);
            let ib_cfg = backend
                .virial_ibfft_config()
                .unwrap_or_else(IbFftConfig::default);
            let rep = virial_scale_init_backing_2d(
                layout,
                &core.affinity,
                core.active_w2,
                core.active_use_coarse,
                &core.active_row_scale_1hop,
                &core.active_row_scale_2hop,
                &ib_cfg,
                &vcfg,
            )?;
            if let Some(ref mut arn) = ws.arn_state {
                arn.virial_done = true;
                arn.last_virial_scale = rep.scale_factor;
            }
            if let Some(ref anc) = core.metric_anchor
                && stage.lambda_metric > 0.0
                && let Some(alpha) = anc.compute_scale_alpha_2d_opt(layout.x(), layout.y())
            {
                core.active_scale_alpha = alpha;
            }
        }
    }

    {
        let xs = layout.x();
        let ys = layout.y();
        for i in 0..n {
            ws.precond_x[i] = xs[i].to_f64();
            ws.precond_y[i] = ys[i].to_f64();
        }
        let arn = ws.arn_state.as_mut().expect("arn_state initialized");
        arn.ensure_initialized(&ws.precond_x, &ws.precond_y);
    }

    let (mut ex, mut ey) = {
        let arn = ws.arn_state.as_ref().expect("arn_state initialized");
        (arn.lookahead_x.clone(), arn.lookahead_y.clone())
    };
    eval_grad_and_lap_2d(
        core,
        stage,
        ws,
        backend,
        backend_state,
        kernels,
        kernel_state,
        &ex,
        &ey,
    )?;

    let restarted = {
        let arn = ws.arn_state.as_mut().expect("arn_state initialized");
        arn.check_and_apply_restart(&ws.vel_x, &ws.vel_y)
    };
    if restarted {
        let arn = ws.arn_state.as_ref().expect("arn_state initialized");
        ex.copy_from_slice(&arn.lookahead_x);
        ey.copy_from_slice(&arn.lookahead_y);
        eval_grad_and_lap_2d(
            core,
            stage,
            ws,
            backend,
            backend_state,
            kernels,
            kernel_state,
            &ex,
            &ey,
        )?;
    }

    let lambda_sum =
        (stage.lambda_kl + stage.lambda_c + stage.lambda_r).max(core.config.min_lambda_sum);
    let kl_scale = stage.lambda_kl / lambda_sum;
    let c_diag = stage.lambda_c / (lambda_sum * nf);
    let phi_1_slice = backend.last_phi_1(backend_state).unwrap_or(&[]);
    let total_z = backend.last_total_z(backend_state).unwrap_or(nf);

    let mut sc = ws.lap_scratch.take().expect("lap_scratch initialized");
    if (kl_scale - 1.0).abs() > 1e-12 {
        for w in &mut sc.edge_w_lap {
            *w *= kl_scale;
        }
        for w in &mut sc.edge_w_lap_2hop {
            *w *= kl_scale;
        }
        for w in &mut sc.edge_w_lap_bridge {
            *w *= kl_scale;
        }
        for d in &mut sc.diag_lap {
            *d *= kl_scale;
        }
    }
    compute_cluster_safe_damping(
        &ex,
        &ey,
        &sc.diag_lap,
        phi_1_slice,
        total_z,
        DEFAULT_CSAFE_C_MESH,
        DEFAULT_CSAFE_C_CLUST,
        &mut sc.damp_diag,
    );
    if c_diag > 0.0 {
        for d in &mut sc.damp_diag {
            *d += c_diag;
        }
    }

    let twohop_shard = core
        .config
        .twohop_shard_policy
        .active_shard(core.stage_idx, core.stage_iter);
    let edge_w_lap_1 = std::mem::take(&mut sc.edge_w_lap);
    let edge_w_lap_2 = std::mem::take(&mut sc.edge_w_lap_2hop);
    let edge_w_lap_b = std::mem::take(&mut sc.edge_w_lap_bridge);
    let diag_lap = std::mem::take(&mut sc.diag_lap);
    let damp_diag = std::mem::take(&mut sc.damp_diag);

    match core.config.accel_policy {
        FieldAccelPolicy::CSafeBChebArn {
            k_cheb, lambda0, ..
        } => {
            apply_bounded_chebyshev_backing_2rhs(
                n,
                &core.affinity,
                core.active_w2,
                core.active_use_coarse,
                twohop_shard,
                &edge_w_lap_1,
                &edge_w_lap_2,
                &edge_w_lap_b,
                &diag_lap,
                &damp_diag,
                &ws.vel_x,
                &ws.vel_y,
                k_cheb,
                lambda0,
                &mut sc,
            );
        }
        FieldAccelPolicy::CSafePcgArn { k_cg, .. } => {
            solve_lap_pcg_backing_2rhs(
                n,
                &core.affinity,
                core.active_w2,
                core.active_use_coarse,
                twohop_shard,
                &edge_w_lap_1,
                &edge_w_lap_2,
                &edge_w_lap_b,
                &diag_lap,
                &damp_diag,
                &ws.vel_x,
                &ws.vel_y,
                k_cg,
                &mut sc,
            );
        }
        FieldAccelPolicy::LegacyJacobs => unreachable!(),
    }

    apply_arn_trust_region_step_2d(
        &ex,
        &ey,
        &sc.ux,
        &sc.uy,
        DEFAULT_ARN_STEP_SCALE,
        DEFAULT_ARN_TRUST_RMS_FRAC,
        DEFAULT_ARN_TRUST_MIN,
        &mut sc.step_x,
        &mut sc.step_y,
        &mut ws.next_x,
        &mut ws.next_y,
    );

    sc.edge_w_lap = edge_w_lap_1;
    sc.edge_w_lap_2hop = edge_w_lap_2;
    sc.edge_w_lap_bridge = edge_w_lap_b;
    sc.diag_lap = diag_lap;
    sc.damp_diag = damp_diag;
    ws.lap_scratch = Some(sc);

    let arn = ws.arn_state.as_mut().expect("arn_state initialized");
    arn.commit_and_extrapolate(&ws.next_x, &ws.next_y, &mut ws.precond_x, &mut ws.precond_y);

    let (xm, ym) = layout.xy_mut();
    for i in 0..n {
        let cx = S::from_f64(ws.precond_x[i]);
        let cy = S::from_f64(ws.precond_y[i]);
        if cx.is_finite() {
            xm[i] = cx;
        }
        if cy.is_finite() {
            ym[i] = cy;
        }
    }
    LayoutStorage::validate_finite(layout)?;
    Ok(())
}
