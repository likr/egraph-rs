//! Stage-wise factorized 1+2-hop affinity synchronization, Jacobi preconditioning, and
//! fail-fast validation helpers for [`TsNetSolver`](super::TsNetSolver).

use egraph_core::{CoreError, CoreResult};
use egraph_neighborhood::{Hop2Budget, RowNormalized12HopAffinities, SparseProbabilities};

use super::config::TsNetConfig;
use super::edge_shard::TwoHopShardPolicy;
use super::space::{TsNetAffinityBacking, TsNetCore};
use super::stage::TsNetStage;
use super::step2d::TsNet2dWorkspace;
use super::step2d_attraction_perm::permute_slice_by_inv;

pub(super) struct FactorizedStageInit {
    pub(super) active_w2: f64,
    pub(super) active_hop2_budget: Hop2Budget,
    pub(super) active_use_coarse: bool,
    pub(super) r1: Vec<f64>,
    pub(super) r2: Vec<f64>,
    pub(super) inv_jacobi: Vec<f64>,
}

/// Resolves `(eff_w2, eff_hop2_budget, eff_use_coarse)` for `stage` against `aff`.
#[inline]
pub(super) fn resolve_stage_affinity_params(
    aff: &RowNormalized12HopAffinities,
    stage: &TsNetStage,
) -> (f64, Hop2Budget, bool) {
    let eff_w2 = stage.w2.unwrap_or_else(|| aff.w2());
    let eff_budget = stage.hop2_budget.unwrap_or_else(|| aff.hop2_budget());
    let eff_coarse = stage.use_coarse_2hop && aff.coarse_2hop_len().is_some();
    (eff_w2, eff_budget, eff_coarse)
}

/// Rejects per-stage `w2`, `hop2_budget`, or `twohop_shard_policy` overrides on non-factorized solvers.
pub(super) fn validate_no_factorized_stage_overrides(config: &TsNetConfig) -> CoreResult<()> {
    if config
        .stages
        .iter()
        .any(|s| s.w2.is_some() || s.hop2_budget.is_some())
    {
        return Err(CoreError::invalid_input(
            "stage w2 and hop2_budget overrides are only supported on factorized row-normalized 1+2-hop solvers",
        ));
    }
    if !matches!(config.twohop_shard_policy, TwoHopShardPolicy::AllEdges) {
        return Err(CoreError::invalid_input(
            "twohop_shard_policy != AllEdges is only supported on factorized row-normalized 1+2-hop 2D solvers",
        ));
    }
    Ok(())
}

/// Rejects `twohop_shard_policy != AllEdges` when factorized affinities carry degree decay or
/// per-edge 2-hop weights.
pub(super) fn validate_factorized_sharding(
    config: &TsNetConfig,
    aff: &RowNormalized12HopAffinities,
) -> CoreResult<()> {
    if matches!(config.twohop_shard_policy, TwoHopShardPolicy::AllEdges) {
        return Ok(());
    }
    if !aff.deg_scale().is_empty() {
        return Err(CoreError::invalid_input(
            "TwoHopShardPolicy::UnbiasedCyclic requires unweighted degree_beta == 0.0 (deg_scale must be empty)",
        ));
    }
    if aff.weights_2hop().is_some_and(|w| !w.is_empty()) {
        return Err(CoreError::invalid_input(
            "TwoHopShardPolicy::UnbiasedCyclic requires uniform 2-hop pairs (weights_2hop must be empty)",
        ));
    }
    Ok(())
}

/// Rejects positive per-stage `w2` or `hop2_budget` overrides when 2-hop pair extraction was skipped.
pub(super) fn validate_skipped_2hop_stage_overrides(
    config: &TsNetConfig,
    skipped_2hop: bool,
) -> CoreResult<()> {
    if skipped_2hop
        && config.stages.iter().any(|s| {
            s.w2.is_some_and(|v| v > 0.0)
                || s.hop2_budget
                    .is_some_and(Hop2Budget::requests_positive_2hop)
        })
    {
        return Err(CoreError::invalid_input(
            "stage w2 > 0 or positive hop2_budget cannot be used when 2-hop extraction was skipped (w2 == 0 or max_2hop_per_node == Some(0))",
        ));
    }
    Ok(())
}

/// Computes per-vertex Jacobi preconditioning factors `1.0 / max(1.0, N * P_{i.})` using the
/// active per-hop scales `(r1, r2)` (which already fold in `eff_w2` and any [`Hop2Budget`]).
pub(super) fn compute_factorized_inv_jacobi(
    aff: &RowNormalized12HopAffinities,
    r1: &[f64],
    r2: &[f64],
    eff_w2: f64,
    use_coarse: bool,
) -> Vec<f64> {
    let n = aff.num_nodes();
    let mut row_sum = vec![0.0_f64; n];
    let deg_scale = aff.deg_scale();
    let has_deg = !deg_scale.is_empty();
    let (u2, v2, w2h) = if use_coarse && let Some(split) = aff.coarse_2hop_len() {
        (
            &aff.u2()[..split],
            &aff.v2()[..split],
            aff.weights_2hop().map(|w| &w[..split]),
        )
    } else {
        (aff.u2(), aff.v2(), aff.weights_2hop())
    };

    if !has_deg {
        assert!(r1.len() >= n && r2.len() >= n && row_sum.len() >= n);
        // SAFETY: `aff.u1()`/`v1()`/`u2`/`v2` are validated `< n`, and slice bounds are checked above.
        unsafe {
            for (&u, &v) in aff.u1().iter().zip(aff.v1().iter()) {
                let (ui, vi) = (u as usize, v as usize);
                let p = *r1.get_unchecked(ui) + *r1.get_unchecked(vi);
                *row_sum.get_unchecked_mut(ui) += p;
                *row_sum.get_unchecked_mut(vi) += p;
            }
            if eff_w2 > 0.0 && !u2.is_empty() {
                if let Some(w2h) = w2h {
                    for ((&u, &v), &w) in u2.iter().zip(v2.iter()).zip(w2h.iter()) {
                        let (ui, vi) = (u as usize, v as usize);
                        let p = (w as f64) * (*r2.get_unchecked(ui) + *r2.get_unchecked(vi));
                        *row_sum.get_unchecked_mut(ui) += p;
                        *row_sum.get_unchecked_mut(vi) += p;
                    }
                } else {
                    let (mut idx, u2_len) = (0usize, u2.len());
                    while idx < u2_len {
                        let ui = *u2.get_unchecked(idx) as usize;
                        let rsu = *r2.get_unchecked(ui);
                        let (mut acc_u, mut cnt) = (0.0_f64, 0usize);
                        while idx < u2_len && *u2.get_unchecked(idx) as usize == ui {
                            let vi = *v2.get_unchecked(idx) as usize;
                            let rsv = *r2.get_unchecked(vi);
                            acc_u += rsv;
                            *row_sum.get_unchecked_mut(vi) += rsu + rsv;
                            cnt += 1;
                            idx += 1;
                        }
                        *row_sum.get_unchecked_mut(ui) += (cnt as f64) * rsu + acc_u;
                    }
                }
            }
        }
    } else {
        for (&u, &v) in aff.u1().iter().zip(aff.v1().iter()) {
            let ui = u as usize;
            let vi = v as usize;
            let p = (deg_scale[ui] * deg_scale[vi]) * (r1[ui] + r1[vi]);
            row_sum[ui] += p;
            row_sum[vi] += p;
        }
        if eff_w2 > 0.0 && !u2.is_empty() {
            if let Some(w2h) = w2h {
                for ((&u, &v), &w) in u2.iter().zip(v2.iter()).zip(w2h.iter()) {
                    let ui = u as usize;
                    let vi = v as usize;
                    let p = (w as f64) * (deg_scale[ui] * deg_scale[vi]) * (r2[ui] + r2[vi]);
                    row_sum[ui] += p;
                    row_sum[vi] += p;
                }
            } else {
                for (&u, &v) in u2.iter().zip(v2.iter()) {
                    let ui = u as usize;
                    let vi = v as usize;
                    let p = (deg_scale[ui] * deg_scale[vi]) * (r2[ui] + r2[vi]);
                    row_sum[ui] += p;
                    row_sum[vi] += p;
                }
            }
        }
    }
    let bridge_boosts = aff.bridge_boosts();
    if !bridge_boosts.is_empty() {
        let u1 = aff.u1();
        let v1 = aff.v1();
        for &(e_idx, mult) in bridge_boosts {
            let e = e_idx as usize;
            let ui = u1[e] as usize;
            let vi = v1[e] as usize;
            let mut p = r1[ui] + r1[vi];
            if has_deg {
                p *= deg_scale[ui] * deg_scale[vi];
            }
            let delta = (mult - 1.0) * p;
            row_sum[ui] += delta;
            row_sum[vi] += delta;
        }
    }

    let n_f64 = n as f64;
    let mut diag = vec![1.0_f64; n];
    for (i, &rs) in row_sum.iter().enumerate() {
        let scale = (n_f64 * rs).max(1.0);
        if scale.is_finite() {
            diag[i] = 1.0 / scale;
        }
    }
    diag
}

/// Computes initial active row scales and Jacobi diagonal for the first active stage.
pub(super) fn init_factorized_stage_state(
    aff: &RowNormalized12HopAffinities,
    config: &TsNetConfig,
    first_active: Option<usize>,
) -> CoreResult<FactorizedStageInit> {
    let n = aff.num_nodes();
    let stage_opt = first_active
        .and_then(|idx| config.stages.get(idx))
        .or_else(|| config.stages.first());
    let (eff_w2, eff_budget, eff_coarse) = match stage_opt {
        Some(stage) => resolve_stage_affinity_params(aff, stage),
        None => (aff.w2(), aff.hop2_budget(), false),
    };
    let mut r1 = vec![0.0_f64; n];
    let mut r2 = vec![0.0_f64; n];
    aff.compute_stage_row_scales(eff_w2, eff_budget, eff_coarse, &mut r1, &mut r2)?;
    let inv_jacobi = if config.jacobi_precondition {
        compute_factorized_inv_jacobi(aff, &r1, &r2, eff_w2, eff_coarse)
    } else {
        Vec::new()
    };
    Ok(FactorizedStageInit {
        active_w2: eff_w2,
        active_hop2_budget: eff_budget,
        active_use_coarse: eff_coarse,
        r1,
        r2,
        inv_jacobi,
    })
}

/// Updates active row scales and Jacobi preconditioning on stage transition (original node order).
/// Returns `Ok(true)` if `(active_w2, active_hop2_budget, active_use_coarse)` changed.
pub(super) fn sync_stage_affinities(core: &mut TsNetCore, stage: &TsNetStage) -> CoreResult<bool> {
    let TsNetAffinityBacking::Factorized12Hop(ref aff) = core.affinity else {
        return Ok(false);
    };
    let (eff_w2, eff_budget, eff_coarse) = resolve_stage_affinity_params(aff, stage);
    if eff_w2.to_bits() == core.active_w2.to_bits()
        && eff_budget.to_bits_key() == core.active_hop2_budget.to_bits_key()
        && eff_coarse == core.active_use_coarse
    {
        return Ok(false);
    }

    aff.compute_stage_row_scales(
        eff_w2,
        eff_budget,
        eff_coarse,
        &mut core.active_row_scale_1hop,
        &mut core.active_row_scale_2hop,
    )?;
    core.active_w2 = eff_w2;
    core.active_hop2_budget = eff_budget;
    core.active_use_coarse = eff_coarse;
    core.affinity_epoch = core.affinity_epoch.wrapping_add(1);

    if core.config.jacobi_precondition {
        core.inv_jacobi = compute_factorized_inv_jacobi(
            aff,
            &core.active_row_scale_1hop,
            &core.active_row_scale_2hop,
            eff_w2,
            eff_coarse,
        );
    }
    Ok(true)
}

/// Synchronizes stage affinities in 2D, keeping active scales and `inv_jacobi` aligned with
/// `core.permuted_2d`.
pub(super) fn sync_stage_affinities_2d(
    core: &mut TsNetCore,
    ws: &mut TsNet2dWorkspace,
    stage: &TsNetStage,
) -> CoreResult<()> {
    if !sync_stage_affinities(core, stage)? {
        return Ok(());
    }
    if core.permuted_2d
        && let Some((_, inv_perm)) = ws.perm_cache.as_ref()
    {
        let n = core.num_nodes;
        if ws.attr_x.len() < n {
            ws.attr_x.resize(n, 0.0);
        }
        if ws.attr_y.len() < n {
            ws.attr_y.resize(n, 0.0);
        }
        permute_slice_by_inv(&mut core.active_row_scale_1hop, &mut ws.attr_x, inv_perm, n);
        permute_slice_by_inv(&mut core.active_row_scale_2hop, &mut ws.attr_y, inv_perm, n);
        if core.config.jacobi_precondition {
            permute_slice_by_inv(&mut core.inv_jacobi, &mut ws.attr_x, inv_perm, n);
        }
    }
    Ok(())
}

/// Expands symmetric CSR probabilities for `stage` honoring `stage.w2`, `stage.hop2_budget`, and
/// `stage.use_coarse_2hop`.
pub(super) fn stage_sparse_probabilities(
    aff: &RowNormalized12HopAffinities,
    stage: &TsNetStage,
) -> CoreResult<SparseProbabilities> {
    let n = aff.num_nodes();
    let (eff_w2, eff_budget, eff_coarse) = resolve_stage_affinity_params(aff, stage);
    let mut r1 = vec![0.0_f64; n];
    let mut r2 = vec![0.0_f64; n];
    aff.compute_stage_row_scales(eff_w2, eff_budget, eff_coarse, &mut r1, &mut r2)?;
    aff.to_sparse_probabilities_with_scales(eff_w2, eff_coarse, &r1, &r2)
}
