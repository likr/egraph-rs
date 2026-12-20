//! Adaptive $k$-NN-preserving clearance radii and external-angle cluster placement kernels.

use std::f64::consts::{PI, TAU};

use egraph_core::{CoreError, CoreResult, Graph};

use super::clearance::ClearanceIndex;
use super::config::ClusterPlacementPolicy;
use super::fast_kdtree::FastKdTree2d;

/// Golden angle in radians: $\pi (3 - \sqrt{5})$.
pub(super) const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653_3;

/// Computes sharp globally $k$-NN-preserving cluster radii
/// $\rho_A^* = (1 - \varepsilon_s) \min(d_1(A)/3, d_{\mathrm{cl}}(A)/4, r_{\mathrm{cap}})$
/// without silently overriding $\rho_A^*$ with `r_need`, returning `(radii, conflict_count)`.
pub(super) fn compute_adaptive_radii(
    n_clusters: usize,
    offsets: &[usize],
    clearance: &mut ClearanceIndex,
    diag: f64,
    r_cap_rel: f64,
    min_pair_rel: f64,
    safety_eps: f64,
) -> CoreResult<(Vec<f64>, usize)> {
    let mut multi_ids = Vec::new();
    let mut multi_cx = Vec::new();
    let mut multi_cy = Vec::new();
    for c in 0..n_clusters {
        let m = offsets[c + 1] - offsets[c];
        if m >= 2 {
            multi_ids.push(c);
            multi_cx.push(clearance.cent_x_at(c));
            multi_cy.push(clearance.cent_y_at(c));
        }
    }
    let multi_count = multi_ids.len();
    let multi_tree = if multi_count >= 2 {
        Some(FastKdTree2d::build(&multi_cx, &multi_cy))
    } else {
        None
    };
    let mut multi_stack = Vec::new();
    let mut radii = vec![0.0_f64; n_clusters];
    let r_cap = r_cap_rel * diag;
    let factor = 1.0 - safety_eps;
    let mut conflicts = 0usize;

    for (mi, &c) in multi_ids.iter().enumerate() {
        let m = offsets[c + 1] - offsets[c];
        let d_1 = clearance.nearest_clearance(c)?;
        let d_cl = if let Some(ref tree) = multi_tree {
            tree.nearest_excluding_self(mi as u32, [multi_cx[mi], multi_cy[mi]], &mut multi_stack)
                .unwrap_or(f64::INFINITY)
        } else {
            f64::INFINITY
        };
        let rho_star = factor * (d_1 / 3.0).min(d_cl / 4.0).min(r_cap);
        let r_need = min_pair_rel * diag * (m as f64).sqrt() / 1.5;
        if rho_star < r_need {
            conflicts += 1;
        }
        radii[c] = rho_star;
    }

    Ok((radii, conflicts))
}

/// Reusable scratch buffers for external-angle cluster placement.
#[derive(Default)]
pub(super) struct ExternalAngleScratch {
    member_stamp: Vec<u32>,
    stamp: u32,
    angles: Vec<f64>,
    norms: Vec<f64>,
    order: Vec<(f64, usize, usize)>,
    slots: Vec<(f64, f64)>,
}

impl ExternalAngleScratch {
    pub(super) fn with_nodes(n: usize) -> Self {
        Self {
            member_stamp: vec![0u32; n],
            stamp: 0,
            angles: Vec::new(),
            norms: Vec::new(),
            order: Vec::new(),
            slots: Vec::new(),
        }
    }

    fn next_stamp(&mut self) -> u32 {
        if self.stamp == u32::MAX {
            self.member_stamp.fill(0);
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
        self.stamp
    }
}

/// Exact `O(k)` closed-form optimal rigid rotation
/// $\phi_0^* = -\mathrm{atan2}(B, A)$ maximizing
/// $\sum_s r_s w_s \cos(\phi_0 + \phi_s - \theta_s)$.
#[inline]
pub(super) fn optimal_rigid_rotation(
    slots: &[(f64, f64)],
    order: &[(f64, usize, usize)],
    norms: &[f64],
) -> f64 {
    let mut a = 0.0_f64;
    let mut b = 0.0_f64;
    for (&(slot_ang, slot_r), &(theta, local_idx, _)) in slots.iter().zip(order.iter()) {
        let w = slot_r * norms[local_idx].max(1e-12);
        let psi = slot_ang - theta;
        a += w * psi.cos();
        b += w * psi.sin();
    }
    if a == 0.0 && b == 0.0 {
        0.0
    } else {
        -b.atan2(a)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_cluster_targets_with_graph<W>(
    policy: ClusterPlacementPolicy,
    graph: &Graph<W>,
    members: &[usize],
    fx: &[f64],
    fy: &[f64],
    cx: f64,
    cy: f64,
    rho: f64,
    min_pair_rel: f64,
    diag: f64,
    scratch: &mut ExternalAngleScratch,
    out_targets: &mut Vec<(usize, f64, f64)>,
) -> CoreResult<()> {
    let m = members.len();
    out_targets.clear();
    out_targets.reserve(m);

    let mark = scratch.next_stamp();
    for &vid in members {
        scratch.member_stamp[vid] = mark;
    }

    scratch.angles.clear();
    scratch.norms.clear();
    scratch.angles.reserve(m);
    scratch.norms.reserve(m);
    let mut first_active_angle: Option<f64> = None;
    let mut has_distinct = false;
    let mut missing_external = false;

    for &vid in members {
        let mut wx = 0.0_f64;
        let mut wy = 0.0_f64;
        let mut ext_count = 0usize;
        for &nb in graph.neighbors(vid) {
            let ni = nb as usize;
            if scratch.member_stamp[ni] != mark {
                wx += fx[ni] - cx;
                wy += fy[ni] - cy;
                ext_count += 1;
            }
        }
        let norm = wx.hypot(wy);
        if ext_count == 0 || norm <= 1e-15 || !norm.is_finite() {
            scratch.angles.push(0.0);
            scratch.norms.push(0.0);
            missing_external = true;
            continue;
        }
        let theta = wy.atan2(wx).rem_euclid(TAU);
        scratch.angles.push(theta);
        scratch.norms.push(norm);
        if let Some(a0) = first_active_angle {
            let diff = (theta - a0).abs();
            let circ_diff = diff.min(TAU - diff);
            if circ_diff > 1e-6 {
                has_distinct = true;
            }
        } else {
            first_active_angle = Some(theta);
        }
    }

    let inv_m = 1.0 / (m as f64);
    let effective_policy = match policy {
        ClusterPlacementPolicy::HybridRingVogelExternalAngle { ring_max_size } => {
            if m <= ring_max_size {
                ClusterPlacementPolicy::RingExternalAngleSorted
            } else {
                ClusterPlacementPolicy::VogelExternalAngleSorted
            }
        }
        other => other,
    };
    match effective_policy {
        ClusterPlacementPolicy::VogelVertexOrder
        | ClusterPlacementPolicy::HybridRingVogelExternalAngle { .. } => unreachable!(),
        ClusterPlacementPolicy::VogelExternalAngleSorted => {
            if !has_distinct {
                scratch.order.clear();
                for (li, &vid) in members.iter().enumerate() {
                    scratch.order.push((0.0, li, vid));
                }
                scratch.order.sort_unstable_by_key(|&(_, _, vid)| vid);
                for (s, &(_, _, vid)) in scratch.order.iter().enumerate() {
                    let th = (s as f64) * GOLDEN_ANGLE;
                    let r = rho * (((s as f64) + 0.5) * inv_m).sqrt();
                    out_targets.push((vid, cx + r * th.cos(), cy + r * th.sin()));
                }
                return Ok(());
            }

            scratch.order.clear();
            for (li, &vid) in members.iter().enumerate() {
                scratch.order.push((scratch.angles[li], li, vid));
            }
            scratch
                .order
                .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));

            scratch.slots.clear();
            scratch.slots.reserve(m);
            for s in 0..m {
                let th = ((s as f64) * GOLDEN_ANGLE).rem_euclid(TAU);
                let r = rho * (((s as f64) + 0.5) * inv_m).sqrt();
                scratch.slots.push((th, r));
            }
            scratch
                .slots
                .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

            let rot = optimal_rigid_rotation(&scratch.slots, &scratch.order, &scratch.norms);
            for (&(slot_ang, slot_r), &(_, _, vid)) in
                scratch.slots.iter().zip(scratch.order.iter())
            {
                let th = slot_ang + rot;
                out_targets.push((vid, cx + slot_r * th.cos(), cy + slot_r * th.sin()));
            }
            Ok(())
        }
        ClusterPlacementPolicy::RingExternalAngleSorted => {
            if !has_distinct {
                scratch.order.clear();
                for (li, &vid) in members.iter().enumerate() {
                    scratch.order.push((0.0, li, vid));
                }
                scratch.order.sort_unstable_by_key(|&(_, _, vid)| vid);
                for (s, &(_, _, vid)) in scratch.order.iter().enumerate() {
                    let th = TAU * (s as f64) * inv_m;
                    out_targets.push((vid, cx + rho * th.cos(), cy + rho * th.sin()));
                }
                return Ok(());
            }

            scratch.order.clear();
            for (li, &vid) in members.iter().enumerate() {
                scratch.order.push((scratch.angles[li], li, vid));
            }
            scratch
                .order
                .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));

            scratch.slots.clear();
            scratch.slots.reserve(m);
            for s in 0..m {
                let th = TAU * (s as f64) * inv_m;
                scratch.slots.push((th, rho));
            }

            let rot = optimal_rigid_rotation(&scratch.slots, &scratch.order, &scratch.norms);
            for (&(slot_ang, slot_r), &(_, _, vid)) in
                scratch.slots.iter().zip(scratch.order.iter())
            {
                let th = slot_ang + rot;
                out_targets.push((vid, cx + slot_r * th.cos(), cy + slot_r * th.sin()));
            }
            Ok(())
        }
        ClusterPlacementPolicy::RingDirectExternalAngle => {
            if missing_external {
                return Err(CoreError::numerical_breakdown(
                    "RingDirectExternalAngle: cluster member lacks a non-degenerate external neighbor centroid angle",
                ));
            }
            scratch.order.clear();
            for (li, &vid) in members.iter().enumerate() {
                scratch.order.push((scratch.angles[li], li, vid));
            }
            scratch
                .order
                .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));

            let mut min_gap = (scratch.order[0].0 + TAU) - scratch.order[m - 1].0;
            for pair in scratch.order.windows(2) {
                min_gap = min_gap.min(pair[1].0 - pair[0].0);
            }
            let min_chord = if min_gap > 0.0 && min_gap <= PI {
                2.0 * rho * (0.5 * min_gap).sin()
            } else if min_gap > PI {
                2.0 * rho
            } else {
                0.0
            };
            let req_chord = min_pair_rel * diag;
            if !(min_gap > 0.0 && min_chord.is_finite() && min_chord >= req_chord) {
                return Err(CoreError::numerical_breakdown(format!(
                    "RingDirectExternalAngle: minimum direct-ring chord {min_chord:.3e} < required {req_chord:.3e} (min_gap={min_gap:.3e} rad, rho={rho:.3e})"
                )));
            }
            for &(theta, _, vid) in &scratch.order {
                out_targets.push((vid, cx + rho * theta.cos(), cy + rho * theta.sin()));
            }
            Ok(())
        }
    }
}
