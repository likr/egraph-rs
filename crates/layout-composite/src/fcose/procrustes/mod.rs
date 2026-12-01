//! Phase II 3-tier SVD Orthogonal Procrustes alignment, `EnforceConstraints` / `EnforceAux`,
//! and Phase III per-step `AdjustDisplacements` (Balcı & Doğrusöz, 2022).

mod enforce;
#[cfg(test)]
mod tests;

use egraph_core::CoreResult;

use crate::compound::CompoundHierarchy;

use super::constraints::CompiledConstraints;
use enforce::{
    enforce_axis_dag_with_buf, enforce_constraints, largest_relative_wcc,
    longest_path_targets_for_wcc, reflect_axes_if_majority_inverted, translate_to_single_fixed,
};

/// Applies Phase II 3-tier SVD Orthogonal Procrustes rotation/reflection + `EnforceConstraints`
/// and `EnforceAux` in-place on `x` and `y` (`f64` coordinates).
pub(crate) fn apply_phase2_procrustes_and_enforce(
    hierarchy: &CompoundHierarchy,
    compiled: &CompiledConstraints,
    x: &mut [f64],
    y: &mut [f64],
) -> CoreResult<()> {
    let n = hierarchy.num_nodes();
    if n == 0 {
        return Ok(());
    }

    let simple_mask: Vec<bool> = (0..n)
        .map(|u| {
            let u32_u = u as u32;
            !hierarchy.is_compound(u32_u) || hierarchy.children(Some(u32_u)).is_empty()
        })
        .collect();

    apply_procrustes_cascade(compiled, &simple_mask, x, y)?;
    enforce_constraints(compiled, &simple_mask, x, y)
}

/// Applies `EnforceConstraints` + `EnforceAux` directly onto `x` and `y` without Procrustes
/// rotation (used when `use_spectral_init == false`).
pub(crate) fn enforce_constraints_on_layout(
    hierarchy: &CompoundHierarchy,
    compiled: &CompiledConstraints,
    x: &mut [f64],
    y: &mut [f64],
) -> CoreResult<()> {
    let n = hierarchy.num_nodes();
    if n == 0 {
        return Ok(());
    }
    let simple_mask: Vec<bool> = (0..n)
        .map(|u| {
            let u32_u = u as u32;
            !hierarchy.is_compound(u32_u) || hierarchy.children(Some(u32_u)).is_empty()
        })
        .collect();
    enforce_constraints(compiled, &simple_mask, x, y)
}

/// Applies Phase III `AdjustDisplacements` directly on post-cart candidate coordinates
/// `(cand_x, cand_y)`, enforcing $C^f$, $C^a$ ("rigid stick"), and $C^r$ (`EnforceAux`).
pub(crate) fn adjust_post_cart_positions(
    compiled: &CompiledConstraints,
    cand_x: &mut [f64],
    cand_y: &mut [f64],
    m_coord: &mut [f64],
) {
    for &(u, fx, fy) in &compiled.fixed {
        cand_x[u as usize] = fx;
        cand_y[u as usize] = fy;
    }
    enforce_axis_dag_with_buf(&compiled.dag_h, cand_x, m_coord);
    enforce_axis_dag_with_buf(&compiled.dag_v, cand_y, m_coord);
    for &(u, fx, fy) in &compiled.fixed {
        cand_x[u as usize] = fx;
        cand_y[u as usize] = fy;
    }
}

fn apply_procrustes_cascade(
    compiled: &CompiledConstraints,
    simple_mask: &[bool],
    x: &mut [f64],
    y: &mut [f64],
) -> CoreResult<()> {
    let num_fixed = compiled.fixed.len();
    let has_align = !compiled.h_align_groups.is_empty() || !compiled.v_align_groups.is_empty();
    let has_rel = !compiled.rel_h.is_empty() || !compiled.rel_v.is_empty();

    if num_fixed >= 2 {
        // Tier 1: |C^f| >= 2.
        let target: Vec<[f64; 2]> = compiled.fixed.iter().map(|&(_, fx, fy)| [fx, fy]).collect();
        let source: Vec<[f64; 2]> = compiled
            .fixed
            .iter()
            .map(|&(u, _, _)| [x[u as usize], y[u as usize]])
            .collect();
        apply_orthogonal_procrustes(&target, &source, simple_mask, x, y);
        return Ok(());
    }

    if has_align {
        // Tier 2: |C^f| <= 1 && |C^a| > 0.
        let n = x.len();
        let mut target_x = x.to_vec();
        let mut target_y = y.to_vec();
        let mut in_align = vec![false; n];

        for group in &compiled.v_align_groups {
            let mean = group.iter().map(|&u| x[u as usize]).sum::<f64>() / (group.len() as f64);
            for &u in group {
                target_x[u as usize] = mean;
                in_align[u as usize] = true;
            }
        }
        for group in &compiled.h_align_groups {
            let mean = group.iter().map(|&u| y[u as usize]).sum::<f64>() / (group.len() as f64);
            for &u in group {
                target_y[u as usize] = mean;
                in_align[u as usize] = true;
            }
        }

        let mut target = Vec::new();
        let mut source = Vec::new();
        for (u, &used) in in_align.iter().enumerate() {
            if used {
                target.push([target_x[u], target_y[u]]);
                source.push([x[u], y[u]]);
            }
        }
        apply_orthogonal_procrustes(&target, &source, simple_mask, x, y);

        if has_rel {
            reflect_axes_if_majority_inverted(compiled, simple_mask, x, y);
        }
        if num_fixed == 1 {
            translate_to_single_fixed(compiled.fixed[0], simple_mask, x, y);
        }
        return Ok(());
    }

    if has_rel {
        // Tier 3: |C^f| <= 1 && |C^a| == 0 && |C^r| > 0.
        let (comp_nodes, total_d_nodes) = largest_relative_wcc(x.len(), compiled);
        if comp_nodes.len() * 2 < total_d_nodes || comp_nodes.len() < 2 {
            reflect_axes_if_majority_inverted(compiled, simple_mask, x, y);
        } else {
            let (tx, ty) = longest_path_targets_for_wcc(&comp_nodes, compiled, x, y);
            let target: Vec<[f64; 2]> = comp_nodes
                .iter()
                .map(|&u| [tx[u as usize], ty[u as usize]])
                .collect();
            let source: Vec<[f64; 2]> = comp_nodes
                .iter()
                .map(|&u| [x[u as usize], y[u as usize]])
                .collect();
            apply_orthogonal_procrustes(&target, &source, simple_mask, x, y);
            reflect_axes_if_majority_inverted(compiled, simple_mask, x, y);
        }
        if num_fixed == 1 {
            translate_to_single_fixed(compiled.fixed[0], simple_mask, x, y);
        }
        return Ok(());
    }

    if num_fixed == 1 {
        translate_to_single_fixed(compiled.fixed[0], simple_mask, x, y);
    }

    Ok(())
}

/// Computes the optimal orthogonal transformation $R = P Q^T \in O(2)$ from $A_c^T B_c = P \Sigma Q^T$
/// (allowing rotations and reflections) and maps every simple vertex by $p \mapsto R(p - \bar{b}) + \bar{a}$.
pub(crate) fn apply_orthogonal_procrustes(
    target: &[[f64; 2]],
    source: &[[f64; 2]],
    simple_mask: &[bool],
    x: &mut [f64],
    y: &mut [f64],
) {
    let k = target.len();
    if k == 0 || k != source.len() {
        return;
    }

    let k_f = k as f64;
    let (mut ax, mut ay, mut bx, mut by) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..k {
        ax += target[i][0];
        ay += target[i][1];
        bx += source[i][0];
        by += source[i][1];
    }
    ax /= k_f;
    ay /= k_f;
    bx /= k_f;
    by /= k_f;

    let (mut m00, mut m01, mut m10, mut m11) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..k {
        let tax = target[i][0] - ax;
        let tay = target[i][1] - ay;
        let sbx = source[i][0] - bx;
        let sby = source[i][1] - by;
        m00 += tax * sbx;
        m01 += tax * sby;
        m10 += tay * sbx;
        m11 += tay * sby;
    }

    let r = orthogonal_factor_2x2(m00, m01, m10, m11);
    for i in 0..x.len() {
        if simple_mask[i] {
            let dx = x[i] - bx;
            let dy = y[i] - by;
            x[i] = r[0][0] * dx + r[0][1] * dy + ax;
            y[i] = r[1][0] * dx + r[1][1] * dy + ay;
        }
    }
}

/// Computes $R = P Q^T$ from SVD $M = P \Sigma Q^T$ of a $2 \times 2$ matrix $M$.
#[inline]
pub(crate) fn orthogonal_factor_2x2(m00: f64, m01: f64, m10: f64, m11: f64) -> [[f64; 2]; 2] {
    let frob_sq = m00 * m00 + m01 * m01 + m10 * m10 + m11 * m11;
    if frob_sq <= 1e-24 {
        return [[1.0, 0.0], [0.0, 1.0]];
    }

    // M^T M = [[g00, g01], [g01, g11]]
    let g00 = m00 * m00 + m10 * m10;
    let g01 = m00 * m01 + m10 * m11;
    let g11 = m01 * m01 + m11 * m11;

    let trace = g00 + g11;
    let diff = g00 - g11;
    let disc = (diff * diff + 4.0 * g01 * g01).sqrt();
    let lambda1 = 0.5 * (trace + disc);
    let lambda2 = (0.5 * (trace - disc)).max(0.0);

    let sigma1 = lambda1.sqrt();
    if sigma1 <= 1e-12 {
        return [[1.0, 0.0], [0.0, 1.0]];
    }

    let phi = 0.5 * (2.0 * g01).atan2(diff);
    let (s, c) = phi.sin_cos();
    let q1 = [c, s];
    let q2 = [-s, c];

    let p1 = [
        (m00 * q1[0] + m01 * q1[1]) / sigma1,
        (m10 * q1[0] + m11 * q1[1]) / sigma1,
    ];

    let sigma2 = lambda2.sqrt();
    let p2 = if sigma2 > 1e-12 * sigma1 {
        let mut raw = [
            (m00 * q2[0] + m01 * q2[1]) / sigma2,
            (m10 * q2[0] + m11 * q2[1]) / sigma2,
        ];
        // Gram-Schmidt re-orthogonalization against p1.
        let dot = raw[0] * p1[0] + raw[1] * p1[1];
        raw[0] -= dot * p1[0];
        raw[1] -= dot * p1[1];
        let norm = raw[0].hypot(raw[1]);
        if norm > 1e-12 {
            [raw[0] / norm, raw[1] / norm]
        } else {
            [-p1[1], p1[0]]
        }
    } else {
        [-p1[1], p1[0]]
    };

    [
        [p1[0] * q1[0] + p2[0] * q2[0], p1[0] * q1[1] + p2[0] * q2[1]],
        [p1[1] * q1[0] + p2[1] * q2[0], p1[1] * q1[1] + p2[1] * q2[1]],
    ]
}
