use egraph_core::{CoreError, CoreResult, DeterministicRng, Graph};
use egraph_linalg_amg::{EffectiveResistanceConfig, compute_effective_resistances};

use super::config::StressSparsificationPolicy;

const WD_SEED_SALT: u64 = 0x9e37_79b9_7f4a_7c15;
const SAMPLE_SEED_SALT: u64 = 0x517c_c1b7_2722_0a95;

/// Applies opt-in spectral or Crofton--Coarea Dual-Leverage sparsification to the symmetric
/// `(n, n)` stress weight matrix `weights` in place.
///
/// When `policy` is [`StressSparsificationPolicy::None`], this returns immediately without
/// inspecting or modifying `weights`, preserving `v6.0.0` bit-for-bit.
pub(super) fn apply_sparsification(
    n: usize,
    dists: &[f64],
    weights: &mut [f64],
    policy: StressSparsificationPolicy,
) -> CoreResult<()> {
    let (epsilon, seed, is_dual) = match policy {
        StressSparsificationPolicy::None => return Ok(()),
        StressSparsificationPolicy::PureResistance { epsilon, seed } => (epsilon, seed, false),
        StressSparsificationPolicy::DualLeverage { epsilon, seed } => (epsilon, seed, true),
    };

    if !epsilon.is_finite() {
        return Err(CoreError::non_finite("StressSparsificationPolicy::epsilon"));
    }
    if epsilon <= 0.0 || epsilon >= 1.0 {
        return Err(CoreError::invalid_input(format!(
            "sparsification epsilon must be in (0.0, 1.0), got {epsilon}"
        )));
    }

    let expected = n
        .checked_mul(n)
        .ok_or_else(|| CoreError::invalid_input("sparsification matrix dimension overflow"))?;
    if dists.len() != expected {
        return Err(CoreError::dimension_mismatch(
            expected,
            dists.len(),
            "apply_sparsification::dists",
        ));
    }
    if weights.len() != expected {
        return Err(CoreError::dimension_mismatch(
            expected,
            weights.len(),
            "apply_sparsification::weights",
        ));
    }

    if n <= 2 {
        return Ok(());
    }
    if u32::try_from(n).is_err() {
        return Err(CoreError::invalid_input(
            "vertex count exceeds u32 index capacity for sparsification",
        ));
    }

    let mut pairs: Vec<(u32, u32)> = Vec::new();
    let mut w_edges: Vec<f64> = Vec::new();
    let mut wd_edges: Vec<f64> = Vec::new();
    let mut c_terms: Vec<f64> = Vec::new();
    let mut c_total = 0.0_f64;

    for i in 0..n {
        let row_off = i * n;
        for j in (i + 1)..n {
            let idx = row_off + j;
            let w = weights[idx];
            let d = dists[idx];
            if w > 0.0 && w.is_finite() && d > 0.0 && d.is_finite() {
                if !(1.0 / w).is_finite() {
                    return Ok(());
                }
                if is_dual {
                    let wd = w * d;
                    if !wd.is_finite() || wd <= 0.0 || !(1.0 / wd).is_finite() {
                        return Ok(());
                    }
                    let c = wd * d;
                    if !c.is_finite() || c <= 0.0 {
                        return Ok(());
                    }
                    wd_edges.push(wd);
                    c_terms.push(c);
                    c_total += c;
                }
                pairs.push((i as u32, j as u32));
                w_edges.push(w);
            }
        }
    }

    let m = pairs.len();
    if m <= 1 {
        return Ok(());
    }

    let nf = n as f64;
    let raw_budget = (nf * nf.ln() / (epsilon * epsilon)).ceil();
    if !raw_budget.is_finite() || raw_budget >= m as f64 {
        return Ok(());
    }
    let budget = raw_budget.max(1.0);

    let graph_w = Graph::<f64>::from_edges(n, &pairs, Some(&w_edges), false, false)?;
    let cfg_w = EffectiveResistanceConfig::new()
        .with_weights_are_lengths(false)
        .with_seed(seed);
    let res_w = compute_effective_resistances(&graph_w, &cfg_w)?;
    if res_w.effective_resistances.len() != m {
        return Err(CoreError::dimension_mismatch(
            m,
            res_w.effective_resistances.len(),
            "apply_sparsification::res_w",
        ));
    }

    let mut probs = vec![0.0_f64; m];
    if is_dual {
        let graph_wd = Graph::<f64>::from_edges(n, &pairs, Some(&wd_edges), false, false)?;
        let cfg_wd = EffectiveResistanceConfig::new()
            .with_weights_are_lengths(false)
            .with_seed(seed.wrapping_add(WD_SEED_SALT));
        let res_wd = compute_effective_resistances(&graph_wd, &cfg_wd)?;
        if res_wd.effective_resistances.len() != m {
            return Err(CoreError::dimension_mismatch(
                m,
                res_wd.effective_resistances.len(),
                "apply_sparsification::res_wd",
            ));
        }

        let inv_c_total = if c_total > 0.0 && c_total.is_finite() {
            1.0 / c_total
        } else {
            0.0
        };
        for e in 0..m {
            let ell_w = (w_edges[e] * res_w.effective_resistances[e]).max(0.0);
            let ell_wd = (wd_edges[e] * res_wd.effective_resistances[e]).max(0.0);
            let const_term = c_terms[e] * inv_c_total;
            probs[e] = ell_w + ell_wd + const_term;
        }
    } else {
        for e in 0..m {
            probs[e] = (w_edges[e] * res_w.effective_resistances[e]).max(0.0);
        }
    }

    let total_score: f64 = probs.iter().sum();
    if !total_score.is_finite() || total_score <= 0.0 {
        return Ok(());
    }
    let inv_total = 1.0 / total_score;
    for p in &mut probs {
        *p *= inv_total;
    }

    let alpha = calibrate_inclusion_scale(&probs, budget);
    let mut rng = DeterministicRng::from_seed_u64(seed ^ SAMPLE_SEED_SALT);

    for e in 0..m {
        let (iu, ju) = (pairs[e].0 as usize, pairs[e].1 as usize);
        let q_e = (alpha * probs[e]).min(1.0);
        let keep = q_e >= 1.0 || (q_e > 0.0 && rng.next_f64() < q_e);
        let new_w = if keep {
            let reweighted = w_edges[e] / q_e;
            if reweighted.is_finite() && reweighted > 0.0 {
                reweighted
            } else {
                w_edges[e]
            }
        } else {
            0.0
        };
        weights[iu * n + ju] = new_w;
        weights[ju * n + iu] = new_w;
    }

    Ok(())
}

fn calibrate_inclusion_scale(probs: &[f64], budget: f64) -> f64 {
    let mut lo = budget;
    let mut hi = budget.max(1.0);
    for _ in 0..64 {
        let sum: f64 = probs.iter().map(|&p| (hi * p).min(1.0)).sum();
        if sum >= budget {
            break;
        }
        lo = hi;
        hi *= 2.0;
        if !hi.is_finite() {
            hi = f64::MAX / 4.0;
            break;
        }
    }
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let sum: f64 = probs.iter().map(|&p| (mid * p).min(1.0)).sum();
        if sum < budget {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}
