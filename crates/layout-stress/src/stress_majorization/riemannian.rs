use egraph_core::{CoreError, CoreResult, RiemannianLayout};

use super::coincident::coincident_pair_dir_nd_into;
use super::config::StressMajorizationConfig;
use super::strategy::{GeodesicGradient, StressMajorizationStrategy};

/// Internal workspace state for [`GeodesicGradient`].
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct GeodesicGradientState {
    nd_rhs: Vec<f64>,
    log_buf: Vec<f64>,
    step_buf: Vec<f64>,
    locked_dim: Option<usize>,
    probed_kappa: Option<f64>,
}

#[inline]
fn ln_cosh(x: f64) -> f64 {
    let ax = x.abs();
    ax + (-2.0 * ax).exp().ln_1p() - std::f64::consts::LN_2
}

/// Evaluates the constant-curvature Jacobi comparison function $\phi_\kappa(r)$:
/// - $\kappa = -c^2 < 0$: $c r \coth(c r) > 1$
/// - $\kappa = 0$: $1$
/// - $\kappa = +c^2 > 0$: $c r \cot(c r) < 1$
#[inline]
fn phi_kappa(kappa: f64, r: f64) -> f64 {
    if !kappa.is_finite() || kappa == 0.0 || !r.is_finite() || r <= 0.0 {
        return 1.0;
    }
    if kappa < 0.0 {
        let c = (-kappa).sqrt();
        let xi = c * r;
        if xi < 1e-4 {
            1.0 + (xi * xi) / 3.0
        } else if xi > 40.0 {
            xi
        } else {
            xi / xi.tanh()
        }
    } else {
        let c = kappa.sqrt();
        let xi = c * r;
        if xi < 1e-4 {
            1.0 - (xi * xi) / 3.0
        } else {
            let (s, cs) = xi.sin_cos();
            let s_safe = if s >= 0.0 {
                s.max(1e-12)
            } else {
                s.min(-1e-12)
            };
            xi * cs / s_safe
        }
    }
}

/// Infers constant sectional curvature $\kappa$ from a right geodesic triangle `(r0, s, r1)`
/// obtained by stepping orthogonally by `s` from a pair at separation `r0`.
fn infer_kappa_from_right_triangle(r0: f64, s: f64, r1: f64) -> f64 {
    if !r0.is_finite() || !s.is_finite() || !r1.is_finite() || r0 <= 0.0 || s <= 0.0 || r1 <= 0.0 {
        return 0.0;
    }
    let r_eucl = r0.hypot(s);
    let diff = r1 - r_eucl;
    let tol = 2e-6 * r_eucl;
    if diff.abs() <= tol {
        return 0.0;
    }
    if diff > 0.0 {
        if r1 >= r0 + s {
            return 0.0;
        }
        let g = |c: f64| ln_cosh(c * r1) - ln_cosh(c * r0) - ln_cosh(c * s);
        let mut lo = 0.0_f64;
        let mut hi = 1.0 / r_eucl.max(1e-12);
        for _ in 0..60 {
            if g(hi) <= 0.0 {
                break;
            }
            hi *= 2.0;
            if !hi.is_finite() {
                return 0.0;
            }
        }
        if g(hi) > 0.0 {
            return 0.0;
        }
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if g(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let c = 0.5 * (lo + hi);
        -(c * c)
    } else {
        if r1 <= (r0 - s).abs() {
            return 0.0;
        }
        let h = |c: f64| (c * r1).cos() - (c * r0).cos() * (c * s).cos();
        let mut lo = 0.0_f64;
        let mut hi = std::f64::consts::PI / r0.max(r1).max(s);
        if h(hi) > 0.0 {
            return 0.0;
        }
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if h(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let c = 0.5 * (lo + hi);
        c * c
    }
}

fn probe_sectional_curvature<L: RiemannianLayout + Clone>(
    layout: &L,
    n: usize,
    d: usize,
    min_norm: f64,
    log_buf: &mut [f64],
    step_buf: &mut [f64],
) -> CoreResult<Option<f64>> {
    if d < 2 || n < 2 {
        return Ok(Some(0.0));
    }
    let mut best_pair = None;
    let mut best_r = 0.0_f64;
    for i in 0..n.min(8) {
        for j in (i + 1)..n.min(16) {
            let r = layout.distance(i, j);
            if r.is_finite() && r > min_norm.max(1e-6) && r > best_r {
                best_r = r;
                best_pair = Some((i, j));
            }
        }
    }
    let Some((i0, j0)) = best_pair else {
        return Ok(None);
    };

    layout.log_map_into(i0, j0, log_buf)?;
    let r0 = euclid_norm(&log_buf[..d]);
    if !r0.is_finite() || r0 <= min_norm.max(1e-6) {
        return Ok(None);
    }

    // Build a unit tangent vector orthogonal to log_map(i0, j0).
    let mut min_axis = 0usize;
    let mut min_abs = log_buf[0].abs();
    for (a, &v) in log_buf[..d].iter().enumerate().skip(1) {
        let av = v.abs();
        if av < min_abs {
            min_abs = av;
            min_axis = a;
        }
    }
    step_buf[..d].fill(0.0);
    step_buf[min_axis] = 1.0;
    let proj = log_buf[min_axis] / (r0 * r0);
    for a in 0..d {
        step_buf[a] -= proj * log_buf[a];
    }
    let p_norm = euclid_norm(&step_buf[..d]);
    if !p_norm.is_finite() || p_norm <= 1e-15 {
        return Ok(None);
    }
    let s = (0.02 * r0).max(1e-5);
    let scale = s / p_norm;
    for v in &mut step_buf[..d] {
        *v *= scale;
    }

    let mut probe_plus = layout.clone();
    probe_plus.exp_map(i0, &step_buf[..d])?;
    let r_plus = probe_plus.distance(i0, j0);

    for v in &mut step_buf[..d] {
        *v = -*v;
    }
    let mut probe_minus = layout.clone();
    probe_minus.exp_map(i0, &step_buf[..d])?;
    let r_minus = probe_minus.distance(i0, j0);

    // If one side hit a boundary clamp, both deviate asymmetrically; take the consistent pair
    // or fall back to Euclidean curvature 0.0 if flat transport confirms Torus/Euclidean.
    let mut vec_check = [0.0_f64; 2];
    let mut delta_check = vec![0.0_f64; d];
    delta_check[0] = 0.2 * r0;
    delta_check[1] = 0.25 * r0;
    let mut transport_vec = vec![0.0_f64; d];
    transport_vec[0] = 1.0;
    layout.parallel_transport_into(i0, &delta_check[..d], &mut transport_vec[..d])?;
    vec_check[0] = transport_vec[0] - 1.0;
    vec_check[1] = transport_vec[1];
    let is_flat_transport = vec_check[0].hypot(vec_check[1]) <= 1e-12;

    if !r_plus.is_finite() || !r_minus.is_finite() {
        return Ok(Some(0.0));
    }
    let k_plus = infer_kappa_from_right_triangle(r0, s, r_plus);
    let k_minus = infer_kappa_from_right_triangle(r0, s, r_minus);
    if is_flat_transport && k_plus >= 0.0 && k_minus >= 0.0 {
        return Ok(Some(0.0));
    }
    if k_plus * k_minus > 0.0 {
        Ok(Some(0.5 * (k_plus + k_minus)))
    } else if (r_plus - r_minus).abs() <= 1e-6 * r0 {
        Ok(Some(k_plus))
    } else {
        // One side hit a Poincaré rim clamp; the larger distance corresponds to the unclamped step.
        Ok(Some(infer_kappa_from_right_triangle(
            r0,
            s,
            r_plus.max(r_minus),
        )))
    }
}

#[inline]
fn euclid_norm(vec: &[f64]) -> f64 {
    let mut sum_sq = 0.0_f64;
    for &v in vec {
        sum_sq += v * v;
    }
    if sum_sq.is_finite() {
        return sum_sq.sqrt();
    }
    let mut max_abs = 0.0_f64;
    for &v in vec {
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if !max_abs.is_finite() || max_abs == 0.0 {
        return max_abs;
    }
    let mut scaled_sq = 0.0_f64;
    for &v in vec {
        let r = v / max_abs;
        scaled_sq += r * r;
    }
    max_abs * scaled_sq.sqrt()
}

fn compute_stress_riemannian<L: RiemannianLayout + ?Sized>(
    n: usize,
    dists: &[f64],
    weights: &[f64],
    layout: &L,
) -> CoreResult<f64> {
    let mut total = 0.0_f64;
    for i in 0..n {
        let row_off = i * n;
        for j in (i + 1)..n {
            let w = weights[row_off + j];
            if w <= 0.0 {
                continue;
            }
            let d_target = dists[row_off + j];
            let norm = layout.distance(i, j);
            if !norm.is_finite() {
                return Err(CoreError::non_finite(
                    "StressMajorizationSolver::compute_stress",
                ));
            }
            let diff = norm - d_target;
            total += w * diff * diff;
        }
    }
    if !total.is_finite() {
        return Err(CoreError::non_finite(
            "StressMajorizationSolver::compute_stress",
        ));
    }
    Ok(total)
}

impl<L: RiemannianLayout + Clone> StressMajorizationStrategy<L> for GeodesicGradient {
    type State = GeodesicGradientState;

    fn init_state(&self, _num_nodes: usize, _weights: &[f64]) -> CoreResult<Self::State> {
        Ok(GeodesicGradientState {
            nd_rhs: Vec::new(),
            log_buf: Vec::new(),
            step_buf: Vec::new(),
            locked_dim: None,
            probed_kappa: None,
        })
    }

    fn validate_target(&self, state: &Self::State, num_nodes: usize, target: &L) -> CoreResult<()> {
        if target.len() != num_nodes {
            return Err(CoreError::dimension_mismatch(
                num_nodes,
                target.len(),
                "StressMajorizationSolver::validate_target",
            ));
        }
        let dim = target.tangent_dim();
        if dim == 0 && num_nodes > 0 {
            return Err(CoreError::invalid_input("tangent_dim must be >= 1"));
        }
        if let Some(prev) = state.locked_dim
            && prev != dim
        {
            return Err(CoreError::dimension_mismatch(
                prev,
                dim,
                "StressMajorizationSolver::validate_target::dims",
            ));
        }
        target.validate_finite()
    }

    fn compute_stress(
        &self,
        _state: &Self::State,
        num_nodes: usize,
        dists: &[f64],
        weights: &[f64],
        layout: &L,
    ) -> CoreResult<f64> {
        compute_stress_riemannian(num_nodes, dists, weights, layout)
    }

    fn step(
        &self,
        state: &mut Self::State,
        num_nodes: usize,
        dists: &[f64],
        weights: &[f64],
        config: &StressMajorizationConfig,
        prev_stress: f64,
        layout: &mut L,
    ) -> CoreResult<Option<f64>> {
        let d = layout.tangent_dim();
        if d > 0 && state.locked_dim.is_none() {
            state.locked_dim = Some(d);
        }

        let n = num_nodes;
        if n <= 1 {
            return Ok(None);
        }

        let grad_len = n
            .checked_mul(d)
            .ok_or_else(|| CoreError::invalid_input("Riemannian gradient buffer overflow"))?;
        if state.nd_rhs.len() != grad_len {
            state.nd_rhs.resize(grad_len, 0.0);
        }
        if state.log_buf.len() != d {
            state.log_buf.resize(d, 0.0);
            state.step_buf.resize(d, 0.0);
        }

        let kappa = match state.probed_kappa {
            Some(k) => k,
            None => {
                if let Some(k) = probe_sectional_curvature(
                    layout,
                    n,
                    d,
                    config.min_norm,
                    &mut state.log_buf,
                    &mut state.step_buf,
                )? {
                    state.probed_kappa = Some(k);
                    k
                } else {
                    0.0
                }
            }
        };
        let c_sph = if kappa > 0.0 { kappa.sqrt() } else { 0.0 };

        let eff_min_norm = config.min_norm;
        for i in 0..n {
            let row_off = i * n;
            let grad_off = i * d;
            state.nd_rhs[grad_off..grad_off + d].fill(0.0);
            let mut diag_w = 0.0_f64;
            for j in 0..n {
                if j == i {
                    continue;
                }
                let w = weights[row_off + j];
                if w <= 0.0 {
                    continue;
                }
                layout.log_map_into(i, j, &mut state.log_buf)?;
                let norm = euclid_norm(&state.log_buf[..d]);
                if norm >= eff_min_norm && norm.is_finite() {
                    let d_target = dists[row_off + j];
                    // Curvature-compensated majorizer D_i^Riem (T19):
                    // - Hyperbolic (kappa < 0): max(1, phi_kappa(r)) = c*r*coth(c*r).
                    // - Spherical (kappa > 0): 1 inside hemisphere (c*r <= pi/2); past the equator
                    //   (c*r > pi/2), guard compressed edges (r < d_target) where (1 - d/r)*phi > 0.
                    let phi = phi_kappa(kappa, norm);
                    let majorizer = if c_sph > 0.0 && c_sph * norm > std::f64::consts::FRAC_PI_2 {
                        ((1.0 - d_target / norm) * phi).max(1.0)
                    } else {
                        phi.max(1.0)
                    };
                    diag_w += w * majorizer;
                    let coeff = w * (1.0 - d_target / norm);
                    if coeff.is_finite() {
                        for a in 0..d {
                            state.nd_rhs[grad_off + a] += coeff * state.log_buf[a];
                        }
                    }
                } else {
                    diag_w += w;
                    if config.coincident_escape && norm.is_finite() {
                        let d_target = dists[row_off + j];
                        if d_target > 0.0 {
                            coincident_pair_dir_nd_into(i, j, &mut state.step_buf[..d]);
                            let sign = if i < j { 1.0 } else { -1.0 };
                            for a in 0..d {
                                state.nd_rhs[grad_off + a] +=
                                    w * (state.log_buf[a] - sign * d_target * state.step_buf[a]);
                            }
                        }
                    }
                }
            }
            if diag_w > 0.0
                && state.nd_rhs[grad_off..grad_off + d]
                    .iter()
                    .all(|v| v.is_finite())
            {
                for a in 0..d {
                    state.nd_rhs[grad_off + a] /= diag_w;
                }
            } else {
                state.nd_rhs[grad_off..grad_off + d].fill(0.0);
            }
        }

        // Backtrack over damped Jacobi SMACOF steps so curved manifolds never increase stress.
        let mut new_stress = prev_stress;
        let saved = layout.clone();
        for &alpha in &config.backtrack_alphas {
            for i in 0..n {
                let grad_off = i * d;
                let mut any_nonzero = false;
                for a in 0..d {
                    let v = alpha * state.nd_rhs[grad_off + a];
                    state.step_buf[a] = v;
                    if v != 0.0 {
                        any_nonzero = true;
                    }
                }
                if any_nonzero {
                    layout.exp_map(i, &state.step_buf[..d])?;
                }
            }
            let cand_stress = compute_stress_riemannian(n, dists, weights, layout)?;
            if cand_stress <= prev_stress {
                new_stress = cand_stress;
                break;
            }
            *layout = saved.clone();
        }

        Ok(Some(new_stress))
    }
}

#[cfg(test)]
#[path = "riemannian_tests.rs"]
mod tests;
