use egraph_core::{CoreResult, RiemannianLayout};

#[inline]
pub(super) fn euclid_norm(vec: &[f64]) -> f64 {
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
pub(super) fn phi_kappa(kappa: f64, r: f64) -> f64 {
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

fn is_flat_parallel_transport<L: RiemannianLayout>(
    layout: &L,
    node: usize,
    d: usize,
    r_ref: f64,
) -> CoreResult<bool> {
    if d < 2 {
        return Ok(true);
    }
    let mut delta = vec![0.0_f64; d];
    let mut vec = vec![0.0_f64; d];
    delta[0] = 0.2 * r_ref;
    delta[1] = 0.25 * r_ref;
    vec[0] = 1.0;
    layout.parallel_transport_into(node, &delta, &mut vec)?;
    let mut diff_sq = (vec[0] - 1.0) * (vec[0] - 1.0);
    for &v in &vec[1..] {
        diff_sq += v * v;
    }
    Ok(diff_sq.sqrt() <= 1e-12)
}

fn infer_kappa_from_triangle(r1: f64, r2: f64, r12: f64, cos_theta: f64) -> f64 {
    if !r1.is_finite()
        || !r2.is_finite()
        || !r12.is_finite()
        || !cos_theta.is_finite()
        || r1 <= 0.0
        || r2 <= 0.0
        || r12 <= 0.0
    {
        return 0.0;
    }
    let r_eucl = (r1 * r1 + r2 * r2 - 2.0 * r1 * r2 * cos_theta)
        .max(0.0)
        .sqrt();
    let diff = r12 - r_eucl;
    let tol = 2e-6 * r_eucl.max(r1).max(r2);
    if diff.abs() <= tol {
        return 0.0;
    }
    if diff > 0.0 {
        if r12 >= r1 + r2 {
            return 0.0;
        }
        let w1 = (0.5 * (1.0 - cos_theta)).max(0.0);
        let w2 = (0.5 * (1.0 + cos_theta)).max(0.0);
        let g = |c: f64| {
            let lhs = ln_cosh(c * r12);
            let rhs = if w1 > 0.0 && w2 > 0.0 {
                let a = w1.ln() + ln_cosh(c * (r1 + r2));
                let b = w2.ln() + ln_cosh(c * (r1 - r2).abs());
                let mx = a.max(b);
                mx + (-(a - b).abs()).exp().ln_1p()
            } else if w1 > 0.0 {
                w1.ln() + ln_cosh(c * (r1 + r2))
            } else {
                w2.ln() + ln_cosh(c * (r1 - r2).abs())
            };
            lhs - rhs
        };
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
        if r12 <= (r1 - r2).abs() {
            return 0.0;
        }
        let h = |c: f64| {
            (c * r12).cos()
                - ((c * r1).cos() * (c * r2).cos() + (c * r1).sin() * (c * r2).sin() * cos_theta)
        };
        let mut lo = 0.0_f64;
        let mut hi = std::f64::consts::PI / r1.max(r2).max(r12);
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

fn restore_node_from_anchor<L: RiemannianLayout>(
    layout: &mut L,
    m: usize,
    anchor: usize,
    saved_from_anchor: &[f64],
    d: usize,
    r1: f64,
) -> CoreResult<f64> {
    let mut cur_from_anchor = vec![0.0_f64; d];
    let mut err_at_anchor = vec![0.0_f64; d];
    let tol = 1e-13 * r1.max(1.0);
    let mut initial_err = 0.0_f64;
    for iter in 0..8 {
        layout.log_map_into(anchor, m, &mut cur_from_anchor)?;
        for a in 0..d {
            err_at_anchor[a] = saved_from_anchor[a] - cur_from_anchor[a];
        }
        let err_norm = euclid_norm(&err_at_anchor);
        if iter == 0 {
            initial_err = err_norm;
        }
        if !err_norm.is_finite() || err_norm <= tol {
            break;
        }
        layout.parallel_transport_into(anchor, &cur_from_anchor, &mut err_at_anchor)?;
        layout.exp_map(m, &err_at_anchor)?;
    }
    Ok(initial_err)
}

fn probe_collinear_step<L: RiemannianLayout>(
    layout: &mut L,
    m: usize,
    j1: usize,
    step_vec: &[f64],
    saved_from_j1: &[f64],
    d: usize,
    r1: f64,
) -> CoreResult<(f64, f64)> {
    let mut transported = step_vec.to_vec();
    layout.exp_map_and_transport(m, step_vec, &mut transported)?;
    let r_after = layout.distance(m, j1);
    for v in &mut transported {
        *v = -*v;
    }
    layout.exp_map(m, &transported)?;
    let roundtrip_err = restore_node_from_anchor(layout, m, j1, saved_from_j1, d, r1)?;
    Ok((r_after, roundtrip_err))
}

pub(super) fn detect_sectional_curvature<L: RiemannianLayout>(
    layout: &mut L,
    m: usize,
    n: usize,
    d: usize,
    min_sep: f64,
    log_buf: &mut [f64],
) -> CoreResult<f64> {
    if d < 2 || n < 2 {
        return Ok(0.0);
    }
    // 1. Try immutable non-collinear geodesic triangle probe across all vertices first.
    let mut vec1 = vec![0.0_f64; d];
    let mut chosen_j1 = None;
    let mut r1 = 0.0_f64;
    for j in 0..n {
        if j == m {
            continue;
        }
        layout.log_map_into(m, j, log_buf)?;
        let r = euclid_norm(&log_buf[..d]);
        if r.is_finite() && r > min_sep.max(1e-6) {
            if chosen_j1.is_none() {
                chosen_j1 = Some(j);
                r1 = r;
                vec1.copy_from_slice(&log_buf[..d]);
                continue;
            }
            let j1 = chosen_j1.unwrap();
            let mut dot = 0.0_f64;
            for a in 0..d {
                dot += vec1[a] * log_buf[a];
            }
            let cos_theta = (dot / (r1 * r)).clamp(-1.0, 1.0);
            let sin_sq = (1.0 - cos_theta * cos_theta).max(0.0);
            if sin_sq > 1e-4 {
                let r12 = layout.distance(j1, j);
                if r12.is_finite() && r12 > min_sep.max(1e-6) {
                    let k = infer_kappa_from_triangle(r1, r, r12, cos_theta);
                    if k > 0.0 && is_flat_parallel_transport(layout, m, d, r1)? {
                        return Ok(0.0);
                    }
                    return Ok(k);
                }
            }
        }
    }

    // 2. Collinear / 2-node fallback: probe orthogonally while restoring exact pre-probe m via anchor j1.
    let Some(j1) = chosen_j1 else {
        return Ok(0.0);
    };
    let mut min_axis = 0usize;
    let mut min_abs = vec1[0].abs();
    for (a, &v) in vec1.iter().enumerate().skip(1) {
        let av = v.abs();
        if av < min_abs {
            min_abs = av;
            min_axis = a;
        }
    }
    let mut ortho = vec![0.0_f64; d];
    ortho[min_axis] = 1.0;
    let proj = vec1[min_axis] / (r1 * r1);
    for a in 0..d {
        ortho[a] -= proj * vec1[a];
    }
    let o_norm = euclid_norm(&ortho);
    if !o_norm.is_finite() || o_norm <= 1e-15 {
        return Ok(0.0);
    }
    let s = (0.01 * r1).clamp(1e-5, 0.05);
    let scale = s / o_norm;
    for v in &mut ortho {
        *v *= scale;
    }
    let is_flat = is_flat_parallel_transport(layout, m, d, r1)?;
    let mut saved_from_j1 = vec![0.0_f64; d];
    layout.log_map_into(j1, m, &mut saved_from_j1)?;

    let (mut r_after, err_pos) =
        probe_collinear_step(layout, m, j1, &ortho, &saved_from_j1, d, r1)?;
    if err_pos > 1e-8 * r1.max(1.0) {
        let neg_ortho: Vec<f64> = ortho.iter().map(|&v| -v).collect();
        let (r_after_neg, err_neg) =
            probe_collinear_step(layout, m, j1, &neg_ortho, &saved_from_j1, d, r1)?;
        if err_neg < err_pos {
            r_after = r_after_neg;
        }
    }
    let k = infer_kappa_from_triangle(r1, s, r_after, 0.0);
    if k > 0.0 && is_flat {
        return Ok(0.0);
    }
    Ok(k)
}

/// Solves `h * out = rhs` (`d x d` symmetric dense row-major) via Cholesky factorization
/// $H = L L^T$. Returns `false` if any pivot is `<= diag_tol` or non-finite, ensuring
/// indefinite or negative-definite Hessians fall back cleanly to steepest descent.
pub(super) fn solve_spd_cholesky(
    h: &mut [f64],
    rhs: &[f64],
    out: &mut [f64],
    d: usize,
    diag_tol: f64,
) -> bool {
    for j in 0..d {
        let mut diag_sum = h[j * d + j];
        for k in 0..j {
            let l_jk = h[j * d + k];
            diag_sum -= l_jk * l_jk;
        }
        if !diag_sum.is_finite() || diag_sum <= diag_tol {
            return false;
        }
        let l_jj = diag_sum.sqrt();
        h[j * d + j] = l_jj;
        let inv_diag = 1.0 / l_jj;
        for i in (j + 1)..d {
            let mut sum = h[i * d + j];
            for k in 0..j {
                sum -= h[i * d + k] * h[j * d + k];
            }
            let l_ij = sum * inv_diag;
            if !l_ij.is_finite() {
                return false;
            }
            h[i * d + j] = l_ij;
        }
    }

    // Forward substitution: L y = rhs.
    for i in 0..d {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= h[i * d + k] * out[k];
        }
        let val = sum / h[i * d + i];
        if !val.is_finite() {
            return false;
        }
        out[i] = val;
    }

    // Backward substitution: L^T out = y.
    for i in (0..d).rev() {
        let mut sum = out[i];
        for k in (i + 1)..d {
            sum -= h[k * d + i] * out[k];
        }
        let val = sum / h[i * d + i];
        if !val.is_finite() {
            return false;
        }
        out[i] = val;
    }

    true
}
