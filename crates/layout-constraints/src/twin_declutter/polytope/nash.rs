const DCA_MAX_SWEEPS: usize = 128;

#[inline]
fn solve_dual_1d(rb_u: f64, rb_v: f64, su0: f64, sv0: f64, a: f64, b: f64, dt: f64) -> f64 {
    let l_thr_u = ((1.0 / rb_u - su0) / a).max(0.0);
    let l_thr_v = ((1.0 / rb_v - sv0) / b).max(0.0);
    let l_hi = l_thr_u.max(l_thr_v);
    let ru_hi = rb_u.min(1.0 / (su0 + a * l_hi));
    let rv_hi = rb_v.min(1.0 / (sv0 + b * l_hi));
    if a * ru_hi + b * rv_hi > dt {
        let mu1 = su0 / a + l_hi;
        let nu1 = sv0 / b + l_hi;
        let sum = mu1 + nu1;
        let prod = mu1 * nu1;
        let half_b = 0.5 * (dt * sum - 2.0);
        let c_term = dt * prod - sum;
        let disc = (half_b * half_b - dt * c_term).max(0.0).sqrt();
        let delta = if half_b > 0.0 {
            -c_term / (half_b + disc)
        } else {
            (-half_b + disc) / dt
        };
        l_hi + delta.max(0.0)
    } else if l_thr_u < l_thr_v {
        let rem = (dt - b * rb_v).max(1e-300);
        (1.0 / rem - su0 / a).clamp(l_thr_u, l_thr_v)
    } else {
        let rem = (dt - a * rb_u).max(1e-300);
        (1.0 / rem - sv0 / b).clamp(l_thr_v, l_thr_u)
    }
}

/// Solves $\max_{\rho \in \mathcal{P}} \sum_i \ln \rho_i$ over the anti-monotone asymmetric
/// radius polytope using closed-form dual coordinate ascent + synchronous feasibility trim.
pub(super) fn solve_nash_polytope(
    rho_bar: &mut [f64],
    kappas: &[f64],
    betas: &[f64],
    edges: &[(u32, u32, f64)],
    r_cap: f64,
    rho_out: &mut [f64],
) {
    let mc = rho_bar.len();
    let max_rb = rho_bar.iter().copied().fold(0.0_f64, f64::max).max(r_cap);
    if max_rb <= 0.0 {
        rho_out.fill(0.0);
        return;
    }
    let scale = max_rb;
    let inv_scale = 1.0 / scale;
    let mut rb_norm: Vec<f64> = rho_bar.iter().map(|&r| (r * inv_scale).max(0.0)).collect();

    let mut constraints: Vec<(usize, usize, f64, f64, f64)> = Vec::with_capacity(edges.len() * 2);
    for &(u_u32, v_u32, dt) in edges {
        let u = u_u32 as usize;
        let v = v_u32 as usize;
        let dt_norm = dt * inv_scale;
        if dt_norm <= 0.0 {
            rb_norm[u] = 0.0;
            rb_norm[v] = 0.0;
            continue;
        }
        for (a, b) in [(kappas[u], betas[v]), (betas[u], kappas[v])] {
            if rb_norm[u] <= 0.0 {
                rb_norm[v] = rb_norm[v].min(dt_norm / b);
            } else if rb_norm[v] <= 0.0 {
                rb_norm[u] = rb_norm[u].min(dt_norm / a);
            } else if a * rb_norm[u] + b * rb_norm[v] > dt_norm {
                constraints.push((u, v, a, b, dt_norm));
            }
        }
    }

    if constraints.is_empty() {
        for i in 0..mc {
            rho_out[i] = (rb_norm[i] * scale).min(rho_bar[i]);
        }
        return;
    }

    let mut lambda = vec![0.0_f64; constraints.len()];
    let mut s = vec![0.0_f64; mc];
    let mut rho_prev = rb_norm.clone();
    let mut rho_cur = rb_norm.clone();

    for _ in 0..DCA_MAX_SWEEPS {
        for (c_idx, &(u, v, a, b, dt_norm)) in constraints.iter().enumerate() {
            if rb_norm[u] <= 0.0 || rb_norm[v] <= 0.0 {
                continue;
            }
            let lam_old = lambda[c_idx];
            let su0 = (s[u] - a * lam_old).max(0.0);
            let sv0 = (s[v] - b * lam_old).max(0.0);
            let ru0 = if su0 > 0.0 {
                rb_norm[u].min(1.0 / su0)
            } else {
                rb_norm[u]
            };
            let rv0 = if sv0 > 0.0 {
                rb_norm[v].min(1.0 / sv0)
            } else {
                rb_norm[v]
            };
            let lam_new = if a * ru0 + b * rv0 <= dt_norm {
                0.0
            } else {
                solve_dual_1d(rb_norm[u], rb_norm[v], su0, sv0, a, b, dt_norm)
            };
            lambda[c_idx] = lam_new;
            s[u] = su0 + a * lam_new;
            s[v] = sv0 + b * lam_new;
        }

        // Refresh dual gradients from lambda to prevent subtraction drift, then check primal step.
        s.fill(0.0);
        for (c_idx, &(u, v, a, b, _)) in constraints.iter().enumerate() {
            let l = lambda[c_idx];
            s[u] += a * l;
            s[v] += b * l;
        }
        let mut max_rho_delta = 0.0_f64;
        for i in 0..mc {
            let next = if rb_norm[i] <= 0.0 {
                0.0
            } else if s[i] > 0.0 {
                rb_norm[i].min(1.0 / s[i])
            } else {
                rb_norm[i]
            };
            max_rho_delta = max_rho_delta.max((next - rho_prev[i]).abs());
            rho_cur[i] = next;
        }
        rho_prev.copy_from_slice(&rho_cur);
        if max_rho_delta <= 1e-13 {
            break;
        }
    }

    // Synchronous primal feasibility trim ensuring strict kNN_intrusion == 0 across all pairs.
    let mut trim = vec![1.0_f64; mc];
    for &(u, v, a, b, dt_norm) in &constraints {
        let lhs = a * rho_cur[u] + b * rho_cur[v];
        if lhs > dt_norm && lhs > 0.0 {
            let factor = ((dt_norm / lhs) * (1.0 - 1e-15)).clamp(0.0, 1.0);
            trim[u] = trim[u].min(factor);
            trim[v] = trim[v].min(factor);
        }
    }
    for i in 0..mc {
        rho_out[i] = (rho_cur[i] * trim[i] * scale).min(rho_bar[i]).max(0.0);
    }
}
