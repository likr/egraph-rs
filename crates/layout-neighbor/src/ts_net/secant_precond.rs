//! Secant attractive-Laplacian preconditioning, Bochner diagonal majorizer,
//! cluster-safe spectral damping, bounded-spectrum Chebyshev / Jacobi-PCG solvers,
//! and velocity-gradient Adaptive-Restart Nesterov (`CSafe-BCheb-ARN` / `CSafe-PCG-ARN`).
//!
//! Strictly single-threaded pure Rust with deterministic fixed-chunk reductions.

use egraph_core::{CoreError, CoreResult};

use super::scale_polish::scale_normalized_attr_factor;

/// Default preconditioned ARN step scale (`0.65`).
pub const DEFAULT_ARN_STEP_SCALE: f64 = 0.65;
/// Default maximum Nesterov extrapolation factor (`0.85`).
pub const DEFAULT_ARN_BETA_MAX: f64 = 0.85;
/// Default smooth trust-region radius as a fraction of layout RMS (`0.25`).
pub const DEFAULT_ARN_TRUST_RMS_FRAC: f64 = 0.25;
/// Default minimum smooth trust-region radius (`1.0`).
pub const DEFAULT_ARN_TRUST_MIN: f64 = 1.0;
/// Default uniform-mesh damping coefficient $c_{\mathrm{mesh}}$ (`1.0`).
pub const DEFAULT_CSAFE_C_MESH: f64 = 1.0;
/// Default dense-cluster Bochner excess damping coefficient $c_{\mathrm{clust}}$ (`2.0`).
pub const DEFAULT_CSAFE_C_CLUST: f64 = 2.0;

const DET_SUM_CHUNK: usize = 64;

#[inline]
pub(super) fn det_sum_slice_f64_seq(vals: &[f64]) -> f64 {
    let mut total = 0.0_f64;
    for chunk in vals.chunks(DET_SUM_CHUNK) {
        let mut acc = 0.0_f64;
        for &v in chunk {
            acc += v;
        }
        total += acc;
    }
    total
}

#[inline]
pub(super) fn det_sum_indexed_f64_seq<F: Fn(usize) -> f64>(len: usize, f: F) -> f64 {
    let mut total = 0.0_f64;
    let mut start = 0usize;
    while start < len {
        let end = (start + DET_SUM_CHUNK).min(len);
        let mut acc = 0.0_f64;
        for i in start..end {
            acc += f(i);
        }
        total += acc;
        start = end;
    }
    total
}

/// Opt-in optimization acceleration policy for [`TsNetSolver`](super::TsNetSolver).
///
/// Defaults to [`Self::LegacyJacobs`], preserving exact legacy heavy-ball momentum and
/// optional Jacobi preconditioning.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum FieldAccelPolicy {
    /// Legacy heavy-ball momentum with optional Jacobi preconditioning.
    #[default]
    LegacyJacobs,
    /// Cluster-Safe Bounded-Spectrum 3-Term Chebyshev + Velocity-Gradient Adaptive-Restart
    /// Nesterov (`CSafe-BCheb-ARN`). Uses zero global inner-product reductions inside the
    /// preconditioner and guarantees $0 < \lambda(P_k^{\mathrm{norm}} A) \le 1.0$.
    CSafeBChebArn {
        /// Number of Chebyshev matrix-vector iterations (`>= 1`, recommended `5`).
        k_cheb: usize,
        /// Lower normalized-spectrum endpoint $\lambda_0 \in (0, 1)$ (recommended `0.04`).
        lambda0: f64,
        /// Whether to apply 1D Parseval virial scale initialization prior to step `0`.
        virial_init: bool,
    },
    /// Cluster-Safe Jacobi-PCG + Velocity-Gradient Adaptive-Restart Nesterov (`CSafe-PCG-ARN`).
    CSafePcgArn {
        /// Number of Jacobi-PCG iterations (`>= 1`, recommended `5`).
        k_cg: usize,
        /// Whether to apply 1D Parseval virial scale initialization prior to step `0`.
        virial_init: bool,
    },
}

impl FieldAccelPolicy {
    /// Canonical `CSafe-BCheb5-ARN` preset (`k_cheb = 5, lambda0 = 0.04`).
    #[inline]
    pub const fn csafe_bcheb5_arn(virial_init: bool) -> Self {
        Self::CSafeBChebArn {
            k_cheb: 5,
            lambda0: 0.04,
            virial_init,
        }
    }

    /// Canonical `CSafe-PCG5-ARN` preset (`k_cg = 5`).
    #[inline]
    pub const fn csafe_pcg5_arn(virial_init: bool) -> Self {
        Self::CSafePcgArn {
            k_cg: 5,
            virial_init,
        }
    }

    /// Returns `true` when this policy activates preconditioned Adaptive-Restart Nesterov.
    #[inline]
    pub const fn is_preconditioned_arn(&self) -> bool {
        !matches!(self, Self::LegacyJacobs)
    }

    /// Returns `true` when 1D Parseval virial scale initialization is requested before step `0`.
    #[inline]
    pub const fn uses_virial_init(&self) -> bool {
        match *self {
            Self::LegacyJacobs => false,
            Self::CSafeBChebArn { virial_init, .. } | Self::CSafePcgArn { virial_init, .. } => {
                virial_init
            }
        }
    }

    /// Validates all policy parameters fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        match *self {
            Self::LegacyJacobs => Ok(()),
            Self::CSafeBChebArn {
                k_cheb, lambda0, ..
            } => {
                if k_cheb == 0 {
                    return Err(CoreError::invalid_input(
                        "FieldAccelPolicy::CSafeBChebArn requires k_cheb >= 1",
                    ));
                }
                if !lambda0.is_finite() || lambda0 <= 0.0 || lambda0 >= 1.0 {
                    return Err(CoreError::invalid_input(format!(
                        "FieldAccelPolicy::CSafeBChebArn requires finite lambda0 in (0, 1), got {lambda0}"
                    )));
                }
                Ok(())
            }
            Self::CSafePcgArn { k_cg, .. } => {
                if k_cg == 0 {
                    return Err(CoreError::invalid_input(
                        "FieldAccelPolicy::CSafePcgArn requires k_cg >= 1",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Computes the exact Bochner 2x-tightened diagonal majorizer
/// $D_R^{\mathrm{Bochner}}(X) = \operatorname{diag}(4(\phi_{1,i} + 1) / Z)$ for $\ln Z(X)$.
pub fn compute_bochner_diagonal_majorizer(phi_1: &[f64], total_z: f64, out_diag: &mut [f64]) {
    let inv_z = 1.0 / total_z.max(1e-12);
    for (dst, &p1) in out_diag.iter_mut().zip(phi_1.iter()) {
        *dst = 4.0 * (p1 + 1.0) * inv_z;
    }
}

/// Computes unified mesh and cluster-safe optimal spectral damping:
///
/// $$\mu_i^*(X) = \frac{c_{\mathrm{mesh}}}{N R_{\mathrm{rms}}^2}
///   + c_{\mathrm{clust}} \frac{(\phi_{1,i}(X) - Z(X)/N)_+}{Z(X)}
///   + 10^{-3} \overline{d}_A.$$
///
/// Passing an empty `phi_1` slice disables the per-vertex excess term while retaining positive
/// mesh and mean-diagonal regularization.
#[allow(clippy::too_many_arguments)]
pub fn compute_cluster_safe_damping(
    x: &[f64],
    y: &[f64],
    diag_lap: &[f64],
    phi_1: &[f64],
    total_z: f64,
    c_mesh: f64,
    c_clust: f64,
    out_damp: &mut [f64],
) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let nf = n as f64;
    let sum_r2 = det_sum_indexed_f64_seq(n, |i| x[i] * x[i] + y[i] * y[i]);
    let r_rms_sq = (sum_r2 / nf).max(1e-4);
    let mean_d = (det_sum_slice_f64_seq(&diag_lap[..n]) / nf).max(1e-12);
    let z_safe = total_z.max(1e-12);
    let inv_z = 1.0 / z_safe;
    let phi_bar = z_safe / nf;
    let base = c_mesh / (nf * r_rms_sq) + 1e-3 * mean_d;
    let has_phi1 = phi_1.len() == n;
    for (i, dst) in out_damp.iter_mut().enumerate().take(n) {
        let excess = if has_phi1 {
            c_clust * (phi_1[i] - phi_bar).max(0.0) * inv_z
        } else {
            0.0
        };
        *dst = base + excess;
    }
}

/// Computes the exact upper-spectrum normalization factor $(1 + 1 / T_k(\sigma))^{-1}$
/// guaranteeing $0 < \lambda(P_k^{\mathrm{norm}}(A) A) \le 1.0$ for all $\lambda(D^{-1} A) \in (0, 2]$.
#[inline]
pub fn bounded_chebyshev_norm_factor(k_cheb: usize, lambda0: f64) -> f64 {
    if k_cheb == 0 {
        return 1.0;
    }
    let l_lo = lambda0.clamp(1e-3, 0.5);
    let d_c = 0.5 * (2.0 + l_lo);
    let c_c = 0.5 * (2.0 - l_lo);
    let sigma = d_c / c_c;
    let mut t_prev = 1.0_f64;
    let mut t_curr = sigma;
    for _ in 1..k_cheb {
        let t_next = 2.0 * sigma * t_curr - t_prev;
        t_prev = t_curr;
        t_curr = t_next;
    }
    1.0 / (1.0 + 1.0 / t_curr.max(1.0))
}

/// Evaluates attraction and assembles the undirected-edge secant Laplacian
/// $L_A^+(X) = \sum_{\{i,j\}} 4 \alpha_e P_{ij} q_{ij}(b) (e_i - e_j)(e_i - e_j)^\top$
/// in a single CSR sweep over `probs`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_secant_laplacian_2d(
    probs: &egraph_neighborhood::SparseProbabilities,
    x: &[f64],
    y: &[f64],
    exag: f64,
    attr_b: f64,
    attr_x: &mut [f64],
    attr_y: &mut [f64],
    edge_w_lap: &mut [f64],
    diag_lap: &mut [f64],
) {
    let n = probs.num_nodes();
    let indptr = probs.indptr();
    let indices = probs.indices();
    let values = probs.values();
    let lw_factor = (2.0 * attr_b - 1.0).max(1.0) * 4.0;
    for i in 0..n {
        let xi = x[i];
        let yi = y[i];
        let start = indptr[i] as usize;
        let end = indptr[i + 1] as usize;
        let mut ax = 0.0_f64;
        let mut ay = 0.0_f64;
        let mut d_acc = 0.0_f64;
        for pos in start..end {
            let j = indices[pos] as usize;
            if j == i {
                edge_w_lap[pos] = 0.0;
                continue;
            }
            let dx = xi - x[j];
            let dy = yi - y[j];
            let r2 = dx * dx + dy * dy;
            let q = scale_normalized_attr_factor(r2, attr_b);
            let mult = values[pos] * exag * q;
            ax += mult * dx;
            ay += mult * dy;
            let lw = lw_factor * mult;
            edge_w_lap[pos] = lw;
            d_acc += lw;
        }
        attr_x[i] = ax;
        attr_y[i] = ay;
        diag_lap[i] = d_acc;
    }
}

/// Tight isotropic edge-Laplacian multiplier `(2b - 1).max(1) * 4` majorizing generalized
/// scale-normalized attraction $\phi_b(r) = \frac{1}{2b}\ln(1 + r^{2b})$ for all $b \ge 1$.
#[allow(dead_code)]
#[inline]
pub fn tight_secant_lw_multiplier(attr_b: f64) -> f64 {
    (2.0 * attr_b - 1.0).max(1.0) * 4.0
}

/// Practical $O(|E|)$ momentum-direction metric-drift surrogate restart condition:
/// returns `true` when $\|v_k\|_{P_k^{-1}}^2 > (1 + 1/t_{k-1}) \|v_k\|_{P_{k-1}^{-1}}^2$.
#[allow(dead_code)]
#[inline]
pub fn arn_metric_drift_surrogate_exceeded(
    v_norm_sq_pk_inv: f64,
    v_norm_sq_pk_prev_inv: f64,
    t_prev: f64,
) -> bool {
    if !v_norm_sq_pk_inv.is_finite()
        || !v_norm_sq_pk_prev_inv.is_finite()
        || !t_prev.is_finite()
        || t_prev <= 0.0
        || v_norm_sq_pk_prev_inv <= 0.0
    {
        return false;
    }
    v_norm_sq_pk_inv > (1.0 + 1.0 / t_prev) * v_norm_sq_pk_prev_inv
}

/// Applies the smooth centered trust-region step from lookahead iterate `(xn, yn)` along
/// preconditioned direction `(dx_p, dy_p)` with deterministic fixed-chunk centering.
#[allow(clippy::too_many_arguments)]
pub fn apply_arn_trust_region_step_2d(
    xn: &[f64],
    yn: &[f64],
    dx_p: &[f64],
    dy_p: &[f64],
    step_scale: f64,
    trust_rms_frac: f64,
    trust_min: f64,
    step_x_buf: &mut [f64],
    step_y_buf: &mut [f64],
    out_x_new: &mut [f64],
    out_y_new: &mut [f64],
) {
    let n = xn.len();
    if n == 0 {
        return;
    }
    let nf = n as f64;
    let mdx = det_sum_slice_f64_seq(&dx_p[..n]) / nf;
    let mdy = det_sum_slice_f64_seq(&dy_p[..n]) / nf;
    let r_rms = (det_sum_indexed_f64_seq(n, |i| xn[i] * xn[i] + yn[i] * yn[i]) / nf)
        .sqrt()
        .max(0.5);
    let r_max = (trust_rms_frac * r_rms).max(trust_min);
    let inv_rmax_sq = 1.0 / (r_max * r_max);
    for i in 0..n {
        let raw_x = -step_scale * (dx_p[i] - mdx);
        let raw_y = -step_scale * (dy_p[i] - mdy);
        let n2 = raw_x * raw_x + raw_y * raw_y;
        let sc = 1.0 / (1.0 + n2 * inv_rmax_sq).sqrt();
        step_x_buf[i] = if raw_x.is_finite() { raw_x * sc } else { 0.0 };
        step_y_buf[i] = if raw_y.is_finite() { raw_y * sc } else { 0.0 };
    }
    let mux = det_sum_slice_f64_seq(&step_x_buf[..n]) / nf;
    let muy = det_sum_slice_f64_seq(&step_y_buf[..n]) / nf;
    for i in 0..n {
        let nx = xn[i] + (step_x_buf[i] - mux);
        let ny = yn[i] + (step_y_buf[i] - muy);
        out_x_new[i] = if nx.is_finite() { nx } else { xn[i] };
        out_y_new[i] = if ny.is_finite() { ny } else { yn[i] };
    }
    let mx = det_sum_slice_f64_seq(&out_x_new[..n]) / nf;
    let my = det_sum_slice_f64_seq(&out_y_new[..n]) / nf;
    for i in 0..n {
        out_x_new[i] -= mx;
        out_y_new[i] -= my;
    }
}

#[cfg(test)]
mod tests {
    use egraph_neighborhood::SparseProbabilities;

    use super::*;

    #[test]
    fn t14_tight_majorizer_metric_drift_restart_and_nonconvex_cauchy_guard() {
        // T14.1: For generalized phi_b(r) = (1/(2b))*ln(1+r^(2b)), sup lambda_parallel / q_b = 2b - 1.
        let probs =
            SparseProbabilities::from_csr(2, vec![0, 1, 2], vec![1, 0], vec![0.5, 0.5]).unwrap();
        let x = [0.0, 1e-4];
        let y = [0.0, 0.0];
        let (mut ax, mut ay, mut ew, mut diag) =
            (vec![0.0; 2], vec![0.0; 2], vec![0.0; 2], vec![0.0; 2]);
        for b in [1.0_f64, 1.25, 1.5, 2.0, 3.0] {
            assemble_secant_laplacian_2d(
                &probs, &x, &y, 1.0, b, &mut ax, &mut ay, &mut ew, &mut diag,
            );
            let r2 = 1e-8_f64;
            let q = scale_normalized_attr_factor(r2, b);
            let expected_lw = (2.0 * b - 1.0).max(1.0) * 4.0 * 0.5 * q;
            assert!((ew[0] - expected_lw).abs() <= 1e-14 * expected_lw.max(1.0));
            // True radial Hessian of phi_b along edge (0,1) is 2 * [(2b-1 - r^(2b))/(1+r^(2b))] * 0.5 * q,
            // and 2-node edge Laplacian contribution on (u - v) has eigenvalue 2 * lw = 8*(2b-1)*0.5*q >= 4 * lam_par.
            let lam_par = 0.5 * q * ((2.0 * b - 1.0) - r2.powf(b)) / (1.0 + r2.powf(b));
            assert!(ew[0] >= 2.0 * lam_par);
        }

        // T14.2: Critical condition drift threshold 1 + 1/t_{k-1} vs (t_k/t_{k-1})^2.
        let mut t = 1.0_f64;
        for _ in 0..8 {
            t = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
        }
        assert!(arn_metric_drift_surrogate_exceeded(
            1.0 + 1.0 / t + 1e-3,
            1.0,
            t
        ));
        assert!(!arn_metric_drift_surrogate_exceeded(1.0 + 0.5 / t, 1.0, t));

        // T14.3: Non-convex Cauchy region (r > 1) extrapolation ascent counterexample where
        // <g(y), v> < 0 (Euclidean restart silent) yet F(y) > F(x).
        let f_ex = |z: f64| 2.0 * (1.0 + z * z).ln() - 0.22 * z;
        let g_ex = |z: f64| 4.0 * z / (1.0 + z * z) - 0.22;
        let (x_k, y_k, v_k) = (2.0_f64, 20.0_f64, 18.0_f64);
        assert!(g_ex(y_k) * v_k < 0.0, "Euclidean restart stays silent");
        assert!(
            f_ex(y_k) > f_ex(x_k),
            "non-convex Cauchy extrapolation increases F"
        );
    }
}
