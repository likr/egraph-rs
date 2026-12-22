//! Force evaluation kernels and sparse active-entry index for [`UnifiedMetricAnchor`].

use egraph_core::{CoreError, CoreResult, ForceBufferMut, Scalar};

#[path = "metric_anchor_forces_ndim.rs"]
mod ndim;
#[cfg(test)]
#[path = "metric_anchor_forces_tests.rs"]
mod tests;

use super::metric_anchor::UnifiedMetricAnchor;

/// Sparse row-major (pivot-major) active `(node, distance, weight)` entries for fast iteration.
#[derive(Debug, Clone)]
pub(super) struct ActiveAnchorCsr {
    pub(super) ptr: Vec<usize>,
    pub(super) nodes: Vec<u32>,
    pub(super) dists: Vec<f32>,
    pub(super) weights: Vec<f32>,
}

impl ActiveAnchorCsr {
    pub(super) fn from_dense(
        num_nodes: usize,
        pivots: &[u32],
        piv_dists_f32: &[f32],
        weights: &[f32],
        active_cnt: usize,
    ) -> Self {
        let h = pivots.len();
        let mut ptr = Vec::with_capacity(h + 1);
        let mut nodes = Vec::with_capacity(active_cnt);
        let mut dists = Vec::with_capacity(active_cnt);
        let mut active_weights = Vec::with_capacity(active_cnt);
        for (k, &p) in pivots.iter().enumerate() {
            ptr.push(nodes.len());
            let pi = p as usize;
            let row_off = k * num_nodes;
            for v in 0..num_nodes {
                let idx = row_off + v;
                let d = piv_dists_f32[idx];
                let w = weights[idx];
                if v != pi && d > 0.0 && w > 0.0 {
                    nodes.push(v as u32);
                    dists.push(d);
                    active_weights.push(w);
                }
            }
        }
        ptr.push(nodes.len());
        Self {
            ptr,
            nodes,
            dists,
            weights: active_weights,
        }
    }
}

#[inline]
fn dist_2d(dx: f64, dy: f64) -> f64 {
    let r2 = dx * dx + dy * dy;
    if r2.is_finite() {
        r2.sqrt()
    } else {
        dx.hypot(dy)
    }
}

impl UnifiedMetricAnchor {
    /// Computes optimal Self-Softened BSM scale $\alpha^*$ solving
    /// $V(\alpha) = \sum w r \frac{r - \alpha d}{r + \alpha d} = 0$ from 2D SoA slices via
    /// safeguarded Newton-bisection seeded at $\alpha_{\mathrm{LS}}$ without mutating `self`.
    pub(super) fn compute_scale_alpha_2d_opt<S: Scalar>(&self, x: &[S], y: &[S]) -> Option<f64> {
        let n = self.num_nodes;
        if n == 0 || x.len() != n || y.len() != n {
            return None;
        }
        let mut num = 0.0_f64;
        let mut r_sum = 0.0_f64;
        for (k, &p) in self.pivots.iter().enumerate() {
            let pi = p as usize;
            let px = x[pi].to_f64();
            let py = y[pi].to_f64();
            let start = self.active_csr.ptr[k];
            let end = self.active_csr.ptr[k + 1];
            for pos in start..end {
                let i = self.active_csr.nodes[pos] as usize;
                let d = self.active_csr.dists[pos] as f64;
                let w = self.active_csr.weights[pos] as f64;
                let r = dist_2d(x[i].to_f64() - px, y[i].to_f64() - py);
                num += w * d * r;
                r_sum += w * r;
            }
        }
        if !r_sum.is_finite() || r_sum <= 0.0 {
            return Some(1e-4);
        }
        let mut lo = 1e-4_f64;
        let mut hi = 1e4_f64;
        let mut alpha = (num / self.sum_wd2).clamp(lo, hi);
        let tol_v = 1e-11 * r_sum;
        for _ in 0..10 {
            let mut v = 0.0_f64;
            let mut dv = 0.0_f64;
            for (k, &p) in self.pivots.iter().enumerate() {
                let pi = p as usize;
                let px = x[pi].to_f64();
                let py = y[pi].to_f64();
                let start = self.active_csr.ptr[k];
                let end = self.active_csr.ptr[k + 1];
                for pos in start..end {
                    let i = self.active_csr.nodes[pos] as usize;
                    let d = self.active_csr.dists[pos] as f64;
                    let w = self.active_csr.weights[pos] as f64;
                    let r = dist_2d(x[i].to_f64() - px, y[i].to_f64() - py);
                    let ad = alpha * d;
                    let sum_rd = r + ad;
                    if sum_rd > 0.0 {
                        v += w * r * (r - ad) / sum_rd;
                        dv -= w * 2.0 * r * r * d / (sum_rd * sum_rd);
                    }
                }
            }
            if !v.is_finite() || v.abs() <= tol_v {
                break;
            }
            if v > 0.0 {
                lo = lo.max(alpha);
            } else {
                hi = hi.min(alpha);
            }
            let cand = if dv < -1e-30 {
                alpha - v / dv
            } else {
                0.5 * (lo + hi)
            };
            let next = if cand > lo && cand < hi && cand.is_finite() {
                cand
            } else {
                0.5 * (lo + hi)
            };
            if (next - alpha).abs() <= 1e-12 * alpha || (hi - lo) <= 1e-12 * alpha {
                alpha = next;
                break;
            }
            alpha = next;
        }
        alpha.is_finite().then_some(alpha)
    }

    /// Computes optimal least-squares scale $\alpha^* = \frac{\sum w d r}{\sum w d^2}$ from 2D SoA
    /// slices without mutating `self` (falling back to `self.scale_alpha()` on empty/invalid inputs).
    pub fn compute_scale_alpha_2d<S: Scalar>(&self, x: &[S], y: &[S]) -> f64 {
        self.compute_scale_alpha_2d_opt(x, y)
            .unwrap_or(self.scale_alpha)
    }

    /// Updates optimal least-squares scale $\alpha^* = \frac{\sum w d r}{\sum w d^2}$ from 2D SoA slices.
    pub fn update_scale_alpha_2d<S: Scalar>(&mut self, x: &[S], y: &[S]) {
        if let Some(alpha) = self.compute_scale_alpha_2d_opt(x, y) {
            self.scale_alpha = alpha;
        }
    }

    /// Accumulates zero-mean-centered scale-aligned Self-Softened BSM anchor forces into
    /// row-major `met` (`len == 2 * num_nodes`), including $O(h^2)$ pivot-to-pivot skeleton forces,
    /// using `self.scale_alpha()`.
    pub fn accumulate_forces_2d<S: Scalar>(&self, x: &[S], y: &[S], met: &mut [f64]) {
        self.accumulate_forces_2d_with_alpha(x, y, met, self.scale_alpha);
    }

    /// Accumulates zero-mean-centered scale-aligned Self-Softened BSM anchor forces into
    /// row-major `met` (`len == 2 * num_nodes`) with an explicit scale `alpha`.
    pub fn accumulate_forces_2d_with_alpha<S: Scalar>(
        &self,
        x: &[S],
        y: &[S],
        met: &mut [f64],
        alpha: f64,
    ) {
        let n = self.num_nodes;
        if n == 0 || x.len() != n || y.len() != n || met.len() != n * 2 {
            return;
        }
        let _ = self.accumulate_forces_2d_buffer_with_alpha(
            x,
            y,
            ForceBufferMut::Interleaved {
                values: met,
                num_nodes: n,
                dims: 2,
            },
            alpha,
        );
    }

    /// Accumulates zero-mean-centered scale-aligned Self-Softened BSM anchor forces into
    /// a native 2D [`ForceBufferMut`] (`Soa2d` or `Interleaved`) using `self.scale_alpha()`.
    #[allow(dead_code)]
    pub(super) fn accumulate_forces_2d_buffer<S: Scalar>(
        &self,
        x: &[S],
        y: &[S],
        met: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        self.accumulate_forces_2d_buffer_with_alpha(x, y, met, self.scale_alpha)
    }

    /// Accumulates zero-mean-centered scale-aligned Self-Softened BSM anchor forces into
    /// a native 2D [`ForceBufferMut`] (`Soa2d` or `Interleaved`) with an explicit scale `alpha`.
    pub(super) fn accumulate_forces_2d_buffer_with_alpha<S: Scalar>(
        &self,
        x: &[S],
        y: &[S],
        mut met: ForceBufferMut<'_>,
        alpha: f64,
    ) -> CoreResult<()> {
        let n = self.num_nodes;
        met.validate_shape(n, 2, "UnifiedMetricAnchor::accumulate_forces_2d")?;
        if n == 0 || x.len() != n || y.len() != n {
            met.zero_fill();
            return Ok(());
        }
        met.zero_fill();
        let add_force = |buf: &mut ForceBufferMut<'_>, idx: usize, fx: f64, fy: f64| match buf {
            ForceBufferMut::Soa2d { x: mx, y: my } => {
                mx[idx] += fx;
                my[idx] += fy;
            }
            ForceBufferMut::Interleaved { values, .. } => {
                values[2 * idx] += fx;
                values[2 * idx + 1] += fy;
            }
            _ => {}
        };
        for (k, &p) in self.pivots.iter().enumerate() {
            let pi = p as usize;
            let px = x[pi].to_f64();
            let py = y[pi].to_f64();
            let start = self.active_csr.ptr[k];
            let end = self.active_csr.ptr[k + 1];
            for pos in start..end {
                let i = self.active_csr.nodes[pos] as usize;
                let d_raw = self.active_csr.dists[pos] as f64;
                let w = self.active_csr.weights[pos] as f64;
                let dx = x[i].to_f64() - px;
                let dy = y[i].to_f64() - py;
                let r = dist_2d(dx, dy);
                if r <= 1e-12 {
                    continue;
                }
                let d = (alpha * d_raw).max(self.soft_eps);
                let coeff = w * (r - d) / (r * (r + d));
                let fx = coeff * dx;
                let fy = coeff * dy;
                if fx.is_finite() && fy.is_finite() {
                    add_force(&mut met, i, fx, fy);
                }
            }
        }
        let nf = n as f64;
        match met {
            ForceBufferMut::Soa2d {
                x: mx_buf,
                y: my_buf,
            } => {
                let mx = mx_buf.iter().sum::<f64>() / nf;
                let my = my_buf.iter().sum::<f64>() / nf;
                for v in mx_buf.iter_mut() {
                    *v -= mx;
                }
                for v in my_buf.iter_mut() {
                    *v -= my;
                }
            }
            ForceBufferMut::Interleaved { values, .. } => {
                let mut mx = 0.0_f64;
                let mut my = 0.0_f64;
                for i in 0..n {
                    mx += values[2 * i];
                    my += values[2 * i + 1];
                }
                mx /= nf;
                my /= nf;
                for i in 0..n {
                    values[2 * i] -= mx;
                    values[2 * i + 1] -= my;
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "UnifiedMetricAnchor 2D requires Soa2d or Interleaved ForceBufferMut",
                ));
            }
        }
        Ok(())
    }
}
