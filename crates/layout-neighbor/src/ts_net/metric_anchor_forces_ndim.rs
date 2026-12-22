//! 3D and general Riemannian force/scale methods for [`UnifiedMetricAnchor`].

use egraph_core::{CoreResult, RiemannianLayout, Scalar};

use super::super::metric_anchor::UnifiedMetricAnchor;

impl UnifiedMetricAnchor {
    /// Computes optimal Self-Softened BSM scale $\alpha^*$ from 3D SoA slices without mutating `self`.
    pub(in super::super) fn compute_scale_alpha_3d_opt<S: Scalar>(
        &self,
        x: &[S],
        y: &[S],
        z: &[S],
    ) -> Option<f64> {
        let n = self.num_nodes;
        if n == 0 || x.len() != n || y.len() != n || z.len() != n {
            return None;
        }
        let mut num = 0.0_f64;
        let mut r_sum = 0.0_f64;
        for (k, &p) in self.pivots.iter().enumerate() {
            let pi = p as usize;
            let px = x[pi].to_f64();
            let py = y[pi].to_f64();
            let pz = z[pi].to_f64();
            let start = self.active_csr.ptr[k];
            let end = self.active_csr.ptr[k + 1];
            for pos in start..end {
                let i = self.active_csr.nodes[pos] as usize;
                let d = self.active_csr.dists[pos] as f64;
                let w = self.active_csr.weights[pos] as f64;
                let dx = x[i].to_f64() - px;
                let dy = y[i].to_f64() - py;
                let dz = z[i].to_f64() - pz;
                let r = (dx * dx + dy * dy + dz * dz).sqrt();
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
                let pz = z[pi].to_f64();
                let start = self.active_csr.ptr[k];
                let end = self.active_csr.ptr[k + 1];
                for pos in start..end {
                    let i = self.active_csr.nodes[pos] as usize;
                    let d = self.active_csr.dists[pos] as f64;
                    let w = self.active_csr.weights[pos] as f64;
                    let dx = x[i].to_f64() - px;
                    let dy = y[i].to_f64() - py;
                    let dz = z[i].to_f64() - pz;
                    let r = (dx * dx + dy * dy + dz * dz).sqrt();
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

    /// Computes optimal least-squares scale $\alpha^*$ from 3D SoA slices without mutating `self`.
    #[allow(dead_code)]
    pub(in super::super) fn compute_scale_alpha_3d<S: Scalar>(
        &self,
        x: &[S],
        y: &[S],
        z: &[S],
    ) -> f64 {
        self.compute_scale_alpha_3d_opt(x, y, z)
            .unwrap_or(self.scale_alpha)
    }

    /// Updates optimal least-squares scale $\alpha^*$ from 3D SoA slices.
    #[allow(dead_code)]
    pub(in super::super) fn update_scale_alpha_3d<S: Scalar>(&mut self, x: &[S], y: &[S], z: &[S]) {
        if let Some(alpha) = self.compute_scale_alpha_3d_opt(x, y, z) {
            self.scale_alpha = alpha;
        }
    }

    /// Accumulates zero-mean-centered 3D Self-Softened BSM anchor forces into row-major `met` (`3*n`)
    /// using `self.scale_alpha()`.
    #[allow(dead_code)]
    pub(in super::super) fn accumulate_forces_3d<S: Scalar>(
        &self,
        x: &[S],
        y: &[S],
        z: &[S],
        met: &mut [f64],
    ) {
        self.accumulate_forces_3d_with_alpha(x, y, z, met, self.scale_alpha);
    }

    /// Accumulates zero-mean-centered 3D Self-Softened BSM anchor forces into row-major `met` (`3*n`)
    /// with an explicit scale `alpha`.
    pub(in super::super) fn accumulate_forces_3d_with_alpha<S: Scalar>(
        &self,
        x: &[S],
        y: &[S],
        z: &[S],
        met: &mut [f64],
        alpha: f64,
    ) {
        let n = self.num_nodes;
        if n == 0 || x.len() != n || y.len() != n || z.len() != n || met.len() != n * 3 {
            return;
        }
        met.fill(0.0);
        for (k, &p) in self.pivots.iter().enumerate() {
            let pi = p as usize;
            let px = x[pi].to_f64();
            let py = y[pi].to_f64();
            let pz = z[pi].to_f64();
            let start = self.active_csr.ptr[k];
            let end = self.active_csr.ptr[k + 1];
            for pos in start..end {
                let i = self.active_csr.nodes[pos] as usize;
                let d_raw = self.active_csr.dists[pos] as f64;
                let w = self.active_csr.weights[pos] as f64;
                let dx = x[i].to_f64() - px;
                let dy = y[i].to_f64() - py;
                let dz = z[i].to_f64() - pz;
                let r = (dx * dx + dy * dy + dz * dz).sqrt();
                if r <= 1e-12 {
                    continue;
                }
                let d = (alpha * d_raw).max(self.soft_eps);
                let coeff = w * (r - d) / (r * (r + d));
                let fx = coeff * dx;
                let fy = coeff * dy;
                let fz = coeff * dz;
                if fx.is_finite() && fy.is_finite() && fz.is_finite() {
                    met[3 * i] += fx;
                    met[3 * i + 1] += fy;
                    met[3 * i + 2] += fz;
                }
            }
        }
        let nf = n as f64;
        let mut mx = 0.0_f64;
        let mut my = 0.0_f64;
        let mut mz = 0.0_f64;
        for i in 0..n {
            mx += met[3 * i];
            my += met[3 * i + 1];
            mz += met[3 * i + 2];
        }
        mx /= nf;
        my /= nf;
        mz /= nf;
        for i in 0..n {
            met[3 * i] -= mx;
            met[3 * i + 1] -= my;
            met[3 * i + 2] -= mz;
        }
    }

    /// Computes optimal Self-Softened BSM scale $\alpha^*$ from any [`RiemannianLayout`] without mutating `self`.
    pub(in super::super) fn compute_scale_alpha_riemannian_opt<L: RiemannianLayout + ?Sized>(
        &self,
        layout: &L,
    ) -> Option<f64> {
        let n = self.num_nodes;
        if n == 0 || layout.len() != n {
            return None;
        }
        let mut num = 0.0_f64;
        let mut r_sum = 0.0_f64;
        for (k, &p) in self.pivots.iter().enumerate() {
            let pi = p as usize;
            let start = self.active_csr.ptr[k];
            let end = self.active_csr.ptr[k + 1];
            for pos in start..end {
                let i = self.active_csr.nodes[pos] as usize;
                let d = self.active_csr.dists[pos] as f64;
                let w = self.active_csr.weights[pos] as f64;
                let r = layout.distance(i, pi);
                if r.is_finite() {
                    num += w * d * r;
                    r_sum += w * r;
                }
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
                let start = self.active_csr.ptr[k];
                let end = self.active_csr.ptr[k + 1];
                for pos in start..end {
                    let i = self.active_csr.nodes[pos] as usize;
                    let d = self.active_csr.dists[pos] as f64;
                    let w = self.active_csr.weights[pos] as f64;
                    let r = layout.distance(i, pi);
                    if !r.is_finite() {
                        continue;
                    }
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

    /// Computes optimal least-squares scale $\alpha^*$ from any [`RiemannianLayout`] without mutating `self`.
    #[allow(dead_code)]
    pub(in super::super) fn compute_scale_alpha_riemannian<L: RiemannianLayout + ?Sized>(
        &self,
        layout: &L,
    ) -> f64 {
        self.compute_scale_alpha_riemannian_opt(layout)
            .unwrap_or(self.scale_alpha)
    }

    /// Updates optimal least-squares scale $\alpha^*$ from any [`RiemannianLayout`].
    #[allow(dead_code)]
    pub(in super::super) fn update_scale_alpha_riemannian<L: RiemannianLayout + ?Sized>(
        &mut self,
        layout: &L,
    ) {
        if let Some(alpha) = self.compute_scale_alpha_riemannian_opt(layout) {
            self.scale_alpha = alpha;
        }
    }

    /// Accumulates Riemannian tangent-space Self-Softened BSM anchor forces into row-major `met`
    /// (`len == num_nodes * dims`) using `self.scale_alpha()`.
    #[allow(dead_code)]
    pub(in super::super) fn accumulate_forces_riemannian<L: RiemannianLayout + ?Sized>(
        &self,
        layout: &L,
        dims: usize,
        met: &mut [f64],
        log_buf: &mut [f64],
        zero_mean: bool,
    ) -> CoreResult<()> {
        self.accumulate_forces_riemannian_with_alpha(
            layout,
            dims,
            met,
            log_buf,
            zero_mean,
            self.scale_alpha,
        )
    }

    /// Accumulates Riemannian tangent-space Self-Softened BSM anchor forces into row-major `met`
    /// (`len == num_nodes * dims`) with an explicit scale `alpha`.
    pub(in super::super) fn accumulate_forces_riemannian_with_alpha<
        L: RiemannianLayout + ?Sized,
    >(
        &self,
        layout: &L,
        dims: usize,
        met: &mut [f64],
        log_buf: &mut [f64],
        zero_mean: bool,
        alpha: f64,
    ) -> CoreResult<()> {
        let n = self.num_nodes;
        if n == 0 || dims == 0 || layout.len() != n || met.len() != n * dims {
            return Ok(());
        }
        met.fill(0.0);
        for (k, &p) in self.pivots.iter().enumerate() {
            let pi = p as usize;
            let start = self.active_csr.ptr[k];
            let end = self.active_csr.ptr[k + 1];
            for pos in start..end {
                let i = self.active_csr.nodes[pos] as usize;
                let d_raw = self.active_csr.dists[pos] as f64;
                let w = self.active_csr.weights[pos] as f64;
                layout.log_map_into(i, pi, log_buf)?;
                let mut r2 = 0.0_f64;
                for &v in &log_buf[..dims] {
                    r2 += v * v;
                }
                let r = r2.sqrt();
                if r <= 1e-12 {
                    continue;
                }
                let d = (alpha * d_raw).max(self.soft_eps);
                let coeff = w * (r - d) / (r * (r + d));
                let i_base = i * dims;
                for c in 0..dims {
                    let f = coeff * (-log_buf[c]);
                    if f.is_finite() {
                        met[i_base + c] += f;
                    }
                }
            }
        }
        if zero_mean {
            let nf = n as f64;
            for c in 0..dims {
                let mut mean = 0.0_f64;
                for i in 0..n {
                    mean += met[i * dims + c];
                }
                mean /= nf;
                for i in 0..n {
                    met[i * dims + c] -= mean;
                }
            }
        }
        Ok(())
    }
}
