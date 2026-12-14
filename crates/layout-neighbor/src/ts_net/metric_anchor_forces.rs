//! Force evaluation kernels and sparse active-entry index for [`UnifiedMetricAnchor`].

use egraph_core::{CoreError, CoreResult, ForceBufferMut, RiemannianLayout, Scalar};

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
    /// Computes optimal least-squares scale $\alpha^* = \frac{\sum w d r}{\sum w d^2}$ from 2D SoA
    /// slices without mutating `self`, returning `None` on empty/mismatched or non-finite inputs.
    pub(super) fn compute_scale_alpha_2d_opt<S: Scalar>(&self, x: &[S], y: &[S]) -> Option<f64> {
        let n = self.num_nodes;
        if n == 0 || x.len() != n || y.len() != n {
            return None;
        }
        let mut num = 0.0_f64;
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
            }
        }
        let alpha = (num / self.sum_wd2).clamp(1e-4, 1e4);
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
        let h = self.pivots.len();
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
                let d = (alpha * d_raw).max(1e-6);
                let coeff = w * (r - d) / (r * (r + d));
                let fx = coeff * dx;
                let fy = coeff * dy;
                if fx.is_finite() && fy.is_finite() {
                    add_force(&mut met, i, fx, fy);
                }
            }
        }
        if h >= 2 {
            let piv_scale = 1.0 / ((n as f64) * ((h - 1) as f64));
            for a in 0..h {
                let pa = self.pivots[a] as usize;
                for b in (a + 1)..h {
                    let pb = self.pivots[b] as usize;
                    let d_ab = self.piv_dists_f32[a * n + pb] as f64;
                    let d_ba = self.piv_dists_f32[b * n + pa] as f64;
                    let d_raw = if d_ab > 0.0 && d_ba > 0.0 {
                        0.5 * (d_ab + d_ba)
                    } else {
                        d_ab.max(d_ba)
                    };
                    if d_raw <= 0.0 {
                        continue;
                    }
                    let dx = x[pa].to_f64() - x[pb].to_f64();
                    let dy = y[pa].to_f64() - y[pb].to_f64();
                    let r = dist_2d(dx, dy);
                    if r <= 1e-12 {
                        continue;
                    }
                    let d = (alpha * d_raw).max(1e-6);
                    let coeff = piv_scale * (r - d) / (r * (r + d));
                    let fx = coeff * dx;
                    let fy = coeff * dy;
                    if fx.is_finite() && fy.is_finite() {
                        add_force(&mut met, pa, fx, fy);
                        add_force(&mut met, pb, -fx, -fy);
                    }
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

    /// Computes optimal least-squares scale $\alpha^*$ from 3D SoA slices without mutating `self`.
    pub(super) fn compute_scale_alpha_3d_opt<S: Scalar>(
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
                num += w * d * (dx * dx + dy * dy + dz * dz).sqrt();
            }
        }
        let alpha = (num / self.sum_wd2).clamp(1e-4, 1e4);
        alpha.is_finite().then_some(alpha)
    }

    /// Computes optimal least-squares scale $\alpha^*$ from 3D SoA slices without mutating `self`.
    #[allow(dead_code)]
    pub(super) fn compute_scale_alpha_3d<S: Scalar>(&self, x: &[S], y: &[S], z: &[S]) -> f64 {
        self.compute_scale_alpha_3d_opt(x, y, z)
            .unwrap_or(self.scale_alpha)
    }

    /// Updates optimal least-squares scale $\alpha^*$ from 3D SoA slices.
    #[allow(dead_code)]
    pub(super) fn update_scale_alpha_3d<S: Scalar>(&mut self, x: &[S], y: &[S], z: &[S]) {
        if let Some(alpha) = self.compute_scale_alpha_3d_opt(x, y, z) {
            self.scale_alpha = alpha;
        }
    }

    /// Accumulates zero-mean-centered 3D Self-Softened BSM anchor forces into row-major `met` (`3*n`)
    /// using `self.scale_alpha()`.
    #[allow(dead_code)]
    pub(super) fn accumulate_forces_3d<S: Scalar>(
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
    pub(super) fn accumulate_forces_3d_with_alpha<S: Scalar>(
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
        let h = self.pivots.len();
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
                let d = (alpha * d_raw).max(1e-6);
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
        if h >= 2 {
            let piv_scale = 1.0 / ((n as f64) * ((h - 1) as f64));
            for a in 0..h {
                let pa = self.pivots[a] as usize;
                for b in (a + 1)..h {
                    let pb = self.pivots[b] as usize;
                    let d_ab = self.piv_dists_f32[a * n + pb] as f64;
                    let d_ba = self.piv_dists_f32[b * n + pa] as f64;
                    let d_raw = if d_ab > 0.0 && d_ba > 0.0 {
                        0.5 * (d_ab + d_ba)
                    } else {
                        d_ab.max(d_ba)
                    };
                    if d_raw <= 0.0 {
                        continue;
                    }
                    let dx = x[pa].to_f64() - x[pb].to_f64();
                    let dy = y[pa].to_f64() - y[pb].to_f64();
                    let dz = z[pa].to_f64() - z[pb].to_f64();
                    let r = (dx * dx + dy * dy + dz * dz).sqrt();
                    if r <= 1e-12 {
                        continue;
                    }
                    let d = (alpha * d_raw).max(1e-6);
                    let coeff = piv_scale * (r - d) / (r * (r + d));
                    let fx = coeff * dx;
                    let fy = coeff * dy;
                    let fz = coeff * dz;
                    if fx.is_finite() && fy.is_finite() && fz.is_finite() {
                        met[3 * pa] += fx;
                        met[3 * pa + 1] += fy;
                        met[3 * pa + 2] += fz;
                        met[3 * pb] -= fx;
                        met[3 * pb + 1] -= fy;
                        met[3 * pb + 2] -= fz;
                    }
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

    /// Computes optimal least-squares scale $\alpha^*$ from any [`RiemannianLayout`] without mutating `self`.
    pub(super) fn compute_scale_alpha_riemannian_opt<L: RiemannianLayout + ?Sized>(
        &self,
        layout: &L,
    ) -> Option<f64> {
        let n = self.num_nodes;
        if n == 0 || layout.len() != n {
            return None;
        }
        let mut num = 0.0_f64;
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
                }
            }
        }
        let alpha = (num / self.sum_wd2).clamp(1e-4, 1e4);
        alpha.is_finite().then_some(alpha)
    }

    /// Computes optimal least-squares scale $\alpha^*$ from any [`RiemannianLayout`] without mutating `self`.
    #[allow(dead_code)]
    pub(super) fn compute_scale_alpha_riemannian<L: RiemannianLayout + ?Sized>(
        &self,
        layout: &L,
    ) -> f64 {
        self.compute_scale_alpha_riemannian_opt(layout)
            .unwrap_or(self.scale_alpha)
    }

    /// Updates optimal least-squares scale $\alpha^*$ from any [`RiemannianLayout`].
    #[allow(dead_code)]
    pub(super) fn update_scale_alpha_riemannian<L: RiemannianLayout + ?Sized>(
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
    pub(super) fn accumulate_forces_riemannian<L: RiemannianLayout + ?Sized>(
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
    pub(super) fn accumulate_forces_riemannian_with_alpha<L: RiemannianLayout + ?Sized>(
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
        let h = self.pivots.len();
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
                let d = (alpha * d_raw).max(1e-6);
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
        if h >= 2 {
            let piv_scale = 1.0 / ((n as f64) * ((h - 1) as f64));
            for a in 0..h {
                let pa = self.pivots[a] as usize;
                for b in (a + 1)..h {
                    let pb = self.pivots[b] as usize;
                    let d_ab = self.piv_dists_f32[a * n + pb] as f64;
                    let d_ba = self.piv_dists_f32[b * n + pa] as f64;
                    let d_raw = if d_ab > 0.0 && d_ba > 0.0 {
                        0.5 * (d_ab + d_ba)
                    } else {
                        d_ab.max(d_ba)
                    };
                    if d_raw <= 0.0 {
                        continue;
                    }
                    layout.log_map_into(pa, pb, log_buf)?;
                    let mut r2 = 0.0_f64;
                    for &v in &log_buf[..dims] {
                        r2 += v * v;
                    }
                    let r = r2.sqrt();
                    if r <= 1e-12 {
                        continue;
                    }
                    let d = (alpha * d_raw).max(1e-6);
                    let coeff = piv_scale * (r - d) / (r * (r + d));
                    let a_base = pa * dims;
                    for c in 0..dims {
                        let f = coeff * (-log_buf[c]);
                        if f.is_finite() {
                            met[a_base + c] += f;
                        }
                    }
                    layout.log_map_into(pb, pa, log_buf)?;
                    let b_base = pb * dims;
                    for c in 0..dims {
                        let f = coeff * (-log_buf[c]);
                        if f.is_finite() {
                            met[b_base + c] += f;
                        }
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
