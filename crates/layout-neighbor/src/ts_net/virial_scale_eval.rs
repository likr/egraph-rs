//! Parseval virial Newton solver internals for 1D global scale initialization.

use egraph_core::{CoreError, CoreResult};
use egraph_spatial_fft::{
    Complex64, IbFftConfig, IbFftGridSpec, InterpolationOrder, SmoothFft2dWorkspace,
};

use super::secant_precond::det_sum_indexed_f64_seq;
use super::virial_scale::{VirialScaleInitConfig, VirialScaleInitReport};

#[inline]
fn cubic_weights(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

#[inline]
fn stencil_axis(
    u_real: f64,
    dim: usize,
    order: InterpolationOrder,
) -> CoreResult<(usize, [f64; 4], usize)> {
    match order {
        InterpolationOrder::Bilinear => {
            let u0 = (u_real.floor() as isize).clamp(0, (dim as isize) - 2) as usize;
            let t = (u_real - u0 as f64).clamp(0.0, 1.0);
            Ok((u0, [1.0 - t, t, 0.0, 0.0], 2))
        }
        InterpolationOrder::Cubic => {
            let u0 = (u_real.floor() as isize).clamp(1, (dim as isize) - 3) as usize;
            let t = (u_real - u0 as f64).clamp(0.0, 1.0);
            Ok((u0 - 1, cubic_weights(t), 4))
        }
        other => Err(CoreError::unsupported(format!(
            "virial_scale_init_2d does not support InterpolationOrder {other:?}"
        ))),
    }
}

fn eval_attraction_scale_only(
    s: f64,
    r2_edges: &[f64],
    edge_weights: &[f64],
    exag: f64,
) -> (f64, f64, f64) {
    let s2 = s * s;
    let m = edge_weights.len();
    let e_a = det_sum_indexed_f64_seq(m, |k| {
        let sr2 = s2 * r2_edges[k];
        exag * edge_weights[k] * sr2.ln_1p()
    });
    let v_p = det_sum_indexed_f64_seq(m, |k| {
        let sr2 = s2 * r2_edges[k];
        let q = 1.0 / (1.0 + sr2);
        edge_weights[k] * (sr2 * q)
    });
    let dvp_dt = det_sum_indexed_f64_seq(m, |k| {
        let sr2 = s2 * r2_edges[k];
        let q = 1.0 / (1.0 + sr2);
        2.0 * edge_weights[k] * (sr2 * q) * q
    });
    (e_a, v_p, dvp_dt)
}

#[allow(clippy::too_many_arguments)]
fn eval_parseval_scale_only(
    s: f64,
    p_spec: &[f64],
    m7: &[f64; 49],
    hx: f64,
    hy: f64,
    pad_nx: usize,
    pad_ny: usize,
    softening_sq: f64,
    k12_buf: &mut [Complex64],
    k3_buf: &mut [Complex64],
    ws: &mut SmoothFft2dWorkspace,
) -> CoreResult<(f64, f64, f64)> {
    let shx = s * hx;
    let shy = s * hy;
    let half_nx = pad_nx / 2;
    let half_ny = pad_ny / 2;
    let base_denom = 1.0 + softening_sq;
    for v in 0..pad_ny {
        let iv = if v <= half_ny {
            v as f64
        } else {
            (v as f64) - (pad_ny as f64)
        };
        let dy = iv * shy;
        let dy2 = dy * dy;
        let row_off = v * pad_nx;
        for u in 0..pad_nx {
            let iu = if u <= half_nx {
                u as f64
            } else {
                (u as f64) - (pad_nx as f64)
            };
            let dx = iu * shx;
            let r2 = dx * dx + dy2;
            let k1 = 1.0 / (base_denom + r2);
            let k2 = k1 * k1;
            let k3 = k2 * k1;
            k12_buf[row_off + u] = Complex64::new(k1, k2);
            k3_buf[row_off + u] = Complex64::new(k3, 0.0);
        }
    }

    ws.fft_2d(k12_buf, pad_nx, pad_ny, false)?;
    ws.fft_2d(k3_buf, pad_nx, pad_ny, false)?;

    let len = pad_nx * pad_ny;
    let inv_pix = 1.0 / (len as f64);
    let raw_z = det_sum_indexed_f64_seq(len, |i| p_spec[i] * k12_buf[i].re) * inv_pix;
    let raw_z2 = det_sum_indexed_f64_seq(len, |i| p_spec[i] * k12_buf[i].im) * inv_pix;
    let raw_z3 = det_sum_indexed_f64_seq(len, |i| p_spec[i] * k3_buf[i].re) * inv_pix;

    let mut self_z = 0.0_f64;
    let mut self_z2 = 0.0_f64;
    let mut self_z3 = 0.0_f64;
    for du_i in 0..7usize {
        let dx = ((du_i as f64) - 3.0) * shx;
        let dx2 = dx * dx;
        for dv_i in 0..7usize {
            let dy = ((dv_i as f64) - 3.0) * shy;
            let k1 = 1.0 / (base_denom + (dx2 + dy * dy));
            let k2 = k1 * k1;
            let k3 = k2 * k1;
            let m = m7[du_i * 7 + dv_i];
            self_z += m * k1;
            self_z2 += m * k2;
            self_z3 += m * k3;
        }
    }

    let z = (raw_z - self_z).max(1e-12);
    let z2 = (raw_z2 - self_z2).max(0.0);
    let z3 = (raw_z3 - self_z3).max(0.0);
    let q1 = z2 / z;
    let q2 = z3 / z;
    let vq = 1.0 - base_denom * q1;
    let dvq_dt = 2.0 * base_denom * (q1 - 2.0 * base_denom * q2 + base_denom * q1 * q1);
    Ok((z, vq, dvq_dt))
}

struct ScatteredVirialState {
    s_scatter: f64,
    spec: IbFftGridSpec,
    p_spec: Vec<f64>,
    m7: [f64; 49],
    k12_buf: Vec<Complex64>,
    k3_buf: Vec<Complex64>,
}

fn scatter_at_scale(
    x: &[f64],
    y: &[f64],
    bounds: (f64, f64, f64, f64),
    s_scatter: f64,
    ibfft_cfg: &IbFftConfig,
    ws: &mut SmoothFft2dWorkspace,
) -> CoreResult<ScatteredVirialState> {
    let (min_x, max_x, min_y, max_y) = bounds;
    let spec = IbFftGridSpec::from_bounds_smooth(
        s_scatter * min_x,
        s_scatter * max_x,
        s_scatter * min_y,
        s_scatter * max_y,
        ibfft_cfg,
    )?;
    let (pad_nx, pad_ny) = (spec.pad_nx, spec.pad_ny);
    let (inv_hx, inv_hy) = (1.0 / spec.hx, 1.0 / spec.hy);
    let mut g1 = vec![Complex64::ZERO; pad_nx * pad_ny];
    let mut m7 = [0.0_f64; 49];

    for i in 0..x.len() {
        let qx = s_scatter * x[i] - spec.center_x;
        let qy = s_scatter * y[i] - spec.center_y;
        let u_real = (qx - spec.bbox_min_x) * inv_hx;
        let v_real = (qy - spec.bbox_min_y) * inv_hy;
        let (bu, wu, lu) = stencil_axis(u_real, spec.nx, spec.order)?;
        let (bv, wv, lv) = stencil_axis(v_real, spec.ny, spec.order)?;
        for (dv, &wy) in wv[..lv].iter().enumerate() {
            let row_off = (bv + dv) * pad_nx + bu;
            for (du, &wx) in wu[..lu].iter().enumerate() {
                g1[row_off + du].re += wx * wy;
            }
        }
        let mut wx7 = [0.0_f64; 7];
        let mut wy7 = [0.0_f64; 7];
        for a in 0..lu {
            for c in 0..lu {
                wx7[c + 3 - a] += wu[a] * wu[c];
            }
        }
        for a in 0..lv {
            for c in 0..lv {
                wy7[c + 3 - a] += wv[a] * wv[c];
            }
        }
        for (du_i, &wx) in wx7.iter().enumerate() {
            let off = du_i * 7;
            for (dv_i, &wy) in wy7.iter().enumerate() {
                m7[off + dv_i] += wx * wy;
            }
        }
    }

    ws.fft_2d(&mut g1, pad_nx, pad_ny, false)?;
    let p_spec: Vec<f64> = g1.iter().map(|c| c.re * c.re + c.im * c.im).collect();
    let k12_buf = vec![Complex64::ZERO; pad_nx * pad_ny];
    let k3_buf = vec![Complex64::ZERO; pad_nx * pad_ny];
    Ok(ScatteredVirialState {
        s_scatter,
        spec,
        p_spec,
        m7,
        k12_buf,
        k3_buf,
    })
}

pub(super) fn solve_virial_scale_f64(
    x: &[f64],
    y: &[f64],
    r2_edges: &[f64],
    edge_weights: &[f64],
    ibfft_cfg: &IbFftConfig,
    cfg: &VirialScaleInitConfig,
) -> CoreResult<VirialScaleInitReport> {
    let n = x.len();
    if n < 2 || edge_weights.is_empty() {
        return Ok(VirialScaleInitReport {
            scale_factor: 1.0,
            newton_steps: 0,
            v_p_final: 0.0,
            v_q_final: 0.0,
            kl_before: 0.0,
            kl_after: 0.0,
            accepted: false,
        });
    }

    let (mut min_x, mut max_x, mut min_y, mut max_y) = (x[0], x[0], y[0], y[0]);
    for i in 1..n {
        min_x = min_x.min(x[i]);
        max_x = max_x.max(x[i]);
        min_y = min_y.min(y[i]);
        max_y = max_y.max(y[i]);
    }
    let bounds = (min_x, max_x, min_y, max_y);
    let mut ws = SmoothFft2dWorkspace::new();
    let mut scat = scatter_at_scale(x, y, bounds, 1.0, ibfft_cfg, &mut ws)?;

    let (ea0, vp0, _) = eval_attraction_scale_only(1.0, r2_edges, edge_weights, cfg.exag);
    let (z0, vq0, _) = eval_parseval_scale_only(
        1.0,
        &scat.p_spec,
        &scat.m7,
        scat.spec.hx,
        scat.spec.hy,
        scat.spec.pad_nx,
        scat.spec.pad_ny,
        scat.spec.softening_sq,
        &mut scat.k12_buf,
        &mut scat.k3_buf,
        &mut ws,
    )?;
    let kl0 = ea0 + z0.ln();

    let (t_min, t_max) = (cfg.s_min.ln(), cfg.s_max.ln());
    let mut t = 0.0_f64;
    let mut steps_used = 0usize;
    for it in 0..cfg.max_iters {
        steps_used = it + 1;
        let s = t.exp();
        let mut s_rel = s / scat.s_scatter;
        if s_rel * scat.spec.hx.max(scat.spec.hy) > 0.75 {
            scat = scatter_at_scale(x, y, bounds, s, ibfft_cfg, &mut ws)?;
            s_rel = 1.0;
        }
        let (_, vp, dvp) = eval_attraction_scale_only(s, r2_edges, edge_weights, cfg.exag);
        let (_, vq, dvq) = eval_parseval_scale_only(
            s_rel,
            &scat.p_spec,
            &scat.m7,
            scat.spec.hx,
            scat.spec.hy,
            scat.spec.pad_nx,
            scat.spec.pad_ny,
            scat.spec.softening_sq,
            &mut scat.k12_buf,
            &mut scat.k3_buf,
            &mut ws,
        )?;
        let g = cfg.exag * vp - vq;
        let dg = cfg.exag * dvp - dvq;
        if g.abs() < 1e-7 {
            break;
        }
        let dt = if dg > 1e-4 {
            (-g / dg).clamp(-1.5, 1.5)
        } else if g > 0.0 {
            -0.5
        } else {
            0.5
        };
        let t_new = (t + dt).clamp(t_min, t_max);
        if (t_new - t).abs() < 1e-7 {
            t = t_new;
            break;
        }
        t = t_new;
    }

    let s_star = t.exp();
    let mut s_rel_star = s_star / scat.s_scatter;
    if s_rel_star * scat.spec.hx.max(scat.spec.hy) > 0.75 {
        scat = scatter_at_scale(x, y, bounds, s_star, ibfft_cfg, &mut ws)?;
        s_rel_star = 1.0;
    }
    let (ea_f, vp_f, _) = eval_attraction_scale_only(s_star, r2_edges, edge_weights, cfg.exag);
    let (z_f, vq_f, _) = eval_parseval_scale_only(
        s_rel_star,
        &scat.p_spec,
        &scat.m7,
        scat.spec.hx,
        scat.spec.hy,
        scat.spec.pad_nx,
        scat.spec.pad_ny,
        scat.spec.softening_sq,
        &mut scat.k12_buf,
        &mut scat.k3_buf,
        &mut ws,
    )?;
    let kl_f = ea_f + z_f.ln();

    if kl_f.is_finite() && kl_f < kl0 {
        Ok(VirialScaleInitReport {
            scale_factor: s_star,
            newton_steps: steps_used,
            v_p_final: vp_f,
            v_q_final: vq_f,
            kl_before: kl0,
            kl_after: kl_f,
            accepted: true,
        })
    } else {
        Ok(VirialScaleInitReport {
            scale_factor: 1.0,
            newton_steps: steps_used,
            v_p_final: vp0,
            v_q_final: vq0,
            kl_before: kl0,
            kl_after: kl0,
            accepted: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use egraph_spatial_fft::KernelSofteningPolicy;

    use super::*;

    #[test]
    fn t61_base_denom_softening_and_rescatter_match_exact_virial_and_slope() {
        let n = 16usize;
        let xs: Vec<f64> = (0..n).map(|i| (i % 4) as f64 * 0.4).collect();
        let ys: Vec<f64> = (0..n).map(|i| (i / 4) as f64 * 0.4).collect();
        let ib_cfg =
            IbFftConfig::default().with_softening_policy(KernelSofteningPolicy::Fixed(0.8));
        let mut ws = SmoothFft2dWorkspace::new();
        let bounds = (0.0, 1.2, 0.0, 1.2);
        let s_test = 20.0_f64; // large expansion where initial s_scatter=1 has s * h > 0.75
        let mut scat = scatter_at_scale(&xs, &ys, bounds, s_test, &ib_cfg, &mut ws).unwrap();
        let (z, vq, dvq_dt) = eval_parseval_scale_only(
            1.0,
            &scat.p_spec,
            &scat.m7,
            scat.spec.hx,
            scat.spec.hy,
            scat.spec.pad_nx,
            scat.spec.pad_ny,
            scat.spec.softening_sq,
            &mut scat.k12_buf,
            &mut scat.k3_buf,
            &mut ws,
        )
        .unwrap();

        let exact_vals = |s: f64| -> (f64, f64) {
            let s2 = s * s;
            let (mut ez, mut ez2) = (0.0, 0.0);
            for i in 0..n {
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let dx = xs[i] - xs[j];
                    let dy = ys[i] - ys[j];
                    let r2 = s2 * (dx * dx + dy * dy);
                    let w = 1.0 / (1.0 + 0.8 + r2);
                    ez += w;
                    ez2 += w * w * r2;
                }
            }
            (ez, ez2 / ez)
        };
        let (ez, evq) = exact_vals(s_test);
        let eps = 1e-5_f64;
        let (_, evq_p) = exact_vals(s_test * (0.5 * eps).exp());
        let (_, evq_m) = exact_vals(s_test * (-0.5 * eps).exp());
        let edvq = (evq_p - evq_m) / eps;
        assert!((z - ez).abs() / ez < 1e-2, "z={z} vs exact={ez}");
        assert!((vq - evq).abs() < 2e-3, "vq={vq} vs exact={evq}");
        assert!(
            (dvq_dt - edvq).abs() < 3e-3,
            "dvq_dt={dvq_dt} vs exact={edvq}"
        );
    }
}
