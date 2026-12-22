use egraph_core::{CoreError, CoreResult, Scalar};

#[inline]
pub(super) fn sanitize_force(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn update_global_speed(
    total_swing: f64,
    total_traction: f64,
    jt: f64,
    min_speed: f64,
    iter: usize,
    global_speed: &mut f64,
) {
    let max_speed = 10.0 * jt.max(1.0);
    let target_speed = if total_swing > 1e-12 {
        (jt * jt * total_traction / total_swing).clamp(min_speed, max_speed)
    } else {
        (*global_speed * 1.5).min(max_speed)
    };
    if iter > 0 {
        let max_rise = 0.5 * *global_speed;
        *global_speed += (target_speed - *global_speed).min(max_rise);
    } else {
        *global_speed = target_speed;
    }
    *global_speed = global_speed.clamp(min_speed, max_speed);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn update_2d<S: Scalar>(
    xs: &mut [S],
    ys: &mut [S],
    fx: &[f64],
    fy: &[f64],
    prev_fx: &mut [f64],
    prev_fy: &mut [f64],
    masses: &[f64],
    swing_buf: &mut [f64],
    global_speed: &mut f64,
    prevent_overlap: bool,
    jitter_tolerance: f64,
    min_speed: f64,
    max_displacement: f64,
    iter: usize,
) -> CoreResult<()> {
    let n = xs.len();
    let mut total_swing = 0.0_f64;
    let mut total_traction = 0.0_f64;
    for i in 0..n {
        let fxi = sanitize_force(fx[i]);
        let fyi = sanitize_force(fy[i]);
        let pfx = prev_fx[i];
        let pfy = prev_fy[i];
        let swg = (fxi - pfx).hypot(fyi - pfy);
        let tra = 0.5 * (fxi + pfx).hypot(fyi + pfy);
        swing_buf[i] = swg;
        let m = masses[i];
        total_swing += m * swg;
        total_traction += m * tra;
    }

    update_global_speed(
        total_swing,
        total_traction,
        jitter_tolerance,
        min_speed,
        iter,
        global_speed,
    );

    let speed = *global_speed;
    let speed_scale = if prevent_overlap { 0.1 } else { 1.0 };
    let max_disp = max_displacement;
    for i in 0..n {
        let fxi = sanitize_force(fx[i]);
        let fyi = sanitize_force(fy[i]);
        let pfx = prev_fx[i];
        let pfy = prev_fy[i];
        let deg_est = (masses[i] - 1.0).max(0.0);
        let reversing = iter > 0 && (fxi * pfx + fyi * pfy) < 0.0;
        let eff_speed = if reversing {
            speed.min(1.0_f64.max(min_speed))
        } else if deg_est > 0.0 {
            speed.min((1.0 + 1.0 / deg_est).max(min_speed))
        } else {
            speed
        };
        let rev_damp = if reversing {
            let tra = 0.5 * (fxi + pfx).hypot(fyi + pfy);
            let swg = swing_buf[i];
            ((tra + 0.25 * swg) / (tra + swg).max(1e-18)).clamp(0.25, 1.0)
        } else {
            1.0
        };
        let local_factor = speed_scale
            * rev_damp
            * (eff_speed / (1.0 + (eff_speed * swing_buf[i]).sqrt() + 0.5 * deg_est));
        let mut dx = fxi * local_factor;
        let mut dy = fyi * local_factor;
        let disp = dx.hypot(dy);
        if disp > max_disp {
            let cap = max_disp / disp;
            dx *= cap;
            dy *= cap;
        }
        let nx = S::from_f64(xs[i].to_f64() + dx);
        let ny = S::from_f64(ys[i].to_f64() + dy);
        if !nx.is_finite() || !ny.is_finite() {
            return Err(CoreError::numerical_breakdown(
                "ForceAtlas2Solver 2D coordinates became non-finite",
            ));
        }
        xs[i] = nx;
        ys[i] = ny;
        prev_fx[i] = fxi;
        prev_fy[i] = fyi;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn update_3d<S: Scalar>(
    xs: &mut [S],
    ys: &mut [S],
    zs: &mut [S],
    forces: &[f64],
    prev_forces: &mut [f64],
    masses: &[f64],
    swing_buf: &mut [f64],
    global_speed: &mut f64,
    prevent_overlap: bool,
    jitter_tolerance: f64,
    min_speed: f64,
    max_displacement: f64,
    iter: usize,
) -> CoreResult<()> {
    let n = xs.len();
    let mut total_swing = 0.0_f64;
    let mut total_traction = 0.0_f64;
    for i in 0..n {
        let fxi = sanitize_force(forces[3 * i]);
        let fyi = sanitize_force(forces[3 * i + 1]);
        let fzi = sanitize_force(forces[3 * i + 2]);
        let pfx = prev_forces[3 * i];
        let pfy = prev_forces[3 * i + 1];
        let pfz = prev_forces[3 * i + 2];
        let dx_s = fxi - pfx;
        let dy_s = fyi - pfy;
        let dz_s = fzi - pfz;
        let swg = (dx_s * dx_s + dy_s * dy_s + dz_s * dz_s).sqrt();
        let dx_t = fxi + pfx;
        let dy_t = fyi + pfy;
        let dz_t = fzi + pfz;
        let tra = 0.5 * (dx_t * dx_t + dy_t * dy_t + dz_t * dz_t).sqrt();
        swing_buf[i] = swg;
        let m = masses[i];
        total_swing += m * swg;
        total_traction += m * tra;
    }

    update_global_speed(
        total_swing,
        total_traction,
        jitter_tolerance,
        min_speed,
        iter,
        global_speed,
    );

    let speed = *global_speed;
    let speed_scale = if prevent_overlap { 0.1 } else { 1.0 };
    let max_disp = max_displacement;
    for i in 0..n {
        let fxi = sanitize_force(forces[3 * i]);
        let fyi = sanitize_force(forces[3 * i + 1]);
        let fzi = sanitize_force(forces[3 * i + 2]);
        let pfx = prev_forces[3 * i];
        let pfy = prev_forces[3 * i + 1];
        let pfz = prev_forces[3 * i + 2];
        let deg_est = (masses[i] - 1.0).max(0.0);
        let reversing = iter > 0 && (fxi * pfx + fyi * pfy + fzi * pfz) < 0.0;
        let eff_speed = if reversing {
            speed.min(1.0_f64.max(min_speed))
        } else if deg_est > 0.0 {
            speed.min((1.0 + 1.0 / deg_est).max(min_speed))
        } else {
            speed
        };
        let rev_damp = if reversing {
            let tx = fxi + pfx;
            let ty = fyi + pfy;
            let tz = fzi + pfz;
            let tra = 0.5 * (tx * tx + ty * ty + tz * tz).sqrt();
            let swg = swing_buf[i];
            ((tra + 0.25 * swg) / (tra + swg).max(1e-18)).clamp(0.25, 1.0)
        } else {
            1.0
        };
        let local_factor = speed_scale
            * rev_damp
            * (eff_speed / (1.0 + (eff_speed * swing_buf[i]).sqrt() + 0.5 * deg_est));
        let mut dx = fxi * local_factor;
        let mut dy = fyi * local_factor;
        let mut dz = fzi * local_factor;
        let disp = (dx * dx + dy * dy + dz * dz).sqrt();
        if disp > max_disp {
            let cap = max_disp / disp;
            dx *= cap;
            dy *= cap;
            dz *= cap;
        }
        let nx = S::from_f64(xs[i].to_f64() + dx);
        let ny = S::from_f64(ys[i].to_f64() + dy);
        let nz = S::from_f64(zs[i].to_f64() + dz);
        if !nx.is_finite() || !ny.is_finite() || !nz.is_finite() {
            return Err(CoreError::numerical_breakdown(
                "ForceAtlas2Solver 3D coordinates became non-finite",
            ));
        }
        xs[i] = nx;
        ys[i] = ny;
        zs[i] = nz;
        prev_forces[3 * i] = fxi;
        prev_forces[3 * i + 1] = fyi;
        prev_forces[3 * i + 2] = fzi;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn update_nd<S: Scalar>(
    coords: &mut [S],
    n: usize,
    dims: usize,
    forces: &[f64],
    prev_forces: &mut [f64],
    masses: &[f64],
    swing_buf: &mut [f64],
    global_speed: &mut f64,
    prevent_overlap: bool,
    jitter_tolerance: f64,
    min_speed: f64,
    max_displacement: f64,
    iter: usize,
) -> CoreResult<()> {
    let mut total_swing = 0.0_f64;
    let mut total_traction = 0.0_f64;
    for i in 0..n {
        let base = i * dims;
        let mut swg_sq = 0.0_f64;
        let mut tra_sq = 0.0_f64;
        for axis in 0..dims {
            let idx = base + axis;
            let fi = sanitize_force(forces[idx]);
            let df = fi - prev_forces[idx];
            let sf = fi + prev_forces[idx];
            swg_sq += df * df;
            tra_sq += sf * sf;
        }
        let swg = swg_sq.sqrt();
        let tra = 0.5 * tra_sq.sqrt();
        swing_buf[i] = swg;
        let m = masses[i];
        total_swing += m * swg;
        total_traction += m * tra;
    }

    update_global_speed(
        total_swing,
        total_traction,
        jitter_tolerance,
        min_speed,
        iter,
        global_speed,
    );

    let speed = *global_speed;
    let speed_scale = if prevent_overlap { 0.1 } else { 1.0 };
    let max_disp = max_displacement;
    for (i, &swing) in swing_buf.iter().enumerate().take(n) {
        let base = i * dims;
        let mut dot_prev = 0.0_f64;
        let mut tra_sq = 0.0_f64;
        for axis in 0..dims {
            let idx = base + axis;
            let fi = sanitize_force(forces[idx]);
            let pfi = prev_forces[idx];
            dot_prev += fi * pfi;
            let sf = fi + pfi;
            tra_sq += sf * sf;
        }
        let deg_est = (masses[i] - 1.0).max(0.0);
        let reversing = iter > 0 && dot_prev < 0.0;
        let eff_speed = if reversing {
            speed.min(1.0_f64.max(min_speed))
        } else if deg_est > 0.0 {
            speed.min((1.0 + 1.0 / deg_est).max(min_speed))
        } else {
            speed
        };
        let rev_damp = if reversing {
            let tra = 0.5 * tra_sq.sqrt();
            ((tra + 0.25 * swing) / (tra + swing).max(1e-18)).clamp(0.25, 1.0)
        } else {
            1.0
        };
        let local_factor = speed_scale
            * rev_damp
            * (eff_speed / (1.0 + (eff_speed * swing).sqrt() + 0.5 * deg_est));
        let mut disp_sq = 0.0_f64;
        for axis in 0..dims {
            let d_axis = sanitize_force(forces[base + axis]) * local_factor;
            disp_sq += d_axis * d_axis;
        }
        let disp = disp_sq.sqrt();
        let cap = if disp > max_disp {
            max_disp / disp
        } else {
            1.0
        };
        for axis in 0..dims {
            let idx = base + axis;
            let fi = sanitize_force(forces[idx]);
            let next_val = S::from_f64(coords[idx].to_f64() + fi * local_factor * cap);
            if !next_val.is_finite() {
                return Err(CoreError::numerical_breakdown(
                    "ForceAtlas2Solver N-D coordinates became non-finite",
                ));
            }
            coords[idx] = next_val;
            prev_forces[idx] = fi;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_t38_force_atlas2_suppresses_hub_period2_oscillation() {
        // Stiff hub mode (deg = 20 -> mass = 21, lambda = 20) plus calm bulk vertex:
        // bulk keeps global_speed = 10.0, which previously drove a period-2 limit cycle of
        // amplitude A* = (v_g*lambda - 2)^2 / (8*v_g*lambda) ~ 24.5; with T38 stabilization,
        // the hub converges monotonically to 0.
        let mut xs = vec![1.0_f64, 0.0];
        let mut ys = vec![0.0_f64, 0.0];
        let mut prev_fx = vec![0.0_f64; 2];
        let mut prev_fy = vec![0.0_f64; 2];
        let masses = vec![21.0_f64, 1.0_f64];
        let mut swing = vec![0.0_f64; 2];
        let mut global_speed = 10.0_f64;

        for iter in 0..60 {
            let fx = [-20.0 * xs[0], 0.0];
            let fy = [-20.0 * ys[0], 0.0];
            update_2d(
                &mut xs,
                &mut ys,
                &fx,
                &fy,
                &mut prev_fx,
                &mut prev_fy,
                &masses,
                &mut swing,
                &mut global_speed,
                false,
                1.0,
                1e-4,
                50.0,
                iter,
            )
            .unwrap();
        }
        assert!(
            xs[0].abs() < 1e-3,
            "expected hub period-2 oscillation suppressed, got x={}",
            xs[0]
        );
    }
}
