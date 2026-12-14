use egraph_core::CoreResult;

use super::kernels::{BasicYifanHuKernelsState, YifanHuLevelStepOutcome, YifanHuLevelStepParams};

#[inline]
fn sanitize(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn update_step_length(
    energy: f64,
    level_iter: usize,
    k_level: f64,
    step_ratio: f64,
    prev_energy: &mut f64,
    level_progress: &mut usize,
    level_step_len: &mut f64,
) {
    let clamped_energy = if energy.is_finite() { energy } else { f64::MAX };
    if level_iter > 0 {
        if clamped_energy < *prev_energy {
            *level_progress += 1;
            if *level_progress >= 5 {
                *level_progress = 0;
                *level_step_len = (*level_step_len / step_ratio).min(4.0 * k_level);
            }
        } else {
            *level_progress = 0;
            *level_step_len *= step_ratio;
        }
    }
    *prev_energy = clamped_energy;
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_2d_soa(
    ax: &mut [f64],
    ay: &mut [f64],
    fx: &[f64],
    fy: &[f64],
    prev_energy: &mut f64,
    level_progress: &mut usize,
    level_step_len: &mut f64,
    params: &YifanHuLevelStepParams<'_>,
) -> CoreResult<YifanHuLevelStepOutcome> {
    let ln = ax.len();
    let mut energy = 0.0_f64;
    for i in 0..ln {
        let fxi = sanitize(fx[i]);
        let fyi = sanitize(fy[i]);
        energy += fxi * fxi + fyi * fyi;
    }
    update_step_length(
        energy,
        params.level_iter,
        params.optimal_distance,
        params.step_ratio,
        prev_energy,
        level_progress,
        level_step_len,
    );

    let mut max_disp = 0.0_f64;
    let mut max_force = 0.0_f64;
    let step_len = *level_step_len;
    for i in 0..ln {
        let fxi = sanitize(fx[i]);
        let fyi = sanitize(fy[i]);
        let f_norm = fxi.hypot(fyi);
        if f_norm > max_force {
            max_force = f_norm;
        }
        if f_norm > 1e-12 {
            let scale = step_len / f_norm;
            let nx = ax[i] + fxi * scale;
            let ny = ay[i] + fyi * scale;
            if nx.is_finite() && ny.is_finite() {
                ax[i] = nx;
                ay[i] = ny;
                if step_len > max_disp {
                    max_disp = step_len;
                }
            }
        }
    }
    Ok(YifanHuLevelStepOutcome::new(max_disp, max_force))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_3d_soa_coords(
    ax: &mut [f64],
    ay: &mut [f64],
    az: &mut [f64],
    forces: &[f64],
    prev_energy: &mut f64,
    level_progress: &mut usize,
    level_step_len: &mut f64,
    params: &YifanHuLevelStepParams<'_>,
) -> CoreResult<YifanHuLevelStepOutcome> {
    let ln = ax.len();
    let mut energy = 0.0_f64;
    for i in 0..ln {
        let fxi = sanitize(forces[3 * i]);
        let fyi = sanitize(forces[3 * i + 1]);
        let fzi = sanitize(forces[3 * i + 2]);
        energy += fxi * fxi + fyi * fyi + fzi * fzi;
    }
    update_step_length(
        energy,
        params.level_iter,
        params.optimal_distance,
        params.step_ratio,
        prev_energy,
        level_progress,
        level_step_len,
    );

    let mut max_disp = 0.0_f64;
    let mut max_force = 0.0_f64;
    let step_len = *level_step_len;
    for i in 0..ln {
        let fxi = sanitize(forces[3 * i]);
        let fyi = sanitize(forces[3 * i + 1]);
        let fzi = sanitize(forces[3 * i + 2]);
        let f_norm = (fxi * fxi + fyi * fyi + fzi * fzi).sqrt();
        if f_norm > max_force {
            max_force = f_norm;
        }
        if f_norm > 1e-12 {
            let scale = step_len / f_norm;
            let nx = ax[i] + fxi * scale;
            let ny = ay[i] + fyi * scale;
            let nz = az[i] + fzi * scale;
            if nx.is_finite() && ny.is_finite() && nz.is_finite() {
                ax[i] = nx;
                ay[i] = ny;
                az[i] = nz;
                if step_len > max_disp {
                    max_disp = step_len;
                }
            }
        }
    }
    Ok(YifanHuLevelStepOutcome::new(max_disp, max_force))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_nd_interleaved(
    state: &mut BasicYifanHuKernelsState,
    active: &mut [f64],
    ln: usize,
    dims: usize,
    forces: &[f64],
    prev_energy: &mut f64,
    level_progress: &mut usize,
    level_step_len: &mut f64,
    params: &YifanHuLevelStepParams<'_>,
) -> CoreResult<YifanHuLevelStepOutcome> {
    let mut energy = 0.0_f64;
    for &v in forces.iter().take(ln * dims) {
        let fi = sanitize(v);
        energy += fi * fi;
    }
    update_step_length(
        energy,
        params.level_iter,
        params.optimal_distance,
        params.step_ratio,
        prev_energy,
        level_progress,
        level_step_len,
    );

    state.dir_buf.resize(dims, 0.0);
    let mut max_disp = 0.0_f64;
    let mut max_force = 0.0_f64;
    let step_len = *level_step_len;
    for i in 0..ln {
        let base = i * dims;
        let mut f_norm_sq = 0.0_f64;
        for axis in 0..dims {
            let fi = sanitize(forces[base + axis]);
            f_norm_sq += fi * fi;
        }
        let f_norm = f_norm_sq.sqrt();
        if f_norm > max_force {
            max_force = f_norm;
        }
        if f_norm > 1e-12 {
            let scale = step_len / f_norm;
            let mut all_finite = true;
            for axis in 0..dims {
                let fi = sanitize(forces[base + axis]);
                let next_c = active[base + axis] + fi * scale;
                state.dir_buf[axis] = next_c;
                if !next_c.is_finite() {
                    all_finite = false;
                }
            }
            if all_finite {
                active[base..base + dims].copy_from_slice(&state.dir_buf[..dims]);
                if step_len > max_disp {
                    max_disp = step_len;
                }
            }
        }
    }
    Ok(YifanHuLevelStepOutcome::new(max_disp, max_force))
}
