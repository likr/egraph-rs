use egraph_core::Scalar;

use super::kernels::LinLogAttractionParams;

#[inline]
fn attraction_factor_and_hess(
    d_sq: f64,
    w: f64,
    a_exp: f64,
    a_is_zero: bool,
    a_is_one: bool,
    a_hess_scale: f64,
) -> (f64, f64) {
    if a_is_zero {
        if d_sq > 1e-24 {
            let d = d_sq.sqrt();
            (w / d, w / d)
        } else {
            (0.0, 0.0)
        }
    } else if a_is_one {
        (w, w)
    } else if a_exp > 0.0 && d_sq <= 1e-24 {
        (0.0, 0.0)
    } else {
        let d_reg = (d_sq + 1e-24).sqrt();
        let f = w * d_reg.powf(a_exp - 1.0);
        (f, a_hess_scale * f)
    }
}

pub(super) fn attraction_2d_soa<S: Scalar>(
    xs: &[S],
    ys: &[S],
    params: &LinLogAttractionParams<'_>,
    fx: &mut [f64],
    fy: &mut [f64],
    att_hess: &mut [f64],
) {
    let n = xs.len();
    let a_exp = params.attraction_exponent;
    let a_is_zero = a_exp.abs() <= 1e-12;
    let a_is_one = (a_exp - 1.0).abs() <= 1e-12;
    let a_hess_scale = a_exp.abs().max(1.0);
    att_hess.fill(0.0);

    for idx in 0..params.edges_u.len() {
        let u = params.edges_u[idx] as usize;
        let v = params.edges_v[idx] as usize;
        let w = params.edges_w[idx];
        if w == 0.0 {
            continue;
        }
        let dx = xs[v].to_f64() - xs[u].to_f64();
        let dy = ys[v].to_f64() - ys[u].to_f64();
        let (factor, hess) = attraction_factor_and_hess(
            dx * dx + dy * dy,
            w,
            a_exp,
            a_is_zero,
            a_is_one,
            a_hess_scale,
        );
        let ax = factor * dx;
        let ay = factor * dy;
        fx[u] += ax;
        fy[u] += ay;
        fx[v] -= ax;
        fy[v] -= ay;
        att_hess[u] += hess;
        att_hess[v] += hess;
    }

    if params.gravity > 0.0 && params.total_mass > 0.0 {
        let mut bx = 0.0_f64;
        let mut by = 0.0_f64;
        for i in 0..n {
            bx += params.masses[i] * xs[i].to_f64();
            by += params.masses[i] * ys[i].to_f64();
        }
        bx /= params.total_mass;
        by /= params.total_mass;

        let g = params.gravity;
        for i in 0..n {
            let dx = bx - xs[i].to_f64();
            let dy = by - ys[i].to_f64();
            let d = dx.hypot(dy);
            if d > 1e-12 {
                let factor = if a_is_zero {
                    (g * params.masses[i]) / d
                } else if a_is_one {
                    g * params.masses[i]
                } else {
                    g * params.masses[i] * d.powf(a_exp - 1.0)
                };
                fx[i] += factor * dx;
                fy[i] += factor * dy;
                att_hess[i] += a_hess_scale * factor;
            }
        }
    }
}

pub(super) fn attraction_2d_interleaved<S: Scalar>(
    xs: &[S],
    ys: &[S],
    params: &LinLogAttractionParams<'_>,
    forces: &mut [f64],
    att_hess: &mut [f64],
) {
    let n = xs.len();
    let a_exp = params.attraction_exponent;
    let a_is_zero = a_exp.abs() <= 1e-12;
    let a_is_one = (a_exp - 1.0).abs() <= 1e-12;
    let a_hess_scale = a_exp.abs().max(1.0);
    att_hess.fill(0.0);

    for idx in 0..params.edges_u.len() {
        let u = params.edges_u[idx] as usize;
        let v = params.edges_v[idx] as usize;
        let w = params.edges_w[idx];
        if w == 0.0 {
            continue;
        }
        let dx = xs[v].to_f64() - xs[u].to_f64();
        let dy = ys[v].to_f64() - ys[u].to_f64();
        let (factor, hess) = attraction_factor_and_hess(
            dx * dx + dy * dy,
            w,
            a_exp,
            a_is_zero,
            a_is_one,
            a_hess_scale,
        );
        let ax = factor * dx;
        let ay = factor * dy;
        forces[2 * u] += ax;
        forces[2 * u + 1] += ay;
        forces[2 * v] -= ax;
        forces[2 * v + 1] -= ay;
        att_hess[u] += hess;
        att_hess[v] += hess;
    }

    if params.gravity > 0.0 && params.total_mass > 0.0 {
        let mut bx = 0.0_f64;
        let mut by = 0.0_f64;
        for i in 0..n {
            bx += params.masses[i] * xs[i].to_f64();
            by += params.masses[i] * ys[i].to_f64();
        }
        bx /= params.total_mass;
        by /= params.total_mass;

        let g = params.gravity;
        for i in 0..n {
            let dx = bx - xs[i].to_f64();
            let dy = by - ys[i].to_f64();
            let d = dx.hypot(dy);
            if d > 1e-12 {
                let factor = if a_is_zero {
                    (g * params.masses[i]) / d
                } else if a_is_one {
                    g * params.masses[i]
                } else {
                    g * params.masses[i] * d.powf(a_exp - 1.0)
                };
                forces[2 * i] += factor * dx;
                forces[2 * i + 1] += factor * dy;
                att_hess[i] += a_hess_scale * factor;
            }
        }
    }
}

pub(super) fn attraction_3d<S: Scalar>(
    xs: &[S],
    ys: &[S],
    zs: &[S],
    params: &LinLogAttractionParams<'_>,
    forces: &mut [f64],
    att_hess: &mut [f64],
) {
    let n = xs.len();
    let a_exp = params.attraction_exponent;
    let a_is_zero = a_exp.abs() <= 1e-12;
    let a_is_one = (a_exp - 1.0).abs() <= 1e-12;
    let a_hess_scale = a_exp.abs().max(1.0);
    att_hess.fill(0.0);

    for idx in 0..params.edges_u.len() {
        let u = params.edges_u[idx] as usize;
        let v = params.edges_v[idx] as usize;
        let w = params.edges_w[idx];
        if w == 0.0 {
            continue;
        }
        let dx = xs[v].to_f64() - xs[u].to_f64();
        let dy = ys[v].to_f64() - ys[u].to_f64();
        let dz = zs[v].to_f64() - zs[u].to_f64();
        let (factor, hess) = attraction_factor_and_hess(
            dx * dx + dy * dy + dz * dz,
            w,
            a_exp,
            a_is_zero,
            a_is_one,
            a_hess_scale,
        );
        let ax = factor * dx;
        let ay = factor * dy;
        let az = factor * dz;
        forces[3 * u] += ax;
        forces[3 * u + 1] += ay;
        forces[3 * u + 2] += az;
        forces[3 * v] -= ax;
        forces[3 * v + 1] -= ay;
        forces[3 * v + 2] -= az;
        att_hess[u] += hess;
        att_hess[v] += hess;
    }

    if params.gravity > 0.0 && params.total_mass > 0.0 {
        let mut bx = 0.0_f64;
        let mut by = 0.0_f64;
        let mut bz = 0.0_f64;
        for i in 0..n {
            let m = params.masses[i];
            bx += m * xs[i].to_f64();
            by += m * ys[i].to_f64();
            bz += m * zs[i].to_f64();
        }
        bx /= params.total_mass;
        by /= params.total_mass;
        bz /= params.total_mass;

        let g = params.gravity;
        for i in 0..n {
            let dx = bx - xs[i].to_f64();
            let dy = by - ys[i].to_f64();
            let dz = bz - zs[i].to_f64();
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if d > 1e-12 {
                let factor = if a_is_zero {
                    (g * params.masses[i]) / d
                } else if a_is_one {
                    g * params.masses[i]
                } else {
                    g * params.masses[i] * d.powf(a_exp - 1.0)
                };
                forces[3 * i] += factor * dx;
                forces[3 * i + 1] += factor * dy;
                forces[3 * i + 2] += factor * dz;
                att_hess[i] += a_hess_scale * factor;
            }
        }
    }
}

pub(super) fn attraction_nd<S: Scalar>(
    coords: &[S],
    n: usize,
    dims: usize,
    params: &LinLogAttractionParams<'_>,
    barycenter: &mut Vec<f64>,
    forces: &mut [f64],
    att_hess: &mut [f64],
) {
    let a_exp = params.attraction_exponent;
    let a_is_zero = a_exp.abs() <= 1e-12;
    let a_is_one = (a_exp - 1.0).abs() <= 1e-12;
    let a_hess_scale = a_exp.abs().max(1.0);
    att_hess.fill(0.0);

    for idx in 0..params.edges_u.len() {
        let u = params.edges_u[idx] as usize;
        let v = params.edges_v[idx] as usize;
        let w = params.edges_w[idx];
        if w == 0.0 {
            continue;
        }
        let base_u = u * dims;
        let base_v = v * dims;
        let mut d_sq = 0.0_f64;
        for axis in 0..dims {
            let delta = coords[base_v + axis].to_f64() - coords[base_u + axis].to_f64();
            d_sq += delta * delta;
        }
        let (factor, hess) =
            attraction_factor_and_hess(d_sq, w, a_exp, a_is_zero, a_is_one, a_hess_scale);
        for axis in 0..dims {
            let a = factor * (coords[base_v + axis].to_f64() - coords[base_u + axis].to_f64());
            forces[base_u + axis] += a;
            forces[base_v + axis] -= a;
        }
        att_hess[u] += hess;
        att_hess[v] += hess;
    }

    if params.gravity > 0.0 && params.total_mass > 0.0 {
        barycenter.resize(dims, 0.0);
        barycenter.fill(0.0);
        for (i, &m) in params.masses.iter().enumerate().take(n) {
            let base = i * dims;
            for axis in 0..dims {
                barycenter[axis] += m * coords[base + axis].to_f64();
            }
        }
        for b in barycenter.iter_mut() {
            *b /= params.total_mass;
        }

        let g = params.gravity;
        for i in 0..n {
            let base = i * dims;
            let mut d_sq = 0.0_f64;
            for axis in 0..dims {
                let delta = barycenter[axis] - coords[base + axis].to_f64();
                d_sq += delta * delta;
            }
            let dist = d_sq.sqrt();
            if dist > 1e-12 {
                let factor = if a_is_zero {
                    (g * params.masses[i]) / dist
                } else if a_is_one {
                    g * params.masses[i]
                } else {
                    g * params.masses[i] * dist.powf(a_exp - 1.0)
                };
                for axis in 0..dims {
                    forces[base + axis] +=
                        factor * (barycenter[axis] - coords[base + axis].to_f64());
                }
                att_hess[i] += a_hess_scale * factor;
            }
        }
    }
}
