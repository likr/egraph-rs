use egraph_core::Scalar;

use super::kernels::ForceAtlas2AttractionParams;

#[inline]
fn edge_attraction_factor(
    d_sq: f64,
    r_sum: f64,
    w: f64,
    prevent_overlap: bool,
    linlog: bool,
) -> f64 {
    if prevent_overlap {
        let d = d_sq.sqrt();
        let d_prime = d - r_sum;
        if d_prime > 0.0 && d > 1e-12 {
            if linlog {
                w * d_prime.ln_1p() / d
            } else {
                w * d_prime / d
            }
        } else {
            0.0
        }
    } else if linlog {
        if d_sq > 1e-24 {
            let d = d_sq.sqrt();
            w * d.ln_1p() / d
        } else {
            0.0
        }
    } else {
        w
    }
}

pub(super) fn attraction_2d<S: Scalar>(
    xs: &[S],
    ys: &[S],
    params: &ForceAtlas2AttractionParams<'_>,
    fx: &mut [f64],
    fy: &mut [f64],
) {
    let n = xs.len();
    let prevent_overlap = params.prevent_overlap;
    let linlog = params.linlog_mode;
    for idx in 0..params.edges_u.len() {
        let u = params.edges_u[idx] as usize;
        let v = params.edges_v[idx] as usize;
        let w = params.edges_w[idx];
        if w == 0.0 {
            continue;
        }
        let dx = xs[v].to_f64() - xs[u].to_f64();
        let dy = ys[v].to_f64() - ys[u].to_f64();
        let factor = edge_attraction_factor(
            dx * dx + dy * dy,
            params.node_radii[u] + params.node_radii[v],
            w,
            prevent_overlap,
            linlog,
        );
        if factor == 0.0 {
            continue;
        }
        let ax = factor * dx;
        let ay = factor * dy;
        fx[u] += ax;
        fy[u] += ay;
        fx[v] -= ax;
        fy[v] -= ay;
    }

    if params.gravity > 0.0 {
        let g = params.gravity;
        if params.strong_gravity {
            for i in 0..n {
                let gf = g * params.masses[i];
                fx[i] -= gf * xs[i].to_f64();
                fy[i] -= gf * ys[i].to_f64();
            }
        } else {
            for i in 0..n {
                let xi = xs[i].to_f64();
                let yi = ys[i].to_f64();
                let d = xi.hypot(yi);
                if d > 1e-12 {
                    let gf = (g * params.masses[i]) / d;
                    fx[i] -= gf * xi;
                    fy[i] -= gf * yi;
                }
            }
        }
    }
}

pub(super) fn attraction_2d_interleaved<S: Scalar>(
    xs: &[S],
    ys: &[S],
    params: &ForceAtlas2AttractionParams<'_>,
    forces: &mut [f64],
) {
    let n = xs.len();
    let prevent_overlap = params.prevent_overlap;
    let linlog = params.linlog_mode;
    for idx in 0..params.edges_u.len() {
        let u = params.edges_u[idx] as usize;
        let v = params.edges_v[idx] as usize;
        let w = params.edges_w[idx];
        if w == 0.0 {
            continue;
        }
        let dx = xs[v].to_f64() - xs[u].to_f64();
        let dy = ys[v].to_f64() - ys[u].to_f64();
        let factor = edge_attraction_factor(
            dx * dx + dy * dy,
            params.node_radii[u] + params.node_radii[v],
            w,
            prevent_overlap,
            linlog,
        );
        if factor == 0.0 {
            continue;
        }
        let ax = factor * dx;
        let ay = factor * dy;
        forces[2 * u] += ax;
        forces[2 * u + 1] += ay;
        forces[2 * v] -= ax;
        forces[2 * v + 1] -= ay;
    }

    if params.gravity > 0.0 {
        let g = params.gravity;
        if params.strong_gravity {
            for i in 0..n {
                let gf = g * params.masses[i];
                forces[2 * i] -= gf * xs[i].to_f64();
                forces[2 * i + 1] -= gf * ys[i].to_f64();
            }
        } else {
            for i in 0..n {
                let xi = xs[i].to_f64();
                let yi = ys[i].to_f64();
                let d = xi.hypot(yi);
                if d > 1e-12 {
                    let gf = (g * params.masses[i]) / d;
                    forces[2 * i] -= gf * xi;
                    forces[2 * i + 1] -= gf * yi;
                }
            }
        }
    }
}

pub(super) fn attraction_3d<S: Scalar>(
    xs: &[S],
    ys: &[S],
    zs: &[S],
    params: &ForceAtlas2AttractionParams<'_>,
    forces: &mut [f64],
) {
    let n = xs.len();
    let prevent_overlap = params.prevent_overlap;
    let linlog = params.linlog_mode;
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
        let factor = edge_attraction_factor(
            dx * dx + dy * dy + dz * dz,
            params.node_radii[u] + params.node_radii[v],
            w,
            prevent_overlap,
            linlog,
        );
        if factor == 0.0 {
            continue;
        }
        let ax = factor * dx;
        let ay = factor * dy;
        let az = factor * dz;
        forces[3 * u] += ax;
        forces[3 * u + 1] += ay;
        forces[3 * u + 2] += az;
        forces[3 * v] -= ax;
        forces[3 * v + 1] -= ay;
        forces[3 * v + 2] -= az;
    }

    if params.gravity > 0.0 {
        let g = params.gravity;
        if params.strong_gravity {
            for i in 0..n {
                let gf = g * params.masses[i];
                forces[3 * i] -= gf * xs[i].to_f64();
                forces[3 * i + 1] -= gf * ys[i].to_f64();
                forces[3 * i + 2] -= gf * zs[i].to_f64();
            }
        } else {
            for i in 0..n {
                let xi = xs[i].to_f64();
                let yi = ys[i].to_f64();
                let zi = zs[i].to_f64();
                let d = (xi * xi + yi * yi + zi * zi).sqrt();
                if d > 1e-12 {
                    let gf = (g * params.masses[i]) / d;
                    forces[3 * i] -= gf * xi;
                    forces[3 * i + 1] -= gf * yi;
                    forces[3 * i + 2] -= gf * zi;
                }
            }
        }
    }
}

pub(super) fn attraction_3d_soa<S: Scalar>(
    xs: &[S],
    ys: &[S],
    zs: &[S],
    params: &ForceAtlas2AttractionParams<'_>,
    fx: &mut [f64],
    fy: &mut [f64],
    fz: &mut [f64],
) {
    let n = xs.len();
    let prevent_overlap = params.prevent_overlap;
    let linlog = params.linlog_mode;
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
        let factor = edge_attraction_factor(
            dx * dx + dy * dy + dz * dz,
            params.node_radii[u] + params.node_radii[v],
            w,
            prevent_overlap,
            linlog,
        );
        if factor == 0.0 {
            continue;
        }
        let ax = factor * dx;
        let ay = factor * dy;
        let az = factor * dz;
        fx[u] += ax;
        fy[u] += ay;
        fz[u] += az;
        fx[v] -= ax;
        fy[v] -= ay;
        fz[v] -= az;
    }

    if params.gravity > 0.0 {
        let g = params.gravity;
        if params.strong_gravity {
            for i in 0..n {
                let gf = g * params.masses[i];
                fx[i] -= gf * xs[i].to_f64();
                fy[i] -= gf * ys[i].to_f64();
                fz[i] -= gf * zs[i].to_f64();
            }
        } else {
            for i in 0..n {
                let xi = xs[i].to_f64();
                let yi = ys[i].to_f64();
                let zi = zs[i].to_f64();
                let d = (xi * xi + yi * yi + zi * zi).sqrt();
                if d > 1e-12 {
                    let gf = (g * params.masses[i]) / d;
                    fx[i] -= gf * xi;
                    fy[i] -= gf * yi;
                    fz[i] -= gf * zi;
                }
            }
        }
    }
}

pub(super) fn attraction_nd<S: Scalar>(
    coords: &[S],
    n: usize,
    dims: usize,
    params: &ForceAtlas2AttractionParams<'_>,
    forces: &mut [f64],
) {
    let prevent_overlap = params.prevent_overlap;
    let linlog = params.linlog_mode;
    for idx in 0..params.edges_u.len() {
        let u = params.edges_u[idx] as usize;
        let v = params.edges_v[idx] as usize;
        let w = params.edges_w[idx];
        if w == 0.0 {
            continue;
        }
        let base_u = u * dims;
        let base_v = v * dims;
        let mut dist_sq = 0.0_f64;
        for axis in 0..dims {
            let delta = coords[base_v + axis].to_f64() - coords[base_u + axis].to_f64();
            dist_sq += delta * delta;
        }
        let factor = edge_attraction_factor(
            dist_sq,
            params.node_radii[u] + params.node_radii[v],
            w,
            prevent_overlap,
            linlog,
        );
        if factor == 0.0 {
            continue;
        }
        for axis in 0..dims {
            let a = factor * (coords[base_v + axis].to_f64() - coords[base_u + axis].to_f64());
            forces[base_u + axis] += a;
            forces[base_v + axis] -= a;
        }
    }

    if params.gravity > 0.0 {
        let g = params.gravity;
        if params.strong_gravity {
            for (i, &mi) in params.masses.iter().enumerate().take(n) {
                let gf = g * mi;
                let base = i * dims;
                for axis in 0..dims {
                    forces[base + axis] -= gf * coords[base + axis].to_f64();
                }
            }
        } else {
            for (i, &mi) in params.masses.iter().enumerate().take(n) {
                let base = i * dims;
                let mut dist_sq = 0.0_f64;
                for axis in 0..dims {
                    let c = coords[base + axis].to_f64();
                    dist_sq += c * c;
                }
                let dist = dist_sq.sqrt();
                if dist > 1e-12 {
                    let gf = (g * mi) / dist;
                    for axis in 0..dims {
                        forces[base + axis] -= gf * coords[base + axis].to_f64();
                    }
                }
            }
        }
    }
}
