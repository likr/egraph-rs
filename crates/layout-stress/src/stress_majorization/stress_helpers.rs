use egraph_core::{CoreError, CoreResult, EuclideanLayout, EuclideanStorageRef, Scalar};

#[inline]
pub(super) fn norm3_f64(dx: f64, dy: f64, dz: f64) -> f64 {
    let m = dx.abs().max(dy.abs()).max(dz.abs());
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    let sx = dx / m;
    let sy = dy / m;
    let sz = dz / m;
    m * (sx * sx + sy * sy + sz * sz).sqrt()
}

#[inline]
fn euclid_norm_diff_flat<S: Scalar>(coords: &[S], d: usize, i: usize, j: usize) -> f64 {
    let base_i = i * d;
    let base_j = j * d;
    let mut sum_sq = 0.0_f64;
    for a in 0..d {
        let diff = coords[base_i + a].to_f64() - coords[base_j + a].to_f64();
        sum_sq += diff * diff;
    }
    if sum_sq.is_finite() {
        return sum_sq.sqrt();
    }
    let mut max_abs = 0.0_f64;
    for a in 0..d {
        let abs_d = (coords[base_i + a].to_f64() - coords[base_j + a].to_f64()).abs();
        if abs_d > max_abs {
            max_abs = abs_d;
        }
    }
    if !max_abs.is_finite() || max_abs == 0.0 {
        return max_abs;
    }
    let mut scaled_sq = 0.0_f64;
    for a in 0..d {
        let r = (coords[base_i + a].to_f64() - coords[base_j + a].to_f64()) / max_abs;
        scaled_sq += r * r;
    }
    max_abs * scaled_sq.sqrt()
}

#[inline]
pub(super) fn euclid_norm_diff_axis_major(
    sol: &[f64],
    n: usize,
    d: usize,
    i: usize,
    j: usize,
) -> f64 {
    let mut sum_sq = 0.0_f64;
    for a in 0..d {
        let off = a * n;
        let diff = sol[off + i] - sol[off + j];
        sum_sq += diff * diff;
    }
    if sum_sq.is_finite() {
        return sum_sq.sqrt();
    }
    let mut max_abs = 0.0_f64;
    for a in 0..d {
        let off = a * n;
        let abs_d = (sol[off + i] - sol[off + j]).abs();
        if abs_d > max_abs {
            max_abs = abs_d;
        }
    }
    if !max_abs.is_finite() || max_abs == 0.0 {
        return max_abs;
    }
    let mut scaled_sq = 0.0_f64;
    for a in 0..d {
        let off = a * n;
        let r = (sol[off + i] - sol[off + j]) / max_abs;
        scaled_sq += r * r;
    }
    max_abs * scaled_sq.sqrt()
}

fn compute_stress_2d<S: Scalar>(
    n: usize,
    dists: &[f64],
    weights: &[f64],
    xs: &[S],
    ys: &[S],
) -> f64 {
    let mut total = 0.0_f64;
    for i in 0..n {
        let xi = xs[i].to_f64();
        let yi = ys[i].to_f64();
        let row_off = i * n;
        for j in (i + 1)..n {
            let w = weights[row_off + j];
            if w <= 0.0 {
                continue;
            }
            let d_target = dists[row_off + j];
            let norm = (xi - xs[j].to_f64()).hypot(yi - ys[j].to_f64());
            let diff = norm - d_target;
            total += w * diff * diff;
        }
    }
    total
}

fn compute_stress_3d<S: Scalar>(
    n: usize,
    dists: &[f64],
    weights: &[f64],
    xs: &[S],
    ys: &[S],
    zs: &[S],
) -> f64 {
    let mut total = 0.0_f64;
    for i in 0..n {
        let xi = xs[i].to_f64();
        let yi = ys[i].to_f64();
        let zi = zs[i].to_f64();
        let row_off = i * n;
        for j in (i + 1)..n {
            let w = weights[row_off + j];
            if w <= 0.0 {
                continue;
            }
            let d_target = dists[row_off + j];
            let norm = norm3_f64(
                xi - xs[j].to_f64(),
                yi - ys[j].to_f64(),
                zi - zs[j].to_f64(),
            );
            let diff = norm - d_target;
            total += w * diff * diff;
        }
    }
    total
}

fn compute_stress_nd_slice<S: Scalar>(
    n: usize,
    dists: &[f64],
    weights: &[f64],
    coords: &[S],
    d: usize,
) -> f64 {
    let mut total = 0.0_f64;
    for i in 0..n {
        let row_off = i * n;
        for j in (i + 1)..n {
            let w = weights[row_off + j];
            if w <= 0.0 {
                continue;
            }
            let d_target = dists[row_off + j];
            let norm = euclid_norm_diff_flat(coords, d, i, j);
            let diff = norm - d_target;
            total += w * diff * diff;
        }
    }
    total
}

pub(super) fn compute_stress_euclidean<L: EuclideanLayout>(
    n: usize,
    dists: &[f64],
    weights: &[f64],
    layout: &L,
) -> CoreResult<f64> {
    let total = match layout.as_euclidean_storage() {
        EuclideanStorageRef::Soa2d { x, y } => compute_stress_2d(n, dists, weights, x, y),
        EuclideanStorageRef::Soa3d { x, y, z } => compute_stress_3d(n, dists, weights, x, y, z),
        EuclideanStorageRef::FlatNd { coords, dims, .. } => {
            compute_stress_nd_slice(n, dists, weights, coords, dims)
        }
    };
    if !total.is_finite() {
        return Err(CoreError::non_finite(
            "StressMajorizationSolver::compute_stress",
        ));
    }
    Ok(total)
}
