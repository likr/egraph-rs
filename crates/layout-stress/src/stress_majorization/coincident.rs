use std::f64::consts::TAU;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn pair_seed(i: usize, j: usize, axis: usize) -> u64 {
    let (a, b) = if i <= j {
        (i as u64, j as u64)
    } else {
        (j as u64, i as u64)
    };
    let h = splitmix64(a.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ b.wrapping_add(1));
    splitmix64(
        h ^ ((axis as u64)
            .wrapping_add(1)
            .wrapping_mul(0x517c_c1b7_2722_0a95)),
    )
}

#[inline]
fn unit_f64_signed(bits: u64) -> f64 {
    let u = ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u - 1.0
}

#[inline]
pub(super) fn coincident_pair_dir_2d(i: usize, j: usize) -> (f64, f64) {
    let u = ((pair_seed(i, j, 0) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let (s, c) = (TAU * u).sin_cos();
    (c, s)
}

#[inline]
pub(super) fn coincident_pair_dir_3d(i: usize, j: usize) -> (f64, f64, f64) {
    let u = ((pair_seed(i, j, 0) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let v = ((pair_seed(i, j, 1) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let z = 2.0 * u - 1.0;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let (s, c) = (TAU * v).sin_cos();
    (r * c, r * s, z)
}

#[inline]
pub(super) fn coincident_pair_dir_nd_into(i: usize, j: usize, out: &mut [f64]) {
    let d = out.len();
    if d == 0 {
        return;
    }
    if d == 1 {
        out[0] = if (pair_seed(i, j, 0) & 1) == 0 {
            1.0
        } else {
            -1.0
        };
        return;
    }
    if d == 2 {
        let (x, y) = coincident_pair_dir_2d(i, j);
        out[0] = x;
        out[1] = y;
        return;
    }
    if d == 3 {
        let (x, y, z) = coincident_pair_dir_3d(i, j);
        out[0] = x;
        out[1] = y;
        out[2] = z;
        return;
    }
    let mut norm_sq = 0.0_f64;
    for (axis, slot) in out.iter_mut().enumerate() {
        let val = unit_f64_signed(pair_seed(i, j, axis));
        *slot = val;
        norm_sq += val * val;
    }
    if norm_sq > 0.0 && norm_sq.is_finite() {
        let inv = 1.0 / norm_sq.sqrt();
        for slot in out.iter_mut() {
            *slot *= inv;
        }
    } else {
        out.fill(0.0);
        out[0] = 1.0;
    }
}
