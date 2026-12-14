use crate::Complex32;

#[inline(always)]
pub(super) fn self_z_cubic_f32(wu: &[f32; 4], wv: &[f32; 4], k1_rows: &[[f32; 4]; 4]) -> f64 {
    let au0 = wu[0] * wu[0] + wu[1] * wu[1] + wu[2] * wu[2] + wu[3] * wu[3];
    let au1 = 2.0 * (wu[0] * wu[1] + wu[1] * wu[2] + wu[2] * wu[3]);
    let au2 = 2.0 * (wu[0] * wu[2] + wu[1] * wu[3]);
    let au3 = 2.0 * (wu[0] * wu[3]);
    let av0 = wv[0] * wv[0] + wv[1] * wv[1] + wv[2] * wv[2] + wv[3] * wv[3];
    let av1 = 2.0 * (wv[0] * wv[1] + wv[1] * wv[2] + wv[2] * wv[3]);
    let av2 = 2.0 * (wv[0] * wv[2] + wv[1] * wv[3]);
    let av3 = 2.0 * (wv[0] * wv[3]);
    let r0 = k1_rows[0][0] * av0 + k1_rows[0][1] * av1 + k1_rows[0][2] * av2 + k1_rows[0][3] * av3;
    let r1 = k1_rows[1][0] * av0 + k1_rows[1][1] * av1 + k1_rows[1][2] * av2 + k1_rows[1][3] * av3;
    let r2 = k1_rows[2][0] * av0 + k1_rows[2][1] * av1 + k1_rows[2][2] * av2 + k1_rows[2][3] * av3;
    let r3 = k1_rows[3][0] * av0 + k1_rows[3][1] * av1 + k1_rows[3][2] * av2 + k1_rows[3][3] * av3;
    f64::from(au0 * r0 + au1 * r1 + au2 * r2 + au3 * r3)
}

#[inline(always)]
pub(super) fn read_cubic_real_row(
    grid_r2c: &[Complex32],
    row: usize,
    u_start: usize,
    stride: usize,
) -> [f32; 4] {
    let base = row * stride;
    let c = base + (u_start >> 1);
    let s0 = grid_r2c[c];
    let s1 = grid_r2c[c + 1];
    if (u_start & 1) == 0 {
        [s0.re, s0.im, s1.re, s1.im]
    } else {
        let s2 = grid_r2c[c + 2];
        [s0.im, s1.re, s1.im, s2.re]
    }
}
