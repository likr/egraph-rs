#[inline]
pub(super) fn accumulate_k3_r3(
    u_slice: &[u32],
    v_slice: &[u32],
    scale: f64,
    xy_r: &[[f64; 3]],
    attr_x: &mut [f64],
    attr_y: &mut [f64],
) {
    let len = u_slice.len();
    let chunks = len / 4;
    let rem_start = chunks * 4;

    for k in 0..chunks {
        let base = k * 4;
        let u0 = u_slice[base] as usize;
        let v0 = v_slice[base] as usize;
        let u1 = u_slice[base + 1] as usize;
        let v1 = v_slice[base + 1] as usize;
        let u2 = u_slice[base + 2] as usize;
        let v2 = v_slice[base + 2] as usize;
        let u3 = u_slice[base + 3] as usize;
        let v3 = v_slice[base + 3] as usize;

        let a0 = xy_r[u0];
        let b0 = xy_r[v0];
        let a1 = xy_r[u1];
        let b1 = xy_r[v1];
        let a2 = xy_r[u2];
        let b2 = xy_r[v2];
        let a3 = xy_r[u3];
        let b3 = xy_r[v3];

        let dx0 = a0[0] - b0[0];
        let dy0 = a0[1] - b0[1];
        let dx1 = a1[0] - b1[0];
        let dy1 = a1[1] - b1[1];
        let dx2 = a2[0] - b2[0];
        let dy2 = a2[1] - b2[1];
        let dx3 = a3[0] - b3[0];
        let dy3 = a3[1] - b3[1];

        let m0 = scale * (a0[2] + b0[2]) / (1.0 + dx0 * dx0 + dy0 * dy0);
        let m1 = scale * (a1[2] + b1[2]) / (1.0 + dx1 * dx1 + dy1 * dy1);
        let m2 = scale * (a2[2] + b2[2]) / (1.0 + dx2 * dx2 + dy2 * dy2);
        let m3 = scale * (a3[2] + b3[2]) / (1.0 + dx3 * dx3 + dy3 * dy3);

        let fx0 = m0 * dx0;
        let fy0 = m0 * dy0;
        let fx1 = m1 * dx1;
        let fy1 = m1 * dy1;
        let fx2 = m2 * dx2;
        let fy2 = m2 * dy2;
        let fx3 = m3 * dx3;
        let fy3 = m3 * dy3;

        attr_x[u0] += fx0;
        attr_y[u0] += fy0;
        attr_x[v0] -= fx0;
        attr_y[v0] -= fy0;

        attr_x[u1] += fx1;
        attr_y[u1] += fy1;
        attr_x[v1] -= fx1;
        attr_y[v1] -= fy1;

        attr_x[u2] += fx2;
        attr_y[u2] += fy2;
        attr_x[v2] -= fx2;
        attr_y[v2] -= fy2;

        attr_x[u3] += fx3;
        attr_y[u3] += fy3;
        attr_x[v3] -= fx3;
        attr_y[v3] -= fy3;
    }

    for k in rem_start..len {
        let u = u_slice[k] as usize;
        let v = v_slice[k] as usize;
        let a = xy_r[u];
        let b = xy_r[v];
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let m = scale * (a[2] + b[2]) / (1.0 + dx * dx + dy * dy);
        let fx = m * dx;
        let fy = m * dy;
        attr_x[u] += fx;
        attr_y[u] += fy;
        attr_x[v] -= fx;
        attr_y[v] -= fy;
    }
}

#[inline]
pub(super) fn accumulate_k3_r3_weighted(
    u_slice: &[u32],
    v_slice: &[u32],
    weights: &[f32],
    scale: f64,
    xy_r: &[[f64; 3]],
    attr_x: &mut [f64],
    attr_y: &mut [f64],
) {
    for ((&u, &v), &w) in u_slice.iter().zip(v_slice.iter()).zip(weights.iter()) {
        let ui = u as usize;
        let vi = v as usize;
        let a = xy_r[ui];
        let b = xy_r[vi];
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let m = scale * (w as f64) * (a[2] + b[2]) / (1.0 + dx * dx + dy * dy);
        let fx = m * dx;
        let fy = m * dy;
        attr_x[ui] += fx;
        attr_y[ui] += fy;
        attr_x[vi] -= fx;
        attr_y[vi] -= fy;
    }
}

#[inline]
pub(super) fn accumulate_k3_r4(
    u_slice: &[u32],
    v_slice: &[u32],
    scale: f64,
    xy_r: &[[f64; 4]],
    attr_x: &mut [f64],
    attr_y: &mut [f64],
) {
    let len = u_slice.len();
    let chunks = len / 4;
    let rem_start = chunks * 4;

    for k in 0..chunks {
        let base = k * 4;
        let u0 = u_slice[base] as usize;
        let v0 = v_slice[base] as usize;
        let u1 = u_slice[base + 1] as usize;
        let v1 = v_slice[base + 1] as usize;
        let u2 = u_slice[base + 2] as usize;
        let v2 = v_slice[base + 2] as usize;
        let u3 = u_slice[base + 3] as usize;
        let v3 = v_slice[base + 3] as usize;

        let a0 = xy_r[u0];
        let b0 = xy_r[v0];
        let a1 = xy_r[u1];
        let b1 = xy_r[v1];
        let a2 = xy_r[u2];
        let b2 = xy_r[v2];
        let a3 = xy_r[u3];
        let b3 = xy_r[v3];

        let dx0 = a0[0] - b0[0];
        let dy0 = a0[1] - b0[1];
        let dx1 = a1[0] - b1[0];
        let dy1 = a1[1] - b1[1];
        let dx2 = a2[0] - b2[0];
        let dy2 = a2[1] - b2[1];
        let dx3 = a3[0] - b3[0];
        let dy3 = a3[1] - b3[1];

        let m0 = scale * (a0[3] * b0[3]) * (a0[2] + b0[2]) / (1.0 + dx0 * dx0 + dy0 * dy0);
        let m1 = scale * (a1[3] * b1[3]) * (a1[2] + b1[2]) / (1.0 + dx1 * dx1 + dy1 * dy1);
        let m2 = scale * (a2[3] * b2[3]) * (a2[2] + b2[2]) / (1.0 + dx2 * dx2 + dy2 * dy2);
        let m3 = scale * (a3[3] * b3[3]) * (a3[2] + b3[2]) / (1.0 + dx3 * dx3 + dy3 * dy3);

        let fx0 = m0 * dx0;
        let fy0 = m0 * dy0;
        let fx1 = m1 * dx1;
        let fy1 = m1 * dy1;
        let fx2 = m2 * dx2;
        let fy2 = m2 * dy2;
        let fx3 = m3 * dx3;
        let fy3 = m3 * dy3;

        attr_x[u0] += fx0;
        attr_y[u0] += fy0;
        attr_x[v0] -= fx0;
        attr_y[v0] -= fy0;

        attr_x[u1] += fx1;
        attr_y[u1] += fy1;
        attr_x[v1] -= fx1;
        attr_y[v1] -= fy1;

        attr_x[u2] += fx2;
        attr_y[u2] += fy2;
        attr_x[v2] -= fx2;
        attr_y[v2] -= fy2;

        attr_x[u3] += fx3;
        attr_y[u3] += fy3;
        attr_x[v3] -= fx3;
        attr_y[v3] -= fy3;
    }

    for k in rem_start..len {
        let u = u_slice[k] as usize;
        let v = v_slice[k] as usize;
        let a = xy_r[u];
        let b = xy_r[v];
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let m = scale * (a[3] * b[3]) * (a[2] + b[2]) / (1.0 + dx * dx + dy * dy);
        let fx = m * dx;
        let fy = m * dy;
        attr_x[u] += fx;
        attr_y[u] += fy;
        attr_x[v] -= fx;
        attr_y[v] -= fy;
    }
}

#[inline]
pub(super) fn accumulate_k3_r4_weighted(
    u_slice: &[u32],
    v_slice: &[u32],
    weights: &[f32],
    scale: f64,
    xy_r: &[[f64; 4]],
    attr_x: &mut [f64],
    attr_y: &mut [f64],
) {
    for ((&u, &v), &w) in u_slice.iter().zip(v_slice.iter()).zip(weights.iter()) {
        let ui = u as usize;
        let vi = v as usize;
        let a = xy_r[ui];
        let b = xy_r[vi];
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let m = scale * (w as f64) * (a[3] * b[3]) * (a[2] + b[2]) / (1.0 + dx * dx + dy * dy);
        let fx = m * dx;
        let fy = m * dy;
        attr_x[ui] += fx;
        attr_y[ui] += fy;
        attr_x[vi] -= fx;
        attr_y[vi] -= fy;
    }
}
