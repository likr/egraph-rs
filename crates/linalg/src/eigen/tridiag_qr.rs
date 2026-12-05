use egraph_core::{CoreError, CoreResult};

/// Computes all eigenpairs `(eigenvalues, row_major_eigenvectors)` of an $n \times n$ symmetric
/// matrix using Householder tridiagonalization (`tred2`) and implicit QL shifts (`tql2`),
/// sorted in ascending eigenvalue order.
///
/// Matches [`super::symmetric_eigen_jacobi`] output layout (`eigenvalues` ascending, eigenvector
/// column `mode` stored at `vectors[row * n + mode]`) in $O(n^3)$ time with unit-stride sweeps.
pub fn symmetric_eigen_tridiagonal_qr(
    a_row_major: &[f64],
    n: usize,
) -> CoreResult<(Vec<f64>, Vec<f64>)> {
    let expected = n
        .checked_mul(n)
        .ok_or_else(|| CoreError::invalid_input("symmetric_eigen_tridiagonal_qr size overflow"))?;
    if a_row_major.len() != expected {
        return Err(CoreError::dimension_mismatch(
            expected,
            a_row_major.len(),
            "symmetric_eigen_tridiagonal_qr::a_row_major",
        ));
    }
    if a_row_major.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::non_finite(
            "symmetric_eigen_tridiagonal_qr::a_row_major",
        ));
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if n == 1 {
        return Ok((vec![a_row_major[0]], vec![1.0]));
    }

    let mut z = vec![0.0_f64; expected];
    for i in 0..n {
        z[i * n + i] = a_row_major[i * n + i];
        for j in (i + 1)..n {
            let sym = 0.5 * (a_row_major[i * n + j] + a_row_major[j * n + i]);
            z[i * n + j] = sym;
            z[j * n + i] = sym;
        }
    }

    let mut d = vec![0.0_f64; n];
    let mut e = vec![0.0_f64; n];

    // EISPACK `tred2`: reduce symmetric `z` to tridiagonal `(d, e)` and accumulate `Q` in `z`.
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0_f64;
        let mut scale = 0.0_f64;
        if l > 0 {
            for k in 0..=l {
                scale += z[i * n + k].abs();
            }
        }
        if scale == 0.0 {
            e[i] = z[i * n + l];
        } else {
            let inv_scale = 1.0 / scale;
            for k in 0..=l {
                let v = z[i * n + k] * inv_scale;
                z[i * n + k] = v;
                h += v * v;
            }
            let f = z[i * n + l];
            let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
            e[i] = scale * g;
            h -= f * g;
            z[i * n + l] = f - g;
            let mut f_acc = 0.0_f64;
            let inv_h = 1.0 / h;
            for j in 0..=l {
                z[j * n + i] = z[i * n + j] * inv_h;
                let mut g_acc = 0.0_f64;
                for k in 0..=j {
                    g_acc += z[j * n + k] * z[i * n + k];
                }
                for k in (j + 1)..=l {
                    g_acc += z[k * n + j] * z[i * n + k];
                }
                let ej = g_acc * inv_h;
                e[j] = ej;
                f_acc += ej * z[i * n + j];
            }
            let hh = f_acc / (h + h);
            for j in 0..=l {
                let f = z[i * n + j];
                let g = e[j] - hh * f;
                e[j] = g;
                for k in 0..=j {
                    z[j * n + k] -= f * e[k] + g * z[i * n + k];
                }
            }
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;

    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0_f64;
                for k in 0..i {
                    g += z[i * n + k] * z[k * n + j];
                }
                for k in 0..i {
                    z[k * n + j] -= g * z[k * n + i];
                }
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
        for j in 0..i {
            z[j * n + i] = 0.0;
            z[i * n + j] = 0.0;
        }
    }

    // Transpose `Q` so column vectors become contiguous rows in `q_t` during `tql2` sweeps.
    let mut q_t = vec![0.0_f64; expected];
    for r in 0..n {
        for c in 0..n {
            q_t[c * n + r] = z[r * n + c];
        }
    }

    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    let mut f = 0.0_f64;
    let mut tst1 = 0.0_f64;
    for l in 0..n {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n - 1 {
            let tst2 = tst1 + e[m].abs();
            if tst2 == tst1 {
                break;
            }
            m += 1;
        }
        if m != l {
            let mut iter = 0usize;
            loop {
                if iter >= 60 {
                    return Err(CoreError::numerical_breakdown(
                        "symmetric_eigen_tridiagonal_qr failed to converge within 60 iterations",
                    ));
                }
                iter += 1;

                let mut g = d[l];
                let p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                let denom = p + if p >= 0.0 { r } else { -r };
                d[l] = e[l] / denom;
                d[l + 1] = e[l] * denom;
                let dl1 = d[l + 1];
                let h = g - d[l];
                for dk in &mut d[(l + 2)..n] {
                    *dk -= h;
                }
                f += h;

                let mut p = d[m];
                let mut c = 1.0_f64;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = 0.0_f64;
                let mut s2 = 0.0_f64;

                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    let h = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    if r == 0.0 {
                        c = 1.0;
                        s = 0.0;
                    } else {
                        s = e[i] / r;
                        c = p / r;
                    }
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);

                    // Apply Givens rotation across contiguous rows `i` and `i + 1` of `q_t`.
                    let off_i = i * n;
                    let off_i1 = (i + 1) * n;
                    // SAFETY: `off_i + n <= q_t.len()` and `off_i1 + n <= q_t.len()` since `i + 1 < n`.
                    unsafe {
                        let p_i = q_t.as_mut_ptr().add(off_i);
                        let p_i1 = q_t.as_mut_ptr().add(off_i1);
                        for k in 0..n {
                            let vi = *p_i.add(k);
                            let vi1 = *p_i1.add(k);
                            *p_i.add(k) = c * vi - s * vi1;
                            *p_i1.add(k) = s * vi + c * vi1;
                        }
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                let tst2 = tst1 + e[l].abs();
                if tst2 <= tst1 {
                    break;
                }
            }
        }
        d[l] += f;
    }

    for dl in &mut d {
        if *dl == -0.0 {
            *dl = 0.0;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[i].total_cmp(&d[j]).then_with(|| i.cmp(&j)));

    let mut lambdas = Vec::with_capacity(n);
    let mut vectors = vec![0.0_f64; expected];
    for (mode, &orig) in order.iter().enumerate() {
        lambdas.push(d[orig]);
        let src = &q_t[orig * n..(orig + 1) * n];
        for row in 0..n {
            vectors[row * n + mode] = src[row];
        }
    }

    Ok((lambdas, vectors))
}

#[cfg(test)]
mod tests {
    use super::symmetric_eigen_tridiagonal_qr;
    use crate::symmetric_eigen_jacobi;

    #[test]
    fn test_tridiagonal_qr_matches_jacobi_on_dense_and_degenerate_matrices() {
        for n in [0usize, 1, 2, 5, 16, 48] {
            let mut a = vec![0.0_f64; n * n];
            for i in 0..n {
                for j in i..n {
                    let v = ((i * 17 + j * 31 + 7) % 97) as f64 / 19.0 - 2.3;
                    a[i * n + j] = v;
                    a[j * n + i] = v;
                }
            }
            let (l_qr, v_qr) = symmetric_eigen_tridiagonal_qr(&a, n).unwrap();
            let (l_jac, _) = symmetric_eigen_jacobi(&a, n, 120, 1e-12).unwrap();
            assert_eq!(l_qr.len(), l_jac.len());
            for (x, y) in l_qr.iter().zip(l_jac.iter()) {
                assert!((x - y).abs() <= 1e-9, "mismatch {x} vs {y}");
            }
            for mode in 0..n {
                let mut norm_sq = 0.0;
                for r in 0..n {
                    let mut av = 0.0;
                    for c in 0..n {
                        av += a[r * n + c] * v_qr[c * n + mode];
                    }
                    let diff = av - l_qr[mode] * v_qr[r * n + mode];
                    norm_sq += diff * diff;
                }
                assert!(norm_sq.sqrt() <= 1e-8, "residual {norm_sq} for mode {mode}");
            }
        }
        let zero = vec![0.0_f64; 16];
        let (lz, _) = symmetric_eigen_tridiagonal_qr(&zero, 4).unwrap();
        assert_eq!(lz, vec![0.0; 4]);
    }
}
