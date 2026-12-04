use egraph_core::{
    CoreError, CoreResult, DeterministicRng, EuclideanLayout, EuclideanStorageMut, Layout2d, Scalar,
};

use super::normalize::next_gaussian_pair;
use super::normalize_robust::{gaussian_radial_quantile, median_of_slice, quantile_of_slice};

fn per_axis_normalize_slice<S: Scalar>(
    axis: &mut [S],
    target_std: f64,
    quantile: f64,
    gauss_factor: f64,
    scratch: &mut Vec<f64>,
    rng: &mut DeterministicRng,
) {
    let n = axis.len();
    for val in axis.iter_mut() {
        if !val.is_finite() {
            *val = S::from_f64(next_gaussian_pair(rng).0);
        }
    }
    if n == 1 {
        axis[0] = S::ZERO;
        return;
    }

    scratch.clear();
    scratch.extend(axis.iter().map(|v| v.to_f64()));
    let center = median_of_slice(scratch);

    scratch.clear();
    scratch.extend(axis.iter().map(|v| (v.to_f64() - center).abs()));
    let q_axis = quantile_of_slice(scratch, quantile);
    let mut sigma = q_axis / gauss_factor;

    if !sigma.is_finite() || sigma < 1e-12 {
        let mut sum_sq = 0.0_f64;
        for val in axis.iter() {
            let diff = val.to_f64() - center;
            sum_sq += diff * diff;
        }
        let axis_std = (sum_sq / (n as f64)).sqrt();
        if axis_std.is_finite() && axis_std >= 1e-12 {
            sigma = axis_std;
        } else {
            let mut g_sum = 0.0_f64;
            scratch.clear();
            for _ in 0..n {
                let g = next_gaussian_pair(rng).0;
                scratch.push(g);
                g_sum += g;
            }
            let g_mean = g_sum / (n as f64);
            let mut g_sum_sq = 0.0_f64;
            for &g in scratch.iter() {
                let diff = g - g_mean;
                g_sum_sq += diff * diff;
            }
            let g_std = (g_sum_sq / (n as f64)).sqrt();
            if !g_std.is_finite() || g_std < 1e-12 {
                axis.fill(S::ZERO);
                return;
            }
            let scale = target_std / g_std;
            for (dst, &g) in axis.iter_mut().zip(scratch.iter()) {
                *dst = S::from_f64((g - g_mean) * scale);
            }
            return;
        }
    }

    let scale = target_std / sigma;
    for val in axis.iter_mut() {
        *val = S::from_f64((val.to_f64() - center) * scale);
    }
}

/// Sanitizes non-finite entries and independently centers and scales each coordinate axis using
/// its median and Gaussian-calibrated absolute deviation quantile
/// $\hat{\sigma}_d = q_{\mathrm{axis}} / \Phi^{-1}((1 + \mathrm{quantile}) / 2)$ so core spread
/// along every axis matches `target_std` even under extreme anisotropic aspect ratios or outliers.
///
/// For any axis whose quantile scale collapses (`< 1e-12`), falls back to that axis's standard
/// deviation around its median, and deterministically to Gaussian coordinates from `seed` if that
/// axis has collapsed completely.
pub fn per_axis_robust_normalize_euclidean_layout<L: EuclideanLayout + ?Sized>(
    layout: &mut L,
    target_std: f64,
    quantile: f64,
    seed: u64,
) -> CoreResult<()> {
    if !target_std.is_finite() || !L::Scalar::from_f64(target_std).is_finite() {
        return Err(CoreError::non_finite(
            "per_axis_robust_normalize_euclidean_layout::target_std",
        ));
    }
    if target_std <= 0.0 {
        return Err(CoreError::invalid_input(
            "target_std must be strictly positive",
        ));
    }
    if !quantile.is_finite() {
        return Err(CoreError::non_finite(
            "per_axis_robust_normalize_euclidean_layout::quantile",
        ));
    }
    if quantile <= 0.0 || quantile >= 1.0 {
        return Err(CoreError::invalid_input(
            "quantile must be strictly in (0, 1)",
        ));
    }

    let n = layout.len();
    if n == 0 {
        return Ok(());
    }

    let gauss_factor = gaussian_radial_quantile(1, quantile);
    let mut rng = DeterministicRng::from_seed_u64(seed);
    let mut scratch = Vec::with_capacity(n);

    match layout.as_euclidean_storage_mut() {
        EuclideanStorageMut::Soa2d { x, y } => {
            per_axis_normalize_slice(
                x,
                target_std,
                quantile,
                gauss_factor,
                &mut scratch,
                &mut rng,
            );
            per_axis_normalize_slice(
                y,
                target_std,
                quantile,
                gauss_factor,
                &mut scratch,
                &mut rng,
            );
        }
        EuclideanStorageMut::Soa3d { x, y, z } => {
            per_axis_normalize_slice(
                x,
                target_std,
                quantile,
                gauss_factor,
                &mut scratch,
                &mut rng,
            );
            per_axis_normalize_slice(
                y,
                target_std,
                quantile,
                gauss_factor,
                &mut scratch,
                &mut rng,
            );
            per_axis_normalize_slice(
                z,
                target_std,
                quantile,
                gauss_factor,
                &mut scratch,
                &mut rng,
            );
        }
        EuclideanStorageMut::FlatNd {
            coords,
            num_nodes,
            dims,
        } => {
            if num_nodes == 0 || dims == 0 {
                return Ok(());
            }
            let mut axis_buf = vec![0.0_f64; num_nodes];
            for axis in 0..dims {
                for i in 0..num_nodes {
                    axis_buf[i] = coords[i * dims + axis].to_f64();
                }
                per_axis_normalize_slice(
                    &mut axis_buf,
                    target_std,
                    quantile,
                    gauss_factor,
                    &mut scratch,
                    &mut rng,
                );
                for i in 0..num_nodes {
                    coords[i * dims + axis] = L::Scalar::from_f64(axis_buf[i]);
                }
            }
        }
    }
    Ok(())
}

/// Sanitizes non-finite entries and independently centers and scales `x` and `y` using per-axis
/// medians and Gaussian-calibrated absolute deviation quantiles
/// $\hat{\sigma}_d = q_{\mathrm{axis}} / \Phi^{-1}((1 + \mathrm{quantile}) / 2)$ so core spread
/// along each axis matches `target_std`.
pub fn per_axis_robust_normalize_layout_2d<S: Scalar>(
    layout: &mut Layout2d<S>,
    target_std: f64,
    quantile: f64,
    seed: u64,
) -> CoreResult<()> {
    per_axis_robust_normalize_euclidean_layout(layout, target_std, quantile, seed)
}
