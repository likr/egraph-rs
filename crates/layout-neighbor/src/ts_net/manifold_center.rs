use std::f64::consts::TAU;

use egraph_core::{
    ManifoldKind, ManifoldLayout2d, Scalar, cartesian_to_spherical, lorentz_log_map,
    poincare_log_map, spherical_log_map, spherical_to_cartesian, torus_delta,
};

pub(super) enum CompressionCenter {
    Origin,
    SphericalMean(Option<(f64, f64)>),
    TorusMean { mx: Option<f64>, my: Option<f64> },
    None,
}

impl CompressionCenter {
    pub(super) fn compute<S: Scalar>(layout: &ManifoldLayout2d<S>) -> Self {
        let n = layout.len();
        if n == 0 {
            return Self::None;
        }
        let n_f64 = n as f64;
        match layout.kind() {
            ManifoldKind::HyperbolicPoincare | ManifoldKind::HyperbolicLorentz => Self::Origin,
            ManifoldKind::Spherical => {
                let mut sx = 0.0_f64;
                let mut sy = 0.0_f64;
                let mut sz = 0.0_f64;
                for (&lon, &colat) in layout.x().iter().zip(layout.y().iter()) {
                    let p = spherical_to_cartesian(lon.to_f64(), colat.to_f64());
                    sx += p[0];
                    sy += p[1];
                    sz += p[2];
                }
                let norm = (sx * sx + sy * sy + sz * sz).sqrt();
                if norm > 1e-12 * n_f64 && norm.is_finite() {
                    let (mlon, mcolat) = cartesian_to_spherical(sx, sy, sz);
                    Self::SphericalMean(Some((mlon, mcolat)))
                } else {
                    Self::SphericalMean(None)
                }
            }
            ManifoldKind::Torus2d => {
                let mut cx = 0.0_f64;
                let mut sx = 0.0_f64;
                let mut cy = 0.0_f64;
                let mut sy = 0.0_f64;
                for (&x, &y) in layout.x().iter().zip(layout.y().iter()) {
                    let (sin_x, cos_x) = (TAU * x.to_f64()).sin_cos();
                    let (sin_y, cos_y) = (TAU * y.to_f64()).sin_cos();
                    cx += cos_x;
                    sx += sin_x;
                    cy += cos_y;
                    sy += sin_y;
                }
                let mx = if cx.hypot(sx) > 1e-12 * n_f64 {
                    Some((sx.atan2(cx) / TAU).rem_euclid(1.0))
                } else {
                    None
                };
                let my = if cy.hypot(sy) > 1e-12 * n_f64 {
                    Some((sy.atan2(cy) / TAU).rem_euclid(1.0))
                } else {
                    None
                };
                Self::TorusMean { mx, my }
            }
            _ => Self::None,
        }
    }

    pub(super) fn gradient_at<S: Scalar>(
        &self,
        layout: &ManifoldLayout2d<S>,
        idx: usize,
    ) -> (f64, f64) {
        let n_f64 = layout.len() as f64;
        let xi = layout.x()[idx].to_f64();
        let yi = layout.y()[idx].to_f64();
        let scale = layout.scale();
        match (self, layout.kind()) {
            (Self::Origin, ManifoldKind::HyperbolicPoincare) => {
                let (vx, vy) = poincare_log_map(xi, yi, 0.0, 0.0);
                (-scale * vx / n_f64, -scale * vy / n_f64)
            }
            (Self::Origin, ManifoldKind::HyperbolicLorentz) => {
                let (vx, vy) = lorentz_log_map(xi, yi, 0.0, 0.0);
                (-scale * vx / n_f64, -scale * vy / n_f64)
            }
            (Self::SphericalMean(Some((mlon, mcolat))), ManifoldKind::Spherical) => {
                let (vx, vy) = spherical_log_map(xi, yi, *mlon, *mcolat);
                (-scale * vx / n_f64, -scale * vy / n_f64)
            }
            (Self::TorusMean { mx, my }, ManifoldKind::Torus2d) => {
                let lx = scale * layout.aspect();
                let ly = scale;
                let dx = mx.map_or(0.0, |m| torus_delta(m, 0.0, xi, 0.0).0);
                let dy = my.map_or(0.0, |m| torus_delta(0.0, m, 0.0, yi).1);
                (-lx * dx / n_f64, -ly * dy / n_f64)
            }
            _ => (0.0, 0.0),
        }
    }
}
