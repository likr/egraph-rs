use super::lorentz::{lorentz_distance, lorentz_exp_map, lorentz_log_map};
use super::poincare::{
    clamp_poincare_point_with_eps, poincare_distance_with_eps, poincare_exp_map_with_eps,
    poincare_log_map_with_eps,
};
use super::spherical::{
    project_spherical_coords, spherical_distance, spherical_exp_map, spherical_log_map,
};
use super::torus::{torus_delta, wrap_torus_point};
use super::{ManifoldKind, ManifoldLayout2d};
use crate::error::{CoreError, CoreResult};
use crate::scalar::Scalar;

impl<S: Scalar> ManifoldLayout2d<S> {
    /// Projects all coordinates onto the manifold's valid domain after checking finiteness.
    pub fn project_all(&mut self) -> CoreResult<()> {
        self.validate_finite()?;
        let kind = self.kind();
        let eps = self.poincare_eps();
        let n = self.len();
        let (xs, ys) = self.xy_mut();
        for i in 0..n {
            let (px, py) = project_point_with_eps(kind, xs[i], ys[i], eps);
            xs[i] = px;
            ys[i] = py;
        }
        Ok(())
    }

    /// Sets vertex `index`'s coordinates, projecting onto the manifold domain.
    pub fn set_point(&mut self, index: usize, x: S, y: S) -> CoreResult<()> {
        if index >= self.len() {
            return Err(CoreError::index_out_of_bounds(
                index,
                self.len(),
                "ManifoldLayout2d::set_point",
            ));
        }
        if !x.is_finite() || !y.is_finite() {
            return Err(CoreError::non_finite("ManifoldLayout2d::set_point"));
        }
        let kind = self.kind();
        let eps = self.poincare_eps();
        let (px, py) = project_point_with_eps(kind, x, y, eps);
        let (xs, ys) = self.xy_mut();
        xs[index] = px;
        ys[index] = py;
        Ok(())
    }

    /// Computes the exact metric-scaled geodesic distance between vertices `i` and `j`.
    pub fn geodesic_distance(&self, i: usize, j: usize) -> CoreResult<S> {
        let n = self.len();
        if i >= n {
            return Err(CoreError::index_out_of_bounds(
                i,
                n,
                "ManifoldLayout2d::geodesic_distance",
            ));
        }
        if j >= n {
            return Err(CoreError::index_out_of_bounds(
                j,
                n,
                "ManifoldLayout2d::geodesic_distance",
            ));
        }
        let x1 = self.x()[i];
        let y1 = self.y()[i];
        let x2 = self.x()[j];
        let y2 = self.y()[j];
        let m = self.metric_ref();
        let s = m.scale;
        let eps = self.poincare_eps();
        Ok(match self.kind() {
            ManifoldKind::HyperbolicPoincare => {
                S::from_f64(s * poincare_distance_with_eps(x1, y1, x2, y2, eps).to_f64())
            }
            ManifoldKind::HyperbolicLorentz => {
                S::from_f64(s * lorentz_distance(x1, y1, x2, y2).to_f64())
            }
            ManifoldKind::Spherical => S::from_f64(s * spherical_distance(x1, y1, x2, y2).to_f64()),
            ManifoldKind::Torus2d => {
                let (dx_norm, dy_norm) = torus_delta(x2, y2, x1, y1);
                let lx = s * m.aspect;
                let ly = s;
                S::from_f64((lx * dx_norm.to_f64()).hypot(ly * dy_norm.to_f64()))
            }
        })
    }

    /// Computes the metric-scaled Riemannian logarithmic map (tangent vector at vertex `i`
    /// pointing toward `j` with Euclidean norm equal to the geodesic distance).
    pub fn tangent_delta(&self, i: usize, j: usize) -> CoreResult<(S, S)> {
        let n = self.len();
        if i >= n {
            return Err(CoreError::index_out_of_bounds(
                i,
                n,
                "ManifoldLayout2d::tangent_delta",
            ));
        }
        if j >= n {
            return Err(CoreError::index_out_of_bounds(
                j,
                n,
                "ManifoldLayout2d::tangent_delta",
            ));
        }
        let x1 = self.x()[i];
        let y1 = self.y()[i];
        let x2 = self.x()[j];
        let y2 = self.y()[j];
        let m = self.metric_ref();
        let s = m.scale;
        let eps = self.poincare_eps();
        Ok(match self.kind() {
            ManifoldKind::HyperbolicPoincare => {
                let (vx, vy) = poincare_log_map_with_eps(x1, y1, x2, y2, eps);
                (S::from_f64(s * vx.to_f64()), S::from_f64(s * vy.to_f64()))
            }
            ManifoldKind::HyperbolicLorentz => {
                let (vx, vy) = lorentz_log_map(x1, y1, x2, y2);
                (S::from_f64(s * vx.to_f64()), S::from_f64(s * vy.to_f64()))
            }
            ManifoldKind::Spherical => {
                let (vx, vy) = spherical_log_map(x1, y1, x2, y2);
                (S::from_f64(s * vx.to_f64()), S::from_f64(s * vy.to_f64()))
            }
            ManifoldKind::Torus2d => {
                let (dx_norm, dy_norm) = torus_delta(x2, y2, x1, y1);
                let lx = s * m.aspect;
                let ly = s;
                (
                    S::from_f64(lx * dx_norm.to_f64()),
                    S::from_f64(ly * dy_norm.to_f64()),
                )
            }
        })
    }

    /// Advances vertex `i` along the geodesic defined by metric-scaled tangent vector `(vx, vy)`.
    pub fn apply_tangent_step(&mut self, i: usize, vx: S, vy: S) -> CoreResult<()> {
        let n = self.len();
        if i >= n {
            return Err(CoreError::index_out_of_bounds(
                i,
                n,
                "ManifoldLayout2d::apply_tangent_step",
            ));
        }
        if !vx.is_finite() || !vy.is_finite() {
            return Err(CoreError::non_finite(
                "ManifoldLayout2d::apply_tangent_step",
            ));
        }
        let x = self.x()[i];
        let y = self.y()[i];
        let m = self.metric_ref();
        let s = m.scale;
        let aspect = m.aspect;
        let eps = self.poincare_eps();
        let (nx, ny) = match self.kind() {
            ManifoldKind::HyperbolicPoincare => poincare_exp_map_with_eps(
                x,
                y,
                S::from_f64(vx.to_f64() / s),
                S::from_f64(vy.to_f64() / s),
                eps,
            ),
            ManifoldKind::HyperbolicLorentz => lorentz_exp_map(
                x,
                y,
                S::from_f64(vx.to_f64() / s),
                S::from_f64(vy.to_f64() / s),
            ),
            ManifoldKind::Spherical => spherical_exp_map(
                x,
                y,
                S::from_f64(vx.to_f64() / s),
                S::from_f64(vy.to_f64() / s),
            ),
            ManifoldKind::Torus2d => {
                let lx = s * aspect;
                let ly = s;
                wrap_torus_point(
                    S::from_f64(x.to_f64() + vx.to_f64() / lx),
                    S::from_f64(y.to_f64() + vy.to_f64() / ly),
                )
            }
        };
        let (xs, ys) = self.xy_mut();
        xs[i] = nx;
        ys[i] = ny;
        Ok(())
    }
}

#[inline]
fn project_point_with_eps<S: Scalar>(kind: ManifoldKind, x: S, y: S, eps: f64) -> (S, S) {
    match kind {
        ManifoldKind::HyperbolicPoincare => clamp_poincare_point_with_eps(x, y, eps),
        ManifoldKind::HyperbolicLorentz => (x, y),
        ManifoldKind::Spherical => project_spherical_coords(x, y),
        ManifoldKind::Torus2d => wrap_torus_point(x, y),
    }
}
