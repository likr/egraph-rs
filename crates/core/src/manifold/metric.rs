use crate::error::{CoreError, CoreResult};
use crate::scalar::Scalar;

/// Physical Riemannian metric scaling and disk boundary parameters carried by [`super::ManifoldLayout2d`].
///
/// For conformal manifolds ([`super::ManifoldKind::HyperbolicPoincare`],
/// [`super::ManifoldKind::HyperbolicLorentz`], [`super::ManifoldKind::Spherical`]), `scale` scales geodesic
/// distances and tangent vectors (`d_phys = scale * d_unit`).
/// For [`super::ManifoldKind::Torus2d`], coordinates remain stored in canonical `[0, 1)^2` while physical
/// box extents are `(Lx, Ly) = (scale * aspect, scale)`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ManifoldMetric {
    pub scale: f64,
    pub aspect: f64,
    /// Boundary safety margin `eps` inside the open Poincaré unit disk (`||p|| <= 1 - eps`) for `f64`.
    pub poincare_eps_f64: f64,
    /// Boundary safety margin `eps` inside the open Poincaré unit disk (`||p|| <= 1 - eps`) for `f32`.
    pub poincare_eps_f32: f32,
}

impl ManifoldMetric {
    /// Creates a new [`ManifoldMetric`] with default values.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the physical geodesic scale factor (`> 0`).
    #[inline]
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Returns the physical aspect ratio (`Lx / Ly` for `Torus2d`, `> 0`).
    #[inline]
    pub fn aspect(&self) -> f64 {
        self.aspect
    }

    /// Returns the Poincaré boundary margin for `f64` layouts (`0 < eps < 0.5`).
    #[inline]
    pub fn poincare_eps_f64(&self) -> f64 {
        self.poincare_eps_f64
    }

    /// Returns the Poincaré boundary margin for `f32` layouts (`0 < eps < 0.5`).
    #[inline]
    pub fn poincare_eps_f32(&self) -> f32 {
        self.poincare_eps_f32
    }

    /// Sets the physical geodesic scale factor.
    #[inline]
    pub fn with_scale(mut self, scale: f64) -> Self {
        self.scale = scale;
        self
    }

    /// Sets the physical aspect ratio (`Lx / Ly` for `Torus2d`).
    #[inline]
    pub fn with_aspect(mut self, aspect: f64) -> Self {
        self.aspect = aspect;
        self
    }

    /// Sets the Poincaré boundary margin for `f64` layouts.
    #[inline]
    pub fn with_poincare_eps_f64(mut self, poincare_eps_f64: f64) -> Self {
        self.poincare_eps_f64 = poincare_eps_f64;
        self
    }

    /// Sets the Poincaré boundary margin for `f32` layouts.
    #[inline]
    pub fn with_poincare_eps_f32(mut self, poincare_eps_f32: f32) -> Self {
        self.poincare_eps_f32 = poincare_eps_f32;
        self
    }

    /// Validates and sets the physical geodesic scale factor (`> 0`, finite), rolling back on error.
    pub fn set_scale(&mut self, scale: f64) -> CoreResult<&mut Self> {
        let prev = self.scale;
        self.scale = scale;
        if let Err(err) = self.validate() {
            self.scale = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets the physical aspect ratio (`> 0`, finite), rolling back on error.
    pub fn set_aspect(&mut self, aspect: f64) -> CoreResult<&mut Self> {
        let prev = self.aspect;
        self.aspect = aspect;
        if let Err(err) = self.validate() {
            self.aspect = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets the Poincaré boundary margin for `f64` layouts (`0 < eps < 0.5`),
    /// rolling back on error.
    pub fn set_poincare_eps_f64(&mut self, poincare_eps_f64: f64) -> CoreResult<&mut Self> {
        let prev = self.poincare_eps_f64;
        self.poincare_eps_f64 = poincare_eps_f64;
        if let Err(err) = self.validate() {
            self.poincare_eps_f64 = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets the Poincaré boundary margin for `f32` layouts (`0 < eps < 0.5`),
    /// rolling back on error.
    pub fn set_poincare_eps_f32(&mut self, poincare_eps_f32: f32) -> CoreResult<&mut Self> {
        let prev = self.poincare_eps_f32;
        self.poincare_eps_f32 = poincare_eps_f32;
        if let Err(err) = self.validate() {
            self.poincare_eps_f32 = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates all metric parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.scale.is_finite() {
            return Err(CoreError::non_finite("ManifoldMetric::scale"));
        }
        if self.scale <= 0.0 {
            return Err(CoreError::invalid_input("scale must be strictly positive"));
        }
        if !self.aspect.is_finite() {
            return Err(CoreError::non_finite("ManifoldMetric::aspect"));
        }
        if self.aspect <= 0.0 {
            return Err(CoreError::invalid_input("aspect must be strictly positive"));
        }
        if !self.poincare_eps_f64.is_finite() {
            return Err(CoreError::non_finite("ManifoldMetric::poincare_eps_f64"));
        }
        if self.poincare_eps_f64 <= 0.0 || self.poincare_eps_f64 >= 0.5 {
            return Err(CoreError::invalid_input(
                "poincare_eps_f64 must be strictly in (0, 0.5)",
            ));
        }
        if !self.poincare_eps_f32.is_finite() {
            return Err(CoreError::non_finite("ManifoldMetric::poincare_eps_f32"));
        }
        if self.poincare_eps_f32 <= 0.0 || self.poincare_eps_f32 >= 0.5 {
            return Err(CoreError::invalid_input(
                "poincare_eps_f32 must be strictly in (0, 0.5)",
            ));
        }
        Ok(())
    }

    #[inline]
    pub(super) fn poincare_eps<S: Scalar>(&self) -> f64 {
        if std::mem::size_of::<S>() == 4 {
            f64::from(self.poincare_eps_f32)
        } else {
            self.poincare_eps_f64
        }
    }

    #[inline]
    pub(super) fn poincare_max_radius<S: Scalar>(&self) -> f64 {
        1.0 - self.poincare_eps::<S>()
    }
}

impl Default for ManifoldMetric {
    fn default() -> Self {
        Self {
            scale: 1.0,
            aspect: 1.0,
            poincare_eps_f64: 1e-5,
            poincare_eps_f32: 1e-4,
        }
    }
}
