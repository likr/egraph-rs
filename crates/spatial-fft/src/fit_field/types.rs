use egraph_core::{CoreError, CoreResult, Scalar};

use crate::ibfft::{IbFftConfig, IbFftGridSpec, InterpolationOrder};

use super::compensation::KernelCompensationPolicy;

/// Entropy repulsion kernel family evaluated by [`super::FitField2d`] when
/// `compute_entropy == true`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EntropyKernel {
    /// Linear inverse distance kernel (Eq. 2):
    /// $K_e(r) = \frac{1}{r (r + \varepsilon_r)}$.
    InverseDistanceLinear,
    /// Softened inverse squared distance kernel (Eq. 8):
    /// $K_e(r) = \frac{1}{\varepsilon_r + s^2 + r^2}$.
    #[default]
    InverseSquaredSoftened,
}

/// Isotropic 2D radial repulsion kernel family for Fenchel $\ln Z$ normalization in
/// [`super::FitField2d`].
///
/// For any radial potential kernel $K_1(r^2)$, its exact variational force kernel is
/// $K_2(r^2) = -\mathrm{d}K_1/\mathrm{d}(r^2)$, giving
/// $\nabla_{x_i} \ln Z = -(2/Z)\sum_{j \neq i} K_2(r_{ij}^2)(x_i - x_j)$.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum FieldRepulsionKernel {
    /// Classic Student-$t$ Cauchy kernel: $K_1 = (1 + r^2)^{-1}$, $K_2 = (1 + r^2)^{-2}$.
    #[default]
    Cauchy,
    /// Generalized Box-Cox $\gamma$-tail kernel: $K_1 = (1 + r^2)^{-\gamma}$,
    /// $K_2 = \gamma (1 + r^2)^{-(\gamma + 1)}$ with $\gamma \in (0.25, 6.0]$.
    ///
    /// For $\gamma > 1$, the 2D radial integral $\pi / (\gamma - 1)$ is strictly finite,
    /// eliminating long-range logarithmic circular surface tension.
    GeneralizedCauchy {
        /// Radial decay exponent $\gamma \in (0.25, 6.0]$.
        gamma: f64,
    },
    /// Rational screened (Yukawa-like) Cauchy kernel:
    /// $K_1(r^2) = (1 + r^2)^{-1}(1 + r^2 / \ell^2)^{-1}$ where
    /// $\ell = \max(\mathrm{min\_screen}, \mathrm{screen\_frac} \cdot \mathrm{span})$.
    ///
    /// Matches exact Cauchy locally ($r \ll \ell$) while decaying as $r^{-4}$ globally
    /// ($r \gg \ell$).
    ScreenedCauchy {
        /// Screening length fraction relative to the active coordinate bounding-box span (`> 0`).
        screen_frac: f64,
        /// Minimum absolute screening length $\ell_{\min} > 0$.
        min_screen: f64,
    },
}

impl FieldRepulsionKernel {
    /// Validates kernel parameters.
    pub fn validate(&self) -> CoreResult<()> {
        match *self {
            Self::Cauchy => Ok(()),
            Self::GeneralizedCauchy { gamma } => {
                if !gamma.is_finite() || gamma <= 0.25 || gamma > 6.0 {
                    return Err(CoreError::invalid_input(format!(
                        "GeneralizedCauchy gamma must be finite and in (0.25, 6.0], got {gamma}"
                    )));
                }
                Ok(())
            }
            Self::ScreenedCauchy {
                screen_frac,
                min_screen,
            } => {
                if !screen_frac.is_finite() || screen_frac <= 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "ScreenedCauchy screen_frac must be finite and > 0.0, got {screen_frac}"
                    )));
                }
                if !min_screen.is_finite() || min_screen <= 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "ScreenedCauchy min_screen must be finite and > 0.0, got {min_screen}"
                    )));
                }
                let inv_min_sq = 1.0 / (min_screen * min_screen);
                if !inv_min_sq.is_finite() {
                    return Err(CoreError::invalid_input(format!(
                        "ScreenedCauchy min_screen is too small (1 / min_screen^2 overflows f64): {min_screen}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Computes screening inverse-square $s = 1 / \ell^2$ from a coordinate bounding-box span.
    #[inline]
    pub fn screen_inv_sq_from_span(&self, span: f64) -> f64 {
        match *self {
            Self::ScreenedCauchy {
                screen_frac,
                min_screen,
            } => {
                let eff_span = span.max(1e-3);
                let ell = (screen_frac * eff_span).max(min_screen);
                let inv_ell = 1.0 / ell;
                let s = inv_ell * inv_ell;
                if s.is_finite() { s } else { 0.0 }
            }
            _ => 0.0,
        }
    }

    /// Computes screening inverse-square $s = 1 / \ell^2$ from the adaptive FFT grid geometry.
    #[inline]
    pub fn screen_inv_sq(&self, spec: &IbFftGridSpec) -> f64 {
        let span_x = (spec.nx as f64) * spec.hx / 1.2;
        let span_y = (spec.ny as f64) * spec.hy / 1.2;
        self.screen_inv_sq_from_span(span_x.max(span_y))
    }

    /// Evaluates `(K1(r2), K2(r2))` where $K_2(r^2) = -\mathrm{d}K_1/\mathrm{d}(r^2)$.
    #[inline]
    pub fn eval_k1_k2(&self, r2: f64, softening_sq: f64, screen_inv_sq: f64) -> (f64, f64) {
        let a = (1.0 + softening_sq) + r2;
        match *self {
            Self::Cauchy => {
                let k1 = 1.0 / a;
                (k1, k1 * k1)
            }
            Self::GeneralizedCauchy { gamma } => {
                let k1 = if (gamma - 1.5).abs() < 1e-12 {
                    1.0 / (a * a.sqrt())
                } else if (gamma - 2.0).abs() < 1e-12 {
                    1.0 / (a * a)
                } else {
                    a.powf(-gamma)
                };
                let k2 = gamma * k1 / a;
                (k1, k2)
            }
            Self::ScreenedCauchy { .. } => {
                if r2 == 0.0 {
                    let k1 = 1.0 / a;
                    let k2 = k1 * (1.0 / a + screen_inv_sq);
                    return (k1, k2);
                }
                let sr2 = screen_inv_sq * r2;
                if !sr2.is_finite() {
                    return (0.0, 0.0);
                }
                let b = 1.0 + sr2;
                let k1 = 1.0 / (a * b);
                let k2 = k1 * (1.0 / a + screen_inv_sq / b);
                (k1, k2)
            }
        }
    }

    /// Returns the attractive multiplier matching the kernel's local scale (`gamma` for
    /// [`GeneralizedCauchy`](Self::GeneralizedCauchy), `1.0` otherwise).
    #[inline]
    pub fn attr_gamma(&self) -> f64 {
        match *self {
            Self::GeneralizedCauchy { gamma } => gamma,
            _ => 1.0,
        }
    }

    /// Returns the safety norm cap for normalized KL repulsion $\|F_i\| / Z$.
    ///
    /// Exact analytical upper bounds are $0.25$ for Cauchy, $0.25 \gamma$ for
    /// `GeneralizedCauchy`, and $0.25 (1 + \sqrt{s})$ for `ScreenedCauchy`; this helper applies
    /// a `2x` FFT discretization headroom (`0.5` for standard `Cauchy`).
    #[inline]
    pub fn max_normalized_repulsion_norm(&self, screen_inv_sq: f64) -> f64 {
        match *self {
            Self::Cauchy => 0.5,
            Self::GeneralizedCauchy { gamma } => 0.5 * gamma.max(1.0),
            Self::ScreenedCauchy { .. } => 0.5 * (1.0 + screen_inv_sq.max(0.0).sqrt()),
        }
    }
}

/// Configuration for [`super::FitField2d`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FitFieldConfig {
    /// Grid & interpolation configuration (`Bilinear` $p=1$ by default).
    pub ibfft: IbFftConfig,
    /// Entropy softening constant $\varepsilon_r > 0$.
    pub epsilon_r: f64,
    /// Whether to evaluate C2 entropy repulsion alongside C1 KL repulsion.
    pub compute_entropy: bool,
    /// Radial repulsion kernel family (`Cauchy` by default).
    pub repulsion_kernel: FieldRepulsionKernel,
    /// Entropy repulsion kernel family (`InverseSquaredSoftened` by default).
    pub entropy_kernel: EntropyKernel,
    /// Relative tolerance on `(hx, hy, softening_sq)` for reusing cached kernel forward FFTs
    /// across iterations (`0.005` by default; `0.0` disables kernel FFT caching).
    pub kernel_cache_tolerance: f64,
    /// Explicit bilinear influence-function compensation policy (`None` by default).
    pub kernel_compensation: KernelCompensationPolicy,
}

impl Default for FitFieldConfig {
    fn default() -> Self {
        Self {
            ibfft: IbFftConfig::default(),
            epsilon_r: 0.05,
            compute_entropy: true,
            repulsion_kernel: FieldRepulsionKernel::Cauchy,
            entropy_kernel: EntropyKernel::InverseSquaredSoftened,
            kernel_cache_tolerance: 0.005,
            kernel_compensation: KernelCompensationPolicy::None,
        }
    }
}

impl FitFieldConfig {
    /// Validates field parameters.
    pub fn validate(&self) -> CoreResult<()> {
        self.ibfft.validate()?;
        if !self.epsilon_r.is_finite() || self.epsilon_r <= 0.0 {
            return Err(CoreError::invalid_input(
                "epsilon_r must be finite and strictly positive",
            ));
        }
        if !self.kernel_cache_tolerance.is_finite() || self.kernel_cache_tolerance < 0.0 {
            return Err(CoreError::invalid_input(
                "kernel_cache_tolerance must be finite and >= 0.0",
            ));
        }
        self.repulsion_kernel.validate()?;
        self.kernel_compensation
            .validate_compatibility(self.ibfft.order, self.repulsion_kernel)?;
        Ok(())
    }

    /// Sets the underlying [`IbFftConfig`].
    pub fn with_ibfft(mut self, ibfft: IbFftConfig) -> Self {
        self.ibfft = ibfft;
        self
    }

    /// Sets the interpolation order inside `ibfft`.
    pub fn with_order(mut self, order: InterpolationOrder) -> Self {
        self.ibfft.order = order;
        self
    }

    /// Sets the entropy softening constant $\varepsilon_r > 0$.
    pub fn with_epsilon_r(mut self, epsilon_r: f64) -> Self {
        self.epsilon_r = epsilon_r;
        self
    }

    /// Sets whether to evaluate C2 entropy repulsion alongside C1 KL repulsion.
    pub fn with_compute_entropy(mut self, compute_entropy: bool) -> Self {
        self.compute_entropy = compute_entropy;
        self
    }

    /// Sets the radial KL repulsion kernel family.
    pub fn with_repulsion_kernel(mut self, repulsion_kernel: FieldRepulsionKernel) -> Self {
        self.repulsion_kernel = repulsion_kernel;
        self
    }

    /// Sets the entropy repulsion kernel family.
    pub fn with_entropy_kernel(mut self, entropy_kernel: EntropyKernel) -> Self {
        self.entropy_kernel = entropy_kernel;
        self
    }

    /// Sets the relative tolerance on `(hx, hy, softening_sq)` for kernel forward-FFT caching
    /// (`0.0` disables kernel FFT caching).
    pub fn with_kernel_cache_tolerance(mut self, tol: f64) -> Self {
        self.kernel_cache_tolerance = tol;
        self
    }

    /// Sets the explicit bilinear influence-function compensation policy.
    pub fn with_kernel_compensation(
        mut self,
        kernel_compensation: KernelCompensationPolicy,
    ) -> Self {
        self.kernel_compensation = kernel_compensation;
        self
    }
}

/// Telemetry counters recorded for each [`super::FitField2d::evaluate`] invocation.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FitFieldStats {
    /// Number of forward 2D FFTs executed on particle charge grids (`2` when `n >= 2`).
    pub particle_forward_ffts: u64,
    /// Number of forward 2D FFTs executed on kernel grids (`0..=2` depending on cache hits).
    pub kernel_forward_ffts: u64,
    /// Number of inverse 2D FFTs executed (`4` when fused, `2` for KL-only).
    pub inverse_ffts: u64,
    /// Total `fft_2d` calls (`particle_forward_ffts + kernel_forward_ffts + inverse_ffts <= 8`).
    pub total_fft_2d_calls: u64,
    /// Number of kernel forward 2D FFTs satisfied from the kernel FFT cache (`0..=2`).
    pub kernel_cache_hits: u64,
}

#[inline]
pub(super) fn rel_within_tol(a: f64, b: f64, tol: f64) -> bool {
    if tol <= 0.0 {
        return false;
    }
    if a == b {
        return true;
    }
    let scale = a.abs().max(b.abs());
    if scale == 0.0 {
        return true;
    }
    (a - b).abs() <= tol * scale
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct KlCacheKey {
    pub(super) pad_nx: usize,
    pub(super) pad_ny: usize,
    pub(super) repulsion_kernel: FieldRepulsionKernel,
    pub(super) kernel_compensation: KernelCompensationPolicy,
    pub(super) hx: f64,
    pub(super) hy: f64,
    pub(super) softening_sq: f64,
}

impl KlCacheKey {
    pub(super) fn from_spec(
        spec: &IbFftGridSpec,
        repulsion_kernel: FieldRepulsionKernel,
        kernel_compensation: KernelCompensationPolicy,
    ) -> Self {
        Self {
            pad_nx: spec.pad_nx,
            pad_ny: spec.pad_ny,
            repulsion_kernel,
            kernel_compensation,
            hx: spec.hx,
            hy: spec.hy,
            softening_sq: spec.softening_sq,
        }
    }

    pub(super) fn matches(&self, other: &Self, tol: f64) -> bool {
        tol > 0.0
            && self.pad_nx == other.pad_nx
            && self.pad_ny == other.pad_ny
            && self.repulsion_kernel == other.repulsion_kernel
            && self.kernel_compensation == other.kernel_compensation
            && rel_within_tol(self.hx, other.hx, tol)
            && rel_within_tol(self.hy, other.hy, tol)
            && rel_within_tol(self.softening_sq, other.softening_sq, tol)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct EntropyCacheKey {
    pub(super) pad_nx: usize,
    pub(super) pad_ny: usize,
    pub(super) entropy_kernel: EntropyKernel,
    pub(super) epsilon_r: f64,
    pub(super) hx: f64,
    pub(super) hy: f64,
    pub(super) softening_sq: f64,
}

impl EntropyCacheKey {
    pub(super) fn from_spec(
        spec: &IbFftGridSpec,
        entropy_kernel: EntropyKernel,
        epsilon_r: f64,
    ) -> Self {
        Self {
            pad_nx: spec.pad_nx,
            pad_ny: spec.pad_ny,
            entropy_kernel,
            epsilon_r,
            hx: spec.hx,
            hy: spec.hy,
            softening_sq: spec.softening_sq,
        }
    }

    pub(super) fn matches(&self, other: &Self, tol: f64) -> bool {
        tol > 0.0
            && self.pad_nx == other.pad_nx
            && self.pad_ny == other.pad_ny
            && self.entropy_kernel == other.entropy_kernel
            && self.epsilon_r == other.epsilon_r
            && rel_within_tol(self.hx, other.hx, tol)
            && rel_within_tol(self.hy, other.hy, tol)
            && rel_within_tol(self.softening_sq, other.softening_sq, tol)
    }
}

/// Reusable output buffers filled by [`super::FitField2d::evaluate`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct FitFieldOutput<S: Scalar = f64> {
    /// Normalized C1 KL repulsive force $x$-components: $(1/Z) \sum_{j \neq i} (y_{i,x} - y_{j,x})/(1 + d_{ij}^2)^2$.
    pub kl_repulsion_x: Vec<S>,
    /// Normalized C1 KL repulsive force $y$-components.
    pub kl_repulsion_y: Vec<S>,
    /// Estimated global Student-$t$ partition sum $Z = \sum_{i \neq j} (1 + d_{ij}^2)^{-1}$.
    pub total_z: S,
    /// Estimated global squared-Cauchy sum $Z_2 = \sum_{i \neq j} K_2(d_{ij}^2)$ evaluated during
    /// C1 gather at zero extra FFT cost (`0` when `n < 2`).
    pub total_z2: S,
    /// Unnormalized C2 entropy repulsive force $x$-components: $\sum_{j \neq i} (y_{i,x} - y_{j,x})/(\varepsilon_r + d_{ij}^2)$.
    pub entropy_repulsion_x: Vec<S>,
    /// Unnormalized C2 entropy repulsive force $y$-components.
    pub entropy_repulsion_y: Vec<S>,
    /// Call-count telemetry for the completed evaluation.
    pub stats: FitFieldStats,
}

impl<S: Scalar> Default for FitFieldOutput<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Scalar> FitFieldOutput<S> {
    /// Allocates an empty reusable output buffer.
    pub fn new() -> Self {
        Self {
            kl_repulsion_x: Vec::new(),
            kl_repulsion_y: Vec::new(),
            total_z: S::ONE,
            total_z2: S::ZERO,
            entropy_repulsion_x: Vec::new(),
            entropy_repulsion_y: Vec::new(),
            stats: FitFieldStats::default(),
        }
    }

    pub(super) fn resize_no_zero(&mut self, n: usize, compute_entropy: bool) {
        self.kl_repulsion_x.resize(n, S::ZERO);
        self.kl_repulsion_y.resize(n, S::ZERO);
        if compute_entropy {
            self.entropy_repulsion_x.resize(n, S::ZERO);
            self.entropy_repulsion_y.resize(n, S::ZERO);
        } else {
            self.entropy_repulsion_x.clear();
            self.entropy_repulsion_y.clear();
        }
        self.total_z = S::ONE;
        self.total_z2 = S::ZERO;
        self.stats = FitFieldStats::default();
    }

    pub(super) fn zero_outputs(&mut self, compute_entropy: bool) {
        self.kl_repulsion_x.fill(S::ZERO);
        self.kl_repulsion_y.fill(S::ZERO);
        if compute_entropy {
            self.entropy_repulsion_x.fill(S::ZERO);
            self.entropy_repulsion_y.fill(S::ZERO);
        }
    }
}
