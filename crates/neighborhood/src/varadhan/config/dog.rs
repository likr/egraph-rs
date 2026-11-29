//! Configuration and diagnostic summary types for regularized DoG Varadhan landmarks.

use egraph_linalg::{SpectralMomentStats, SpectrumEstimateConfig};

/// Configuration for [`compute_regularized_dog_varadhan_landmarks`](super::super::compute_regularized_dog_varadhan_landmarks).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct DogVaradhanConfig {
    /// Optional short-range diffusion time $t_1$ (`None` uses R1 $1 / (1 + \sigma_\lambda)$).
    pub t1: Option<f64>,
    /// Optional long-range diffusion time $t_2$ (`None` uses R1 $4 / (1 + \sigma_\lambda)$).
    pub t2: Option<f64>,
    /// Optional DoG attenuation $\alpha$ (`None` uses R1 $\max(0, 1 - \sigma_\lambda)$).
    pub alpha: Option<f64>,
    /// Optional explicit rank-1 positivity floor $\beta \in [0, 1)$ (`None` uses `beta_auto`).
    pub beta_floor: Option<f64>,
    /// Optional Chebyshev polynomial degree (`None` uses [`egraph_linalg::adaptive_chebyshev_degree`]).
    pub degree: Option<usize>,
    /// Number of Core-First MaxMin shortest-path landmarks (`default: 64`).
    pub n_landmarks: usize,
    /// Minimum degree threshold for Core-First MaxMin landmark selection (`default: 2`).
    pub min_degree: usize,
    /// Johnson-Lindenstrauss embedding dimension for positive kernel diagonal estimation (`default: 64`).
    pub jl_dim: usize,
    /// Minimum spectral floor $\epsilon_{\mathrm{psd}}$ enforced during R2 PSD projection (`default: 1e-4`).
    pub eps_psd: f64,
    /// Spectral upper bound $\lambda_{\max}$ for $L_{\mathrm{sym}}$ (`default: 2.0`).
    pub lambda_max: f64,
    /// Whether Varadhan similarities normalize by $\sqrt{K_{uu} K_{pp}}$ (`default: true`).
    pub degree_normalize: bool,
    /// Power exponent $p$ applied to $[-4 t \ln(\mathrm{sim})]^p$ (`default: 0.5`).
    pub p_exp: f64,
    /// Minimum similarity clamp $\epsilon_{\mathrm{sim}} \in (0, 1]$ (`default: 1e-12`).
    pub eps_sim: f64,
    /// Coarse diffusive scaffold time $t_{\mathrm{coarse}}$ evaluated when $\max(t_1, t_2) < 32$ (`default: 48.0`, `0.0` disables).
    pub t_coarse: f64,
    /// Deterministic explicit seed (`default: 42`).
    pub seed: u64,
    /// Configuration for dynamic Lanczos spectral upper bound estimation (`default: SpectrumEstimateConfig::default()`).
    pub spectrum_config: SpectrumEstimateConfig,
}

impl Default for DogVaradhanConfig {
    fn default() -> Self {
        Self {
            t1: None,
            t2: None,
            alpha: None,
            beta_floor: None,
            degree: None,
            n_landmarks: 64,
            min_degree: 2,
            jl_dim: 64,
            eps_psd: 1e-4,
            lambda_max: 2.0,
            degree_normalize: true,
            p_exp: 0.5,
            eps_sim: 1e-12,
            t_coarse: 48.0,
            seed: 42,
            spectrum_config: SpectrumEstimateConfig::default(),
        }
    }
}

impl DogVaradhanConfig {
    /// Creates a new [`DogVaradhanConfig`] initialized with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the optional short-range diffusion time `t1`.
    #[inline]
    pub fn t1(&self) -> Option<f64> {
        self.t1
    }

    /// Returns the optional long-range diffusion time `t2`.
    #[inline]
    pub fn t2(&self) -> Option<f64> {
        self.t2
    }

    /// Returns the optional DoG attenuation `alpha`.
    #[inline]
    pub fn alpha(&self) -> Option<f64> {
        self.alpha
    }

    /// Returns the optional explicit rank-1 positivity floor `beta_floor`.
    #[inline]
    pub fn beta_floor(&self) -> Option<f64> {
        self.beta_floor
    }

    /// Returns the optional Chebyshev polynomial `degree`.
    #[inline]
    pub fn degree(&self) -> Option<usize> {
        self.degree
    }

    /// Returns the number of Core-First MaxMin shortest-path landmarks `n_landmarks`.
    #[inline]
    pub fn n_landmarks(&self) -> usize {
        self.n_landmarks
    }

    /// Returns the minimum degree threshold for landmark selection `min_degree`.
    #[inline]
    pub fn min_degree(&self) -> usize {
        self.min_degree
    }

    /// Returns the Johnson-Lindenstrauss embedding dimension `jl_dim`.
    #[inline]
    pub fn jl_dim(&self) -> usize {
        self.jl_dim
    }

    /// Returns the minimum spectral floor `eps_psd`.
    #[inline]
    pub fn eps_psd(&self) -> f64 {
        self.eps_psd
    }

    /// Returns the spectral upper bound `lambda_max`.
    #[inline]
    pub fn lambda_max(&self) -> f64 {
        self.lambda_max
    }

    /// Returns whether Varadhan similarities normalize by degree (`degree_normalize`).
    #[inline]
    pub fn degree_normalize(&self) -> bool {
        self.degree_normalize
    }

    /// Returns the Varadhan power exponent `p_exp`.
    #[inline]
    pub fn p_exp(&self) -> f64 {
        self.p_exp
    }

    /// Returns the minimum similarity clamp `eps_sim`.
    #[inline]
    pub fn eps_sim(&self) -> f64 {
        self.eps_sim
    }

    /// Returns the coarse diffusive scaffold time `t_coarse`.
    #[inline]
    pub fn t_coarse(&self) -> f64 {
        self.t_coarse
    }

    /// Returns the deterministic explicit PRNG `seed`.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the spectral upper bound estimation configuration `spectrum_config`.
    #[inline]
    pub fn spectrum_config(&self) -> &SpectrumEstimateConfig {
        &self.spectrum_config
    }

    /// Sets the optional short-range diffusion time `t1`.
    pub fn with_t1(mut self, t1: Option<f64>) -> Self {
        self.t1 = t1;
        self
    }

    /// Sets the optional long-range diffusion time `t2`.
    pub fn with_t2(mut self, t2: Option<f64>) -> Self {
        self.t2 = t2;
        self
    }

    /// Sets the optional DoG attenuation `alpha`.
    pub fn with_alpha(mut self, alpha: Option<f64>) -> Self {
        self.alpha = alpha;
        self
    }

    /// Sets the optional explicit rank-1 positivity floor `beta_floor`.
    pub fn with_beta_floor(mut self, beta_floor: Option<f64>) -> Self {
        self.beta_floor = beta_floor;
        self
    }

    /// Sets the optional Chebyshev polynomial degree `degree`.
    pub fn with_degree(mut self, degree: Option<usize>) -> Self {
        self.degree = degree;
        self
    }

    /// Sets the number of Core-First MaxMin shortest-path landmarks `n_landmarks`.
    pub fn with_n_landmarks(mut self, n_landmarks: usize) -> Self {
        self.n_landmarks = n_landmarks;
        self
    }

    /// Sets the minimum degree threshold for landmark selection `min_degree`.
    pub fn with_min_degree(mut self, min_degree: usize) -> Self {
        self.min_degree = min_degree;
        self
    }

    /// Sets the Johnson-Lindenstrauss embedding dimension `jl_dim`.
    pub fn with_jl_dim(mut self, jl_dim: usize) -> Self {
        self.jl_dim = jl_dim;
        self
    }

    /// Sets the minimum spectral floor `eps_psd` enforced during R2 PSD projection.
    pub fn with_eps_psd(mut self, eps_psd: f64) -> Self {
        self.eps_psd = eps_psd;
        self
    }

    /// Sets the spectral upper bound `lambda_max` for $L_{\mathrm{sym}}$.
    pub fn with_lambda_max(mut self, lambda_max: f64) -> Self {
        self.lambda_max = lambda_max;
        self
    }

    /// Sets whether Varadhan similarities normalize by $\sqrt{K_{uu} K_{pp}}$ (`degree_normalize`).
    pub fn with_degree_normalize(mut self, degree_normalize: bool) -> Self {
        self.degree_normalize = degree_normalize;
        self
    }

    /// Sets the power exponent `p_exp` applied to $[-4 t \ln(\mathrm{sim})]^p$.
    pub fn with_p_exp(mut self, p_exp: f64) -> Self {
        self.p_exp = p_exp;
        self
    }

    /// Sets the minimum similarity clamp `eps_sim`.
    pub fn with_eps_sim(mut self, eps_sim: f64) -> Self {
        self.eps_sim = eps_sim;
        self
    }

    /// Sets the coarse diffusive scaffold time `t_coarse`.
    pub fn with_t_coarse(mut self, t_coarse: f64) -> Self {
        self.t_coarse = t_coarse;
        self
    }

    /// Sets the deterministic explicit PRNG seed `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the spectral upper bound estimation configuration `spectrum_config`.
    pub fn with_spectrum_config(mut self, spectrum_config: SpectrumEstimateConfig) -> Self {
        self.spectrum_config = spectrum_config;
        self
    }
}

/// Summary diagnostics emitted by [`compute_regularized_dog_varadhan_landmarks`](super::super::compute_regularized_dog_varadhan_landmarks).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct DogVaradhanStats {
    pub moment_stats: SpectralMomentStats,
    pub t1: f64,
    pub t2: f64,
    pub alpha: f64,
    pub degree: usize,
    pub delta_psd: f64,
    pub h_min: f64,
    pub k_min: f64,
    pub k_med: f64,
    pub beta_auto: f64,
    pub beta_eff: f64,
    pub n_landmarks: usize,
    pub t_coarse: f64,
    pub used_coarse_scaffold: bool,
}
