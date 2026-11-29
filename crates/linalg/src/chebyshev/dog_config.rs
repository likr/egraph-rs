use egraph_core::{CoreError, CoreResult};

/// Configuration for [`super::ChebyshevDogKernel`] implementing R1/R2 regularized Difference-of-Gaussians
/// with parameter-free `beta_auto` positivity floor and deterministic JL diagonal estimation.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ChebyshevDogConfig {
    /// Optional short-range diffusion time $t_1$ (`None` uses R1 $1 / (1 + \sigma_\lambda)$).
    pub t1: Option<f64>,
    /// Optional long-range diffusion time $t_2$ (`None` uses R1 $4 / (1 + \sigma_\lambda)$).
    pub t2: Option<f64>,
    /// Optional DoG attenuation $\alpha$ (`None` uses R1 $\max(0, 1 - \sigma_\lambda)$).
    pub alpha: Option<f64>,
    /// Optional explicit uniform rank-1 floor $\beta \in [0, 1)$ (`None` computes `beta_auto`).
    pub beta_floor: Option<f64>,
    /// Optional explicit Chebyshev polynomial degree (`None` uses [`super::adaptive_chebyshev_degree`]).
    pub degree: Option<usize>,
    /// Number of Core-First MaxMin shortest-path landmark columns to evaluate.
    pub n_landmarks: usize,
    /// Minimum degree threshold for Core-First MaxMin landmark selection.
    pub min_degree: usize,
    /// Johnson-Lindenstrauss projection dimension $d$ for exact PSD diagonal estimation.
    pub jl_dim: usize,
    /// Minimum spectral floor $\epsilon_{\mathrm{psd}}$ enforced during R2 PSD projection.
    pub eps_psd: f64,
    /// Spectral upper bound $\lambda_{\max}$ for $L_{\mathrm{sym}}$ (default `2.0`).
    pub lambda_max: f64,
    /// Explicit deterministic seed controlling landmark selection and JL Rademacher probes.
    pub seed: u64,
    /// L1 tail truncation tolerance passed to [`super::effective_chebyshev_len`] (`>= 0.0`, default `1e-12`).
    pub tail_l1_tol: f64,
    /// Column tile width used by [`super::ChebyshevWorkspace`] during batched recurrences (`>= 1`, default `16`).
    pub tile_cols: usize,
}

impl Default for ChebyshevDogConfig {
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
            seed: 42,
            tail_l1_tol: 1e-12,
            tile_cols: 16,
        }
    }
}

impl ChebyshevDogConfig {
    /// Creates a new [`ChebyshevDogConfig`] initialized to [`Self::default`].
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

    /// Returns the optional explicit Chebyshev polynomial `degree`.
    #[inline]
    pub fn degree(&self) -> Option<usize> {
        self.degree
    }

    /// Returns the number of landmark columns `n_landmarks`.
    #[inline]
    pub fn n_landmarks(&self) -> usize {
        self.n_landmarks
    }

    /// Returns the minimum degree threshold `min_degree` for landmark selection.
    #[inline]
    pub fn min_degree(&self) -> usize {
        self.min_degree
    }

    /// Returns the Johnson-Lindenstrauss projection dimension `jl_dim`.
    #[inline]
    pub fn jl_dim(&self) -> usize {
        self.jl_dim
    }

    /// Returns the minimum PSD spectral floor `eps_psd`.
    #[inline]
    pub fn eps_psd(&self) -> f64 {
        self.eps_psd
    }

    /// Returns the spectral upper bound `lambda_max`.
    #[inline]
    pub fn lambda_max(&self) -> f64 {
        self.lambda_max
    }

    /// Returns the deterministic PRNG `seed`.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the Chebyshev L1 tail truncation tolerance `tail_l1_tol`.
    #[inline]
    pub fn tail_l1_tol(&self) -> f64 {
        self.tail_l1_tol
    }

    /// Returns the workspace column tile width `tile_cols`.
    #[inline]
    pub fn tile_cols(&self) -> usize {
        self.tile_cols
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

    /// Sets the optional explicit Chebyshev polynomial `degree`.
    pub fn with_degree(mut self, degree: Option<usize>) -> Self {
        self.degree = degree;
        self
    }

    /// Sets the number of landmark columns `n_landmarks`.
    pub fn with_n_landmarks(mut self, n_landmarks: usize) -> Self {
        self.n_landmarks = n_landmarks;
        self
    }

    /// Sets the minimum degree threshold `min_degree` for landmark selection.
    pub fn with_min_degree(mut self, min_degree: usize) -> Self {
        self.min_degree = min_degree;
        self
    }

    /// Sets the Johnson-Lindenstrauss projection dimension `jl_dim`.
    pub fn with_jl_dim(mut self, jl_dim: usize) -> Self {
        self.jl_dim = jl_dim;
        self
    }

    /// Sets the minimum PSD spectral floor `eps_psd`.
    pub fn with_eps_psd(mut self, eps_psd: f64) -> Self {
        self.eps_psd = eps_psd;
        self
    }

    /// Sets the spectral upper bound `lambda_max`.
    pub fn with_lambda_max(mut self, lambda_max: f64) -> Self {
        self.lambda_max = lambda_max;
        self
    }

    /// Sets the deterministic PRNG `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the Chebyshev L1 tail truncation tolerance `tail_l1_tol`.
    pub fn with_tail_l1_tol(mut self, tail_l1_tol: f64) -> Self {
        self.tail_l1_tol = tail_l1_tol;
        self
    }

    /// Sets the workspace column tile width `tile_cols`.
    pub fn with_tile_cols(mut self, tile_cols: usize) -> Self {
        self.tile_cols = tile_cols;
        self
    }

    /// Validates and sets `t1`, rolling back on error.
    pub fn set_t1(&mut self, t1: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.t1;
        self.t1 = t1;
        if let Err(err) = self.validate() {
            self.t1 = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `t2`, rolling back on error.
    pub fn set_t2(&mut self, t2: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.t2;
        self.t2 = t2;
        if let Err(err) = self.validate() {
            self.t2 = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `alpha`, rolling back on error.
    pub fn set_alpha(&mut self, alpha: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.alpha;
        self.alpha = alpha;
        if let Err(err) = self.validate() {
            self.alpha = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `beta_floor`, rolling back on error.
    pub fn set_beta_floor(&mut self, beta_floor: Option<f64>) -> CoreResult<&mut Self> {
        let prev = self.beta_floor;
        self.beta_floor = beta_floor;
        if let Err(err) = self.validate() {
            self.beta_floor = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `degree`, rolling back on error.
    pub fn set_degree(&mut self, degree: Option<usize>) -> CoreResult<&mut Self> {
        let prev = self.degree;
        self.degree = degree;
        if let Err(err) = self.validate() {
            self.degree = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `n_landmarks`, rolling back on error.
    pub fn set_n_landmarks(&mut self, n_landmarks: usize) -> CoreResult<&mut Self> {
        let prev = self.n_landmarks;
        self.n_landmarks = n_landmarks;
        if let Err(err) = self.validate() {
            self.n_landmarks = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `min_degree`, rolling back on error.
    pub fn set_min_degree(&mut self, min_degree: usize) -> CoreResult<&mut Self> {
        let prev = self.min_degree;
        self.min_degree = min_degree;
        if let Err(err) = self.validate() {
            self.min_degree = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `jl_dim`, rolling back on error.
    pub fn set_jl_dim(&mut self, jl_dim: usize) -> CoreResult<&mut Self> {
        let prev = self.jl_dim;
        self.jl_dim = jl_dim;
        if let Err(err) = self.validate() {
            self.jl_dim = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `eps_psd`, rolling back on error.
    pub fn set_eps_psd(&mut self, eps_psd: f64) -> CoreResult<&mut Self> {
        let prev = self.eps_psd;
        self.eps_psd = eps_psd;
        if let Err(err) = self.validate() {
            self.eps_psd = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `lambda_max`, rolling back on error.
    pub fn set_lambda_max(&mut self, lambda_max: f64) -> CoreResult<&mut Self> {
        let prev = self.lambda_max;
        self.lambda_max = lambda_max;
        if let Err(err) = self.validate() {
            self.lambda_max = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates configuration and sets `seed`, rolling back on error.
    pub fn set_seed(&mut self, seed: u64) -> CoreResult<&mut Self> {
        let prev = self.seed;
        self.seed = seed;
        if let Err(err) = self.validate() {
            self.seed = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `tail_l1_tol`, rolling back on error.
    pub fn set_tail_l1_tol(&mut self, tail_l1_tol: f64) -> CoreResult<&mut Self> {
        let prev = self.tail_l1_tol;
        self.tail_l1_tol = tail_l1_tol;
        if let Err(err) = self.validate() {
            self.tail_l1_tol = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `tile_cols`, rolling back on error.
    pub fn set_tile_cols(&mut self, tile_cols: usize) -> CoreResult<&mut Self> {
        let prev = self.tile_cols;
        self.tile_cols = tile_cols;
        if let Err(err) = self.validate() {
            self.tile_cols = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates all Chebyshev DoG kernel configuration parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if let Some(t1) = self.t1 {
            if !t1.is_finite() {
                return Err(CoreError::non_finite("ChebyshevDogConfig::t1"));
            }
            if t1 <= 0.0 {
                return Err(CoreError::invalid_input("t1 must be finite and > 0.0"));
            }
        }
        if let Some(t2) = self.t2 {
            if !t2.is_finite() {
                return Err(CoreError::non_finite("ChebyshevDogConfig::t2"));
            }
            if t2 <= 0.0 {
                return Err(CoreError::invalid_input("t2 must be finite and > 0.0"));
            }
        }
        if let Some(alpha) = self.alpha {
            if !alpha.is_finite() {
                return Err(CoreError::non_finite("ChebyshevDogConfig::alpha"));
            }
            if alpha < 0.0 {
                return Err(CoreError::invalid_input("alpha must be finite and >= 0.0"));
            }
        }
        if let Some(bf) = self.beta_floor {
            if !bf.is_finite() {
                return Err(CoreError::non_finite("ChebyshevDogConfig::beta_floor"));
            }
            if !(0.0..1.0).contains(&bf) {
                return Err(CoreError::invalid_input(
                    "beta_floor must be finite and in [0.0, 1.0)",
                ));
            }
        }
        if let Some(deg) = self.degree
            && deg == 0
        {
            return Err(CoreError::invalid_input("degree must be >= 1"));
        }
        if self.n_landmarks == 0 {
            return Err(CoreError::invalid_input("n_landmarks must be >= 1"));
        }
        if self.jl_dim == 0 {
            return Err(CoreError::invalid_input("jl_dim must be >= 1"));
        }
        if !self.eps_psd.is_finite() {
            return Err(CoreError::non_finite("ChebyshevDogConfig::eps_psd"));
        }
        if self.eps_psd < 0.0 {
            return Err(CoreError::invalid_input("eps_psd must be finite and >= 0"));
        }
        if !self.lambda_max.is_finite() {
            return Err(CoreError::non_finite("ChebyshevDogConfig::lambda_max"));
        }
        if self.lambda_max <= 0.0 {
            return Err(CoreError::invalid_input(
                "lambda_max must be finite and > 0",
            ));
        }
        if !self.tail_l1_tol.is_finite() {
            return Err(CoreError::non_finite("ChebyshevDogConfig::tail_l1_tol"));
        }
        if self.tail_l1_tol < 0.0 {
            return Err(CoreError::invalid_input(
                "tail_l1_tol must be finite and >= 0.0",
            ));
        }
        if self.tile_cols == 0 {
            return Err(CoreError::invalid_input("tile_cols must be >= 1"));
        }
        Ok(())
    }
}
