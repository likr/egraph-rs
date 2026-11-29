//! Validation and checked setters for [`DogVaradhanConfig`].

use egraph_core::{CoreError, CoreResult};
use egraph_linalg::SpectrumEstimateConfig;

use super::dog::DogVaradhanConfig;

impl DogVaradhanConfig {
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

    /// Validates configuration and sets `min_degree`, rolling back on error.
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

    /// Validates configuration and sets `degree_normalize`, rolling back on error.
    pub fn set_degree_normalize(&mut self, degree_normalize: bool) -> CoreResult<&mut Self> {
        let prev = self.degree_normalize;
        self.degree_normalize = degree_normalize;
        if let Err(err) = self.validate() {
            self.degree_normalize = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `p_exp`, rolling back on error.
    pub fn set_p_exp(&mut self, p_exp: f64) -> CoreResult<&mut Self> {
        let prev = self.p_exp;
        self.p_exp = p_exp;
        if let Err(err) = self.validate() {
            self.p_exp = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `eps_sim`, rolling back on error.
    pub fn set_eps_sim(&mut self, eps_sim: f64) -> CoreResult<&mut Self> {
        let prev = self.eps_sim;
        self.eps_sim = eps_sim;
        if let Err(err) = self.validate() {
            self.eps_sim = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates and sets `t_coarse`, rolling back on error.
    pub fn set_t_coarse(&mut self, t_coarse: f64) -> CoreResult<&mut Self> {
        let prev = self.t_coarse;
        self.t_coarse = t_coarse;
        if let Err(err) = self.validate() {
            self.t_coarse = prev;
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

    /// Validates and sets `spectrum_config`, rolling back on error.
    pub fn set_spectrum_config(
        &mut self,
        spectrum_config: SpectrumEstimateConfig,
    ) -> CoreResult<&mut Self> {
        let prev = self.spectrum_config.clone();
        self.spectrum_config = spectrum_config;
        if let Err(err) = self.validate() {
            self.spectrum_config = prev;
            return Err(err);
        }
        Ok(self)
    }

    /// Validates all regularized DoG Varadhan configuration parameters.
    pub fn validate(&self) -> CoreResult<()> {
        if let Some(t1) = self.t1 {
            if !t1.is_finite() {
                return Err(CoreError::non_finite("DogVaradhanConfig::t1"));
            }
            if t1 <= 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "t1 must be > 0, got {t1}"
                )));
            }
        }
        if let Some(t2) = self.t2 {
            if !t2.is_finite() {
                return Err(CoreError::non_finite("DogVaradhanConfig::t2"));
            }
            if t2 <= 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "t2 must be > 0, got {t2}"
                )));
            }
        }
        if let Some(alpha) = self.alpha {
            if !alpha.is_finite() {
                return Err(CoreError::non_finite("DogVaradhanConfig::alpha"));
            }
            if alpha < 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "alpha must be >= 0, got {alpha}"
                )));
            }
        }
        if !self.t_coarse.is_finite() {
            return Err(CoreError::non_finite("DogVaradhanConfig::t_coarse"));
        }
        if self.t_coarse < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "t_coarse must be >= 0, got {}",
                self.t_coarse
            )));
        }
        if !self.p_exp.is_finite() {
            return Err(CoreError::non_finite("DogVaradhanConfig::p_exp"));
        }
        if self.p_exp <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "p_exp must be > 0, got {}",
                self.p_exp
            )));
        }
        if !self.eps_sim.is_finite() {
            return Err(CoreError::non_finite("DogVaradhanConfig::eps_sim"));
        }
        if self.eps_sim <= 0.0 || self.eps_sim > 1.0 {
            return Err(CoreError::invalid_input(format!(
                "eps_sim must be in (0, 1], got {}",
                self.eps_sim
            )));
        }
        if !self.lambda_max.is_finite() {
            return Err(CoreError::non_finite("DogVaradhanConfig::lambda_max"));
        }
        if self.lambda_max <= 0.0 {
            return Err(CoreError::invalid_input(
                "lambda_max must be finite and > 0",
            ));
        }
        if self.n_landmarks == 0 {
            return Err(CoreError::invalid_input("n_landmarks must be >= 1"));
        }
        if self.jl_dim == 0 {
            return Err(CoreError::invalid_input("jl_dim must be >= 1"));
        }
        if !self.eps_psd.is_finite() || self.eps_psd < 0.0 {
            return Err(CoreError::invalid_input("eps_psd must be finite and >= 0"));
        }
        if let Some(bf) = self.beta_floor
            && (!bf.is_finite() || !(0.0..1.0).contains(&bf))
        {
            return Err(CoreError::invalid_input(
                "beta_floor must be finite and in [0.0, 1.0)",
            ));
        }
        if let Some(deg) = self.degree
            && deg == 0
        {
            return Err(CoreError::invalid_input("degree must be >= 1"));
        }
        self.spectrum_config.validate()?;
        Ok(())
    }
}
