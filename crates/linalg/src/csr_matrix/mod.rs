//! Compressed Sparse Row (`CsrMatrix`) representation, graph Laplacians, and $O(|E|)$ spectral moments.

mod anisotropic;
mod laplacians;
mod matrix;
mod moments;
mod spectrum;
mod spectrum_config;
mod spectrum_operator;

pub use anisotropic::{
    AnisotropicLaplacianConfig, AnisotropicLaplacianResult, anisotropic_laplacian,
};
pub use laplacians::{
    LaplacianKind, combinatorial_laplacian, laplacian, random_walk_laplacian,
    shifted_normalized_laplacian, symmetric_normalized_laplacian,
};
pub use matrix::CsrMatrix;
pub use moments::{SpectralMomentStats, spectral_moment_stats};
pub use spectrum_config::SpectrumEstimateConfig;
pub use spectrum_operator::{
    estimate_lambda_max_operator, estimate_lambda_max_operator_with_config,
};

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_config;
