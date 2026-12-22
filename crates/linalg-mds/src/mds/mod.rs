//! Multidimensional Scaling ([`ClassicalMds`], [`PivotMds`], [`RdMds`]), Harel-Koren
//! High-Dimensional Embedding ([`Hde`]), Koren degree-normalized spectral initialization
//! ([`KorenSpectral`]), and isotropic Euclidean coordinate normalization.

mod classical;
mod hde;
mod hde_pca;
mod normalize;
mod normalize_per_axis;
mod normalize_robust;
mod pivot;
mod pivot_config;
mod pivot_exec;
mod pivot_kernel;
mod pivot_kernel_major;
mod pivot_spectral;
mod pluggable_norm;
mod rd_mds;
mod rd_mds_components;
mod spectral;
mod spectral_coords;
mod storage;

pub use classical::{ClassicalMds, ClassicalMdsConfig};
pub use hde::{Hde, HdeConfig};
pub use normalize::{normalize_euclidean_layout, normalize_layout_2d};
pub use normalize_per_axis::{
    per_axis_robust_normalize_euclidean_layout, per_axis_robust_normalize_layout_2d,
};
pub use normalize_robust::{robust_normalize_euclidean_layout, robust_normalize_layout_2d};
pub use pivot::{Evr2FormulaPolicy, PivotMds, PivotMdsConfig, PivotMdsSpectralPolicy};
pub use pivot_kernel::PivotMdsReport;
pub use pluggable_norm::{LayoutNormalization, LayoutNormalizer, reweight_edges_degree_penalty};
pub use rd_mds::{RdMds, RdMdsConfig};
pub use spectral::{KorenSpectral, KorenSpectralConfig};
pub use spectral_coords::{
    SpectralCoords, SpectralCoordsConfig, SpectralCoordsReport, SpectralFilter,
};

#[cfg(test)]
mod tests_generators;
#[cfg(test)]
mod tests_hde;
#[cfg(test)]
mod tests_hde_edge_cases;
#[cfg(test)]
mod tests_hde_oracle;
#[cfg(test)]
mod tests_hde_scale;
#[cfg(test)]
mod tests_mds;
#[cfg(test)]
mod tests_per_axis_normalize;
#[cfg(test)]
mod tests_pivot_config;
#[cfg(test)]
mod tests_pivot_embeddability;
#[cfg(test)]
mod tests_pivot_spectral;
#[cfg(test)]
mod tests_pivot_spectral_euclidean;
#[cfg(test)]
mod tests_rd_mds;
