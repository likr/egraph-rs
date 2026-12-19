//! Classical, Pivot, Landmark, Harel-Koren HDE, and Koren spectral multidimensional scaling for `egraph-rs`.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod mds;

pub use mds::{
    ClassicalMds, ClassicalMdsConfig, Evr2FormulaPolicy, Hde, HdeConfig, KorenSpectral,
    KorenSpectralConfig, LayoutNormalization, LayoutNormalizer, PivotMds, PivotMdsConfig,
    PivotMdsReport, PivotMdsSpectralPolicy, RdMds, RdMdsConfig, SpectralCoords,
    SpectralCoordsConfig, SpectralCoordsReport, SpectralFilter, normalize_euclidean_layout,
    normalize_layout_2d, per_axis_robust_normalize_euclidean_layout,
    per_axis_robust_normalize_layout_2d, reweight_edges_degree_penalty,
    robust_normalize_euclidean_layout, robust_normalize_layout_2d,
};
