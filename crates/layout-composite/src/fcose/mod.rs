//! Fast Compound Spring Embedder (`fCoSE`, Balcı & Doğrusöz, 2022).

mod config;
mod constraints;
mod draft;
mod procrustes;
mod solver;
mod spectral;

pub use config::{FcoseConfig, FcoseQuality};
pub use constraints::FcoseConstraints;
pub use draft::FcoseDraftGenerator;
pub use solver::FcoseSolver;
