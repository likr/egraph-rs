//! Compound Spring Embedder (`CoSE`, Doğrusöz et al., 2009).

mod config;
pub(crate) mod forces;
mod peeling;
mod solver;

pub use config::{CoseConfig, CosePhase, CoseRepulsionBackend};
pub use solver::CoseSolver;
