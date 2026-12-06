use egraph_core::CoreResult;

use super::{BarnesHut, Exact, FitFft, IbFft, LinearFft};

/// Dynamic wrapper over all legal [`TsNetSolver`](crate::TsNetSolver) backends on
/// [`Layout2d`](egraph_core::Layout2d) for runtime-selected bindings.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum TsNetBackend2d {
    /// Exact $O(N^2)$ pairwise repulsion.
    Exact(Exact),
    /// $O(N \log N)$ 2D Barnes-Hut quadtree repulsion.
    BarnesHut(BarnesHut),
    /// Fused 2D FFT interpolation (`FitField2d`, `Cubic` $p=3$ by default).
    FitFft(FitFft),
    /// Linear-time fused 2D FFT interpolation enforcing `Bilinear` ($p=1$).
    LinearFft(LinearFft),
}

impl Default for TsNetBackend2d {
    fn default() -> Self {
        Self::LinearFft(LinearFft::default())
    }
}

impl TsNetBackend2d {
    /// Validates the wrapped 2D backend parameters.
    pub fn validate(&self) -> CoreResult<()> {
        match self {
            Self::Exact(e) => e.validate(),
            Self::BarnesHut(b) => b.validate(),
            Self::FitFft(b) => b.validate(),
            Self::LinearFft(b) => b.validate(),
        }
    }
}

/// Dynamic wrapper over all legal [`TsNetSolver`](crate::TsNetSolver) backends on
/// [`Layout3d`](egraph_core::Layout3d) for runtime-selected bindings.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum TsNetBackend3d {
    /// Exact $O(N^2)$ pairwise repulsion.
    Exact(Exact),
    /// $O(N \log N)$ 3D Barnes-Hut octree repulsion.
    BarnesHut(BarnesHut),
}

impl Default for TsNetBackend3d {
    fn default() -> Self {
        Self::BarnesHut(BarnesHut::default())
    }
}

impl TsNetBackend3d {
    /// Validates the wrapped 3D backend parameters.
    pub fn validate(&self) -> CoreResult<()> {
        match self {
            Self::Exact(e) => e.validate(),
            Self::BarnesHut(b) => b.validate(),
        }
    }
}

/// Dynamic wrapper over all legal [`TFdpSolver`](crate::TFdpSolver) backends on
/// [`Layout2d`](egraph_core::Layout2d) for runtime-selected bindings.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum TFdpBackend2d {
    /// $O(N)$ interpolation-based 2D FFT repulsion.
    IbFft(IbFft),
    /// $O(N \log N)$ 2D Barnes-Hut quadtree repulsion.
    BarnesHut(BarnesHut),
    /// Exact $O(N^2)$ pairwise repulsion.
    Exact(Exact),
}

impl Default for TFdpBackend2d {
    fn default() -> Self {
        Self::IbFft(IbFft::default())
    }
}

impl TFdpBackend2d {
    /// Validates the wrapped 2D backend parameters.
    pub fn validate(&self) -> CoreResult<()> {
        match self {
            Self::IbFft(b) => b.validate(),
            Self::BarnesHut(b) => b.validate(),
            Self::Exact(e) => e.validate(),
        }
    }
}

/// Dynamic wrapper over all legal [`TFdpSolver`](crate::TFdpSolver) backends on
/// [`Layout3d`](egraph_core::Layout3d) for runtime-selected bindings.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum TFdpBackend3d {
    /// $O(N \log N)$ 3D Barnes-Hut octree repulsion.
    BarnesHut(BarnesHut),
    /// Exact $O(N^2)$ pairwise repulsion.
    Exact(Exact),
}

impl Default for TFdpBackend3d {
    fn default() -> Self {
        Self::BarnesHut(BarnesHut::default())
    }
}

impl TFdpBackend3d {
    /// Validates the wrapped 3D backend parameters.
    pub fn validate(&self) -> CoreResult<()> {
        match self {
            Self::BarnesHut(b) => b.validate(),
            Self::Exact(e) => e.validate(),
        }
    }
}

/// Dynamic wrapper over all legal [`IbUmapSolver`](crate::IbUmapSolver) backends on
/// [`Layout2d`](egraph_core::Layout2d) for runtime-selected bindings.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum IbUmapBackend2d {
    /// $O(N)$ interpolation-based 2D FFT repulsion.
    IbFft(IbFft),
    /// $O(N \log N)$ 2D Barnes-Hut quadtree repulsion.
    BarnesHut(BarnesHut),
    /// Exact $O(N^2)$ pairwise repulsion.
    Exact(Exact),
}

impl Default for IbUmapBackend2d {
    fn default() -> Self {
        Self::IbFft(IbFft::default())
    }
}

impl IbUmapBackend2d {
    /// Validates the wrapped 2D backend parameters.
    pub fn validate(&self) -> CoreResult<()> {
        match self {
            Self::IbFft(b) => b.validate(),
            Self::BarnesHut(b) => b.validate(),
            Self::Exact(e) => e.validate(),
        }
    }
}
