use std::marker::PhantomData;

use egraph_core::{CoreError, CoreResult, EdgeWeight, EuclideanLayout, Graph, Layout2d, Scalar};

pub use super::pivot_config::{Evr2FormulaPolicy, PivotMdsConfig, PivotMdsSpectralPolicy};
use super::pivot_kernel::PivotMdsReport;
use super::storage::{EuclideanLayoutAlloc, impl_euclidean_layout_generator, resolve_target_dims};

#[derive(Debug)]
pub(super) enum PivotMdsSource<'a, W> {
    Graph(&'a Graph<W>),
    Distances {
        distances_nk: &'a [f64],
        num_nodes: usize,
        num_pivots: usize,
    },
    PivotDistances {
        distances_kn: &'a [f64],
        num_nodes: usize,
        num_pivots: usize,
    },
    PivotDistancesU32 {
        distances_kn: &'a [u32],
        num_nodes: usize,
        num_pivots: usize,
    },
    PivotDistancesU16 {
        distances_kn: &'a [u16],
        num_nodes: usize,
        num_pivots: usize,
    },
    PivotDistancesU8 {
        distances_kn: &'a [u8],
        num_nodes: usize,
        num_pivots: usize,
    },
}

impl<W> Clone for PivotMdsSource<'_, W> {
    fn clone(&self) -> Self {
        match *self {
            Self::Graph(g) => Self::Graph(g),
            Self::Distances {
                distances_nk,
                num_nodes,
                num_pivots,
            } => Self::Distances {
                distances_nk,
                num_nodes,
                num_pivots,
            },
            Self::PivotDistances {
                distances_kn,
                num_nodes,
                num_pivots,
            } => Self::PivotDistances {
                distances_kn,
                num_nodes,
                num_pivots,
            },
            Self::PivotDistancesU32 {
                distances_kn,
                num_nodes,
                num_pivots,
            } => Self::PivotDistancesU32 {
                distances_kn,
                num_nodes,
                num_pivots,
            },
            Self::PivotDistancesU16 {
                distances_kn,
                num_nodes,
                num_pivots,
            } => Self::PivotDistancesU16 {
                distances_kn,
                num_nodes,
                num_pivots,
            },
            Self::PivotDistancesU8 {
                distances_kn,
                num_nodes,
                num_pivots,
            } => Self::PivotDistancesU8 {
                distances_kn,
                num_nodes,
                num_pivots,
            },
        }
    }
}

/// Core-First MaxMin Pivot / Landmark MDS layout generator implementing
/// [`LayoutGenerator`](egraph_core::LayoutGenerator) for `Layout2d`, `Layout3d`, and `LayoutNd`.
///
/// Reference: Brandes, U., & Pich, C. (2007). "Eigensolver Methods for Progressive
/// Multidimensional Scaling of Large Data." *Graph Drawing (GD 2006)*, LNCS 4372, 42–53.
#[non_exhaustive]
#[derive(Debug)]
pub struct PivotMds<'a, L: EuclideanLayout = Layout2d<f64>, W = f64> {
    pub(super) source: PivotMdsSource<'a, W>,
    pub(super) pivots: Option<&'a [u32]>,
    pub(super) pivot_rows: Option<&'a [usize]>,
    pub(super) config: PivotMdsConfig,
    _layout: PhantomData<fn() -> L>,
}

impl<L: EuclideanLayout, W> Clone for PivotMds<'_, L, W> {
    fn clone(&self) -> Self {
        Self {
            source: self.source.clone(),
            pivots: self.pivots,
            pivot_rows: self.pivot_rows,
            config: self.config.clone(),
            _layout: PhantomData,
        }
    }
}

impl<'a, L: EuclideanLayout, W: EdgeWeight> PivotMds<'a, L, W> {
    /// Creates a [`PivotMds`] generator selecting MaxMin shortest-path pivots on `graph`.
    pub fn new(graph: &'a Graph<W>) -> Self {
        Self {
            source: PivotMdsSource::Graph(graph),
            pivots: None,
            pivot_rows: None,
            config: PivotMdsConfig::default(),
            _layout: PhantomData,
        }
    }

    /// Creates a [`PivotMds`] generator on `graph` with an explicit [`PivotMdsConfig`].
    pub fn from_config(graph: &'a Graph<W>, config: PivotMdsConfig) -> Self {
        Self {
            source: PivotMdsSource::Graph(graph),
            pivots: None,
            pivot_rows: None,
            config,
            _layout: PhantomData,
        }
    }
}

impl<'a, L: EuclideanLayout> PivotMds<'a, L, f64> {
    /// Creates a [`PivotMds`] generator from a precomputed row-major `(num_nodes, num_pivots)`
    /// distance matrix (also serving as Representative / Landmark MDS).
    pub fn from_distances(distances_nk: &'a [f64], num_nodes: usize, num_pivots: usize) -> Self {
        Self {
            source: PivotMdsSource::Distances {
                distances_nk,
                num_nodes,
                num_pivots,
            },
            pivots: None,
            pivot_rows: None,
            config: PivotMdsConfig::default(),
            _layout: PhantomData,
        }
    }

    /// Creates a [`PivotMds`] generator from a precomputed pivot-major `(num_pivots, num_nodes)`
    /// distance matrix (`pivot_distances_kn[k * num_nodes + i]`), reading columns zero-copy via
    /// L1-tiled streaming without transposing into a full `(num_nodes, num_pivots)` buffer.
    pub fn from_pivot_distances(
        pivot_distances_kn: &'a [f64],
        num_nodes: usize,
        num_pivots: usize,
    ) -> Self {
        Self {
            source: PivotMdsSource::PivotDistances {
                distances_kn: pivot_distances_kn,
                num_nodes,
                num_pivots,
            },
            pivots: None,
            pivot_rows: None,
            config: PivotMdsConfig::default(),
            _layout: PhantomData,
        }
    }

    /// Creates a [`PivotMds`] generator from a precomputed pivot-major `(num_pivots, num_nodes)`
    /// unsigned integer hop-distance matrix (`u32::MAX` denotes unreachable pairs), avoiding
    /// `f64` distance table expansion from unweighted CPU/GPU MS-BFS outputs.
    pub fn from_pivot_distances_u32(
        pivot_distances_kn: &'a [u32],
        num_nodes: usize,
        num_pivots: usize,
    ) -> Self {
        Self {
            source: PivotMdsSource::PivotDistancesU32 {
                distances_kn: pivot_distances_kn,
                num_nodes,
                num_pivots,
            },
            pivots: None,
            pivot_rows: None,
            config: PivotMdsConfig::default(),
            _layout: PhantomData,
        }
    }

    /// Creates a [`PivotMds`] generator from a precomputed pivot-major `(num_pivots, num_nodes)`
    /// `u16` hop-distance matrix (`u16::MAX` denotes unreachable pairs).
    pub fn from_pivot_distances_u16(
        pivot_distances_kn: &'a [u16],
        num_nodes: usize,
        num_pivots: usize,
    ) -> Self {
        Self {
            source: PivotMdsSource::PivotDistancesU16 {
                distances_kn: pivot_distances_kn,
                num_nodes,
                num_pivots,
            },
            pivots: None,
            pivot_rows: None,
            config: PivotMdsConfig::default(),
            _layout: PhantomData,
        }
    }

    /// Creates a [`PivotMds`] generator from a precomputed pivot-major `(num_pivots, num_nodes)`
    /// `u8` hop-distance matrix (`u8::MAX` denotes unreachable pairs).
    pub fn from_pivot_distances_u8(
        pivot_distances_kn: &'a [u8],
        num_nodes: usize,
        num_pivots: usize,
    ) -> Self {
        Self {
            source: PivotMdsSource::PivotDistancesU8 {
                distances_kn: pivot_distances_kn,
                num_nodes,
                num_pivots,
            },
            pivots: None,
            pivot_rows: None,
            config: PivotMdsConfig::default(),
            _layout: PhantomData,
        }
    }
}

impl<'a, L: EuclideanLayout, W> PivotMds<'a, L, W> {
    /// Replaces the configuration on this generator.
    pub fn with_config(mut self, config: PivotMdsConfig) -> Self {
        self.config = config;
        self
    }

    /// Uses an explicitly supplied slice of pivot vertex indices instead of MaxMin selection.
    pub fn with_pivots(mut self, pivots: &'a [u32]) -> Self {
        self.pivots = Some(pivots);
        self
    }

    /// Supplies the node row index (in `0..num_nodes`) corresponding to each pivot column for
    /// precomputed distance-matrix sources (`from_distances`, `from_pivot_distances*`), enabling
    /// spectral and EVR2 policies that require the pivot-pivot Gram matrix $B_{PP}$.
    pub fn with_pivot_rows(mut self, pivot_rows: &'a [usize]) -> Self {
        self.pivot_rows = Some(pivot_rows);
        self
    }

    /// Sets the explicit target dimensionality `dims`.
    pub fn with_dims(mut self, dims: usize) -> Self {
        self.config.dims = Some(dims);
        self
    }

    /// Sets the maximum number of pivots `num_pivots`.
    pub fn with_num_pivots(mut self, num_pivots: usize) -> Self {
        self.config.num_pivots = num_pivots;
        self
    }

    /// Sets the minimum degree threshold `min_degree` for pivot selection.
    pub fn with_min_degree(mut self, min_degree: usize) -> Self {
        self.config.min_degree = min_degree;
        self
    }

    /// Sets the deterministic PRNG seed `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    /// Sets the optional target global standard deviation `target_std`.
    pub fn with_target_std(mut self, target_std: Option<f64>) -> Self {
        self.config.target_std = target_std;
        self
    }

    /// Sets the L1-streaming vertex tile size `tile_nodes` (`>= 1`).
    pub fn with_tile_nodes(mut self, tile_nodes: usize) -> Self {
        self.config.tile_nodes = tile_nodes;
        self
    }

    /// Sets the [`PivotMdsSpectralPolicy`].
    pub fn with_spectral_policy(mut self, spectral_policy: PivotMdsSpectralPolicy) -> Self {
        self.config.spectral_policy = spectral_policy;
        self
    }

    /// Sets the [`Evr2FormulaPolicy`].
    pub fn with_evr2_policy(mut self, evr2_policy: Evr2FormulaPolicy) -> Self {
        self.config.evr2_policy = evr2_policy;
        self
    }

    /// Returns a reference to the current [`PivotMdsConfig`].
    pub fn config(&self) -> &PivotMdsConfig {
        &self.config
    }

    pub(super) fn num_nodes(&self) -> usize {
        match self.source {
            PivotMdsSource::Graph(g) => g.num_nodes(),
            PivotMdsSource::Distances { num_nodes, .. }
            | PivotMdsSource::PivotDistances { num_nodes, .. }
            | PivotMdsSource::PivotDistancesU32 { num_nodes, .. }
            | PivotMdsSource::PivotDistancesU16 { num_nodes, .. }
            | PivotMdsSource::PivotDistancesU8 { num_nodes, .. } => num_nodes,
        }
    }

    pub(super) fn validate_target_std(&self) -> CoreResult<()> {
        if let Some(t_std) = self.config.target_std {
            if !t_std.is_finite() || !L::Scalar::from_f64(t_std).is_finite() {
                return Err(CoreError::non_finite("PivotMdsConfig::target_std"));
            }
            if t_std <= 0.0 {
                return Err(CoreError::invalid_input(
                    "target_std must be strictly positive",
                ));
            }
        }
        Ok(())
    }
}

impl<L: EuclideanLayoutAlloc, W> PivotMds<'_, L, W> {
    fn resolve_dims(&self) -> CoreResult<usize> {
        resolve_target_dims::<L>(self.config.dims, "PivotMds::dims")
    }
}

impl<L: EuclideanLayoutAlloc, W: EdgeWeight> PivotMds<'_, L, W> {
    /// Generates a new layout alongside a [`PivotMdsReport`] exposing descending Gram eigenvalues
    /// and the 2D spectral metric embeddability ratio $\rho_{2\mathrm{D}} \in [0, 1]$.
    pub fn generate_with_report(&self) -> CoreResult<(L, PivotMdsReport)> {
        let dims = self.resolve_dims()?;
        let mut layout = L::alloc_zeros(self.num_nodes(), dims)?;
        let report = self.generate_into_layout_with_report(&mut layout, dims)?;
        Ok((layout, report))
    }
}

impl_euclidean_layout_generator!(PivotMds);
