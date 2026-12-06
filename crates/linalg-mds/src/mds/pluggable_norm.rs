//! Pluggable coordinate normalization transforms ([`LayoutNormalization`], [`LayoutNormalizer`])
//! and hub-penalized edge reweighting ([`reweight_edges_degree_penalty`]) for MDS initializers.

use std::marker::PhantomData;

use egraph_core::{CoreError, CoreResult, EuclideanLayout, Graph, Layout2d, LayoutTransform};

use super::normalize::normalize_euclidean_layout;
use super::normalize_per_axis::per_axis_robust_normalize_euclidean_layout;
use super::normalize_robust::robust_normalize_euclidean_layout;

/// Pluggable post-initialization coordinate normalization strategy.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum LayoutNormalization {
    /// Leave coordinates untouched.
    None,
    /// Center coordinates and rescale isotropically so RMS per-axis standard deviation equals
    /// `target_std`.
    IsotropicStd {
        /// Target isotropic per-axis standard deviation (`> 0.0`).
        target_std: f64,
    },
    /// Center by coordinate-wise median and rescale isotropically using the `quantile` radial
    /// distance matched to the Gaussian reference quantile.
    RobustQuantile {
        /// Radial quantile in `(0.0, 1.0)` (for example `0.95`).
        quantile: f64,
        /// Target Gaussian-equivalent isotropic standard deviation (`> 0.0`).
        target_std: f64,
    },
    /// Center and rescale each coordinate axis independently by its `quantile` absolute deviation
    /// matched to the 1D Gaussian reference quantile.
    PerAxisRobustQuantile {
        /// Per-axis absolute-deviation quantile in `(0.0, 1.0)` (for example `0.95`).
        quantile: f64,
        /// Target Gaussian-equivalent per-axis standard deviation (`> 0.0`).
        target_std: f64,
    },
}

impl Default for LayoutNormalization {
    fn default() -> Self {
        Self::IsotropicStd { target_std: 1.0 }
    }
}

impl LayoutNormalization {
    /// Validates normalization hyperparameters fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        match *self {
            Self::None => Ok(()),
            Self::IsotropicStd { target_std } => {
                if !target_std.is_finite() {
                    return Err(CoreError::non_finite("LayoutNormalization::target_std"));
                }
                if target_std <= 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "LayoutNormalization target_std must be > 0.0, got {target_std}"
                    )));
                }
                Ok(())
            }
            Self::RobustQuantile {
                quantile,
                target_std,
            }
            | Self::PerAxisRobustQuantile {
                quantile,
                target_std,
            } => {
                if !quantile.is_finite() {
                    return Err(CoreError::non_finite("LayoutNormalization::quantile"));
                }
                if !(0.0 < quantile && quantile < 1.0) {
                    return Err(CoreError::invalid_input(format!(
                        "LayoutNormalization quantile must be in (0.0, 1.0), got {quantile}"
                    )));
                }
                if !target_std.is_finite() {
                    return Err(CoreError::non_finite("LayoutNormalization::target_std"));
                }
                if target_std <= 0.0 {
                    return Err(CoreError::invalid_input(format!(
                        "LayoutNormalization target_std must be > 0.0, got {target_std}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Applies this normalization strategy directly to any [`EuclideanLayout`].
    pub fn apply_to<L: EuclideanLayout>(&self, layout: &mut L, seed: u64) -> CoreResult<()> {
        self.validate()?;
        match *self {
            Self::None => Ok(()),
            Self::IsotropicStd { target_std } => {
                normalize_euclidean_layout(layout, target_std, seed)
            }
            Self::RobustQuantile {
                quantile,
                target_std,
            } => robust_normalize_euclidean_layout(layout, target_std, quantile, seed),
            Self::PerAxisRobustQuantile {
                quantile,
                target_std,
            } => per_axis_robust_normalize_euclidean_layout(layout, target_std, quantile, seed),
        }
    }
}

/// Pluggable [`LayoutTransform`] applying an explicit [`LayoutNormalization`] strategy to
/// any [`EuclideanLayout`] (`Layout2d`, `Layout3d`, `LayoutNd`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutNormalizer<L: EuclideanLayout = Layout2d<f64>> {
    /// Normalization strategy to apply.
    pub mode: LayoutNormalization,
    /// Deterministic RNG seed used only when input coordinates are degenerate/collapsed.
    pub seed: u64,
    _marker: PhantomData<fn() -> L>,
}

impl<L: EuclideanLayout> Default for LayoutNormalizer<L> {
    fn default() -> Self {
        Self {
            mode: LayoutNormalization::default(),
            seed: 42,
            _marker: PhantomData,
        }
    }
}

impl<L: EuclideanLayout> LayoutNormalizer<L> {
    /// Creates a new [`LayoutNormalizer`] with explicit `mode` and deterministic `seed`.
    pub fn new(mode: LayoutNormalization, seed: u64) -> CoreResult<Self> {
        mode.validate()?;
        Ok(Self {
            mode,
            seed,
            _marker: PhantomData,
        })
    }

    /// Sets the normalization `mode`.
    pub fn with_mode(mut self, mode: LayoutNormalization) -> Self {
        self.mode = mode;
        self
    }

    /// Sets the deterministic `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

impl<L: EuclideanLayout> LayoutTransform for LayoutNormalizer<L> {
    type Target = L;

    fn apply(&mut self, target: &mut Self::Target) -> CoreResult<()> {
        self.mode.apply_to(target, self.seed)
    }
}

/// Reweights every edge `(u, v)` of `graph` by a symmetric endpoint degree penalty
/// $w(u, v) = (\max(\deg(u), 1) \cdot \max(\deg(v), 1))^{\mathrm{exponent}/2}$.
///
/// Passing `exponent > 0.0` (for example `0.5` or `1.0`) increases shortest-path distances routed
/// through super-hubs so weighted [`PivotMds`](super::PivotMds) preserves community separation on
/// small-world and scale-free graphs without changing the unweighted input topology.
/// Passing `exponent == 0.0` produces uniform unit edge lengths `1.0`.
pub fn reweight_edges_degree_penalty<W>(graph: &Graph<W>, exponent: f64) -> CoreResult<Graph<f64>> {
    if !exponent.is_finite() {
        return Err(CoreError::non_finite(
            "reweight_edges_degree_penalty::exponent",
        ));
    }
    if exponent < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "reweight_edges_degree_penalty exponent must be >= 0.0, got {exponent}"
        )));
    }
    let n = graph.num_nodes();
    let deg: Vec<f64> = (0..n).map(|u| (graph.degree(u).max(1)) as f64).collect();
    let half_exp = 0.5 * exponent;
    let indptr = graph.indptr();
    let indices = graph.indices();
    let mut weights = Vec::with_capacity(indices.len());
    for u in 0..n {
        let du_pow = if half_exp == 0.0 {
            1.0
        } else {
            deg[u].powf(half_exp)
        };
        let s = indptr[u] as usize;
        let e = indptr[u + 1] as usize;
        for &v in &indices[s..e] {
            let dv_pow = if half_exp == 0.0 {
                1.0
            } else {
                deg[v as usize].powf(half_exp)
            };
            let w = du_pow * dv_pow;
            if !w.is_finite() || w <= 0.0 {
                return Err(CoreError::numerical_breakdown(
                    "reweight_edges_degree_penalty produced non-finite or non-positive weight",
                ));
            }
            weights.push(w);
        }
    }
    Graph::from_csr(indptr, indices, Some(&weights), graph.is_directed(), false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PivotMds, PivotMdsConfig};
    use egraph_core::{Layout3d, LayoutGenerator};

    #[test]
    fn test_layout_normalizer_variants_and_validation() {
        let base = Layout2d::from_xy(
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 100.0],
            vec![0.0, 0.5, 1.0, 1.5, 2.0, 0.0],
        )
        .unwrap();

        let mut l_none = base.clone();
        LayoutNormalizer::<Layout2d<f64>>::new(LayoutNormalization::None, 42)
            .unwrap()
            .apply(&mut l_none)
            .unwrap();
        assert_eq!(l_none.x(), base.x());
        assert_eq!(l_none.y(), base.y());

        let mut l_std = base.clone();
        LayoutNormalizer::<Layout2d<f64>>::new(
            LayoutNormalization::IsotropicStd { target_std: 2.0 },
            42,
        )
        .unwrap()
        .apply(&mut l_std)
        .unwrap();
        let mut l_ref = base.clone();
        normalize_euclidean_layout(&mut l_ref, 2.0, 42).unwrap();
        assert_eq!(l_std.x(), l_ref.x());

        let mut l_rob = base.clone();
        LayoutNormalizer::<Layout2d<f64>>::new(
            LayoutNormalization::RobustQuantile {
                quantile: 0.95,
                target_std: 1.0,
            },
            42,
        )
        .unwrap()
        .apply(&mut l_rob)
        .unwrap();
        assert!(l_rob.is_all_finite());

        let mut l_axis = base.clone();
        LayoutNormalizer::<Layout2d<f64>>::new(
            LayoutNormalization::PerAxisRobustQuantile {
                quantile: 0.95,
                target_std: 1.0,
            },
            42,
        )
        .unwrap()
        .apply(&mut l_axis)
        .unwrap();
        assert!(l_axis.is_all_finite());

        // Works identically on Layout3d<f32>.
        let mut l3 = Layout3d::<f32>::init(8, 7, 5.0).unwrap();
        LayoutNormalizer::<Layout3d<f32>>::new(
            LayoutNormalization::RobustQuantile {
                quantile: 0.9,
                target_std: 1.0,
            },
            42,
        )
        .unwrap()
        .apply(&mut l3)
        .unwrap();
        assert!(l3.is_all_finite());

        assert!(
            LayoutNormalizer::<Layout2d<f64>>::new(
                LayoutNormalization::IsotropicStd { target_std: 0.0 },
                42
            )
            .is_err()
        );
        assert!(
            LayoutNormalizer::<Layout2d<f64>>::new(
                LayoutNormalization::RobustQuantile {
                    quantile: 1.0,
                    target_std: 1.0
                },
                42
            )
            .is_err()
        );
    }

    #[test]
    fn test_reweight_edges_degree_penalty_and_weighted_pivot_mds() {
        let mut edges = Vec::new();
        for base in [0u32, 4u32] {
            for i in 0..4u32 {
                for j in (i + 1)..4u32 {
                    edges.push((base + i, base + j));
                }
                edges.push((base + i, 8));
            }
        }
        let g = Graph::<()>::from_unweighted_edges(9, &edges, false, false).unwrap();
        let g_unit = reweight_edges_degree_penalty(&g, 0.0).unwrap();
        assert!(g_unit.weights().unwrap().iter().all(|&w| w == 1.0));

        let g_pen = reweight_edges_degree_penalty(&g, 1.0).unwrap();
        let w_hub = g_pen.edge_weight(0, 8).unwrap();
        let w_clique = g_pen.edge_weight(0, 1).unwrap();
        assert!((w_hub - (32.0_f64).sqrt()).abs() < 1e-12);
        assert!((w_clique - 4.0).abs() < 1e-12);
        assert!(w_hub > w_clique);

        let layout: Layout2d<f64> = PivotMds::new(&g_pen)
            .with_config(PivotMdsConfig::new().with_num_pivots(5))
            .generate()
            .unwrap();
        assert_eq!(layout.len(), 9);
        assert!(layout.is_all_finite());

        assert!(reweight_edges_degree_penalty(&g, -0.5).is_err());
        assert!(reweight_edges_degree_penalty(&g, f64::NAN).is_err());
    }
}
