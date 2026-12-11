use egraph_core::{CoreError, CoreResult, EdgeWeight, Graph};
use egraph_linalg::EigenResult;

/// Spectral eigenvalue weighting filter applied to smallest nontrivial eigenpairs of $L_{\mathrm{sym}}$.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SpectralFilter {
    /// Koren (2005) generalized eigenvectors: $w_k = 1.0$.
    Koren,
    /// Truncated effective resistance (RDMDS): $w_k = \lambda_k^{-1/2}$.
    Resistance,
    /// Fractional regularized biharmonic (BFSR): $w_k = (\lambda_k^\alpha + c_\tau \lambda_1)^{-1/2}$.
    BiharmonicFractional {
        /// Fractional exponent $\alpha > 0$.
        alpha: f64,
        /// Regularization constant $c_\tau \ge 0$.
        c_tau: f64,
    },
    /// Discrete-time normalized Laplacian heat/diffusion map: $w_k = \exp(-t \lambda_k)$.
    DiffusionMap {
        /// Diffusion time $t > 0$.
        time: f64,
    },
}

fn check_bound(val: f64, allow_zero: bool, ctx: &'static str) -> CoreResult<()> {
    if !val.is_finite() {
        return Err(CoreError::non_finite(ctx));
    }
    if (allow_zero && val < 0.0) || (!allow_zero && val <= 0.0) {
        let cmp = if allow_zero { ">= 0" } else { "> 0" };
        return Err(CoreError::invalid_input(format!(
            "{ctx} must be {cmp}, got {val}"
        )));
    }
    Ok(())
}

impl SpectralFilter {
    /// Validates filter hyperparameters fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        match *self {
            Self::Koren | Self::Resistance => Ok(()),
            Self::BiharmonicFractional { alpha, c_tau } => {
                check_bound(alpha, false, "SpectralFilter::BiharmonicFractional::alpha")?;
                check_bound(c_tau, true, "SpectralFilter::BiharmonicFractional::c_tau")
            }
            Self::DiffusionMap { time } => {
                check_bound(time, false, "SpectralFilter::DiffusionMap::time")
            }
        }
    }

    #[inline]
    fn weight(&self, lambda_k: f64, lambda_1: f64, eps: f64) -> CoreResult<f64> {
        let w = match *self {
            Self::Koren => 1.0,
            Self::Resistance => lambda_k.max(eps).powf(-0.5),
            Self::BiharmonicFractional { alpha, c_tau } => {
                (lambda_k.max(eps).powf(alpha) + c_tau * lambda_1.max(eps)).powf(-0.5)
            }
            Self::DiffusionMap { time } => (-time * lambda_k.max(0.0)).exp(),
        };
        if !w.is_finite() {
            return Err(CoreError::numerical_breakdown(
                "SpectralFilter produced non-finite weight",
            ));
        }
        Ok(w)
    }
}

/// Configuration for [`SpectralCoords::from_eigenpairs`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpectralCoordsConfig {
    /// Maximum number of spectral modes to retain (`default: 8`).
    pub num_modes: usize,
    /// Spectral eigenvalue weighting filter (`default: SpectralFilter::Resistance`).
    pub filter: SpectralFilter,
    /// Threshold below which eigenvalues are skipped as zero/trivial modes (`default: 1e-8`).
    pub zero_tol: f64,
    /// Positive eigenvalue floor for inverse-power filters (`default: 1e-9`).
    pub eps: f64,
    /// Whether to apply $D^{-1/2}$ degree normalization to eigenvectors (`default: true`).
    pub apply_deg_inv_sqrt: bool,
    /// Whether to include modes with $\lambda_k \le \mathrm{zero\_tol}$ (`default: false`).
    pub include_trivial_mode: bool,
    /// Whether to rescale coordinates so the median 1-hop edge length equals `1.0` (`default: false`).
    pub scale_one_hop_median: bool,
}

impl Default for SpectralCoordsConfig {
    fn default() -> Self {
        Self {
            num_modes: 8,
            filter: SpectralFilter::Resistance,
            zero_tol: 1e-8,
            eps: 1e-9,
            apply_deg_inv_sqrt: true,
            include_trivial_mode: false,
            scale_one_hop_median: false,
        }
    }
}

impl SpectralCoordsConfig {
    /// Creates a new [`SpectralCoordsConfig`] initialized to [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }
    /// Sets the maximum number of retained spectral modes `num_modes`.
    pub fn with_num_modes(mut self, num_modes: usize) -> Self {
        self.num_modes = num_modes;
        self
    }
    /// Sets the [`SpectralFilter`] applied to eigenvalues.
    pub fn with_filter(mut self, filter: SpectralFilter) -> Self {
        self.filter = filter;
        self
    }
    /// Sets the zero-mode skip threshold `zero_tol`.
    pub fn with_zero_tol(mut self, zero_tol: f64) -> Self {
        self.zero_tol = zero_tol;
        self
    }
    /// Sets the positive eigenvalue floor `eps`.
    pub fn with_eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }
    /// Configures whether $D^{-1/2}$ degree normalization is applied.
    pub fn with_apply_deg_inv_sqrt(mut self, apply_deg_inv_sqrt: bool) -> Self {
        self.apply_deg_inv_sqrt = apply_deg_inv_sqrt;
        self
    }
    /// Configures whether modes with $\lambda_k \le \mathrm{zero\_tol}$ are retained.
    pub fn with_include_trivial_mode(mut self, include_trivial_mode: bool) -> Self {
        self.include_trivial_mode = include_trivial_mode;
        self
    }
    /// Configures whether coordinates are rescaled so the median 1-hop edge length equals `1.0`.
    pub fn with_scale_one_hop_median(mut self, scale_one_hop_median: bool) -> Self {
        self.scale_one_hop_median = scale_one_hop_median;
        self
    }
    /// Validates all configuration fields fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        if self.num_modes == 0 {
            return Err(CoreError::invalid_input(
                "SpectralCoordsConfig::num_modes must be >= 1",
            ));
        }
        self.filter.validate()?;
        check_bound(self.zero_tol, true, "SpectralCoordsConfig::zero_tol")?;
        check_bound(self.eps, false, "SpectralCoordsConfig::eps")
    }
}

/// Summary diagnostics produced when constructing [`SpectralCoords`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpectralCoordsReport {
    /// Number of graph vertices.
    pub num_nodes: usize,
    /// Number of spectral modes requested via configuration.
    pub requested_modes: usize,
    /// Number of spectral modes actually retained in `coords`.
    pub used_modes: usize,
    /// Eigenvalues corresponding to the retained modes.
    pub lambdas_used: Vec<f64>,
    /// Filter weights applied to the retained modes.
    pub filter_weights: Vec<f64>,
    /// Pre-scaling median 1-hop Euclidean length when `scale_one_hop_median` is enabled.
    pub raw_one_hop_median: Option<f64>,
    /// Multiplicative coordinate scale factor applied (`1.0` when unscaled).
    pub applied_scale: f64,
}

/// Row-major spectral embedding coordinates constructed from $L_{\mathrm{sym}}$ eigenpairs.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpectralCoords {
    /// Row-major spectral coordinates of shape `(num_nodes, dim)` indexed `coords[i * dim + m]`.
    pub coords: Vec<f64>,
    /// Number of vertices.
    pub num_nodes: usize,
    /// Embedding dimensionality (`used_modes`).
    pub dim: usize,
    /// Construction diagnostics and filter metadata.
    pub report: SpectralCoordsReport,
}

fn check_eigen_slice(slice: &[f64], expected: usize, ctx: &'static str) -> CoreResult<()> {
    if slice.len() != expected {
        return Err(CoreError::dimension_mismatch(expected, slice.len(), ctx));
    }
    if slice.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::non_finite(ctx));
    }
    Ok(())
}

fn validate_eigen_inputs(eigen: &EigenResult) -> CoreResult<()> {
    let (n, m) = (eigen.num_nodes, eigen.num_modes);
    let exp_vecs = n
        .checked_mul(m)
        .ok_or_else(|| CoreError::invalid_input("size overflow"))?;
    check_eigen_slice(&eigen.lambdas, m, "SpectralCoords::lambdas")?;
    check_eigen_slice(&eigen.vectors, exp_vecs, "SpectralCoords::vectors")?;
    check_eigen_slice(&eigen.inv_sqrt_deg, n, "SpectralCoords::inv_sqrt_deg")
}

impl SpectralCoords {
    /// Builds filtered spectral coordinates from precomputed `eigen` pairs and optional `graph`.
    pub fn from_eigenpairs<W: EdgeWeight>(
        eigen: &EigenResult,
        graph: Option<&Graph<W>>,
        cfg: &SpectralCoordsConfig,
    ) -> CoreResult<Self> {
        cfg.validate()?;
        validate_eigen_inputs(eigen)?;
        let (n, m_total) = (eigen.num_nodes, eigen.num_modes);
        if let Some(g) = graph
            && g.num_nodes() != n
        {
            return Err(CoreError::dimension_mismatch(n, g.num_nodes(), "graph"));
        }
        if cfg.scale_one_hop_median && graph.is_none() {
            return Err(CoreError::invalid_input("median scaling requires graph"));
        }

        let mut selected = Vec::with_capacity(cfg.num_modes.min(m_total));
        let mut lambdas_used = Vec::with_capacity(cfg.num_modes.min(m_total));
        for (orig_m, &lam) in eigen.lambdas.iter().enumerate() {
            if !cfg.include_trivial_mode && lam <= cfg.zero_tol {
                continue;
            }
            selected.push(orig_m);
            lambdas_used.push(lam);
            if selected.len() == cfg.num_modes {
                break;
            }
        }
        let dim = selected.len();
        let mut filter_weights = Vec::with_capacity(dim);
        let mut coords = vec![0.0_f64; n * dim];
        if dim > 0 {
            let lambda_1 = lambdas_used[0];
            for &lam in &lambdas_used {
                filter_weights.push(cfg.filter.weight(lam, lambda_1, cfg.eps)?);
            }
            for i in 0..n {
                let ds = if cfg.apply_deg_inv_sqrt {
                    eigen.inv_sqrt_deg[i]
                } else {
                    1.0
                };
                for (m, (&om, &wm)) in selected.iter().zip(filter_weights.iter()).enumerate() {
                    let val = wm * ds * eigen.vectors[i * m_total + om];
                    if !val.is_finite() {
                        return Err(CoreError::numerical_breakdown("non-finite coord"));
                    }
                    coords[i * dim + m] = val;
                }
            }
        }

        let (raw_one_hop_median, applied_scale) =
            if let (true, Some(g)) = (cfg.scale_one_hop_median, graph) {
                scale_by_one_hop_median(&mut coords, dim, g, cfg.eps)?
            } else {
                (None, 1.0)
            };

        Ok(Self {
            coords,
            num_nodes: n,
            dim,
            report: SpectralCoordsReport {
                num_nodes: n,
                requested_modes: cfg.num_modes,
                used_modes: dim,
                lambdas_used,
                filter_weights,
                raw_one_hop_median,
                applied_scale,
            },
        })
    }

    /// Returns the coordinate slice of length `self.dim` for vertex `i`.
    #[inline]
    pub fn row(&self, i: usize) -> &[f64] {
        let start = i * self.dim;
        &self.coords[start..start + self.dim]
    }

    /// Returns the squared Euclidean spectral distance $\|z_u - z_v\|_2^2$.
    #[inline]
    pub fn squared_distance(&self, u: usize, v: usize) -> f64 {
        row_squared_distance(&self.coords, self.dim, u, v)
    }

    /// Returns the Euclidean spectral distance $\|z_u - z_v\|_2$.
    #[inline]
    pub fn distance(&self, u: usize, v: usize) -> f64 {
        self.squared_distance(u, v).sqrt()
    }
}

#[inline]
fn row_squared_distance(coords: &[f64], dim: usize, u: usize, v: usize) -> f64 {
    let (u_off, v_off) = (u * dim, v * dim);
    (0..dim)
        .map(|m| {
            let d = coords[u_off + m] - coords[v_off + m];
            d * d
        })
        .sum()
}

fn scale_by_one_hop_median<W: EdgeWeight>(
    coords: &mut [f64],
    dim: usize,
    graph: &Graph<W>,
    eps: f64,
) -> CoreResult<(Option<f64>, f64)> {
    let mut lengths = Vec::with_capacity(graph.num_edges());
    for (u, v) in graph.canonical_undirected_edges() {
        let dist = row_squared_distance(coords, dim, u as usize, v as usize).sqrt();
        if !dist.is_finite() {
            return Err(CoreError::numerical_breakdown("edge length overflow"));
        }
        lengths.push(dist);
    }
    if lengths.is_empty() {
        return Err(CoreError::invalid_input(
            "median scaling requires >= 1 edge",
        ));
    }
    lengths.sort_unstable_by(f64::total_cmp);
    let mid = lengths.len() / 2;
    let lo = if lengths.len().is_multiple_of(2) {
        mid - 1
    } else {
        mid
    };
    let median = 0.5 * (lengths[lo] + lengths[mid]);
    if !median.is_finite() || median <= eps {
        return Err(CoreError::invalid_input(format!(
            "1-hop median <= eps: {median}"
        )));
    }
    let scale = 1.0 / median;
    if !scale.is_finite() {
        return Err(CoreError::numerical_breakdown("median scale overflow"));
    }
    for c in coords.iter_mut() {
        *c *= scale;
        if !c.is_finite() {
            return Err(CoreError::numerical_breakdown("scaled coord overflow"));
        }
    }
    Ok((Some(median), scale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use egraph_linalg::smallest_sym_laplacian_eigenpairs;

    #[test]
    fn test_spectral_coords_filters_scaling_and_validation() {
        let edges: Vec<(u32, u32)> = (0..11u32).map(|i| (i, i + 1)).collect();
        let g = Graph::<()>::from_unweighted_edges(12, &edges, false, false).unwrap();
        let eig = smallest_sym_laplacian_eigenpairs(&g, 5, 1e-8, 300, 42).unwrap();
        let (l1, l2) = (eig.lambdas[0], eig.lambdas[2]);
        let bf = SpectralFilter::BiharmonicFractional {
            alpha: 1.5,
            c_tau: 0.2,
        };
        let dm = SpectralFilter::DiffusionMap { time: 2.0 };
        let bfw0 = (l1.powf(1.5) + 0.2 * l1).powf(-0.5);
        let bfw2 = (l2.powf(1.5) + 0.2 * l1).powf(-0.5);
        for (f, w0, w2) in [
            (SpectralFilter::Koren, 1.0, 1.0),
            (SpectralFilter::Resistance, l1.powf(-0.5), l2.powf(-0.5)),
            (bf, bfw0, bfw2),
            (dm, (-2.0 * l1).exp(), (-2.0 * l2).exp()),
        ] {
            let mut cfg = SpectralCoordsConfig::new().with_num_modes(4).with_filter(f);
            cfg = cfg.with_scale_one_hop_median(true);
            let sc = SpectralCoords::from_eigenpairs(&eig, Some(&g), &cfg).unwrap();
            assert_eq!((sc.num_nodes, sc.dim, sc.row(0).len()), (12, 4, 4));
            assert!((sc.report.filter_weights[0] - w0).abs() < 1e-12);
            assert!((sc.report.filter_weights[2] - w2).abs() < 1e-12);
            let mut lens: Vec<_> = (0..11).map(|u| sc.distance(u, u + 1)).collect();
            lens.sort_unstable_by(f64::total_cmp);
            assert!((lens[5] - 1.0).abs() < 1e-12);
            assert!((sc.squared_distance(0, 1) - sc.distance(0, 1).powi(2)).abs() < 1e-12);
        }
        let mut ez = eig.clone();
        ez.lambdas[0] = 0.0;
        let base = SpectralCoordsConfig::new().with_num_modes(4);
        let sk = SpectralCoords::from_eigenpairs(&ez, None::<&Graph<()>>, &base).unwrap();
        assert_eq!((sk.dim, sk.report.lambdas_used[0]), (4, eig.lambdas[1]));
        let kp_cfg = base
            .clone()
            .with_include_trivial_mode(true)
            .with_apply_deg_inv_sqrt(false);
        let kp = SpectralCoords::from_eigenpairs(&ez, None::<&Graph<()>>, &kp_cfg).unwrap();
        assert_eq!(kp.report.lambdas_used[0], 0.0);
        assert!((kp.coords[0] - kp.report.filter_weights[0] * ez.vectors[0]).abs() < 1e-12);
        let sc_cfg = SpectralCoordsConfig::new().with_scale_one_hop_median(true);
        assert!(SpectralCoords::from_eigenpairs(&eig, None::<&Graph<()>>, &sc_cfg).is_err());
        let iso = Graph::<()>::from_unweighted_edges(4, &[], false, false).unwrap();
        let e_iso = smallest_sym_laplacian_eigenpairs(&iso, 2, 1e-8, 50, 42).unwrap();
        assert!(SpectralCoords::from_eigenpairs(&e_iso, Some(&iso), &sc_cfg).is_err());
        let bad_bf = SpectralFilter::BiharmonicFractional {
            alpha: 0.0,
            c_tau: 0.1,
        };
        let bad_dm = SpectralFilter::DiffusionMap { time: -1.0 };
        assert!(bad_bf.validate().is_err() && bad_dm.validate().is_err());
        for nd in [0usize, 1usize] {
            let gd = Graph::<()>::from_unweighted_edges(nd, &[], false, false).unwrap();
            let ed = smallest_sym_laplacian_eigenpairs(&gd, 2, 1e-8, 50, 42).unwrap();
            let sd = SpectralCoords::from_eigenpairs(&ed, Some(&gd), &base).unwrap();
            assert_eq!((sd.num_nodes, sd.dim), (nd, 0));
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_spectral_coords_serde_bounds() {
        fn ok<T: serde::Serialize + serde::de::DeserializeOwned>() {}
        ok::<SpectralFilter>();
        ok::<SpectralCoordsConfig>();
        ok::<SpectralCoordsReport>();
        ok::<SpectralCoords>();
    }
}
