//! Pure-Rust Ng-Jordan-Weiss spectral clustering on undirected `Graph` instances.

use std::collections::VecDeque;

use egraph_core::{CoreError, CoreResult, EdgeWeight, Graph, VisitStamp};
use egraph_linalg::{smallest_sym_laplacian_eigenpairs, symmetric_normalized_laplacian};

use crate::clusterer::{ClusterResult, CommunityDetector};
use crate::kmeans::{KMeansConfig, kmeans_plus_plus};

#[cfg(test)]
mod tests;

/// Configuration for [`SpectralClustering`] and [`spectral_clustering`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralClusteringConfig {
    /// Target number of clusters (`>= 1`). Clamped to `graph.num_nodes()` when `k > n`.
    pub k: usize,
    /// Maximum iterations for the Lanczos/Jacobi Laplacian eigensolver.
    pub max_eigen_iterations: usize,
    /// Convergence tolerance for Laplacian eigenpairs (`> 0.0`).
    pub eigen_tol: f64,
    /// Maximum Lloyd iterations for the post-normalization K-Means++ step.
    pub kmeans_max_iterations: usize,
    /// Convergence tolerance for K-Means++.
    pub kmeans_tol: f64,
    /// Deterministic PRNG seed controlling eigensolver initialization and K-Means++.
    pub seed: u64,
}

impl Default for SpectralClusteringConfig {
    fn default() -> Self {
        Self {
            k: 2,
            max_eigen_iterations: 300,
            eigen_tol: 1e-4,
            kmeans_max_iterations: 100,
            kmeans_tol: 1e-4,
            seed: 42,
        }
    }
}

impl SpectralClusteringConfig {
    /// Creates a new [`SpectralClusteringConfig`] initialized to [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the target number of clusters `k`.
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Sets the maximum Laplacian eigensolver iterations `max_eigen_iterations`.
    pub fn with_max_eigen_iterations(mut self, max_eigen_iterations: usize) -> Self {
        self.max_eigen_iterations = max_eigen_iterations;
        self
    }

    /// Sets the Laplacian eigensolver convergence tolerance `eigen_tol`.
    pub fn with_eigen_tol(mut self, eigen_tol: f64) -> Self {
        self.eigen_tol = eigen_tol;
        self
    }

    /// Sets the maximum K-Means++ Lloyd iterations `kmeans_max_iterations`.
    pub fn with_kmeans_max_iterations(mut self, kmeans_max_iterations: usize) -> Self {
        self.kmeans_max_iterations = kmeans_max_iterations;
        self
    }

    /// Sets the K-Means++ convergence tolerance `kmeans_tol`.
    pub fn with_kmeans_tol(mut self, kmeans_tol: f64) -> Self {
        self.kmeans_tol = kmeans_tol;
        self
    }

    /// Sets the deterministic PRNG seed `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates all spectral clustering hyperparameters.
    pub fn validate(&self) -> CoreResult<()> {
        if self.k == 0 {
            return Err(CoreError::invalid_input("k must be >= 1"));
        }
        if self.max_eigen_iterations == 0 {
            return Err(CoreError::invalid_input(
                "max_eigen_iterations must be >= 1",
            ));
        }
        if !self.eigen_tol.is_finite() {
            return Err(CoreError::non_finite("SpectralClusteringConfig::eigen_tol"));
        }
        if self.eigen_tol <= 0.0 {
            return Err(CoreError::invalid_input(
                "eigen_tol must be strictly positive",
            ));
        }
        if self.kmeans_max_iterations == 0 {
            return Err(CoreError::invalid_input(
                "kmeans_max_iterations must be >= 1",
            ));
        }
        if !self.kmeans_tol.is_finite() {
            return Err(CoreError::non_finite(
                "SpectralClusteringConfig::kmeans_tol",
            ));
        }
        if self.kmeans_tol < 0.0 {
            return Err(CoreError::invalid_input("kmeans_tol must be >= 0.0"));
        }
        Ok(())
    }
}

/// Output of [`SpectralClustering::run`] and [`spectral_clustering`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpectralClusteringResult {
    /// Canonical cluster assignment in `0..num_clusters` for each vertex.
    pub labels: Vec<u32>,
    /// Number of distinct non-empty clusters detected.
    pub num_clusters: usize,
    /// Number of Lanczos thick-restart iterations executed (`0` when using dense fallback or trivial graphs).
    pub eigen_iterations: usize,
    /// Whether the final K-Means++ step converged within `kmeans_tol`.
    pub converged: bool,
}

impl From<SpectralClusteringResult> for ClusterResult {
    fn from(res: SpectralClusteringResult) -> Self {
        Self::new(
            res.labels,
            res.num_clusters,
            None,
            res.eigen_iterations,
            res.converged,
        )
    }
}

/// Ng-Jordan-Weiss spectral community detector implementing [`CommunityDetector`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpectralClustering {
    config: SpectralClusteringConfig,
}

impl SpectralClustering {
    /// Creates a new [`SpectralClustering`] detector with the given configuration.
    pub fn new(config: SpectralClusteringConfig) -> Self {
        Self { config }
    }

    /// Returns a reference to the underlying [`SpectralClusteringConfig`].
    #[inline]
    pub fn config(&self) -> &SpectralClusteringConfig {
        &self.config
    }

    /// Replaces the configuration with `config`.
    pub fn with_config(mut self, config: SpectralClusteringConfig) -> Self {
        self.config = config;
        self
    }

    /// Sets the target number of clusters `k`.
    pub fn with_k(mut self, k: usize) -> Self {
        self.config.k = k;
        self
    }

    /// Sets the maximum Laplacian eigensolver iterations `max_eigen_iterations`.
    pub fn with_max_eigen_iterations(mut self, max_eigen_iterations: usize) -> Self {
        self.config.max_eigen_iterations = max_eigen_iterations;
        self
    }

    /// Sets the Laplacian eigensolver convergence tolerance `eigen_tol`.
    pub fn with_eigen_tol(mut self, eigen_tol: f64) -> Self {
        self.config.eigen_tol = eigen_tol;
        self
    }

    /// Sets the maximum K-Means++ Lloyd iterations `kmeans_max_iterations`.
    pub fn with_kmeans_max_iterations(mut self, kmeans_max_iterations: usize) -> Self {
        self.config.kmeans_max_iterations = kmeans_max_iterations;
        self
    }

    /// Sets the K-Means++ convergence tolerance `kmeans_tol`.
    pub fn with_kmeans_tol(mut self, kmeans_tol: f64) -> Self {
        self.config.kmeans_tol = kmeans_tol;
        self
    }

    /// Sets the deterministic PRNG seed `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    /// Runs Ng-Jordan-Weiss spectral clustering and returns [`SpectralClusteringResult`].
    pub fn run<W: EdgeWeight>(&self, graph: &Graph<W>) -> CoreResult<SpectralClusteringResult> {
        spectral_clustering(graph, &self.config)
    }
}

impl<W: EdgeWeight> CommunityDetector<W> for SpectralClustering {
    fn detect(&self, graph: &Graph<W>) -> CoreResult<ClusterResult> {
        self.run(graph).map(Into::into)
    }
}

/// Renumbers labels into canonical `0..c` in ascending order of first appearance and
/// returns the number of distinct clusters.
fn canonicalize_labels(labels: &mut [u32]) -> usize {
    let mut max_label = 0usize;
    for &l in labels.iter() {
        if (l as usize) > max_label {
            max_label = l as usize;
        }
    }
    let mut remap = vec![u32::MAX; max_label + 1];
    let mut next_id = 0u32;
    for label in labels.iter_mut() {
        let idx = *label as usize;
        if remap[idx] == u32::MAX {
            remap[idx] = next_id;
            next_id += 1;
        }
        *label = remap[idx];
    }
    next_id as usize
}

/// Extracts the orthonormal nullspace basis $\{D^{1/2}\mathbf{1}_{C_r} / \|D^{1/2}\mathbf{1}_{C_r}\|\}$
/// across all non-trivial connected components $C_r$ (`|C_r| >= 2`, positive-weight edges)
/// ordered deterministically by each component's minimum vertex index.
fn extract_nontrivial_component_indices<W: EdgeWeight>(graph: &Graph<W>) -> Vec<Vec<usize>> {
    let n = graph.num_nodes();
    let mut visited = VisitStamp::new(n);
    let mut queue = VecDeque::new();
    let mut components = Vec::new();

    for start in 0..n {
        if !visited.visit(start) {
            continue;
        }
        let mut comp = Vec::new();
        queue.push_back(start as u32);
        while let Some(u_u32) = queue.pop_front() {
            let u = u_u32 as usize;
            comp.push(u);
            let nbrs = graph.neighbors(u);
            if let Some(ws) = graph.neighbor_weights(u) {
                for (&v_u32, &w) in nbrs.iter().zip(ws.iter()) {
                    let v = v_u32 as usize;
                    let wf = w.weight_to_f64();
                    if v != u && wf.is_finite() && wf > 0.0 && visited.visit(v) {
                        queue.push_back(v_u32);
                    }
                }
            } else {
                for &v_u32 in nbrs {
                    let v = v_u32 as usize;
                    if v != u && visited.visit(v) {
                        queue.push_back(v_u32);
                    }
                }
            }
        }
        if comp.len() >= 2 {
            components.push(comp);
        }
    }

    components
}

fn build_component_nullspace_modes(
    n: usize,
    components: &[Vec<usize>],
    inv_sqrt_deg: &[f64],
) -> Vec<Vec<f64>> {
    let mut modes = Vec::with_capacity(components.len());
    for comp in components {
        let mut norm_sq = 0.0_f64;
        for &idx in comp {
            let inv = inv_sqrt_deg[idx];
            if inv > 0.0 {
                let d_sqrt = 1.0 / inv;
                norm_sq += d_sqrt * d_sqrt;
            }
        }
        if norm_sq <= 1e-24 || !norm_sq.is_finite() {
            continue;
        }
        let inv_norm = norm_sq.sqrt().recip();
        let mut mode = vec![0.0_f64; n];
        for &idx in comp {
            let inv = inv_sqrt_deg[idx];
            if inv > 0.0 {
                mode[idx] = (1.0 / inv) * inv_norm;
            }
        }
        modes.push(mode);
    }
    modes
}

/// Performs Ng-Jordan-Weiss spectral clustering on an undirected [`Graph`].
///
/// Computes the smallest nontrivial eigenpairs of the symmetric normalized Laplacian
/// $L_{\mathrm{sym}} = I - D^{-1/2} A D^{-1/2}$ via
/// [`smallest_sym_laplacian_eigenpairs`], restores all non-trivial component $\lambda_0 = 0$
/// nullspace modes $D^{1/2}\mathbf{1}_{C_r}$, L2-normalizes each vertex row, clusters the
/// normalized embedding with [`kmeans_plus_plus`], and returns a [`SpectralClusteringResult`]
/// with canonical `0..c` cluster labels.
pub fn spectral_clustering<W: EdgeWeight>(
    graph: &Graph<W>,
    config: &SpectralClusteringConfig,
) -> CoreResult<SpectralClusteringResult> {
    if graph.is_directed() {
        return Err(CoreError::invalid_input(
            "spectral_clustering requires an undirected graph",
        ));
    }
    config.validate()?;

    let n = graph.num_nodes();
    if n == 0 {
        return Ok(SpectralClusteringResult {
            labels: Vec::new(),
            num_clusters: 0,
            eigen_iterations: 0,
            converged: true,
        });
    }
    let effective_k = config.k.min(n);
    if n == 1 || effective_k == 1 {
        return Ok(SpectralClusteringResult {
            labels: vec![0; n],
            num_clusters: 1,
            eigen_iterations: 0,
            converged: true,
        });
    }

    let components = extract_nontrivial_component_indices(graph);
    let num_components = components.len();

    let (inv_sqrt_deg, eig_vectors, eig_num_modes, eigen_iterations) =
        if num_components >= effective_k {
            let (_, inv_sqrt_deg) = symmetric_normalized_laplacian(graph);
            (inv_sqrt_deg, Vec::new(), 0usize, 0usize)
        } else {
            let req_modes = (effective_k - num_components).max(1);
            let eig = smallest_sym_laplacian_eigenpairs(
                graph,
                req_modes,
                config.eigen_tol,
                config.max_eigen_iterations,
                config.seed,
            )?;
            (eig.inv_sqrt_deg, eig.vectors, eig.num_modes, eig.iterations)
        };

    let null_modes = build_component_nullspace_modes(n, &components, &inv_sqrt_deg);
    let num_zero = null_modes.len();

    // Build the Ng-Jordan-Weiss row-normalized spectral matrix T in row-major order.
    let n_cols = num_zero + eig_num_modes;
    let mut row_norm_embed = vec![0.0_f64; n * n_cols];
    for i in 0..n {
        let dst = &mut row_norm_embed[i * n_cols..(i + 1) * n_cols];
        for (c, mode) in null_modes.iter().enumerate() {
            dst[c] = mode[i];
        }
        if eig_num_modes > 0 {
            let src_off = i * eig_num_modes;
            dst[num_zero..(num_zero + eig_num_modes)]
                .copy_from_slice(&eig_vectors[src_off..(src_off + eig_num_modes)]);
        }

        let row_norm = dst.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if row_norm > 1e-12 {
            let inv = row_norm.recip();
            for val in dst.iter_mut() {
                *val *= inv;
            }
        } else {
            dst.fill(0.0);
        }
    }

    let kmeans_cfg = KMeansConfig::new()
        .with_k(effective_k)
        .with_max_iterations(config.kmeans_max_iterations)
        .with_tol(config.kmeans_tol)
        .with_n_init(if effective_k <= 32 { 10 } else { 3 })
        .with_seed(config.seed);
    let kmeans_res = kmeans_plus_plus(&row_norm_embed, n, n_cols, &kmeans_cfg)?;
    let mut labels = kmeans_res.labels;
    let num_clusters = canonicalize_labels(&mut labels);
    Ok(SpectralClusteringResult {
        labels,
        num_clusters,
        eigen_iterations,
        converged: kmeans_res.converged,
    })
}
