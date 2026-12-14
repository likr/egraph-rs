use egraph_core::{CoreResult, EdgeWeight, EuclideanLayout, Graph};
use egraph_neighborhood::{DogVaradhanConfig, DogVaradhanLandmarks, KnnGraph, SparseProbabilities};

use super::ib_umap::IbUmapSolver;
use super::ib_umap_config::IbUmapConfig;
use super::ib_umap_repulsion::{DefaultIbUmapBackend, IbUmapRepulsion, IbUmapStepKernels};

impl<L, R, K> IbUmapSolver<L, R, K>
where
    L: EuclideanLayout + DefaultIbUmapBackend,
    R: IbUmapRepulsion<L>,
    K: IbUmapStepKernels<L> + Default,
{
    /// Constructs an [`IbUmapSolver`] from a [`Graph`] using default regularized DoG
    /// Varadhan parameters, `config.max_2hop_per_node()`, an explicit repulsion `backend`, and `K::default()`.
    #[inline]
    pub fn new_with_backend<W: EdgeWeight>(
        graph: &Graph<W>,
        config: IbUmapConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::new_with_backend_and_kernels(graph, config, backend, K::default())
    }

    /// Constructs an [`IbUmapSolver`] from a [`Graph`], precomputed [`DogVaradhanLandmarks`],
    /// an explicit repulsion `backend`, and `K::default()`.
    #[inline]
    pub fn from_landmarks_with_backend<W>(
        graph: &Graph<W>,
        landmarks: &DogVaradhanLandmarks,
        max_2hop_per_node: usize,
        config: IbUmapConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_landmarks_with_backend_and_kernels(
            graph,
            landmarks,
            max_2hop_per_node,
            config,
            backend,
            K::default(),
        )
    }

    /// Constructs an [`IbUmapSolver`] from a [`Graph`] using $O(|E|)$ 1+2-hop pair sampling,
    /// regularized DoG Varadhan landmark ALT distances, an explicit `backend`, and `K::default()`.
    #[inline]
    pub fn from_graph_dog_with_backend<W: EdgeWeight>(
        graph: &Graph<W>,
        max_2hop_per_node: usize,
        dog_cfg: &DogVaradhanConfig,
        config: IbUmapConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_graph_dog_with_backend_and_kernels(
            graph,
            max_2hop_per_node,
            dog_cfg,
            config,
            backend,
            K::default(),
        )
    }

    /// Constructs an [`IbUmapSolver`] from a validated [`KnnGraph`] via
    /// [`compute_fuzzy_simplicial_set`](egraph_neighborhood::compute_fuzzy_simplicial_set)
    /// with an explicit repulsion `backend` and `K::default()`.
    #[inline]
    pub fn from_knn_with_backend(
        knn: &KnnGraph,
        sigma_iters: usize,
        sigma_tolerance: f64,
        config: IbUmapConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_knn_with_backend_and_kernels(
            knn,
            sigma_iters,
            sigma_tolerance,
            config,
            backend,
            K::default(),
        )
    }

    /// Constructs an [`IbUmapSolver`] directly from a precomputed fuzzy simplicial set
    /// [`SparseProbabilities`], optional per-node degrees, an explicit `backend`, and `K::default()`.
    #[inline]
    pub fn from_fuzzy_set_with_backend(
        probs: SparseProbabilities,
        degrees: Option<&[u32]>,
        config: IbUmapConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_fuzzy_set_with_backend_and_kernels(probs, degrees, config, backend, K::default())
    }

    /// Constructs an [`IbUmapSolver`] from a borrowed [`SparseProbabilities`] without cloning
    /// its `f64` values vector, using an explicit `backend` and `K::default()`.
    #[inline]
    pub fn from_fuzzy_set_ref_with_backend(
        probs: &SparseProbabilities,
        degrees: Option<&[u32]>,
        config: IbUmapConfig,
        backend: R,
    ) -> CoreResult<Self> {
        Self::from_fuzzy_set_ref_with_backend_and_kernels(
            probs,
            degrees,
            config,
            backend,
            K::default(),
        )
    }
}

impl<L, R, K> IbUmapSolver<L, R, K>
where
    L: EuclideanLayout + DefaultIbUmapBackend,
    R: IbUmapRepulsion<L> + Default,
    K: IbUmapStepKernels<L>,
{
    /// Constructs an [`IbUmapSolver`] from a [`Graph`] using `R::default()` and explicit `kernels`.
    #[inline]
    pub fn new_with_kernels<W: EdgeWeight>(
        graph: &Graph<W>,
        config: IbUmapConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::new_with_backend_and_kernels(graph, config, R::default(), kernels)
    }

    /// Constructs an [`IbUmapSolver`] from a [`Graph`], precomputed [`DogVaradhanLandmarks`],
    /// `R::default()`, and explicit `kernels`.
    #[inline]
    pub fn from_landmarks_with_kernels<W>(
        graph: &Graph<W>,
        landmarks: &DogVaradhanLandmarks,
        max_2hop_per_node: usize,
        config: IbUmapConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_landmarks_with_backend_and_kernels(
            graph,
            landmarks,
            max_2hop_per_node,
            config,
            R::default(),
            kernels,
        )
    }

    /// Constructs an [`IbUmapSolver`] from a [`Graph`] using DoG Varadhan landmark distances,
    /// `R::default()`, and explicit `kernels`.
    #[inline]
    pub fn from_graph_dog_with_kernels<W: EdgeWeight>(
        graph: &Graph<W>,
        max_2hop_per_node: usize,
        dog_cfg: &DogVaradhanConfig,
        config: IbUmapConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_graph_dog_with_backend_and_kernels(
            graph,
            max_2hop_per_node,
            dog_cfg,
            config,
            R::default(),
            kernels,
        )
    }

    /// Constructs an [`IbUmapSolver`] from a [`KnnGraph`] using `R::default()` and explicit `kernels`.
    #[inline]
    pub fn from_knn_with_kernels(
        knn: &KnnGraph,
        sigma_iters: usize,
        sigma_tolerance: f64,
        config: IbUmapConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_knn_with_backend_and_kernels(
            knn,
            sigma_iters,
            sigma_tolerance,
            config,
            R::default(),
            kernels,
        )
    }

    /// Constructs an [`IbUmapSolver`] from [`SparseProbabilities`] using `R::default()` and explicit `kernels`.
    #[inline]
    pub fn from_fuzzy_set_with_kernels(
        probs: SparseProbabilities,
        degrees: Option<&[u32]>,
        config: IbUmapConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_fuzzy_set_with_backend_and_kernels(probs, degrees, config, R::default(), kernels)
    }

    /// Constructs an [`IbUmapSolver`] from a borrowed [`SparseProbabilities`] using `R::default()`
    /// and explicit `kernels`.
    #[inline]
    pub fn from_fuzzy_set_ref_with_kernels(
        probs: &SparseProbabilities,
        degrees: Option<&[u32]>,
        config: IbUmapConfig,
        kernels: K,
    ) -> CoreResult<Self> {
        Self::from_fuzzy_set_ref_with_backend_and_kernels(
            probs,
            degrees,
            config,
            R::default(),
            kernels,
        )
    }
}
