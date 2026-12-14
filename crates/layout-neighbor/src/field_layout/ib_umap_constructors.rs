use std::marker::PhantomData;

use egraph_core::{
    CoreError, CoreResult, DeterministicRng, EdgeWeight, EuclideanLayout, Graph, SolverStatus,
};
use egraph_neighborhood::{
    DogVaradhanConfig, DogVaradhanLandmarks, KnnGraph, Sparse12HopPairs, SparseProbabilities,
    build_gumap_12hop_priority_csr, compute_fuzzy_simplicial_set,
    compute_regularized_dog_varadhan_landmarks,
};

use crate::validation::{compute_12hop_alt_distances, validate_sparse_probabilities};

use super::ib_umap::IbUmapSolver;
use super::ib_umap_config::{
    IbUmapConfig, IbUmapHubDamping, compute_median_row_sum_hub_eta, median_positive_row_sum,
};
use super::ib_umap_repulsion::{
    DefaultIbUmapBackend, IbUmapCore, IbUmapRepulsion, IbUmapStepKernels,
};

impl<L, R, K> IbUmapSolver<L, R, K>
where
    L: EuclideanLayout + DefaultIbUmapBackend,
    R: IbUmapRepulsion<L>,
    K: IbUmapStepKernels<L>,
{
    fn finish_from_pairs<W>(
        graph: &Graph<W>,
        pairs: Sparse12HopPairs,
        d1: Vec<f64>,
        d2: Vec<f64>,
        config: IbUmapConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        let n = graph.num_nodes();
        let knn = build_gumap_12hop_priority_csr(
            n,
            pairs.u1(),
            pairs.v1(),
            &d1,
            pairs.u2(),
            pairs.v2(),
            &d2,
            config.tier2_margin,
        )?;
        drop(pairs);
        drop(d1);
        drop(d2);
        let probs = compute_fuzzy_simplicial_set(&knn, config.sigma_iters, config.sigma_tolerance)?;
        drop(knn);
        let mut degrees = vec![0u32; n];
        if !graph.is_directed() {
            for (u, deg_out) in degrees.iter_mut().enumerate() {
                *deg_out = graph.degree(u) as u32;
            }
        } else {
            for u in 0..n {
                for &v in graph.neighbors(u) {
                    let v_usize = v as usize;
                    if v_usize != u && v_usize < n {
                        degrees[u] = degrees[u].saturating_add(1);
                        degrees[v_usize] = degrees[v_usize].saturating_add(1);
                    }
                }
            }
        }
        Self::from_fuzzy_set_with_backend_and_kernels(
            probs,
            Some(&degrees),
            config,
            backend,
            kernels,
        )
    }

    /// Constructs an [`IbUmapSolver`] from a [`Graph`] with explicit `backend` and `kernels`.
    #[inline]
    pub fn new_with_backend_and_kernels<W: EdgeWeight>(
        graph: &Graph<W>,
        config: IbUmapConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        let max_2hop = config.max_2hop_per_node;
        Self::from_graph_dog_with_backend_and_kernels(
            graph,
            max_2hop,
            &DogVaradhanConfig::default(),
            config,
            backend,
            kernels,
        )
    }

    /// Constructs an [`IbUmapSolver`] from a [`Graph`], precomputed [`DogVaradhanLandmarks`],
    /// and explicit `backend` and `kernels`.
    pub fn from_landmarks_with_backend_and_kernels<W>(
        graph: &Graph<W>,
        landmarks: &DogVaradhanLandmarks,
        max_2hop_per_node: usize,
        config: IbUmapConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        let n = graph.num_nodes();
        let (pairs, d1, d2) = compute_12hop_alt_distances(
            graph,
            landmarks,
            max_2hop_per_node,
            config.seed,
            config.eps_dist,
            "IbUmapSolver::from_landmarks_with_backend_and_kernels::landmarks",
        )?;
        if n <= 1 {
            drop(pairs);
            drop(d1);
            drop(d2);
            let degs = vec![0u32; n];
            return Self::from_fuzzy_set_with_backend_and_kernels(
                SparseProbabilities::empty(n),
                Some(&degs),
                config,
                backend,
                kernels,
            );
        }
        Self::finish_from_pairs(graph, pairs, d1, d2, config, backend, kernels)
    }

    /// Constructs an [`IbUmapSolver`] from a [`Graph`] using $O(|E|)$ 1+2-hop pair sampling,
    /// regularized DoG Varadhan landmark ALT distances, and explicit `backend` and `kernels`.
    pub fn from_graph_dog_with_backend_and_kernels<W: EdgeWeight>(
        graph: &Graph<W>,
        max_2hop_per_node: usize,
        dog_cfg: &DogVaradhanConfig,
        config: IbUmapConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        let n = graph.num_nodes();
        if u32::try_from(n).is_err() {
            return Err(CoreError::invalid_csr("n_nodes exceeds u32::MAX"));
        }
        let (landmarks, _dog_stats) = compute_regularized_dog_varadhan_landmarks(graph, dog_cfg)?;
        let (pairs, d1, d2) = compute_12hop_alt_distances(
            graph,
            &landmarks,
            max_2hop_per_node,
            config.seed,
            config.eps_dist,
            "IbUmapSolver::from_graph_dog_with_backend_and_kernels::landmarks",
        )?;
        drop(landmarks);
        if n <= 1 {
            drop(pairs);
            drop(d1);
            drop(d2);
            let degs = vec![0u32; n];
            return Self::from_fuzzy_set_with_backend_and_kernels(
                SparseProbabilities::empty(n),
                Some(&degs),
                config,
                backend,
                kernels,
            );
        }
        Self::finish_from_pairs(graph, pairs, d1, d2, config, backend, kernels)
    }

    /// Constructs an [`IbUmapSolver`] from a validated [`KnnGraph`] via
    /// [`compute_fuzzy_simplicial_set`] with explicit `backend` and `kernels`.
    pub fn from_knn_with_backend_and_kernels(
        knn: &KnnGraph,
        sigma_iters: usize,
        sigma_tolerance: f64,
        config: IbUmapConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        let probs = compute_fuzzy_simplicial_set(knn, sigma_iters, sigma_tolerance)?;
        Self::from_fuzzy_set_with_backend_and_kernels(probs, None, config, backend, kernels)
    }

    /// Constructs an [`IbUmapSolver`] directly from a precomputed fuzzy simplicial set
    /// [`SparseProbabilities`], optional per-node degrees, and explicit `backend` and `kernels`.
    pub fn from_fuzzy_set_with_backend_and_kernels(
        probs: SparseProbabilities,
        degrees: Option<&[u32]>,
        config: IbUmapConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        validate_sparse_probabilities(&probs)?;
        let n = probs.num_nodes();
        if let Some(deg) = degrees
            && deg.len() != n
        {
            return Err(CoreError::dimension_mismatch(
                n,
                deg.len(),
                "IbUmapSolver::from_fuzzy_set_with_backend_and_kernels::degrees",
            ));
        }
        let (_n, indptr, indices, values) = probs.into_parts();
        let mut edge_weights = Vec::with_capacity(values.len());
        for w in values {
            let wf = w as f32;
            if !wf.is_finite() {
                return Err(CoreError::non_finite(
                    "IbUmapSolver::from_fuzzy_set_with_backend_and_kernels::edge_weights",
                ));
            }
            edge_weights.push(wf);
        }
        Self::build_inner(
            n,
            indptr,
            indices,
            edge_weights,
            degrees,
            config,
            backend,
            kernels,
        )
    }

    /// Constructs an [`IbUmapSolver`] from a borrowed [`SparseProbabilities`] without cloning
    /// its `f64` values vector, using explicit `backend` and `kernels`.
    pub fn from_fuzzy_set_ref_with_backend_and_kernels(
        probs: &SparseProbabilities,
        degrees: Option<&[u32]>,
        config: IbUmapConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        config.validate()?;
        backend.validate()?;
        kernels.validate()?;
        validate_sparse_probabilities(probs)?;
        let n = probs.num_nodes();
        if let Some(deg) = degrees
            && deg.len() != n
        {
            return Err(CoreError::dimension_mismatch(
                n,
                deg.len(),
                "IbUmapSolver::from_fuzzy_set_ref_with_backend_and_kernels::degrees",
            ));
        }
        let indptr = probs.indptr().to_vec();
        let indices = probs.indices().to_vec();
        let mut edge_weights = Vec::with_capacity(probs.values().len());
        for &w in probs.values() {
            let wf = w as f32;
            if !wf.is_finite() {
                return Err(CoreError::non_finite(
                    "IbUmapSolver::from_fuzzy_set_ref_with_backend_and_kernels::edge_weights",
                ));
            }
            edge_weights.push(wf);
        }
        Self::build_inner(
            n,
            indptr,
            indices,
            edge_weights,
            degrees,
            config,
            backend,
            kernels,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_inner(
        n: usize,
        indptr: Vec<u32>,
        indices: Vec<u32>,
        edge_weights: Vec<f32>,
        degrees: Option<&[u32]>,
        config: IbUmapConfig,
        backend: R,
        kernels: K,
    ) -> CoreResult<Self> {
        let (a, b) = config.resolve_ab()?;
        let effective_mode = config.effective_hub_damping_mode()?.clone();
        if let IbUmapHubDamping::Explicit(ref explicit) = effective_mode
            && explicit.len() != n
        {
            return Err(CoreError::dimension_mismatch(
                n,
                explicit.len(),
                "IbUmapConfig::hub_damping_mode::Explicit",
            ));
        }

        let mut row_sums = vec![0.0_f64; n];
        for (i, row_sum) in row_sums.iter_mut().enumerate() {
            let start = indptr[i] as usize;
            let end = indptr[i + 1] as usize;
            let mut sum = 0.0_f64;
            for pos in start..end {
                if indices[pos] as usize != i {
                    let w = edge_weights[pos] as f64;
                    if w > 0.0 {
                        sum += w;
                    }
                }
            }
            *row_sum = sum;
        }
        let inv_median_row_sum = if n == 0 {
            1.0
        } else {
            1.0 / median_positive_row_sum(&row_sums)
        };

        let hub_eta = match effective_mode {
            IbUmapHubDamping::None => vec![1.0_f64; n],
            IbUmapHubDamping::InverseDegree => {
                let mut eta = vec![1.0_f64; n];
                for (i, eta_out) in eta.iter_mut().enumerate() {
                    let deg_i = match degrees {
                        Some(deg) => deg[i],
                        None => indptr[i + 1] - indptr[i],
                    };
                    *eta_out = 1.0 / (deg_i.max(1) as f64);
                }
                eta
            }
            IbUmapHubDamping::MedianRowSum => compute_median_row_sum_hub_eta(&row_sums),
            IbUmapHubDamping::InverseDegreePower { exponent } => {
                let mut eta = vec![1.0_f64; n];
                for (i, eta_out) in eta.iter_mut().enumerate() {
                    let deg_i = match degrees {
                        Some(deg) => deg[i],
                        None => indptr[i + 1] - indptr[i],
                    };
                    *eta_out = (deg_i.max(1) as f64).powf(-exponent);
                }
                eta
            }
            IbUmapHubDamping::Explicit(values) => values,
        };

        let backend_state = backend.init_state(n)?;
        let kernel_state = kernels.init_state(n)?;
        let space = L::init_ib_umap_workspace(n);

        let total_iterations = config.iterations;
        let status = if total_iterations == 0 {
            SolverStatus::Completed
        } else {
            SolverStatus::Initialized
        };
        let seed = config.seed;

        let core = IbUmapCore {
            config,
            a,
            b,
            num_nodes: n,
            indptr,
            indices,
            edge_weights,
            hub_eta,
            inv_median_row_sum,
            rng: DeterministicRng::from_seed_u64(seed),
            iteration: 0,
            total_iterations,
            status,
        };

        Ok(Self {
            core,
            space,
            backend,
            backend_state,
            kernels,
            kernel_state,
            _target: PhantomData,
        })
    }
}
