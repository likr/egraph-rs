from __future__ import annotations

from typing import Any, final

import numpy as np
import numpy.typing as npt

from ._core_core import Graph, Layout2d, LayoutNd
from ._core_linalg import CsrMatrix
from ._core_policies import (
    Hop2Budget as Hop2Budget,
    OneHopWeightingMode as OneHopWeightingMode,
    RerankSearchMode as RerankSearchMode,
)
from ._core_types import (
    TwoHopSamplingMode as TwoHopSamplingMode,
    TwoHopScoringMode as TwoHopScoringMode,
    TwoHopWeightingMode as TwoHopWeightingMode,
    _CoordArrayLike,
    _IndexArrayLike,
    _MatrixArrayLike,
    _WeightArrayLike,
)

__all__ = [
    "BridgeCompConfig",
    "BridgeCompReport",
    "DogVaradhanLandmarks",
    "DogVaradhanParamEstimate",
    "Hop2Budget",
    "KnnBuildResult",
    "KnnGraph",
    "KnnStats",
    "OneHopWeightingMode",
    "RerankSearchMode",
    "RhghLandmarkStats",
    "RhghLandmarks",
    "RhghLandmarksResult",
    "RhghTopologyEstimate",
    "Sparse12HopPairs",
    "SparseProbabilities",
    "TarjanBridge",
    "TwoHopSamplingMode",
    "TwoHopScoringMode",
    "TwoHopWeightingMode",
    "apply_chebyshev_dog_reweighting",
    "apply_escape_gated_bridge_compensation",
    "apply_escape_gated_bridge_compensation_with_config",
    "apply_relative_distance_floor",
    "build_capped_12hop_knn",
    "build_escape_tether_weights",
    "build_gumap_12hop_priority_csr",
    "build_hybrid_adaptive_knn",
    "build_pure_2hop_knn",
    "build_rerank_knn",
    "build_row_normalized_12hop_probabilities",
    "compute_2hop_neighborhood_sizes",
    "compute_fuzzy_simplicial_set",
    "compute_horvitz_thompson_gamma",
    "compute_knn_probabilities",
    "compute_median_2hop_perplexity",
    "compute_nodewise_2hop_perplexities",
    "compute_regularized_dog_varadhan_landmarks",
    "compute_regularized_dog_varadhan_landmarks_from_matrix",
    "default_hub_bridge_degree_cap",
    "estimate_dog_varadhan_params",
    "estimate_dog_varadhan_params_from_matrix",
    "estimate_rhgh_topology_params",
    "extract_1hop_2hop_csr",
    "extract_sparse_1hop_2hop_pairs",
    "find_ab_params",
    "find_tarjan_bridges",
    "graph_123hop_row_normalized_probabilities",
    "graph_12hop_row_normalized_probabilities",
    "graph_row_normalized_probabilities",
    "partial_bfs_knn",
    "symmetrize_row_normalized",
]

@final
class KnnStats:
    @property
    def avg_deg1(self) -> float: ...
    @property
    def avg_deg2(self) -> float: ...
    @property
    def avg_row_k(self) -> float: ...
    @property
    def min_row_k(self) -> int: ...
    @property
    def max_row_k(self) -> int: ...
    @property
    def nnz(self) -> int: ...
    @property
    def n_1hop(self) -> int: ...
    @property
    def n_2hop(self) -> int: ...
    @property
    def n_truncated_1hop(self) -> int: ...
    @property
    def n_truncated_2hop(self) -> int: ...
    @property
    def n_filled_residual(self) -> int: ...
    @property
    def n_pure_2hop_rows(self) -> int: ...
    def to_dict(self) -> dict[str, int | float]: ...
    def keys(self) -> list[str]: ...
    def __contains__(self, key: object, /) -> bool: ...
    def __getitem__(self, key: str, /) -> int | float: ...
    def __repr__(self) -> str: ...

@final
class KnnBuildResult:
    @property
    def knn(self) -> KnnGraph: ...
    @property
    def k2_deg(self) -> npt.NDArray[np.uint32] | None: ...
    @property
    def stats(self) -> KnnStats: ...
    def __repr__(self) -> str: ...

@final
class DogVaradhanParamEstimate:
    @property
    def lambda_max(self) -> float: ...
    @property
    def t1(self) -> float: ...
    @property
    def t2(self) -> float: ...
    @property
    def alpha(self) -> float: ...
    @property
    def degree(self) -> int: ...
    @property
    def coarse_degree(self) -> int: ...
    @property
    def t_coarse(self) -> float: ...
    def __repr__(self) -> str: ...

@final
class RhghTopologyEstimate:
    @property
    def deg_cv(self) -> float: ...
    @property
    def leaf_fraction(self) -> float: ...
    @property
    def mean_degree(self) -> float: ...
    @property
    def exp2(self) -> float: ...
    @property
    def s_sw(self) -> float: ...
    @property
    def gamma(self) -> float: ...
    @property
    def p_exp(self) -> float: ...
    def __repr__(self) -> str: ...

@final
class RhghLandmarkStats:
    @property
    def gamma(self) -> float: ...
    @property
    def p_exp(self) -> float: ...
    @property
    def n_landmarks(self) -> int: ...
    @property
    def num_probes(self) -> int: ...
    @property
    def max_pcg_iters(self) -> int: ...
    @property
    def total_pcg_iters(self) -> int: ...
    @property
    def all_converged(self) -> bool: ...
    @property
    def edge_med_scale(self) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...
    def keys(self) -> list[str]: ...
    def __contains__(self, key: object, /) -> bool: ...
    def __getitem__(self, key: str, /) -> Any: ...
    def __repr__(self) -> str: ...

@final
class RhghLandmarksResult:
    @property
    def landmarks(self) -> RhghLandmarks: ...
    @property
    def stats(self) -> RhghLandmarkStats: ...
    def __repr__(self) -> str: ...

@final
class DogVaradhanLandmarks:
    @property
    def num_nodes(self) -> int: ...
    @property
    def num_landmarks(self) -> int: ...
    def landmarks(self) -> npt.NDArray[np.uint32]: ...
    def table(self) -> npt.NDArray[np.float64]: ...
    def coarse_table(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def t1(self) -> float: ...
    @property
    def t2(self) -> float: ...
    @property
    def alpha(self) -> float: ...
    @property
    def delta_psd(self) -> float: ...
    @property
    def beta_eff(self) -> float: ...
    @property
    def beta_recommended(self) -> float: ...
    @property
    def degree(self) -> int: ...
    @property
    def coarse_degree(self) -> int: ...
    @property
    def used_coarse_scaffold(self) -> bool: ...
    def alt_distances(
        self, u: _IndexArrayLike, v: _IndexArrayLike
    ) -> npt.NDArray[np.float64]: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class RhghLandmarks:
    @property
    def num_nodes(self) -> int: ...
    @property
    def num_landmarks(self) -> int: ...
    @property
    def gamma(self) -> float: ...
    @property
    def p_exp(self) -> float: ...
    @property
    def all_converged(self) -> bool: ...
    @property
    def edge_med_scale(self) -> float: ...
    def landmarks(self) -> npt.NDArray[np.uint32]: ...
    def table(self) -> npt.NDArray[np.float64]: ...
    def alt_distances(
        self, u: _IndexArrayLike, v: _IndexArrayLike
    ) -> npt.NDArray[np.float64]: ...
    def to_dog_landmarks(self) -> DogVaradhanLandmarks: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class KnnGraph:
    @staticmethod
    def from_csr(
        num_nodes: int,
        indptr: _IndexArrayLike,
        indices: _IndexArrayLike,
        distances: _WeightArrayLike,
    ) -> KnnGraph: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def nnz(self) -> int: ...
    def indptr(self) -> npt.NDArray[np.uint32]: ...
    def indices(self) -> npt.NDArray[np.uint32]: ...
    def distances(self) -> npt.NDArray[np.float64]: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class Sparse12HopPairs:
    @property
    def num_1hop(self) -> int: ...
    @property
    def num_2hop(self) -> int: ...
    def u1(self) -> npt.NDArray[np.uint32]: ...
    def v1(self) -> npt.NDArray[np.uint32]: ...
    def u2(self) -> npt.NDArray[np.uint32]: ...
    def v2(self) -> npt.NDArray[np.uint32]: ...
    def __repr__(self) -> str: ...

@final
class SparseProbabilities:
    @staticmethod
    def from_csr(
        num_nodes: int,
        indptr: _IndexArrayLike,
        indices: _IndexArrayLike,
        probabilities: _WeightArrayLike,
    ) -> SparseProbabilities: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def nnz(self) -> int: ...
    def indptr(self) -> npt.NDArray[np.uint32]: ...
    def indices(self) -> npt.NDArray[np.uint32]: ...
    def values(self) -> npt.NDArray[np.float64]: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

def apply_chebyshev_dog_reweighting(
    graph: Graph,
    probs: SparseProbabilities,
    *,
    degree: int = 16,
    num_probes: int = 16,
    t_short: float = 0.4,
    t_long: float = 3.5,
    reweight_beta: float = 0.5,
    seed: int = 42,
) -> SparseProbabilities: ...

def apply_relative_distance_floor(
    d1: _WeightArrayLike,
    d2: _WeightArrayLike,
    d3: _WeightArrayLike,
    *,
    eps_dist: float = 1e-6,
    min_ratio: float = 0.5,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    float,
]: ...

def build_capped_12hop_knn(
    graph: Graph,
    *,
    max_2hop_per_node: int = 32,
    seed: int = 42,
) -> KnnBuildResult: ...

def build_gumap_12hop_priority_csr(
    num_nodes: int,
    u1: _IndexArrayLike,
    v1: _IndexArrayLike,
    d1: _WeightArrayLike,
    u2: _IndexArrayLike,
    v2: _IndexArrayLike,
    d2: _WeightArrayLike,
    *,
    tier2_margin: float = 1.1,
) -> KnnGraph: ...

def build_hybrid_adaptive_knn(
    graph: Graph,
    coords: _MatrixArrayLike | Layout2d | LayoutNd,
    perplexities: _WeightArrayLike | float,
    *,
    k_factor: float = 3.0,
    k: int | None = None,
    margin_gap: float = 0.1,
    search_mode: RerankSearchMode | None = None,
    max_row_k: int | None = None,
) -> KnnBuildResult: ...

def build_pure_2hop_knn(
    graph: Graph,
) -> KnnBuildResult: ...

def build_rerank_knn(
    coords: _CoordArrayLike | Layout2d | LayoutNd,
    k: int = 15,
    *,
    search_mode: RerankSearchMode | None = None,
) -> KnnGraph: ...

def build_row_normalized_12hop_probabilities(
    graph: Graph,
    *,
    w2: float = 0.5,
    max_2hop_per_node: int | None = 256,
    sampling_mode: TwoHopSamplingMode | None = None,
    max_bridge_degree: int | None = None,
    degree_beta: float = 0.0,
    deg_decay: float = 0.0,
    hop2_budget: Hop2Budget | None = None,
    one_hop_weighting: OneHopWeightingMode | None = None,
    two_hop_scoring: TwoHopScoringMode | None = None,
    two_hop_weighting: TwoHopWeightingMode | None = None,
    use_2hop_path_scores: bool = False,
    seed: int = 42,
) -> SparseProbabilities: ...

def compute_2hop_neighborhood_sizes(graph: Graph) -> npt.NDArray[np.uint32]: ...

def compute_fuzzy_simplicial_set(
    knn: KnnGraph,
    *,
    sigma_iters: int = 64,
    sigma_tolerance: float = 1e-5,
    fuzzy_threshold: float = 1e-7,
) -> SparseProbabilities: ...

def compute_horvitz_thompson_gamma(
    gamma_non2: float, num_nodes: int, neg_per_node: int
) -> float: ...

def compute_knn_probabilities(
    knn: KnnGraph,
    perplexities: _WeightArrayLike | float,
    *,
    power: float = 2.0,
    sigma_iters: int = 50,
    sigma_tolerance: float = 1e-5,
    row_normalize: bool = False,
    min_prob_sum: float = 1e-12,
    perplexity_margin: float = 0.01,
) -> SparseProbabilities: ...

def compute_median_2hop_perplexity(
    graph: Graph,
    *,
    c: float = 1.5,
    min_perplexity: float = 15.0,
    max_perplexity: float = 1200.0,
) -> float: ...

def compute_nodewise_2hop_perplexities(
    graph: Graph,
    *,
    c: float = 0.9,
    min_perplexity: float = 5.0,
    max_perplexity: float = 1200.0,
) -> npt.NDArray[np.float64]: ...

def compute_regularized_dog_varadhan_landmarks(
    graph: Graph,
    *,
    degree: int = 40,
    coarse_degree: int = 75,
    num_landmarks: int = 64,
    seed: int = 42,
    degree_normalize: bool = True,
    p_exp: float = 0.5,
    eps_psd: float = 1e-4,
    t_coarse: float = 48.0,
    t1: float = 1.0,
    t2: float = 4.0,
    alpha: float = 0.5,
    beta_floor: float = 1e-4,
    eps_sim: float = 1e-12,
) -> DogVaradhanLandmarks: ...

def compute_regularized_dog_varadhan_landmarks_from_matrix(
    graph: Graph,
    matrix: CsrMatrix,
    lambda_max: float,
    *,
    degree: int = 40,
    coarse_degree: int = 75,
    num_landmarks: int = 64,
    min_degree: int = 2,
    jl_dim: int = 64,
    seed: int = 42,
    degree_normalize: bool = True,
    p_exp: float = 0.5,
    eps_psd: float = 1e-4,
    t_coarse: float = 48.0,
    t1: float = 1.0,
    t2: float = 4.0,
    alpha: float = 0.5,
    beta_floor: float = 1e-4,
    eps_sim: float = 1e-12,
) -> DogVaradhanLandmarks: ...

def default_hub_bridge_degree_cap(num_nodes: int) -> int: ...

def estimate_dog_varadhan_params(
    graph: Graph,
    *,
    lambda_max: float = 2.0,
    t_coarse: float = 48.0,
) -> DogVaradhanParamEstimate: ...

def estimate_dog_varadhan_params_from_matrix(
    graph: Graph,
    matrix: CsrMatrix,
    *,
    t_coarse: float = 48.0,
    lanczos_steps: int = 16,
    safety_factor: float = 1.05,
    seed: int = 42,
) -> DogVaradhanParamEstimate: ...

def estimate_rhgh_topology_params(graph: Graph) -> RhghTopologyEstimate: ...

def extract_1hop_2hop_csr(graph: Graph) -> tuple[Graph, Graph]: ...

def extract_sparse_1hop_2hop_pairs(
    graph: Graph,
    *,
    max_2hop_per_node: int = 32,
    seed: int = 42,
    mode: TwoHopSamplingMode | None = None,
    max_bridge_degree: int | None = None,
) -> Sparse12HopPairs: ...

def find_ab_params(
    min_dist: float = 0.1,
    spread: float = 1.0,
    *,
    ab_fit_num_samples: int = 300,
) -> tuple[float, float]: ...

@final
class TarjanBridge:
    @property
    def u(self) -> int: ...
    @property
    def v(self) -> int: ...
    @property
    def small_side(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class BridgeCompConfig:
    def __new__(
        cls, *, b_target: float = 0.5, max_mult: float = 12.0, r_eff_min: float | None = None
    ) -> BridgeCompConfig: ...
    @property
    def b_target(self) -> float: ...
    @property
    def max_mult(self) -> float: ...
    @property
    def r_eff_min(self) -> float | None: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class BridgeCompReport:
    @property
    def total_bridges(self) -> int: ...
    @property
    def boosted_bridges(self) -> int: ...
    @property
    def max_applied_mult(self) -> float: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __repr__(self) -> str: ...

def find_tarjan_bridges(graph: Graph) -> list[TarjanBridge]: ...

def apply_escape_gated_bridge_compensation(
    probs: SparseProbabilities,
    graph: Graph,
    *,
    b_target: float = 0.5,
    max_mult: float = 12.0,
) -> BridgeCompReport: ...

def apply_escape_gated_bridge_compensation_with_config(
    probs: SparseProbabilities,
    graph: Graph,
    config: BridgeCompConfig | None = None,
) -> BridgeCompReport: ...

def build_escape_tether_weights(
    probs: SparseProbabilities,
    graph: Graph,
    *,
    b_thresh: float = 1.0,
    max_w: float = 1.0,
) -> npt.NDArray[np.float32]: ...

def graph_123hop_row_normalized_probabilities(
    graph: Graph,
    *,
    w2: float = 0.5,
    w3: float = 0.157,
    max_2hop_per_node: int = 64,
    max_3hop_per_node: int = 32,
    max_bridge_degree: int | None = None,
    seed: int = 42,
) -> SparseProbabilities: ...

def graph_12hop_row_normalized_probabilities(
    graph: Graph,
    *,
    w2: float = 0.5,
    max_2hop_per_node: int | None = 256,
    degree_beta: float = 0.0,
    mode: TwoHopSamplingMode | None = None,
    max_bridge_degree: int | None = None,
    two_hop_weighting: TwoHopWeightingMode | None = None,
    seed: int = 42,
) -> SparseProbabilities: ...

def graph_row_normalized_probabilities(
    graph: Graph,
) -> SparseProbabilities: ...

def partial_bfs_knn(
    graph: Graph,
    k: int = 30,
    *,
    seed: int = 42,
) -> KnnGraph: ...

def symmetrize_row_normalized(
    num_nodes: int,
    indptr: _IndexArrayLike,
    indices: _IndexArrayLike,
    weights: _WeightArrayLike,
) -> SparseProbabilities: ...
