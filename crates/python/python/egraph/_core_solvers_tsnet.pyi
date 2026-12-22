from __future__ import annotations

from typing import Sequence, final

import numpy as np
import numpy.typing as npt

from ._core_core import Graph, Layout2d, Layout3d, LayoutNd
from ._core_manifold import ManifoldLayout2d
from ._core_neighborhood import BridgeCompConfig, KnnGraph, SparseProbabilities
from ._core_policies import (
    Hop2Budget,
    IbFftGridPolicy,
    KernelCompensationPolicy,
    KernelSofteningPolicy,
    OneHopWeightingMode,
)
from ._core_solvers_conformal import (
    FieldAccelPolicy as FieldAccelPolicy,
    FieldRepulsionKernel as FieldRepulsionKernel,
    ScaleNormalizedPolishConfig as ScaleNormalizedPolishConfig,
    TsNetStage as TsNetStage,
    UnifiedMetricAnchor as UnifiedMetricAnchor,
)
from ._core_types import (
    Dtype as Dtype,
    EntropyKernel as EntropyKernel,
    InterpolationOrder as InterpolationOrder,
    SolverStatus as SolverStatus,
    TargetKind as TargetKind,
    TsNetBackend as TsNetBackend,
    TwoHopSamplingMode as TwoHopSamplingMode,
    TwoHopScoringMode,
    TwoHopWeightingMode,
    _DtypeLike,
    _WeightArrayLike,
)

_AnyLayout = Layout2d | Layout3d | LayoutNd | ManifoldLayout2d

__all__ = [
    "Dtype",
    "EntropyKernel",
    "ExaggerationReleasePolicy",
    "ExaggerationSchedulePolicy",
    "FitFieldStats",
    "InterpolationOrder",
    "SolverStatus",
    "TargetKind",
    "TsNetBackend",
    "TsNetSolver",
    "TsNetStage",
    "TwoHopSamplingMode",
    "TwoHopWeightingMode",
    "compute_critical_exaggeration",
    "critically_damped_release_step",
    "l_tsnet_knn_params",
    "tsnet_linear_lr",
    "tsnet_stability_capped_stage_lr",
]

@final
class ExaggerationSchedulePolicy:
    @staticmethod
    def fixed_stages() -> ExaggerationSchedulePolicy: ...
    @staticmethod
    def spectral_below_critical(margin: float = 0.1) -> ExaggerationSchedulePolicy: ...
    @property
    def kind(self) -> str: ...
    @property
    def margin(self) -> float | None: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class ExaggerationReleasePolicy:
    @staticmethod
    def standard() -> ExaggerationReleasePolicy: ...
    @staticmethod
    def critically_damped_zeta_one() -> ExaggerationReleasePolicy: ...
    @property
    def kind(self) -> str: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __ne__(self, value: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class FitFieldStats:
    @property
    def particle_forward_ffts(self) -> int: ...
    @property
    def kernel_forward_ffts(self) -> int: ...
    @property
    def inverse_ffts(self) -> int: ...
    @property
    def total_fft_2d_calls(self) -> int: ...
    @property
    def kernel_cache_hits(self) -> int: ...
    def to_dict(self) -> dict[str, int]: ...
    def keys(self) -> list[str]: ...
    def __getitem__(self, key: str, /) -> int: ...
    def __contains__(self, key: object, /) -> bool: ...
    def __repr__(self) -> str: ...

@final
class TsNetSolver:
    def __new__(
        cls, graph: Graph, backend: TsNetBackend | None = None, *,
        target: TargetKind | None = None, perplexity_c: float = 0.9, min_perplexity: float = 5.0,
        max_perplexity: float = 1200.0, power: float = 2.0, sigma_iters: int = 50,
        sigma_tolerance: float = 1e-5, row_normalize: bool = False,
        stage_iterations: Sequence[int] | None = None, exaggeration: float = 4.0,
        lambda_c_stage1: float = 0.1, lambda_c_stage2: float = 0.01, lambda_c_stage3: float = 0.0,
        lambda_r_stage3: float = 0.0, learning_rate: float = 200.0, momentum: float = 0.8,
        epsilon_r: float = 0.05, theta: float = 0.5, intervals: int = 25,
        interpolation_order: InterpolationOrder | int | None = None, min_grid_dim: int = 64,
        max_grid_dim: int = 512, grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None, jacobi_precondition: bool = True,
        min_lambda_sum: float = 1e-12, min_total_z: float = 1e-12, entropy_min_dist: float = 1e-12,
        quadtree_max_depth: int = 32, coincident_dist_sq: float = 1e-12,
        lr_warmup_steps: int | None = None, max_step_norm: float | None = None,
        adaptive_gains: bool = False, entropy_kernel: EntropyKernel | None = None,
        kernel_cache_tolerance: float = 0.005, continuous_exag_cosine: bool = False,
        stage3_decay_tether_to_zero: bool = False,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TsNetSolver: ...
    @staticmethod
    def pure_2hop(
        graph: Graph, backend: TsNetBackend | None = None, *,
        target: TargetKind | None = None, perplexity_c: float = 0.9, min_perplexity: float = 5.0,
        max_perplexity: float = 1200.0, power: float = 2.0, sigma_iters: int = 50,
        sigma_tolerance: float = 1e-5, row_normalize: bool = False,
        stage_iterations: Sequence[int] | None = None, exaggeration: float = 4.0,
        lambda_c_stage1: float = 0.1, lambda_c_stage2: float = 0.01, lambda_c_stage3: float = 0.0,
        lambda_r_stage3: float = 0.0, learning_rate: float = 200.0, momentum: float = 0.8,
        epsilon_r: float = 0.05, theta: float = 0.5, intervals: int = 25,
        interpolation_order: InterpolationOrder | int | None = None, min_grid_dim: int = 64,
        max_grid_dim: int = 512, grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None, jacobi_precondition: bool = True,
        min_lambda_sum: float = 1e-12, min_total_z: float = 1e-12, entropy_min_dist: float = 1e-12,
        quadtree_max_depth: int = 32, coincident_dist_sq: float = 1e-12,
        lr_warmup_steps: int | None = None, max_step_norm: float | None = None,
        adaptive_gains: bool = False, entropy_kernel: EntropyKernel | None = None,
        kernel_cache_tolerance: float = 0.005, continuous_exag_cosine: bool = False,
        stage3_decay_tether_to_zero: bool = False,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TsNetSolver: ...
    @staticmethod
    def from_knn(
        knn: KnnGraph, perplexities: _WeightArrayLike | float | None = None,
        uniform_perplexity: float = 15.0, *, target: TargetKind | None = None,
        backend: TsNetBackend | None = None, power: float = 2.0, sigma_iters: int = 50,
        sigma_tolerance: float = 1e-5, row_normalize: bool = False,
        stage_iterations: Sequence[int] | None = None, exaggeration: float = 4.0,
        lambda_c_stage1: float = 0.1, lambda_c_stage2: float = 0.01, lambda_c_stage3: float = 0.0,
        lambda_r_stage3: float = 0.0, learning_rate: float = 200.0, momentum: float = 0.8,
        epsilon_r: float = 0.05, theta: float = 0.5, intervals: int = 25,
        interpolation_order: InterpolationOrder | int | None = None, min_grid_dim: int = 64,
        max_grid_dim: int = 512, grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None, jacobi_precondition: bool = True,
        min_lambda_sum: float = 1e-12, min_total_z: float = 1e-12, entropy_min_dist: float = 1e-12,
        quadtree_max_depth: int = 32, coincident_dist_sq: float = 1e-12,
        lr_warmup_steps: int | None = None, max_step_norm: float | None = None,
        adaptive_gains: bool = False, entropy_kernel: EntropyKernel | None = None,
        kernel_cache_tolerance: float = 0.005, continuous_exag_cosine: bool = False,
        stage3_decay_tether_to_zero: bool = False,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TsNetSolver: ...
    @staticmethod
    def from_probabilities(
        probs: SparseProbabilities, backend: TsNetBackend | None = None, *,
        target: TargetKind | None = None, stage_iterations: Sequence[int] | None = None,
        exaggeration: float = 4.0, lambda_c_stage1: float = 0.1, lambda_c_stage2: float = 0.01,
        lambda_c_stage3: float = 0.0, lambda_r_stage3: float = 0.0, learning_rate: float = 200.0,
        momentum: float = 0.8, epsilon_r: float = 0.05, theta: float = 0.5, intervals: int = 25,
        interpolation_order: InterpolationOrder | int | None = None, min_grid_dim: int = 64,
        max_grid_dim: int = 512, grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None, jacobi_precondition: bool = True,
        min_lambda_sum: float = 1e-12, min_total_z: float = 1e-12, entropy_min_dist: float = 1e-12,
        quadtree_max_depth: int = 32, coincident_dist_sq: float = 1e-12,
        lr_warmup_steps: int | None = None, max_step_norm: float | None = None,
        adaptive_gains: bool = False, entropy_kernel: EntropyKernel | None = None,
        kernel_cache_tolerance: float = 0.005, continuous_exag_cosine: bool = False,
        stage3_decay_tether_to_zero: bool = False,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TsNetSolver: ...
    @staticmethod
    def from_probabilities_with_stages(
        probs: SparseProbabilities, stages: Sequence[TsNetStage], *,
        target: TargetKind | None = None, backend: TsNetBackend | None = None,
        repulsion_kernel: FieldRepulsionKernel | None = None, final_lr_floor: float = 1.0,
        alpha_update_interval: int = 10, learning_rate: float = 200.0,
        jacobi_precondition: bool = True, momentum: float = 0.8, epsilon_r: float = 0.05,
        theta: float = 0.5, intervals: int = 25,
        interpolation_order: InterpolationOrder | int | None = None, min_grid_dim: int = 64,
        max_grid_dim: int = 512, grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None, min_lambda_sum: float = 1e-12,
        min_total_z: float = 1e-12, entropy_min_dist: float = 1e-12, quadtree_max_depth: int = 32,
        coincident_dist_sq: float = 1e-12, lr_warmup_steps: int | None = None,
        max_step_norm: float | None = None, adaptive_gains: bool = False,
        entropy_kernel: EntropyKernel | None = None, kernel_cache_tolerance: float = 0.005,
        continuous_exag_cosine: bool = False, stage3_decay_tether_to_zero: bool = False,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42, dtype: _DtypeLike | None = None,
    ) -> TsNetSolver: ...
    @staticmethod
    def from_probabilities_with_conformal(
        probs: SparseProbabilities, stages: Sequence[TsNetStage], *,
        edge_tether: _WeightArrayLike | None = None,
        metric_anchor: UnifiedMetricAnchor | None = None,
        repulsion_kernel: FieldRepulsionKernel | None = None, final_lr_floor: float = 1.0,
        alpha_update_interval: int = 10, target: TargetKind | None = None,
        backend: TsNetBackend | None = None, learning_rate: float = 200.0,
        jacobi_precondition: bool = True, momentum: float = 0.8, epsilon_r: float = 0.05,
        theta: float = 0.5, intervals: int = 25,
        interpolation_order: InterpolationOrder | int | None = None, min_grid_dim: int = 64,
        max_grid_dim: int = 512, grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None, min_lambda_sum: float = 1e-12,
        min_total_z: float = 1e-12, entropy_min_dist: float = 1e-12, quadtree_max_depth: int = 32,
        coincident_dist_sq: float = 1e-12, lr_warmup_steps: int | None = None,
        max_step_norm: float | None = None, adaptive_gains: bool = False,
        entropy_kernel: EntropyKernel | None = None, kernel_cache_tolerance: float = 0.005,
        continuous_exag_cosine: bool = False, stage3_decay_tether_to_zero: bool = False,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42, dtype: _DtypeLike | None = None,
    ) -> TsNetSolver: ...
    @staticmethod
    def from_graph_partial_bfs(
        graph: Graph, *, k: int = 15, uniform_perplexity: float = 15.0,
        target: TargetKind | None = None, backend: TsNetBackend | None = None, power: float = 2.0,
        sigma_iters: int = 50, sigma_tolerance: float = 1e-5, row_normalize: bool = False,
        stage_iterations: Sequence[int] | None = None, exaggeration: float = 4.0,
        lambda_c_stage1: float = 0.1, lambda_c_stage2: float = 0.01, lambda_c_stage3: float = 0.0,
        lambda_r_stage3: float = 0.0, learning_rate: float = 200.0, momentum: float = 0.8,
        epsilon_r: float = 0.05, theta: float = 0.5, intervals: int = 25,
        interpolation_order: InterpolationOrder | int | None = None, min_grid_dim: int = 64,
        max_grid_dim: int = 512, grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None, jacobi_precondition: bool = True,
        min_lambda_sum: float = 1e-12, min_total_z: float = 1e-12, entropy_min_dist: float = 1e-12,
        quadtree_max_depth: int = 32, coincident_dist_sq: float = 1e-12,
        lr_warmup_steps: int | None = None, max_step_norm: float | None = None,
        adaptive_gains: bool = False, entropy_kernel: EntropyKernel | None = None,
        kernel_cache_tolerance: float = 0.005, continuous_exag_cosine: bool = False,
        stage3_decay_tether_to_zero: bool = False,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TsNetSolver: ...
    @staticmethod
    def from_graph_row_normalized(
        graph: Graph, *, w2: float = 0.5, max_2hop_per_node: int | None = 256,
        stage_two_hop_caps: Sequence[int | None] | None = None, degree_beta: float = 0.0,
        deg_decay: float = 0.0, mode: TwoHopSamplingMode | None = None,
        max_bridge_degree: int | None = None, hop2_budget: Hop2Budget | None = None,
        one_hop_weighting: OneHopWeightingMode | None = None,
        two_hop_scoring: TwoHopScoringMode | None = None,
        two_hop_weighting: TwoHopWeightingMode | None = None,
        use_2hop_path_scores: bool = False,
        bridge_comp: BridgeCompConfig | None = None,
        stage_w2: Sequence[float | None] | None = None,
        stage_hop2_budgets: Sequence[Hop2Budget | None] | None = None,
        metric_anchor: UnifiedMetricAnchor | None = None,
        target: TargetKind | None = None, backend: TsNetBackend | None = None,
        stage_iterations: Sequence[int] | None = None, exaggeration: float = 4.0,
        lambda_c_stage1: float = 0.1, lambda_c_stage2: float = 0.01, lambda_c_stage3: float = 0.0,
        lambda_r_stage3: float = 0.0, learning_rate: float = 200.0, momentum: float = 0.8,
        epsilon_r: float = 0.05, theta: float = 0.5, intervals: int = 25,
        interpolation_order: InterpolationOrder | int | None = None, min_grid_dim: int = 64,
        max_grid_dim: int = 512, grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None, jacobi_precondition: bool = True,
        min_lambda_sum: float = 1e-12, min_total_z: float = 1e-12, entropy_min_dist: float = 1e-12,
        quadtree_max_depth: int = 32, coincident_dist_sq: float = 1e-12,
        lr_warmup_steps: int | None = None, max_step_norm: float | None = None,
        adaptive_gains: bool = False, entropy_kernel: EntropyKernel | None = None,
        kernel_cache_tolerance: float = 0.005, continuous_exag_cosine: bool = False,
        stage3_decay_tether_to_zero: bool = False,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TsNetSolver: ...
    @staticmethod
    def from_graph_row_normalized_with_conformal(
        graph: Graph, metric_anchor: UnifiedMetricAnchor, *,
        stages: Sequence[TsNetStage] | None = None,
        w2: float = 0.5, max_2hop_per_node: int | None = 256,
        stage_two_hop_caps: Sequence[int | None] | None = None, degree_beta: float = 0.0,
        deg_decay: float = 0.0, mode: TwoHopSamplingMode | None = None,
        max_bridge_degree: int | None = None, hop2_budget: Hop2Budget | None = None,
        one_hop_weighting: OneHopWeightingMode | None = None,
        two_hop_scoring: TwoHopScoringMode | None = None,
        two_hop_weighting: TwoHopWeightingMode | None = None,
        use_2hop_path_scores: bool = False,
        bridge_comp: BridgeCompConfig | None = None,
        stage_w2: Sequence[float | None] | None = None,
        stage_hop2_budgets: Sequence[Hop2Budget | None] | None = None,
        repulsion_kernel: FieldRepulsionKernel | None = None,
        final_lr_floor: float = 1.0, alpha_update_interval: int = 10,
        target: TargetKind | None = None, backend: TsNetBackend | None = None,
        stage_iterations: Sequence[int] | None = None, exaggeration: float | None = None,
        lambda_c_stage1: float | None = None, lambda_c_stage2: float | None = None,
        lambda_c_stage3: float | None = None, lambda_r_stage3: float | None = None,
        learning_rate: float = 200.0, momentum: float = 0.8,
        epsilon_r: float = 0.05, theta: float = 0.5, intervals: int = 25,
        interpolation_order: InterpolationOrder | int | None = None, min_grid_dim: int = 64,
        max_grid_dim: int = 512, grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None, jacobi_precondition: bool = True,
        min_lambda_sum: float = 1e-12, min_total_z: float = 1e-12, entropy_min_dist: float = 1e-12,
        quadtree_max_depth: int = 32, coincident_dist_sq: float = 1e-12,
        lr_warmup_steps: int | None = None, max_step_norm: float | None = None,
        adaptive_gains: bool = False, entropy_kernel: EntropyKernel | None = None,
        kernel_cache_tolerance: float = 0.005, continuous_exag_cosine: bool = False,
        stage3_decay_tether_to_zero: bool = False,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TsNetSolver: ...
    @staticmethod
    def rn_tsnet(
        graph: Graph, *, target: TargetKind | None = None, backend: TsNetBackend | None = None,
        w2: float = 0.5, max_2hop_per_node: int | None = 256,
        stage_two_hop_caps: Sequence[int | None] | None = None,
        hop2_budget: Hop2Budget | None = None,
        one_hop_weighting: OneHopWeightingMode | None = None,
        two_hop_scoring: TwoHopScoringMode | None = None,
        two_hop_weighting: TwoHopWeightingMode | None = None,
        use_2hop_path_scores: bool = False,
        bridge_comp: BridgeCompConfig | None = None,
        stage_w2: Sequence[float | None] | None = None,
        stage_hop2_budgets: Sequence[Hop2Budget | None] | None = None,
        stage_iterations: Sequence[int] | None = None, exaggeration: float | None = None,
        lambda_c_stage1: float | None = None, lambda_c_stage2: float | None = None,
        lambda_c_stage3: float | None = None, lambda_r_stage3: float | None = None,
        learning_rate: float | None = None, jacobi_precondition: bool | None = None,
        momentum: float | None = None, epsilon_r: float | None = None, theta: float = 0.5,
        intervals: int = 25, interpolation_order: InterpolationOrder | int | None = None,
        min_grid_dim: int = 64, max_grid_dim: int = 512,
        grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None,
        min_lambda_sum: float | None = None, min_total_z: float = 1e-12,
        entropy_min_dist: float = 1e-12, quadtree_max_depth: int = 32,
        coincident_dist_sq: float = 1e-12, lr_warmup_steps: int | None = None,
        max_step_norm: float | None = 2.0, adaptive_gains: bool = False,
        entropy_kernel: EntropyKernel | None = None, kernel_cache_tolerance: float = 0.005,
        continuous_exag_cosine: bool | None = None,
        stage3_decay_tether_to_zero: bool | None = None,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TsNetSolver: ...
    @staticmethod
    def rn_tsnet_fast(
        graph: Graph, *, target: TargetKind | None = None, backend: TsNetBackend | None = None,
        w2: float = 0.5, max_2hop_per_node: int | None = 256,
        stage_two_hop_caps: Sequence[int | None] | None = None,
        hop2_budget: Hop2Budget | None = None,
        two_hop_weighting: TwoHopWeightingMode | None = None,
        bridge_comp: BridgeCompConfig | None = None,
        stage_w2: Sequence[float | None] | None = None,
        stage_hop2_budgets: Sequence[Hop2Budget | None] | None = None,
        stage_iterations: Sequence[int] | None = None, exaggeration: float | None = None,
        lambda_c_stage1: float | None = None, lambda_c_stage2: float | None = None,
        lambda_c_stage3: float | None = None, lambda_r_stage3: float | None = None,
        learning_rate: float | None = None, jacobi_precondition: bool | None = None,
        momentum: float | None = None, epsilon_r: float | None = None,
        final_lr_floor: float | None = None, theta: float = 0.5, intervals: int = 25,
        interpolation_order: InterpolationOrder | int | None = None, min_grid_dim: int = 64,
        max_grid_dim: int = 512, grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None,
        min_lambda_sum: float | None = None, min_total_z: float = 1e-12,
        entropy_min_dist: float = 1e-12, quadtree_max_depth: int = 32,
        coincident_dist_sq: float = 1e-12, lr_warmup_steps: int | None = None,
        max_step_norm: float | None = 2.0, adaptive_gains: bool = False,
        entropy_kernel: EntropyKernel | None = None, kernel_cache_tolerance: float = 0.005,
        continuous_exag_cosine: bool | None = None,
        stage3_decay_tether_to_zero: bool | None = None,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TsNetSolver: ...
    @staticmethod
    def rn_tsnet_balanced(
        graph: Graph, *, target: TargetKind | None = None, backend: TsNetBackend | None = None,
        w2: float | None = None, max_2hop_per_node: int | None = 256,
        stage_two_hop_caps: Sequence[int | None] | None = None,
        hop2_budget: Hop2Budget | None = None,
        two_hop_weighting: TwoHopWeightingMode | None = None,
        bridge_comp: BridgeCompConfig | None = None,
        stage_w2: Sequence[float | None] | None = None,
        stage_hop2_budgets: Sequence[Hop2Budget | None] | None = None,
        stage_iterations: Sequence[int] | None = None, learning_rate: float | None = None,
        theta: float = 0.5, intervals: int = 25,
        interpolation_order: InterpolationOrder | int | None = None, min_grid_dim: int = 64,
        max_grid_dim: int = 512, grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None, min_total_z: float = 1e-12,
        entropy_min_dist: float = 1e-12, quadtree_max_depth: int = 32,
        coincident_dist_sq: float = 1e-12, max_step_norm: float | None = 2.0,
        adaptive_gains: bool = False, entropy_kernel: EntropyKernel | None = None,
        kernel_cache_tolerance: float = 0.005,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TsNetSolver:
        """Balanced RN-tsNET preset (4 stages (250, 250, 425, 75), w2=0.50, Hop2Budget.capped(0.75) -> capped(0.60))."""
        ...
    @staticmethod
    def rn_tsnet_drng(
        graph: Graph, *, target: TargetKind | None = None, backend: TsNetBackend | None = None,
        w2: float | None = None, max_2hop_per_node: int | None = 256,
        stage_two_hop_caps: Sequence[int | None] | None = None,
        hop2_budget: Hop2Budget | None = None,
        two_hop_weighting: TwoHopWeightingMode | None = None,
        bridge_comp: BridgeCompConfig | None = None,
        stage_w2: Sequence[float | None] | None = None,
        stage_hop2_budgets: Sequence[Hop2Budget | None] | None = None,
        stage_iterations: Sequence[int] | None = None, learning_rate: float | None = None,
        theta: float = 0.5, intervals: int = 25,
        interpolation_order: InterpolationOrder | int | None = None, min_grid_dim: int = 64,
        max_grid_dim: int = 512, grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None, min_total_z: float = 1e-12,
        entropy_min_dist: float = 1e-12, quadtree_max_depth: int = 32,
        coincident_dist_sq: float = 1e-12, max_step_norm: float | None = 2.0,
        adaptive_gains: bool = False, entropy_kernel: EntropyKernel | None = None,
        kernel_cache_tolerance: float = 0.005,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TsNetSolver:
        """dRNG-oriented RN-tsNET preset (3 stages (250, 250, 500), w2=0.50, Hop2Budget.capped(0.50))."""
        ...
    @staticmethod
    def graph_tsne(
        graph: Graph, *, target: TargetKind | None = None, backend: TsNetBackend | None = None,
        stage_iterations: Sequence[int] | None = None, exaggeration: float | None = None,
        lambda_c_stage1: float | None = None, lambda_c_stage2: float | None = None,
        lambda_c_stage3: float | None = None, lambda_r_stage3: float | None = None,
        learning_rate: float | None = None, jacobi_precondition: bool | None = None,
        momentum: float | None = None, epsilon_r: float | None = None, theta: float = 0.5,
        intervals: int = 25, interpolation_order: InterpolationOrder | int | None = None,
        min_grid_dim: int = 64, max_grid_dim: int = 512,
        grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None,
        min_lambda_sum: float | None = None, min_total_z: float = 1e-12,
        entropy_min_dist: float = 1e-12, quadtree_max_depth: int = 32,
        coincident_dist_sq: float = 1e-12, lr_warmup_steps: int | None = None,
        max_step_norm: float | None = 2.0, adaptive_gains: bool = False,
        entropy_kernel: EntropyKernel | None = None, kernel_cache_tolerance: float = 0.005,
        continuous_exag_cosine: bool | None = None,
        stage3_decay_tether_to_zero: bool | None = None,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TsNetSolver: ...
    @staticmethod
    def l_tsnet(
        graph: Graph, *, k: int = 30, uniform_perplexity: float = 30.0,
        target: TargetKind | None = None, backend: TsNetBackend | None = None,
        stage_iterations: Sequence[int] | None = None, exaggeration: float | None = None,
        lambda_c_stage1: float | None = None, lambda_c_stage2: float | None = None,
        lambda_r_stage2: float | None = None, learning_rate: float | None = None,
        jacobi_precondition: bool | None = None, momentum: float | None = None,
        epsilon_r: float | None = None, theta: float = 0.5, intervals: int = 25,
        interpolation_order: InterpolationOrder | int | None = None, min_grid_dim: int = 64,
        max_grid_dim: int = 512, grid_policy: IbFftGridPolicy | None = None,
        softening_policy: KernelSofteningPolicy | None = None, kernel_compensation: KernelCompensationPolicy | None = None,
        min_lambda_sum: float | None = None, min_total_z: float = 1e-12,
        entropy_min_dist: float = 1e-12, quadtree_max_depth: int = 32,
        coincident_dist_sq: float = 1e-12, lr_warmup_steps: int | None = None,
        max_step_norm: float | None = 5.0, adaptive_gains: bool = True,
        entropy_kernel: EntropyKernel | None = None, kernel_cache_tolerance: float = 0.005,
        continuous_exag_cosine: bool | None = None,
        stage3_decay_tether_to_zero: bool | None = None,
        accel_policy: FieldAccelPolicy | None = None,
        scale_normalized_polish: ScaleNormalizedPolishConfig | None = None, amari_alpha: float | None = None, exaggeration_schedule: ExaggerationSchedulePolicy | None = None, release_damping: ExaggerationReleasePolicy | None = None,
        seed: int = 42,
        dtype: _DtypeLike | None = None,
    ) -> TsNetSolver: ...
    def validate_target(self, layout: _AnyLayout) -> None: ...
    def step(self, layout: _AnyLayout) -> SolverStatus: ...
    def run_steps(self, layout: _AnyLayout, steps: int) -> SolverStatus: ...
    def run(self, layout: _AnyLayout) -> SolverStatus: ...
    @property
    def target(self) -> TargetKind: ...
    @property
    def status(self) -> SolverStatus: ...
    @property
    def iteration(self) -> int: ...
    @property
    def total_iterations(self) -> int | None: ...
    @property
    def is_finished(self) -> bool: ...
    @property
    def resolved_backend(self) -> TsNetBackend: ...
    @property
    def total_fft_2d_calls(self) -> int: ...
    def last_fft_stats(self) -> FitFieldStats | None: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def num_edges(self) -> int: ...
    @property
    def num_undirected_edges(self) -> int: ...
    @property
    def stage_index(self) -> int: ...
    @property
    def current_stage_lr(self) -> float: ...
    @property
    def current_effective_lr(self) -> float: ...
    @property
    def adaptive_gains(self) -> bool: ...
    @property
    def entropy_kernel(self) -> EntropyKernel: ...
    @property
    def kernel_cache_tolerance(self) -> float | None: ...
    @property
    def kernel_compensation(self) -> KernelCompensationPolicy | None: ...
    @property
    def continuous_exag_cosine(self) -> bool: ...
    @property
    def stage3_decay_tether_to_zero(self) -> bool: ...
    @property
    def coarse_max_2hop_per_node(self) -> int | None: ...
    @property
    def amari_alpha(self) -> float | None: ...
    @property
    def exaggeration_schedule(self) -> ExaggerationSchedulePolicy: ...
    @property
    def release_damping(self) -> ExaggerationReleasePolicy: ...
    @property
    def arn_restarts(self) -> int: ...
    @property
    def last_virial_scale(self) -> float: ...
    def probabilities_csr(
        self,
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.uint32], npt.NDArray[np.float64]] | None: ...
    def to_sparse_probabilities(self) -> SparseProbabilities: ...
    def to_stage_sparse_probabilities(self, stage_idx: int) -> SparseProbabilities: ...
    @property
    def dtype(self) -> Dtype: ...
    def __repr__(self) -> str: ...

def tsnet_linear_lr(
    num_nodes: int,
    *,
    divisor: float = 3.0,
    min_lr: float = 10.0,
) -> float: ...

def tsnet_stability_capped_stage_lr(
    stage: TsNetStage,
    num_nodes: int,
    base_lr: float,
    *,
    default_momentum: float = 0.8,
    min_lambda_sum: float = 1e-12,
) -> float: ...

def l_tsnet_knn_params(num_nodes: int) -> tuple[int, float]: ...

def compute_critical_exaggeration(graph: Graph, probs: SparseProbabilities) -> float: ...

def critically_damped_release_step(
    x: float, v: float, x_target: float, omega0: float, dt: float
) -> tuple[float, float]: ...
