use std::marker::PhantomData;

use egraph_core::{CoreError, CoreResult, ForceBufferRef, LayoutStorage, Scalar};
use egraph_neighborhood::Hop2Budget;
use egraph_spatial_fft::FieldRepulsionKernel;

use super::edge_shard::TwoHopShardOrdering;
use super::repulsion_fft::{
    amari_renyi_escort_exponents, amari_screen_inv_sq_2d, eval_amari_kernel_terms,
};
use super::space::TsNetCore;

/// Borrowed high-dimensional attraction affinity graph passed inside [`TsNetAttractionParams`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub enum TsNetAttractionGraph<'a> {
    /// Explicit symmetric joint-probability CSR (`indptr`, `indices`, `p_vals`).
    SymmetricWeightedCsr {
        /// CSR row pointer slice (`len == num_nodes + 1`).
        indptr: &'a [u32],
        /// CSR neighbor index slice (`len == nnz`).
        indices: &'a [u32],
        /// CSR symmetric joint probabilities (`len == nnz`).
        p_vals: &'a [f64],
    },
    /// Undirected factorized 1+2-hop row-normalized affinities (`u < v` half-storage).
    UndirectedFactorized12Hop {
        /// Number of vertices in the graph.
        num_nodes: usize,
        /// Canonical 1-hop source vertex slice (`u < v`).
        u1: &'a [u32],
        /// Canonical 1-hop target vertex slice (`u < v`).
        v1: &'a [u32],
        /// Active 2-hop source vertex slice (`u < v`; coarse prefix or full 2-hop).
        u2: &'a [u32],
        /// Active 2-hop target vertex slice (`u < v`; coarse prefix or full 2-hop).
        v2: &'a [u32],
        /// Active 2-hop affinity weight factor $w_2$.
        w2: f64,
        /// Per-node 1-hop scale factor $r_1[u]$ for the active stage.
        row_scale: &'a [f64],
        /// Per-node 2-hop scale factor $r_2[u]$ (with $w_2$ and any `Hop2Budget` folded in).
        row_scale_2hop: &'a [f64],
        /// Optional per-node degree-decay factor (empty when `degree_beta == 0.0`).
        deg_scale: &'a [f64],
        /// Optional per-pair 2-hop weights aligned 1:1 with `u2`/`v2`
        /// (empty for `Uniform`; `len == u2.len()` for `EmpiricalRandomWalk`).
        weights_2hop: &'a [f32],
    },
}

/// Borrowed attraction graph and stage parameters passed to
/// [`TsNetStepKernels::compute_attraction`](super::TsNetStepKernels::compute_attraction).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TsNetAttractionParams<'a> {
    pub(super) graph: TsNetAttractionGraph<'a>,
    pub(super) hop2_budget: Hop2Budget,
    pub(super) affinity_epoch: u64,
    pub(super) permuted_2d: bool,
    pub(super) twohop_shard: Option<(usize, TwoHopShardOrdering, usize)>,
    pub(super) bridge_boosts: &'a [(u32, f64)],
    /// Optional per-edge 1-hop slack-tether weights (`len == nnz` when present on CSR graphs).
    pub edge_tether: Option<&'a [f32]>,
    /// Active stage early exaggeration multiplier.
    pub exaggeration: f64,
    /// Kernel-matched attractive multiplier (`gamma` for `GeneralizedCauchy`, `1.0` otherwise).
    pub attr_gamma: f64,
    /// Active stage Pseudo-Huber coercive 1-hop attraction weight (`0.0` disables).
    pub coercive_1hop: f64,
    /// Active stage harmonic / slack-tether linear 1-hop spring weight (`0.0` disables).
    pub spring_1hop: f64,
    /// Active stage slack-tether deadzone radius $r_0 \ge 0$.
    pub spring_deadzone: f64,
}

impl<'a> TsNetAttractionParams<'a> {
    /// Creates a new [`TsNetAttractionParams`] for external/custom [`TsNetStepKernels`](super::TsNetStepKernels) callers.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn new(
        graph: TsNetAttractionGraph<'a>,
        edge_tether: Option<&'a [f32]>,
        exaggeration: f64,
        attr_gamma: f64,
        coercive_1hop: f64,
        spring_1hop: f64,
        spring_deadzone: f64,
    ) -> Self {
        Self {
            graph,
            hop2_budget: Hop2Budget::Uncapped,
            affinity_epoch: 0,
            permuted_2d: false,
            twohop_shard: None,
            bridge_boosts: &[],
            edge_tether,
            exaggeration,
            attr_gamma,
            coercive_1hop,
            spring_1hop,
            spring_deadzone,
        }
    }

    /// Returns the high-dimensional attraction affinity graph representation.
    #[inline]
    pub fn graph(&self) -> TsNetAttractionGraph<'a> {
        self.graph
    }

    /// Returns `(indptr, indices, p_vals)` when backed by
    /// [`TsNetAttractionGraph::SymmetricWeightedCsr`], or `None` for factorized 1+2-hop affinities.
    #[inline]
    pub fn probabilities_csr(&self) -> Option<(&'a [u32], &'a [u32], &'a [f64])> {
        match self.graph {
            TsNetAttractionGraph::SymmetricWeightedCsr {
                indptr,
                indices,
                p_vals,
            } => Some((indptr, indices, p_vals)),
            TsNetAttractionGraph::UndirectedFactorized12Hop { .. } => None,
        }
    }

    /// Returns the optional per-edge 1-hop slack-tether weights.
    #[inline]
    pub fn edge_tether(&self) -> Option<&'a [f32]> {
        self.edge_tether
    }

    /// Returns the active stage early exaggeration multiplier.
    #[inline]
    pub fn exaggeration(&self) -> f64 {
        self.exaggeration
    }

    /// Returns the kernel-matched attractive multiplier.
    #[inline]
    pub fn attr_gamma(&self) -> f64 {
        self.attr_gamma
    }

    /// Returns the active stage Pseudo-Huber coercive 1-hop weight.
    #[inline]
    pub fn coercive_1hop(&self) -> f64 {
        self.coercive_1hop
    }

    /// Returns the active stage linear 1-hop spring weight.
    #[inline]
    pub fn spring_1hop(&self) -> f64 {
        self.spring_1hop
    }

    /// Returns the active stage slack-tether deadzone radius.
    #[inline]
    pub fn spring_deadzone(&self) -> f64 {
        self.spring_deadzone
    }

    pub(super) fn validate_graph(
        &self,
        expected_nodes: usize,
        ctx: &'static str,
    ) -> CoreResult<()> {
        match self.graph {
            TsNetAttractionGraph::SymmetricWeightedCsr {
                indptr,
                indices,
                p_vals,
            } => {
                if indptr.len() != expected_nodes + 1 {
                    return Err(CoreError::dimension_mismatch(
                        expected_nodes + 1,
                        indptr.len(),
                        ctx,
                    ));
                }
                if indices.len() != p_vals.len() {
                    return Err(CoreError::dimension_mismatch(
                        indices.len(),
                        p_vals.len(),
                        ctx,
                    ));
                }
                if self.coercive_1hop > 0.0 || self.spring_1hop > 0.0 {
                    let t = self.edge_tether.ok_or_else(|| {
                        CoreError::invalid_input(
                            "coercive_1hop or spring_1hop > 0 requires edge_tether weights",
                        )
                    })?;
                    if t.len() != indices.len() {
                        return Err(CoreError::dimension_mismatch(indices.len(), t.len(), ctx));
                    }
                }
            }
            TsNetAttractionGraph::UndirectedFactorized12Hop {
                num_nodes,
                u1,
                v1,
                u2,
                v2,
                row_scale,
                row_scale_2hop,
                deg_scale,
                weights_2hop,
                ..
            } => {
                if num_nodes != expected_nodes {
                    return Err(CoreError::dimension_mismatch(
                        expected_nodes,
                        num_nodes,
                        ctx,
                    ));
                }
                if u1.len() != v1.len() || u2.len() != v2.len() {
                    return Err(CoreError::invalid_input(format!(
                        "{ctx}: mismatched undirected pair slice lengths"
                    )));
                }
                if row_scale.len() != num_nodes || row_scale_2hop.len() != num_nodes {
                    return Err(CoreError::dimension_mismatch(
                        num_nodes,
                        row_scale.len().min(row_scale_2hop.len()),
                        ctx,
                    ));
                }
                if !deg_scale.is_empty() && deg_scale.len() != num_nodes {
                    return Err(CoreError::dimension_mismatch(
                        num_nodes,
                        deg_scale.len(),
                        ctx,
                    ));
                }
                if !weights_2hop.is_empty() && weights_2hop.len() != u2.len() {
                    return Err(CoreError::dimension_mismatch(
                        u2.len(),
                        weights_2hop.len(),
                        ctx,
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Initialization metadata passed to [`TsNetStepKernels::init_state`](super::TsNetStepKernels::init_state).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TsNetKernelInit<'a> {
    /// Number of vertices in the target layout.
    pub num_nodes: usize,
    /// Coordinate or tangent-space dimensionality (`0` if lazily inferred on dynamic N-D layouts).
    pub dims: usize,
    _marker: PhantomData<&'a ()>,
}

impl<'a> TsNetKernelInit<'a> {
    /// Creates a new [`TsNetKernelInit`].
    #[inline]
    pub fn new(num_nodes: usize, dims: usize) -> Self {
        Self {
            num_nodes,
            dims,
            _marker: PhantomData,
        }
    }

    /// Builds [`TsNetKernelInit`] from a concrete target layout's vertex count and dimension.
    #[inline]
    pub fn for_layout<L: LayoutStorage + ?Sized>(num_nodes: usize, dims: usize) -> Self {
        let _ = PhantomData::<L>;
        Self::new(num_nodes, dims)
    }
}

/// Borrowed force buffers and integration parameters passed to
/// [`TsNetStepKernels::apply_update`](super::TsNetStepKernels::apply_update).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TsNetUpdateParams<'a> {
    /// Number of vertices in the target layout.
    pub num_nodes: usize,
    /// Coordinate or tangent-space dimensionality (`dims >= 1`).
    pub dims: usize,
    /// Attractive force buffer view (`len == num_nodes`).
    pub attr_forces: ForceBufferRef<'a>,
    /// KL repulsive force buffer view (`len == num_nodes`).
    pub rep_forces: ForceBufferRef<'a>,
    /// Entropy repulsive force buffer view (`len == num_nodes` when `compute_entropy`).
    pub ent_forces: ForceBufferRef<'a>,
    /// Optional metric skeleton anchor force buffer view (`len == num_nodes` when active).
    pub metric_forces: Option<ForceBufferRef<'a>>,
    /// Precomputed inverse Jacobi factors (`len == num_nodes` when `jacobi_precondition`, else empty).
    pub inv_jacobi: &'a [f64],
    /// Whether per-vertex Jacobi preconditioning is enabled.
    pub jacobi_precondition: bool,
    /// Whether entropy repulsion is active in the current stage.
    pub compute_entropy: bool,
    /// Active stage KL divergence weight.
    pub lambda_kl: f64,
    /// Active stage quadratic centering weight.
    pub lambda_c: f64,
    /// Active stage entropy repulsion weight.
    pub lambda_r: f64,
    /// Minimum clamped sum of KL, centering, and entropy weights.
    pub min_lambda_sum: f64,
    /// Active stage persistent metric anchor weight.
    pub lambda_metric: f64,
    /// Effective step learning rate (after stage capping, Stage-1 warmup, and final-stage cosine annealing).
    pub effective_lr: f64,
    /// Effective momentum factor in `[0.0, 1.0)` (resolving any stage override).
    pub momentum: f64,
    /// Whether Jacobs (1988) adaptive learning-rate gains are active.
    pub adaptive_gains: bool,
    /// Optional per-vertex step displacement norm ceiling `||v_i||_2 <= cap`.
    pub max_step_norm: Option<f64>,
}

impl<'a> TsNetUpdateParams<'a> {
    /// Returns whether Jacobs (1988) adaptive learning-rate gains are enabled.
    #[inline]
    pub fn adaptive_gains(&self) -> bool {
        self.adaptive_gains
    }

    pub(super) fn validate_buffers(
        &self,
        expected_nodes: usize,
        expected_dims: usize,
        ctx: &'static str,
    ) -> CoreResult<()> {
        if self.num_nodes != expected_nodes || self.dims != expected_dims {
            return Err(CoreError::dimension_mismatch(
                expected_nodes,
                self.num_nodes,
                ctx,
            ));
        }
        self.attr_forces
            .validate_shape(expected_nodes, expected_dims, ctx)?;
        self.rep_forces
            .validate_shape(expected_nodes, expected_dims, ctx)?;
        if self.compute_entropy {
            self.ent_forces
                .validate_shape(expected_nodes, expected_dims, ctx)?;
        }
        if let Some(ref met) = self.metric_forces {
            met.validate_shape(expected_nodes, expected_dims, ctx)?;
        }
        if self.jacobi_precondition && self.inv_jacobi.len() != expected_nodes {
            return Err(CoreError::dimension_mismatch(
                expected_nodes,
                self.inv_jacobi.len(),
                ctx,
            ));
        }
        Ok(())
    }
}

/// Evaluates Amari $\alpha$-divergence escort attraction $\tilde{P}^{(\alpha)}$ (`T95(b)`) on 2D CSR
/// affinities using Rényi–Fenchel `IbFFT`-compatible kernel powers `K_1^{(1+\alpha)/2}`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_amari_escort_csr_2d<S: Scalar>(
    xs: &[S],
    ys: &[S],
    indptr: &[u32],
    indices: &[u32],
    p_vals: &[f64],
    params: &TsNetAttractionParams<'_>,
    kernel: FieldRepulsionKernel,
    alpha: f64,
    exag: f64,
    attr_x: &mut [f64],
    attr_y: &mut [f64],
) -> CoreResult<()> {
    let n = xs.len();
    let (p_pow, q_pow) = amari_renyi_escort_exponents(alpha)?;
    let screen_inv_sq = amari_screen_inv_sq_2d(xs, ys, kernel);
    let mut a_alpha = 0.0_f64;

    for i in 0..n {
        let xi = xs[i].to_f64();
        let yi = ys[i].to_f64();
        let start = indptr[i] as usize;
        let end = indptr[i + 1] as usize;
        for pos in start..end {
            let j = indices[pos] as usize;
            let p_ij = p_vals[pos];
            if j == i || p_ij <= 0.0 {
                continue;
            }
            let dx = xi - xs[j].to_f64();
            let dy = yi - ys[j].to_f64();
            let dist_sq = dx * dx + dy * dy;
            let (k1_qpow, _) = eval_amari_kernel_terms(kernel, dist_sq, screen_inv_sq, q_pow);
            a_alpha += p_ij.powf(p_pow) * k1_qpow;
        }
    }

    if !a_alpha.is_finite() {
        return Err(CoreError::numerical_breakdown(
            "Amari escort normalization A_alpha became non-finite",
        ));
    }
    if a_alpha <= 0.0 {
        attr_x[..n].fill(0.0);
        attr_y[..n].fill(0.0);
        return Ok(());
    }

    let inv_a = 1.0 / a_alpha;
    let coer = params.coercive_1hop;
    let spring = params.spring_1hop;
    let dz = params.spring_deadzone;
    let tether = if coer > 0.0 || spring > 0.0 {
        params.edge_tether
    } else {
        None
    };

    for i in 0..n {
        let xi = xs[i].to_f64();
        let yi = ys[i].to_f64();
        let start = indptr[i] as usize;
        let end = indptr[i + 1] as usize;
        let mut ax = 0.0_f64;
        let mut ay = 0.0_f64;
        for pos in start..end {
            let j = indices[pos] as usize;
            let p_ij = p_vals[pos];
            if j == i || p_ij <= 0.0 {
                continue;
            }
            let dx = xi - xs[j].to_f64();
            let dy = yi - ys[j].to_f64();
            let dist_sq = dx * dx + dy * dy;
            let (k1_qpow, k2_over_k1) =
                eval_amari_kernel_terms(kernel, dist_sq, screen_inv_sq, q_pow);
            let p_escort = p_ij.powf(p_pow) * k1_qpow * inv_a;
            let mut mult = p_escort * exag * k2_over_k1;
            if let Some(t) = tether {
                let tw = t[pos] as f64;
                if tw > 0.0 {
                    let full_with_kl = TsNetCore::attraction_edge_mult(
                        p_ij,
                        exag,
                        kernel.attr_gamma(),
                        dist_sq,
                        tw,
                        coer,
                        spring,
                        dz,
                    );
                    let kl_only = (p_ij * exag) * (kernel.attr_gamma() / (1.0 + dist_sq));
                    mult += full_with_kl - kl_only;
                }
            }
            ax += mult * dx;
            ay += mult * dy;
        }
        attr_x[i] = ax;
        attr_y[i] = ay;
    }
    Ok(())
}
