//! Factorized undirected half-storage for row-normalized 1+2-hop joint probabilities,
//! supporting [`Hop2Budget`] normalization, optional empirical 2-hop pair weights, and
//! deterministic coarse-to-fine 2-hop partitioning.

use egraph_core::{CoreError, CoreResult, Graph};

use crate::knn::{
    ExactFirstProbePolicy, Sparse12HopPairs, TwoHopEarlyStopPolicy, TwoHopSamplingMode,
};

use super::bridge_comp_factorized::{
    apply_escape_gated_bridge_compensation_factorized, factorized_bridge_renorm_scale,
};
use super::coarse_partition::partition_coarse_2hop;
use super::factorized_12hop_csr::extract_factorized_pairs_with_weighting_and_policies;
use super::hop_budget::{
    Hop2Budget, TwoHopWeightingMode, build_factorized_scales, compute_row_scales_into,
    validate_factorized_params,
};
use super::pair_csr::{validate_disjoint_sorted_pairs, validate_pair_slice, validate_weights_2hop};
use super::scored_12hop::RowNormalized12HopConfig;

/// Factorized undirected half-storage for directly row-normalized 1+2-hop joint probabilities:
/// $$P_{uv} = P_{vu} = s_u s_v w_{uv}^{(2)} \cdot (r_h[u] + r_h[v])$$
/// where $h = 1$ for 1-hop edges (`row_scale`, $w_{uv}^{(1)} = 1$), $h = 2$ for pure 2-hop edges
/// (`row_scale_2hop`, folding in $w_2$ and any [`Hop2Budget`] constraint, with $w_{uv}^{(2)}$
/// from `weights_2hop()` or $1.0$ when `None`), and
/// $s_u = \max(\deg_1(u), 1)^{-\beta}$ when `degree_beta > 0.0` (or $1.0$ when `deg_scale` is empty).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RowNormalized12HopAffinities {
    pub(super) num_nodes: usize,
    pub(super) u1: Vec<u32>,
    pub(super) v1: Vec<u32>,
    pub(super) u2: Vec<u32>,
    pub(super) v2: Vec<u32>,
    pub(super) weights_2hop: Option<Vec<f32>>,
    pub(super) w2: f64,
    pub(super) degree_beta: f64,
    pub(super) s1: Vec<f64>,
    pub(super) s2_fine: Vec<f64>,
    pub(super) s2_coarse: Vec<f64>,
    pub(super) row_scale: Vec<f64>,
    pub(super) row_scale_2hop: Vec<f64>,
    pub(super) deg_scale: Vec<f64>,
    pub(super) coarse_2hop_len: Option<usize>,
    pub(super) coarse_row_scale: Vec<f64>,
    pub(super) coarse_row_scale_2hop: Vec<f64>,
    pub(super) hop2_budget: Hop2Budget,
    pub(super) bridge_boosts: Vec<(u32, f64)>,
    pub(super) bridge_renorm_scale: f64,
}

impl RowNormalized12HopAffinities {
    /// Builds factorized row-normalized 1+2-hop affinities by consuming `sp` without allocating
    /// per-edge probability vectors or duplicate CSR index buffers.
    pub fn build(
        num_nodes: usize,
        sp: Sparse12HopPairs,
        w2: f64,
        degree_beta: f64,
    ) -> CoreResult<Self> {
        Self::build_inner(
            num_nodes,
            sp,
            None,
            w2,
            degree_beta,
            None,
            Hop2Budget::Uncapped,
            true,
        )
    }

    /// Builds factorized row-normalized 1+2-hop affinities while partitioning `u2`/`v2` into a
    /// deterministic coarse subset `[0..coarse_2hop_len]` (at most `coarse_max_2hop_per_node`
    /// incident coarse 2-hop edges per vertex) and a fine residual `[coarse_2hop_len..]`.
    pub fn build_with_coarse_cap(
        num_nodes: usize,
        sp: Sparse12HopPairs,
        w2: f64,
        degree_beta: f64,
        coarse_max_2hop_per_node: usize,
    ) -> CoreResult<Self> {
        Self::build_inner(
            num_nodes,
            sp,
            None,
            w2,
            degree_beta,
            Some(coarse_max_2hop_per_node),
            Hop2Budget::Uncapped,
            true,
        )
    }

    /// Extracts factorized 1+2-hop affinities from `graph` using a [`RowNormalized12HopConfig`].
    ///
    /// Fails fast without silent fallback if `config` requests non-factorizable scoring or
    /// asymmetric endpoint weighting (`!config.is_factorizable()`).
    pub fn from_graph_with_config<W>(
        graph: &Graph<W>,
        config: &RowNormalized12HopConfig,
    ) -> CoreResult<Self> {
        config.validate()?;
        if !config.is_factorizable() {
            return Err(CoreError::invalid_input(
                "RowNormalized12HopAffinities requires uniform 1-hop weighting, deg_decay == 0.0, UnnormalizedLogDegree scoring, and use_2hop_path_scores == false; use build_row_normalized_12hop_probabilities for scored CSR affinities",
            ));
        }
        let mut aff = Self::from_graph_inner(
            graph,
            config.w2,
            config.max_2hop_per_node,
            config.degree_beta,
            config.sampling_mode,
            config.max_bridge_degree,
            config.coarse_max_2hop_per_node,
            config.hop2_budget,
            config.twohop_weighting,
            config.exact_first_probe_policy,
            config.two_hop_early_stop_policy,
            config.seed,
        )?;
        if let Some(bc) = config.bridge_comp {
            apply_escape_gated_bridge_compensation_factorized(&mut aff, bc.b_target, bc.max_mult)?;
        }
        Ok(aff)
    }

    /// Extracts 1+2-hop pairs from `graph` with optional 2-hop cap, sampling mode, bridge degree
    /// cap, degree decay, and optional coarse-to-fine 2-hop partitioning, returning factorized
    /// undirected affinities directly.
    #[allow(clippy::too_many_arguments)]
    pub fn from_graph_with_options<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        sampling_mode: TwoHopSamplingMode,
        max_bridge_degree: Option<usize>,
        coarse_max_2hop_per_node: Option<usize>,
        seed: u64,
    ) -> CoreResult<Self> {
        Self::from_graph_with_hop_budget(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            sampling_mode,
            max_bridge_degree,
            coarse_max_2hop_per_node,
            Hop2Budget::Uncapped,
            seed,
        )
    }

    /// Extracts 1+2-hop pairs from `graph` with explicit [`Hop2Budget`] normalization, 2-hop cap,
    /// sampling mode, bridge degree cap, degree decay, and optional coarse-to-fine 2-hop partitioning.
    #[allow(clippy::too_many_arguments)]
    pub fn from_graph_with_hop_budget<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        sampling_mode: TwoHopSamplingMode,
        max_bridge_degree: Option<usize>,
        coarse_max_2hop_per_node: Option<usize>,
        hop2_budget: Hop2Budget,
        seed: u64,
    ) -> CoreResult<Self> {
        Self::from_graph_inner(
            graph,
            w2,
            max_2hop_per_node,
            degree_beta,
            sampling_mode,
            max_bridge_degree,
            coarse_max_2hop_per_node,
            hop2_budget,
            TwoHopWeightingMode::Uniform,
            ExactFirstProbePolicy::default(),
            TwoHopEarlyStopPolicy::default(),
            seed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_graph_inner<W>(
        graph: &Graph<W>,
        w2: f64,
        max_2hop_per_node: Option<usize>,
        degree_beta: f64,
        sampling_mode: TwoHopSamplingMode,
        max_bridge_degree: Option<usize>,
        coarse_max_2hop_per_node: Option<usize>,
        hop2_budget: Hop2Budget,
        twohop_weighting: TwoHopWeightingMode,
        probe_policy: ExactFirstProbePolicy,
        early_stop_policy: TwoHopEarlyStopPolicy,
        seed: u64,
    ) -> CoreResult<Self> {
        validate_factorized_params(w2, degree_beta, graph.num_nodes(), hop2_budget)?;
        probe_policy.validate()?;
        early_stop_policy.validate()?;
        let n = graph.num_nodes();
        if n < 2 {
            let empty_weights = match twohop_weighting {
                TwoHopWeightingMode::Uniform => None,
                TwoHopWeightingMode::EmpiricalRandomWalk => Some(Vec::new()),
            };
            return Self::build_inner(
                n,
                Sparse12HopPairs::empty(),
                empty_weights,
                w2,
                degree_beta,
                coarse_max_2hop_per_node,
                hop2_budget,
                false,
            );
        }

        let (sp, weights_2hop) = extract_factorized_pairs_with_weighting_and_policies(
            graph,
            w2,
            max_2hop_per_node,
            sampling_mode,
            max_bridge_degree,
            twohop_weighting,
            probe_policy,
            early_stop_policy,
            seed,
        )?;

        Self::build_inner(
            n,
            sp,
            weights_2hop,
            w2,
            degree_beta,
            coarse_max_2hop_per_node,
            hop2_budget,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_inner(
        num_nodes: usize,
        sp: Sparse12HopPairs,
        mut weights_2hop: Option<Vec<f32>>,
        w2: f64,
        degree_beta: f64,
        coarse_cap: Option<usize>,
        hop2_budget: Hop2Budget,
        validate_pairs: bool,
    ) -> CoreResult<Self> {
        validate_factorized_params(w2, degree_beta, num_nodes, hop2_budget)?;
        let (u1, v1, mut u2, mut v2) = sp.into_parts();
        if validate_pairs {
            validate_pair_slice(num_nodes, &u1, &v1, "RowNormalized12HopAffinities::tier1")?;
            validate_pair_slice(num_nodes, &u2, &v2, "RowNormalized12HopAffinities::tier2")?;
            validate_disjoint_sorted_pairs(&u1, &v1, &u2, &v2, "RowNormalized12HopAffinities")?;
            if let Some(ref w2h) = weights_2hop {
                validate_weights_2hop(w2h, u2.len(), "RowNormalized12HopAffinities::weights_2hop")?;
            }
        } else if let Some(ref w2h) = weights_2hop {
            debug_assert_eq!(w2h.len(), u2.len());
        }

        let deg_scale: Vec<f64> = if degree_beta == 0.0 {
            Vec::new()
        } else {
            let mut deg1 = vec![0usize; num_nodes];
            for (&u, &v) in u1.iter().zip(v1.iter()) {
                deg1[u as usize] += 1;
                deg1[v as usize] += 1;
            }
            (0..num_nodes)
                .map(|u| (deg1[u].max(1) as f64).powf(-degree_beta))
                .collect()
        };

        let coarse_2hop_len = coarse_cap.map(|cap| {
            partition_coarse_2hop(
                num_nodes,
                &mut u2,
                &mut v2,
                weights_2hop.as_deref_mut(),
                cap,
            )
        });

        let scales = build_factorized_scales(
            num_nodes,
            &u1,
            &v1,
            &u2,
            &v2,
            weights_2hop.as_deref(),
            &deg_scale,
            coarse_2hop_len,
            w2,
            hop2_budget,
        );

        Ok(Self {
            num_nodes,
            u1,
            v1,
            u2,
            v2,
            weights_2hop,
            w2,
            degree_beta,
            s1: scales.s1,
            s2_fine: scales.s2_fine,
            s2_coarse: scales.s2_coarse,
            row_scale: scales.row_scale,
            row_scale_2hop: scales.row_scale_2hop,
            deg_scale,
            coarse_2hop_len,
            coarse_row_scale: scales.coarse_row_scale,
            coarse_row_scale_2hop: scales.coarse_row_scale_2hop,
            hop2_budget,
            bridge_boosts: Vec::new(),
            bridge_renorm_scale: 1.0,
        })
    }

    /// Recomputes 1-hop and 2-hop row scales under an updated [`Hop2Budget`].
    pub fn with_hop2_budget(mut self, hop2_budget: Hop2Budget) -> CoreResult<Self> {
        hop2_budget.validate()?;
        self.hop2_budget = hop2_budget;
        compute_row_scales_into(
            self.num_nodes,
            &self.s1,
            &self.s2_fine,
            self.w2,
            hop2_budget,
            &mut self.row_scale,
            &mut self.row_scale_2hop,
        );
        if self.coarse_2hop_len.is_some() {
            compute_row_scales_into(
                self.num_nodes,
                &self.s1,
                &self.s2_coarse,
                self.w2,
                hop2_budget,
                &mut self.coarse_row_scale,
                &mut self.coarse_row_scale_2hop,
            );
        }
        if !self.bridge_boosts.is_empty() {
            let renorm = factorized_bridge_renorm_scale(
                self.num_nodes,
                &self.u1,
                &self.v1,
                &self.deg_scale,
                &self.s1,
                &self.s2_fine,
                &self.bridge_boosts,
                &self.row_scale,
                &self.row_scale_2hop,
            );
            for v in &mut self.row_scale {
                *v *= renorm;
            }
            for v in &mut self.row_scale_2hop {
                *v *= renorm;
            }
            if self.coarse_2hop_len.is_some() {
                let coarse_renorm = factorized_bridge_renorm_scale(
                    self.num_nodes,
                    &self.u1,
                    &self.v1,
                    &self.deg_scale,
                    &self.s1,
                    &self.s2_coarse,
                    &self.bridge_boosts,
                    &self.coarse_row_scale,
                    &self.coarse_row_scale_2hop,
                );
                for v in &mut self.coarse_row_scale {
                    *v *= coarse_renorm;
                }
                for v in &mut self.coarse_row_scale_2hop {
                    *v *= coarse_renorm;
                }
            }
            self.bridge_renorm_scale = renorm;
        }
        Ok(self)
    }

    /// Returns the number of vertices in the affinity graph.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the number of canonical undirected 1-hop pairs (`u < v`).
    #[inline]
    pub fn num_undirected_1hop(&self) -> usize {
        self.u1.len()
    }

    /// Returns the number of canonical undirected 2-hop pairs (`u < v`).
    #[inline]
    pub fn num_undirected_2hop(&self) -> usize {
        self.u2.len()
    }

    /// Returns the 2-hop weight factor $w_2$.
    #[inline]
    pub fn w2(&self) -> f64 {
        self.w2
    }

    /// Returns the degree-decay exponent $\beta$.
    #[inline]
    pub fn degree_beta(&self) -> f64 {
        self.degree_beta
    }

    /// Returns the prefix length of coarse 2-hop pairs inside `u2()` / `v2()`, if partitioned.
    #[inline]
    pub fn coarse_2hop_len(&self) -> Option<usize> {
        self.coarse_2hop_len
    }

    /// Returns the canonical 1-hop source vertex slice (`u < v`).
    #[inline]
    pub fn u1(&self) -> &[u32] {
        &self.u1
    }

    /// Returns the canonical 1-hop target vertex slice aligned with `u1()`.
    #[inline]
    pub fn v1(&self) -> &[u32] {
        &self.v1
    }

    /// Returns the canonical 2-hop source vertex slice (`u < v`).
    #[inline]
    pub fn u2(&self) -> &[u32] {
        &self.u2
    }

    /// Returns the canonical 2-hop target vertex slice aligned with `u2()`.
    #[inline]
    pub fn v2(&self) -> &[u32] {
        &self.v2
    }

    /// Returns the optional canonical 2-hop pair weights aligned 1:1 with `u2()` / `v2()`
    /// (`None` when [`TwoHopWeightingMode::Uniform`], `Some(w)` when
    /// [`TwoHopWeightingMode::EmpiricalRandomWalk`]).
    #[inline]
    pub fn weights_2hop(&self) -> Option<&[f32]> {
        self.weights_2hop.as_deref()
    }

    /// Returns the per-node full-graph 1-hop scale factor $r_1[u]$.
    #[inline]
    pub fn row_scale(&self) -> &[f64] {
        &self.row_scale
    }

    /// Returns the per-node full-graph 2-hop scale factor $r_2[u]$ (with `w2` and any [`Hop2Budget`]
    /// folded in).
    #[inline]
    pub fn row_scale_2hop(&self) -> &[f64] {
        &self.row_scale_2hop
    }

    /// Returns the per-node coarse-stage 1-hop scale factor (empty if `coarse_2hop_len()` is `None`).
    #[inline]
    pub fn coarse_row_scale(&self) -> &[f64] {
        &self.coarse_row_scale
    }

    /// Returns the per-node coarse-stage 2-hop scale factor (empty if `coarse_2hop_len()` is `None`).
    #[inline]
    pub fn coarse_row_scale_2hop(&self) -> &[f64] {
        &self.coarse_row_scale_2hop
    }

    /// Returns the configured [`Hop2Budget`].
    #[inline]
    pub fn hop2_budget(&self) -> Hop2Budget {
        self.hop2_budget
    }

    /// Returns the per-node degree-decay factor $\max(\deg_1(u), 1)^{-\beta}$ (empty if `degree_beta == 0.0`).
    #[inline]
    pub fn deg_scale(&self) -> &[f64] {
        &self.deg_scale
    }

    /// Returns sparse escape-gated Tarjan bridge overrides `(edge_idx_in_u1, mult)` (`&[]` when none).
    #[inline]
    pub fn bridge_boosts(&self) -> &[(u32, f64)] {
        &self.bridge_boosts
    }

    /// Returns the global bridge renormalization factor (`1.0` when `bridge_boosts()` is empty).
    #[inline]
    pub fn bridge_renorm_scale(&self) -> f64 {
        self.bridge_renorm_scale
    }
}
