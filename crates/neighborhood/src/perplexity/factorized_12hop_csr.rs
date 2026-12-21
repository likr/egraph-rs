//! Stage-scale queries, pair extraction helpers, and symmetric CSR expansion for
//! [`RowNormalized12HopAffinities`].

use egraph_core::{CoreError, CoreResult, Graph};

use crate::knn::{
    ExactFirstProbePolicy, Sparse12HopPairs, TwoHopEarlyStopPolicy, TwoHopSamplingMode,
    canonical_unweighted_1hop, extract_1hop_2hop_csr, extract_sparse_1hop_2hop_pairs,
    extract_sparse_1hop_2hop_pairs_random_walk_weighted_with_policies,
    extract_sparse_1hop_2hop_pairs_with_mode, extract_sparse_1hop_2hop_pairs_with_policies,
    extract_uncapped_1hop_2hop_pairs_ra,
};

use super::bridge_comp_factorized::factorized_bridge_renorm_scale;
use super::factorized_12hop::RowNormalized12HopAffinities;
use super::hop_budget::{Hop2Budget, TwoHopWeightingMode, compute_row_scales_into};
use super::pair_csr::expand_three_way_to_csr;
use super::probabilities::SparseProbabilities;

fn collect_upper_pairs(adj: &Graph<f64>) -> (Vec<u32>, Vec<u32>) {
    let n = adj.num_nodes();
    let mut u_out = Vec::with_capacity(adj.num_edges());
    let mut v_out = Vec::with_capacity(adj.num_edges());
    for u in 0..n {
        let u_u32 = u as u32;
        for &v in adj.neighbors(u) {
            if u_u32 < v {
                u_out.push(u_u32);
                v_out.push(v);
            }
        }
    }
    (u_out, v_out)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn extract_factorized_pairs_with_weighting<W>(
    graph: &Graph<W>,
    w2: f64,
    max_2hop_per_node: Option<usize>,
    sampling_mode: TwoHopSamplingMode,
    max_bridge_degree: Option<usize>,
    twohop_weighting: TwoHopWeightingMode,
    seed: u64,
) -> CoreResult<(Sparse12HopPairs, Option<Vec<f32>>)> {
    extract_factorized_pairs_with_weighting_and_policies(
        graph,
        w2,
        max_2hop_per_node,
        sampling_mode,
        max_bridge_degree,
        twohop_weighting,
        ExactFirstProbePolicy::default(),
        TwoHopEarlyStopPolicy::default(),
        seed,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn extract_factorized_pairs_with_weighting_and_policies<W>(
    graph: &Graph<W>,
    w2: f64,
    max_2hop_per_node: Option<usize>,
    sampling_mode: TwoHopSamplingMode,
    max_bridge_degree: Option<usize>,
    twohop_weighting: TwoHopWeightingMode,
    probe_policy: ExactFirstProbePolicy,
    early_stop_policy: TwoHopEarlyStopPolicy,
    seed: u64,
) -> CoreResult<(Sparse12HopPairs, Option<Vec<f32>>)> {
    sampling_mode.validate()?;
    probe_policy.validate()?;
    early_stop_policy.validate()?;
    if w2 == 0.0 || max_2hop_per_node == Some(0) {
        let adj1 = canonical_unweighted_1hop(graph)?;
        let (u1, v1) = collect_upper_pairs(&adj1);
        let sp = Sparse12HopPairs::from_pairs(u1, v1, Vec::new(), Vec::new())?;
        let w = match twohop_weighting {
            TwoHopWeightingMode::Uniform => None,
            TwoHopWeightingMode::EmpiricalRandomWalk => Some(Vec::new()),
        };
        return Ok((sp, w));
    }
    let has_custom_policy = probe_policy != ExactFirstProbePolicy::Unbounded
        || early_stop_policy != TwoHopEarlyStopPolicy::None;
    match (twohop_weighting, max_2hop_per_node) {
        (TwoHopWeightingMode::Uniform, None) => {
            let (adj1, adj2) = extract_1hop_2hop_csr(graph)?;
            let (u1, v1) = collect_upper_pairs(&adj1);
            let (u2, v2) = collect_upper_pairs(&adj2);
            Ok((Sparse12HopPairs::from_pairs(u1, v1, u2, v2)?, None))
        }
        (TwoHopWeightingMode::Uniform, Some(cap)) => {
            let sp = if has_custom_policy {
                extract_sparse_1hop_2hop_pairs_with_policies(
                    graph,
                    cap,
                    sampling_mode,
                    max_bridge_degree,
                    probe_policy,
                    early_stop_policy,
                    seed,
                )?
            } else if sampling_mode == TwoHopSamplingMode::default() && max_bridge_degree.is_none()
            {
                extract_sparse_1hop_2hop_pairs(graph, cap, seed)?
            } else {
                extract_sparse_1hop_2hop_pairs_with_mode(
                    graph,
                    cap,
                    sampling_mode,
                    max_bridge_degree,
                    seed,
                )?
            };
            Ok((sp, None))
        }
        (TwoHopWeightingMode::EmpiricalRandomWalk, None) => {
            let (sp, w2h) = extract_uncapped_1hop_2hop_pairs_ra(graph, max_bridge_degree)?;
            Ok((sp, Some(w2h)))
        }
        (TwoHopWeightingMode::EmpiricalRandomWalk, Some(cap)) => {
            if sampling_mode != TwoHopSamplingMode::TwoStepRandomWalk {
                return Err(CoreError::invalid_input(
                    "TwoHopWeightingMode::EmpiricalRandomWalk requires TwoHopSamplingMode::TwoStepRandomWalk when max_2hop_per_node is Some(...)",
                ));
            }
            let (sp, w2h, _) = extract_sparse_1hop_2hop_pairs_random_walk_weighted_with_policies(
                graph,
                cap,
                max_bridge_degree,
                probe_policy,
                early_stop_policy,
                seed,
            )?;
            Ok((sp, Some(w2h)))
        }
    }
}

impl RowNormalized12HopAffinities {
    /// Computes per-vertex 1-hop (`out_r1`) and 2-hop (`out_r2`) row scales for an arbitrary
    /// stage override `(w2, hop2_budget, use_coarse)` in $O(N)$ without modifying `self`.
    pub fn compute_stage_row_scales(
        &self,
        w2: f64,
        hop2_budget: Hop2Budget,
        use_coarse: bool,
        out_r1: &mut [f64],
        out_r2: &mut [f64],
    ) -> CoreResult<()> {
        if !w2.is_finite() {
            return Err(CoreError::non_finite(
                "RowNormalized12HopAffinities::compute_stage_row_scales::w2",
            ));
        }
        if w2 < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "w2 must be >= 0.0, got {w2}"
            )));
        }
        hop2_budget.validate()?;
        if out_r1.len() != self.num_nodes {
            return Err(CoreError::dimension_mismatch(
                self.num_nodes,
                out_r1.len(),
                "RowNormalized12HopAffinities::compute_stage_row_scales::out_r1",
            ));
        }
        if out_r2.len() != self.num_nodes {
            return Err(CoreError::dimension_mismatch(
                self.num_nodes,
                out_r2.len(),
                "RowNormalized12HopAffinities::compute_stage_row_scales::out_r2",
            ));
        }
        let s2 = if use_coarse && self.coarse_2hop_len.is_some() {
            &self.s2_coarse
        } else {
            &self.s2_fine
        };
        compute_row_scales_into(
            self.num_nodes,
            &self.s1,
            s2,
            w2,
            hop2_budget,
            out_r1,
            out_r2,
        );
        if !self.bridge_boosts.is_empty() {
            let renorm = factorized_bridge_renorm_scale(
                self.num_nodes,
                &self.u1,
                &self.v1,
                &self.deg_scale,
                &self.s1,
                s2,
                &self.bridge_boosts,
                out_r1,
                out_r2,
            );
            for v in out_r1.iter_mut() {
                *v *= renorm;
            }
            for v in out_r2.iter_mut() {
                *v *= renorm;
            }
        }
        Ok(())
    }

    /// Expands factorized 1+2-hop affinities into a symmetric CSR [`SparseProbabilities`] using
    /// caller-supplied `row_scale_1hop` and `row_scale_2hop` slices.
    pub fn to_sparse_probabilities_with_scales(
        &self,
        active_w2: f64,
        use_coarse: bool,
        row_scale_1hop: &[f64],
        row_scale_2hop: &[f64],
    ) -> CoreResult<SparseProbabilities> {
        if row_scale_1hop.len() != self.num_nodes {
            return Err(CoreError::dimension_mismatch(
                self.num_nodes,
                row_scale_1hop.len(),
                "RowNormalized12HopAffinities::to_sparse_probabilities_with_scales::r1",
            ));
        }
        if row_scale_2hop.len() != self.num_nodes {
            return Err(CoreError::dimension_mismatch(
                self.num_nodes,
                row_scale_2hop.len(),
                "RowNormalized12HopAffinities::to_sparse_probabilities_with_scales::r2",
            ));
        }
        let w_all = self.weights_2hop.as_deref();
        let (b_u, b_v, b_w2, c_u, c_v, c_w2) = if active_w2 == 0.0 || self.u2.is_empty() {
            (&[][..], &[][..], &[][..], &[][..], &[][..], &[][..])
        } else if use_coarse && let Some(k) = self.coarse_2hop_len {
            if k == 0 {
                (&[][..], &[][..], &[][..], &[][..], &[][..], &[][..])
            } else {
                let bw = w_all.map_or(&[][..], |w| &w[..k]);
                (&self.u2[..k], &self.v2[..k], bw, &[][..], &[][..], &[][..])
            }
        } else if let Some(k) = self.coarse_2hop_len {
            let (bw, cw) = w_all.map_or((&[][..], &[][..]), |w| (&w[..k], &w[k..]));
            (
                &self.u2[..k],
                &self.v2[..k],
                bw,
                &self.u2[k..],
                &self.v2[k..],
                cw,
            )
        } else {
            let bw = w_all.unwrap_or(&[][..]);
            (&self.u2[..], &self.v2[..], bw, &[][..], &[][..], &[][..])
        };
        let mut probs = expand_three_way_to_csr(
            self.num_nodes,
            &self.u1,
            &self.v1,
            b_u,
            b_v,
            b_w2,
            c_u,
            c_v,
            c_w2,
            row_scale_1hop,
            row_scale_2hop,
            &self.deg_scale,
        )?;
        if !self.bridge_boosts.is_empty() {
            let n = probs.num_nodes();
            let (_, indptr, indices, mut values) = probs.into_parts();
            for &(e_idx, mult) in &self.bridge_boosts {
                let e = e_idx as usize;
                let u = self.u1[e];
                let v = self.v1[e];
                let us = indptr[u as usize] as usize;
                let ue = indptr[u as usize + 1] as usize;
                if let Ok(rel) = indices[us..ue].binary_search(&v) {
                    values[us + rel] *= mult;
                }
                let vs = indptr[v as usize] as usize;
                let ve = indptr[v as usize + 1] as usize;
                if let Ok(rel) = indices[vs..ve].binary_search(&u) {
                    values[vs + rel] *= mult;
                }
            }
            probs = SparseProbabilities::from_validated_parts(n, indptr, indices, values);
        }
        Ok(probs)
    }

    /// Expands the full factorized 1+2-hop affinities into a symmetric CSR [`SparseProbabilities`].
    pub fn to_sparse_probabilities(&self) -> CoreResult<SparseProbabilities> {
        self.to_sparse_probabilities_with_scales(
            self.w2,
            false,
            &self.row_scale,
            &self.row_scale_2hop,
        )
    }

    /// Expands the coarse 1+2-hop subset into a symmetric CSR [`SparseProbabilities`].
    ///
    /// Fails fast if `coarse_2hop_len()` is `None`.
    pub fn to_coarse_sparse_probabilities(&self) -> CoreResult<SparseProbabilities> {
        if self.coarse_2hop_len.is_none() {
            return Err(CoreError::invalid_input(
                "coarse 2-hop subset was not partitioned on RowNormalized12HopAffinities",
            ));
        }
        self.to_sparse_probabilities_with_scales(
            self.w2,
            true,
            &self.coarse_row_scale,
            &self.coarse_row_scale_2hop,
        )
    }
}
