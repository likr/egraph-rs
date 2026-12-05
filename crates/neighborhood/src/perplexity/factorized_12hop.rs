//! Factorized undirected half-storage for row-normalized 1+2-hop joint probabilities,
//! supporting optional deterministic coarse-to-fine 2-hop partitioning.

use egraph_core::{CoreError, CoreResult, Graph};

use crate::knn::{
    Sparse12HopPairs, TwoHopSamplingMode, canonical_unweighted_1hop, extract_1hop_2hop_csr,
    extract_sparse_1hop_2hop_pairs, extract_sparse_1hop_2hop_pairs_with_mode,
};

use super::pair_csr::{
    expand_three_way_to_csr, partition_coarse_2hop, validate_disjoint_sorted_pairs,
    validate_pair_slice,
};
use super::probabilities::SparseProbabilities;

/// Factorized undirected half-storage for directly row-normalized 1+2-hop joint probabilities:
/// $$P_{uv} = P_{vu} = w_{uv} \cdot s_u s_v \cdot (\mathrm{row\_scale}[u] + \mathrm{row\_scale}[v])$$
/// where $w_{uv} = 1$ for 1-hop edges, $w_{uv} = w_2$ for pure 2-hop edges, and
/// $s_u = \max(\deg_1(u), 1)^{-\beta}$ when `degree_beta > 0.0` (or $1.0$ when `deg_scale` is empty).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RowNormalized12HopAffinities {
    num_nodes: usize,
    u1: Vec<u32>,
    v1: Vec<u32>,
    u2: Vec<u32>,
    v2: Vec<u32>,
    w2: f64,
    degree_beta: f64,
    row_scale: Vec<f64>,
    deg_scale: Vec<f64>,
    coarse_2hop_len: Option<usize>,
    coarse_row_scale: Vec<f64>,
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
        Self::build_inner(num_nodes, sp, w2, degree_beta, None, true)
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
            w2,
            degree_beta,
            Some(coarse_max_2hop_per_node),
            true,
        )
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
        validate_params(w2, degree_beta, graph.num_nodes())?;
        let n = graph.num_nodes();
        if n < 2 {
            return Self::build_inner(
                n,
                Sparse12HopPairs::empty(),
                w2,
                degree_beta,
                coarse_max_2hop_per_node,
                false,
            );
        }

        let sp = if w2 == 0.0 || max_2hop_per_node == Some(0) {
            let adj1 = canonical_unweighted_1hop(graph)?;
            let (u1, v1) = collect_upper_pairs(&adj1);
            Sparse12HopPairs::from_pairs(u1, v1, Vec::new(), Vec::new())?
        } else {
            match max_2hop_per_node {
                None => {
                    let (adj1, adj2) = extract_1hop_2hop_csr(graph)?;
                    let (u1, v1) = collect_upper_pairs(&adj1);
                    let (u2, v2) = collect_upper_pairs(&adj2);
                    Sparse12HopPairs::from_pairs(u1, v1, u2, v2)?
                }
                Some(cap) => {
                    if sampling_mode == TwoHopSamplingMode::default() && max_bridge_degree.is_none()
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
                    }
                }
            }
        };

        Self::build_inner(n, sp, w2, degree_beta, coarse_max_2hop_per_node, false)
    }

    fn build_inner(
        num_nodes: usize,
        sp: Sparse12HopPairs,
        w2: f64,
        degree_beta: f64,
        coarse_cap: Option<usize>,
        validate_pairs: bool,
    ) -> CoreResult<Self> {
        validate_params(w2, degree_beta, num_nodes)?;
        let (u1, v1, mut u2, mut v2) = sp.into_parts();
        if validate_pairs {
            validate_pair_slice(num_nodes, &u1, &v1, "RowNormalized12HopAffinities::tier1")?;
            validate_pair_slice(num_nodes, &u2, &v2, "RowNormalized12HopAffinities::tier2")?;
            validate_disjoint_sorted_pairs(&u1, &v1, &u2, &v2, "RowNormalized12HopAffinities")?;
        }

        let mut deg1 = vec![0usize; num_nodes];
        for (&u, &v) in u1.iter().zip(v1.iter()) {
            deg1[u as usize] += 1;
            deg1[v as usize] += 1;
        }
        let deg_scale: Vec<f64> = if degree_beta == 0.0 {
            Vec::new()
        } else {
            (0..num_nodes)
                .map(|u| (deg1[u].max(1) as f64).powf(-degree_beta))
                .collect()
        };

        let coarse_2hop_len =
            coarse_cap.map(|cap| partition_coarse_2hop(num_nodes, &mut u2, &mut v2, cap));

        let mut row_sum = vec![0.0_f64; num_nodes];
        if deg_scale.is_empty() {
            for (u, &d1) in deg1.iter().enumerate() {
                row_sum[u] = d1 as f64;
            }
        } else {
            for (&u, &v) in u1.iter().zip(v1.iter()) {
                let ui = u as usize;
                let vi = v as usize;
                let w_uv = deg_scale[ui] * deg_scale[vi];
                row_sum[ui] += w_uv;
                row_sum[vi] += w_uv;
            }
        }
        drop(deg1);

        let split = coarse_2hop_len.unwrap_or(0);
        if w2 > 0.0 {
            accumulate_2hop_row_sum(&u2[..split], &v2[..split], w2, &deg_scale, &mut row_sum);
        }
        let coarse_row_scale = if coarse_2hop_len.is_some() {
            compute_row_scale(num_nodes, &row_sum)
        } else {
            Vec::new()
        };
        if w2 > 0.0 {
            accumulate_2hop_row_sum(&u2[split..], &v2[split..], w2, &deg_scale, &mut row_sum);
        }
        let row_scale = compute_row_scale(num_nodes, &row_sum);

        Ok(Self {
            num_nodes,
            u1,
            v1,
            u2,
            v2,
            w2,
            degree_beta,
            row_scale,
            deg_scale,
            coarse_2hop_len,
            coarse_row_scale,
        })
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

    /// Returns the per-node full-graph scale factor `0.5 / (row_sum[u] * N)`.
    #[inline]
    pub fn row_scale(&self) -> &[f64] {
        &self.row_scale
    }

    /// Returns the per-node coarse-stage scale factor (empty if `coarse_2hop_len()` is `None`).
    #[inline]
    pub fn coarse_row_scale(&self) -> &[f64] {
        &self.coarse_row_scale
    }

    /// Returns the per-node degree-decay factor $\max(\deg_1(u), 1)^{-\beta}$ (empty if `degree_beta == 0.0`).
    #[inline]
    pub fn deg_scale(&self) -> &[f64] {
        &self.deg_scale
    }

    /// Expands the full factorized 1+2-hop affinities into a symmetric CSR [`SparseProbabilities`].
    pub fn to_sparse_probabilities(&self) -> CoreResult<SparseProbabilities> {
        let (b_u, b_v, c_u, c_v) = if self.w2 == 0.0 || self.u2.is_empty() {
            (&[][..], &[][..], &[][..], &[][..])
        } else if let Some(k) = self.coarse_2hop_len {
            (&self.u2[..k], &self.v2[..k], &self.u2[k..], &self.v2[k..])
        } else {
            (&self.u2[..], &self.v2[..], &[][..], &[][..])
        };
        expand_three_way_to_csr(
            self.num_nodes,
            &self.u1,
            &self.v1,
            b_u,
            b_v,
            c_u,
            c_v,
            self.w2,
            &self.row_scale,
            &self.deg_scale,
        )
    }

    /// Expands the coarse subset (`1`-hop + `[0..coarse_2hop_len]`) into [`SparseProbabilities`],
    /// returning `Ok(None)` when `coarse_2hop_len()` is `None`.
    pub fn to_coarse_sparse_probabilities(&self) -> CoreResult<Option<SparseProbabilities>> {
        let Some(k) = self.coarse_2hop_len else {
            return Ok(None);
        };
        let (b_u, b_v) = if self.w2 == 0.0 || k == 0 {
            (&[][..], &[][..])
        } else {
            (&self.u2[..k], &self.v2[..k])
        };
        let probs = expand_three_way_to_csr(
            self.num_nodes,
            &self.u1,
            &self.v1,
            b_u,
            b_v,
            &[],
            &[],
            self.w2,
            &self.coarse_row_scale,
            &self.deg_scale,
        )?;
        Ok(Some(probs))
    }
}

fn validate_params(w2: f64, degree_beta: f64, num_nodes: usize) -> CoreResult<()> {
    if !w2.is_finite() {
        return Err(CoreError::non_finite("RowNormalized12HopAffinities::w2"));
    }
    if w2 < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "w2 must be >= 0.0, got {w2}"
        )));
    }
    if !degree_beta.is_finite() {
        return Err(CoreError::non_finite(
            "RowNormalized12HopAffinities::degree_beta",
        ));
    }
    if degree_beta < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "degree_beta must be >= 0.0, got {degree_beta}"
        )));
    }
    if u32::try_from(num_nodes).is_err() {
        return Err(CoreError::invalid_csr("num_nodes exceeds u32::MAX"));
    }
    Ok(())
}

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

fn accumulate_2hop_row_sum(
    u2: &[u32],
    v2: &[u32],
    w2: f64,
    deg_scale: &[f64],
    row_sum: &mut [f64],
) {
    if deg_scale.is_empty() {
        let mut deg2 = vec![0u32; row_sum.len()];
        let len = u2.len();
        assert!(v2.len() == len);
        let mut idx = 0usize;
        while idx < len {
            let u = u2[idx];
            let start = idx;
            while idx < len && u2[idx] == u {
                deg2[v2[idx] as usize] += 1;
                idx += 1;
            }
            deg2[u as usize] += (idx - start) as u32;
        }
        for (rs, &d) in row_sum.iter_mut().zip(deg2.iter()) {
            if d != 0 {
                *rs += (d as f64) * w2;
            }
        }
    } else {
        for (&u, &v) in u2.iter().zip(v2.iter()) {
            let ui = u as usize;
            let vi = v as usize;
            let w_uv = w2 * (deg_scale[ui] * deg_scale[vi]);
            row_sum[ui] += w_uv;
            row_sum[vi] += w_uv;
        }
    }
}

fn compute_row_scale(num_nodes: usize, row_sum: &[f64]) -> Vec<f64> {
    let n_f64 = num_nodes as f64;
    row_sum
        .iter()
        .map(|&rs| {
            if rs > 0.0 {
                let s = 0.5 / (rs * n_f64);
                if s.is_finite() { s } else { 0.0 }
            } else {
                0.0
            }
        })
        .collect()
}
