//! Hub-safe capped 1+2-hop pair extraction (`Sparse12HopPairs`) and capped 1+2-hop [`KnnGraph`]
//! construction in $O(|E| + N \cdot \mathrm{cap})$ time.

use egraph_core::{CoreError, CoreResult, Graph};

use super::graph::{KnnGraph, KnnStats, Sparse12HopPairs};
use super::two_hop::Canonical1Hop;

#[path = "capped_2hop_bsbs.rs"]
mod capped_2hop_bsbs;
#[path = "capped_2hop_bucket.rs"]
mod capped_2hop_bucket;
#[path = "capped_2hop_extract.rs"]
mod capped_2hop_extract;
#[path = "capped_2hop_policies.rs"]
mod capped_2hop_policies;
#[path = "capped_2hop_ra.rs"]
mod capped_2hop_ra;
#[path = "capped_2hop_rw.rs"]
mod capped_2hop_rw;
#[path = "capped_2hop_rw_exact.rs"]
mod capped_2hop_rw_exact;
#[path = "capped_2hop_rw_sample.rs"]
mod capped_2hop_rw_sample;
#[cfg(test)]
#[path = "tests_permutation.rs"]
mod tests_permutation;
#[cfg(test)]
#[path = "tests_policies.rs"]
mod tests_policies;

pub use capped_2hop_extract::default_hub_bridge_degree_cap;
use capped_2hop_extract::extract_sparse_1hop_2hop_pairs_degree_ordered;
pub use capped_2hop_policies::{ExactFirstProbePolicy, TwoHopEarlyStopPolicy};
pub(crate) use capped_2hop_ra::extract_uncapped_1hop_2hop_pairs_ra;
#[cfg(not(test))]
use capped_2hop_rw::extract_sparse_1hop_2hop_pairs_random_walk;
#[cfg(test)]
pub(super) use capped_2hop_rw::extract_sparse_1hop_2hop_pairs_random_walk;
#[cfg(test)]
pub(super) use capped_2hop_rw::extract_sparse_1hop_2hop_pairs_random_walk_weighted;
pub(crate) use capped_2hop_rw::extract_sparse_1hop_2hop_pairs_random_walk_weighted_with_policies;
use capped_2hop_rw::{
    extract_sparse_1hop_2hop_pairs_block_stratified_with_policies,
    extract_sparse_1hop_2hop_pairs_random_walk_with_policies,
};

#[inline]
pub(super) fn collect_1hop_pairs(adj1: &Canonical1Hop<'_>) -> (Vec<u32>, Vec<u32>) {
    let n = adj1.num_nodes();
    let num_edges = adj1.num_edges();
    let indptr = adj1.indptr();
    let indices = adj1.indices();
    let mut u1 = Vec::with_capacity(num_edges);
    let mut v1 = Vec::with_capacity(num_edges);
    for u in 0..n {
        let u_u32 = u as u32;
        let s = indptr[u] as usize;
        let e = indptr[u + 1] as usize;
        for &v in &indices[s..e] {
            if u_u32 < v {
                u1.push(u_u32);
                v1.push(v);
            }
        }
    }
    (u1, v1)
}

#[inline]
pub(super) fn finish_2hop_pairs(
    n: usize,
    u1: Vec<u32>,
    v1: Vec<u32>,
    raw_2hop: Vec<(u32, u32)>,
) -> Sparse12HopPairs {
    capped_2hop_bucket::finish_2hop_pairs_bucketed(n, u1, v1, raw_2hop)
}

/// Strategy used by [`extract_sparse_1hop_2hop_pairs_with_mode`] to sample capped 2-hop pairs.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TwoHopSamplingMode {
    /// Expands bridge neighbors in ascending `deg(w)` order (shuffling equal-degree bridge runs
    /// when a row exceeds budget) while suppressing bridges whose degree strictly exceeds the
    /// caller-supplied `max_bridge_degree` (no cap when `None`; callers may pass
    /// `Some(default_hub_bridge_degree_cap(n))` explicitly) and traversing truncated bridges via
    /// random-start coprime-stride indexing.
    DegreeOrderedHubSuppressed,
    /// Uniform 2-step random walk with dead-end leaf filtering (`deg(w) > 1`), exact-first
    /// enumeration when `|H2(u)| <= max_2hop_per_node`, and up to `4 * max_2hop_per_node`
    /// zero-bounce draws otherwise.
    #[default]
    TwoStepRandomWalk,
    /// Deterministic zero-RNG block-stratified bridge scan with strict probe cap
    /// `probe_kappa * max_2hop_per_node` and uniform binary output weights (`weights_2hop: None`).
    /// Orders bridges via coprime stride, reads contiguous slices per bridge with residual
    /// water-filling, and never calls the PRNG.
    BlockStratifiedScan {
        /// Probe budget multiplier `probe_kappa >= 1` applied to `max_2hop_per_node`.
        probe_kappa: usize,
    },
}

impl TwoHopSamplingMode {
    /// Validates sampling-mode parameters fail-fast (`probe_kappa >= 1`).
    pub fn validate(self) -> CoreResult<()> {
        match self {
            Self::DegreeOrderedHubSuppressed | Self::TwoStepRandomWalk => Ok(()),
            Self::BlockStratifiedScan { probe_kappa } => {
                if probe_kappa == 0 {
                    return Err(CoreError::invalid_input(
                        "TwoHopSamplingMode::BlockStratifiedScan probe_kappa must be >= 1",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Extracts canonical undirected 1-hop (`u < v`) and hub-safe capped 2-hop (`u < v`) node pairs
/// without $O(N^2)$ pair explosion on star hubs.
///
/// Delegates to [`TwoHopSamplingMode::default`] ([`TwoHopSamplingMode::TwoStepRandomWalk`] with
/// `max_bridge_degree = None`): dead-end leaves (`deg(w) <= 1`) are filtered out, rows whose
/// unique 2-hop neighborhood satisfies `|H2(u)| <= max_2hop_per_node` are enumerated
/// deterministically (preserving vertex-permutation invariance), and larger rows perform up to
/// `4 * max_2hop_per_node` zero-bounce two-step random walks seeded via
/// `DeterministicRng::from_seed_u64(seed)`. Use [`extract_sparse_1hop_2hop_pairs_with_mode`] to
/// select [`TwoHopSamplingMode::DegreeOrderedHubSuppressed`] or an explicit `max_bridge_degree`
/// cap on intermediate vertices.
pub fn extract_sparse_1hop_2hop_pairs<W>(
    graph: &Graph<W>,
    max_2hop_per_node: usize,
    seed: u64,
) -> CoreResult<Sparse12HopPairs> {
    let (pairs, _) = extract_sparse_1hop_2hop_pairs_inner(graph, max_2hop_per_node, seed)?;
    Ok(pairs)
}

/// Extracts canonical undirected 1-hop (`u < v`) and capped 2-hop (`u < v`) node pairs using the
/// specified [`TwoHopSamplingMode`] and optional `max_bridge_degree` cap on intermediate vertices.
pub fn extract_sparse_1hop_2hop_pairs_with_mode<W>(
    graph: &Graph<W>,
    max_2hop_per_node: usize,
    mode: TwoHopSamplingMode,
    max_bridge_degree: Option<usize>,
    seed: u64,
) -> CoreResult<Sparse12HopPairs> {
    mode.validate()?;
    let (pairs, _) = match mode {
        TwoHopSamplingMode::DegreeOrderedHubSuppressed => {
            extract_sparse_1hop_2hop_pairs_degree_ordered(
                graph,
                max_2hop_per_node,
                max_bridge_degree,
                seed,
            )?
        }
        TwoHopSamplingMode::TwoStepRandomWalk => extract_sparse_1hop_2hop_pairs_random_walk(
            graph,
            max_2hop_per_node,
            max_bridge_degree,
            seed,
        )?,
        TwoHopSamplingMode::BlockStratifiedScan { probe_kappa } => {
            extract_sparse_1hop_2hop_pairs_block_stratified_with_policies(
                graph,
                max_2hop_per_node,
                max_bridge_degree,
                ExactFirstProbePolicy::default(),
                probe_kappa,
            )?
        }
    };
    Ok(pairs)
}

/// Extracts canonical undirected 1-hop (`u < v`) and hub-safe capped 2-hop (`u < v`) node pairs
/// using explicit [`TwoHopSamplingMode`], optional `max_bridge_degree`, [`ExactFirstProbePolicy`],
/// and [`TwoHopEarlyStopPolicy`].
///
/// Fails fast if non-default probe/early-stop policies are requested with
/// [`TwoHopSamplingMode::DegreeOrderedHubSuppressed`], or if a non-default early-stop policy is
/// requested with [`TwoHopSamplingMode::BlockStratifiedScan`].
pub fn extract_sparse_1hop_2hop_pairs_with_policies<W>(
    graph: &Graph<W>,
    max_2hop_per_node: usize,
    mode: TwoHopSamplingMode,
    max_bridge_degree: Option<usize>,
    probe_policy: ExactFirstProbePolicy,
    early_stop_policy: TwoHopEarlyStopPolicy,
    seed: u64,
) -> CoreResult<Sparse12HopPairs> {
    mode.validate()?;
    probe_policy.validate()?;
    early_stop_policy.validate()?;
    let (pairs, _) = match mode {
        TwoHopSamplingMode::DegreeOrderedHubSuppressed => {
            if probe_policy != ExactFirstProbePolicy::Unbounded {
                return Err(CoreError::invalid_input(
                    "ExactFirstProbePolicy requires TwoHopSamplingMode::TwoStepRandomWalk or BlockStratifiedScan",
                ));
            }
            if early_stop_policy != TwoHopEarlyStopPolicy::None {
                return Err(CoreError::invalid_input(
                    "TwoHopEarlyStopPolicy requires TwoHopSamplingMode::TwoStepRandomWalk",
                ));
            }
            extract_sparse_1hop_2hop_pairs_degree_ordered(
                graph,
                max_2hop_per_node,
                max_bridge_degree,
                seed,
            )?
        }
        TwoHopSamplingMode::TwoStepRandomWalk => {
            extract_sparse_1hop_2hop_pairs_random_walk_with_policies(
                graph,
                max_2hop_per_node,
                max_bridge_degree,
                probe_policy,
                early_stop_policy,
                seed,
            )?
        }
        TwoHopSamplingMode::BlockStratifiedScan { probe_kappa } => {
            if early_stop_policy != TwoHopEarlyStopPolicy::None {
                return Err(CoreError::invalid_input(
                    "TwoHopEarlyStopPolicy requires TwoHopSamplingMode::TwoStepRandomWalk",
                ));
            }
            extract_sparse_1hop_2hop_pairs_block_stratified_with_policies(
                graph,
                max_2hop_per_node,
                max_bridge_degree,
                probe_policy,
                probe_kappa,
            )?
        }
    };
    Ok(pairs)
}

pub(crate) fn extract_sparse_1hop_2hop_pairs_inner<W>(
    graph: &Graph<W>,
    max_2hop_per_node: usize,
    seed: u64,
) -> CoreResult<(Sparse12HopPairs, usize)> {
    match TwoHopSamplingMode::default() {
        TwoHopSamplingMode::DegreeOrderedHubSuppressed => {
            extract_sparse_1hop_2hop_pairs_degree_ordered(graph, max_2hop_per_node, None, seed)
        }
        TwoHopSamplingMode::TwoStepRandomWalk => {
            extract_sparse_1hop_2hop_pairs_random_walk(graph, max_2hop_per_node, None, seed)
        }
        TwoHopSamplingMode::BlockStratifiedScan { probe_kappa } => {
            extract_sparse_1hop_2hop_pairs_block_stratified_with_policies(
                graph,
                max_2hop_per_node,
                None,
                ExactFirstProbePolicy::default(),
                probe_kappa,
            )
        }
    }
}

/// Builds a hub-safe capped 1+2-hop CSR [`KnnGraph`] with `{1.0, 2.0}` discrete distances,
/// per-node neighborhood sizes `k2_deg`, and summary [`KnnStats`] in $O(|E| + N \cdot \mathrm{cap})$
/// time via [`extract_sparse_1hop_2hop_pairs`] ([`TwoHopSamplingMode::default`]) and a 2-way
/// lexicographic merge scatter.
pub fn build_capped_12hop_knn<W>(
    graph: &Graph<W>,
    max_2hop_per_node: usize,
    seed: u64,
) -> CoreResult<(KnnGraph, Vec<u32>, KnnStats)> {
    let (sp, n_truncated_2hop) =
        extract_sparse_1hop_2hop_pairs_inner(graph, max_2hop_per_node, seed)?;
    let n = graph.num_nodes();
    let u1 = sp.u1();
    let v1 = sp.v1();
    let u2 = sp.u2();
    let v2 = sp.v2();
    let n_1hop = sp.num_1hop().saturating_mul(2);
    let n_2hop = sp.num_2hop().saturating_mul(2);
    let total_nnz = n_1hop.saturating_add(n_2hop);

    if n == 0 || total_nnz == 0 {
        let knn = KnnGraph::empty(n)?;
        let k2_deg = vec![0u32; n];
        let stats = KnnStats {
            n_truncated_2hop,
            n_pure_2hop_rows: n,
            ..KnnStats::default()
        };
        return Ok((knn, k2_deg, stats));
    }

    let mut deg1 = vec![0usize; n];
    let mut deg2 = vec![0usize; n];
    for (&u, &v) in u1.iter().zip(v1.iter()) {
        deg1[u as usize] += 1;
        deg1[v as usize] += 1;
    }
    for (&u, &v) in u2.iter().zip(v2.iter()) {
        deg2[u as usize] += 1;
        deg2[v as usize] += 1;
    }

    if u32::try_from(total_nnz).is_err() {
        return Err(CoreError::invalid_csr(
            "capped 1+2-hop nnz exceeds u32::MAX",
        ));
    }

    let mut indptr = Vec::with_capacity(n + 1);
    indptr.push(0u32);
    let mut k2_deg = Vec::with_capacity(n);
    let mut min_row_k = usize::MAX;
    let mut max_row_k = 0usize;
    let mut running = 0usize;
    for u in 0..n {
        let row_k = deg1[u] + deg2[u];
        k2_deg.push(row_k as u32);
        min_row_k = min_row_k.min(row_k);
        max_row_k = max_row_k.max(row_k);
        running += row_k;
        let ptr = u32::try_from(running)
            .map_err(|_| CoreError::invalid_csr("capped 1+2-hop nnz exceeds u32::MAX"))?;
        indptr.push(ptr);
    }

    let mut cursor: Vec<usize> = indptr[..n].iter().map(|&p| p as usize).collect();
    let mut indices = vec![0u32; total_nnz];
    let mut distances = vec![0.0_f64; total_nnz];

    let mut i1 = 0usize;
    let mut i2 = 0usize;
    let len1 = u1.len();
    let len2 = u2.len();
    while i1 < len1 || i2 < len2 {
        let take_1hop = match (i1 < len1, i2 < len2) {
            (true, true) => (u1[i1], v1[i1]) <= (u2[i2], v2[i2]),
            (true, false) => true,
            (false, true) => false,
            (false, false) => unreachable!(),
        };
        let (u, v, dist) = if take_1hop {
            let p = (u1[i1], v1[i1], 1.0_f64);
            i1 += 1;
            p
        } else {
            let p = (u2[i2], v2[i2], 2.0_f64);
            i2 += 1;
            p
        };
        let pu = cursor[u as usize];
        indices[pu] = v;
        distances[pu] = dist;
        cursor[u as usize] += 1;

        let pv = cursor[v as usize];
        indices[pv] = u;
        distances[pv] = dist;
        cursor[v as usize] += 1;
    }

    let knn = KnnGraph::new_validated(n, indptr, indices, distances)?;
    let n_f64 = n as f64;
    let avg_deg1 = (n_1hop as f64) / n_f64;
    let avg_deg2 = (total_nnz as f64) / n_f64;
    let stats = KnnStats {
        avg_deg1,
        avg_deg2,
        avg_row_k: avg_deg2,
        min_row_k,
        max_row_k,
        nnz: total_nnz,
        n_1hop,
        n_2hop,
        n_truncated_1hop: 0,
        n_truncated_2hop,
        n_filled_residual: 0,
        n_pure_2hop_rows: n,
    };
    Ok((knn, k2_deg, stats))
}
