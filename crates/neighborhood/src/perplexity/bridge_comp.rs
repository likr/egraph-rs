//! Iterative $O(V + E)$ Tarjan bridge detection and escape-number-gated bridge
//! affinity compensation ([`apply_escape_gated_bridge_compensation`]).
//!
//! Strictly deterministic, zero recursion (stack-safe on deep path graphs), and
//! guarantees bit-exact `0.0` modification on 2-edge-connected graphs.

use std::collections::HashMap;

use egraph_core::{CoreError, CoreResult, Graph};

use crate::knn::canonical_unweighted_1hop;

use super::probabilities::SparseProbabilities;

/// Canonical undirected Tarjan cut-edge (bridge) with its smaller separated component size.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TarjanBridge {
    /// Smaller endpoint vertex index (`u < v`).
    pub u: u32,
    /// Larger endpoint vertex index (`u < v`).
    pub v: u32,
    /// Number of vertices in the smaller connected component separated by this bridge.
    pub small_side: usize,
}

impl TarjanBridge {
    /// Creates a canonical bridge descriptor (`u < v`).
    #[inline]
    pub fn new(a: u32, b: u32, small_side: usize) -> Self {
        Self {
            u: a.min(b),
            v: a.max(b),
            small_side,
        }
    }
}

/// Configuration for escape-number-gated bridge affinity compensation.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BridgeCompConfig {
    /// Target escape-number ratio threshold $\mathcal{B}_{\mathrm{target}} > 0$ (`0.5` default).
    pub b_target: f64,
    /// Maximum multiplicative affinity boost $\ge 1.0$ (`12.0` default).
    pub max_mult: f64,
    /// Optional minimum effective-resistance threshold $R_{\mathrm{eff}}(e) \ge r_{\min} > 0$
    /// (`None` default: Tarjan cut-edges only).
    ///
    /// When `Some(r_min)`, evaluates effective resistance across all 1-hop edges so high-$R_{\mathrm{eff}}$
    /// weighted or non-Tarjan bottleneck edges receive continuous escape compensation while
    /// low-$R_{\mathrm{eff}}$ mega-hub fan edges are excluded.
    pub r_eff_min: Option<f64>,
}

impl Default for BridgeCompConfig {
    fn default() -> Self {
        Self {
            b_target: 0.5,
            max_mult: 12.0,
            r_eff_min: None,
        }
    }
}

impl BridgeCompConfig {
    /// Creates a new [`BridgeCompConfig`] with default `(b_target = 0.5, max_mult = 12.0, r_eff_min = None)`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the target escape-number ratio threshold (`b_target > 0.0`).
    #[inline]
    pub fn with_b_target(mut self, b_target: f64) -> Self {
        self.b_target = b_target;
        self
    }

    /// Sets the maximum multiplicative affinity boost (`max_mult >= 1.0`).
    #[inline]
    pub fn with_max_mult(mut self, max_mult: f64) -> Self {
        self.max_mult = max_mult;
        self
    }

    /// Sets the optional minimum effective-resistance threshold (`None` or finite `> 0.0`).
    #[inline]
    pub fn with_r_eff_min(mut self, min: Option<f64>) -> Self {
        self.r_eff_min = min;
        self
    }

    /// Validates all bridge-compensation hyperparameters fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.b_target.is_finite() || self.b_target <= 0.0 {
            return Err(CoreError::invalid_input(format!(
                "BridgeCompConfig::b_target must be finite and > 0.0, got {}",
                self.b_target
            )));
        }
        if !self.max_mult.is_finite() || self.max_mult < 1.0 {
            return Err(CoreError::invalid_input(format!(
                "BridgeCompConfig::max_mult must be finite and >= 1.0, got {}",
                self.max_mult
            )));
        }
        if let Some(r_min) = self.r_eff_min
            && (!r_min.is_finite() || r_min <= 0.0)
        {
            return Err(CoreError::invalid_input(format!(
                "BridgeCompConfig::r_eff_min must be None or finite and > 0.0, got {r_min}"
            )));
        }
        Ok(())
    }
}

/// Summary report emitted by [`apply_escape_gated_bridge_compensation`] and
/// [`apply_escape_gated_bridge_compensation_factorized`](super::apply_escape_gated_bridge_compensation_factorized).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BridgeCompReport {
    /// Total number of Tarjan bridges detected in the underlying simple undirected graph.
    pub total_bridges: usize,
    /// Number of undirected bridges whose escape-number ratio exceeded `b_target`.
    pub boosted_bridges: usize,
    /// Maximum multiplicative affinity boost applied before global renormalization (`1.0` when none).
    pub max_applied_mult: f64,
}

pub(super) fn find_tarjan_bridges_with_adj<'a, F>(n: usize, neighbors: F) -> Vec<TarjanBridge>
where
    F: Fn(usize) -> &'a [u32],
{
    if n < 2 {
        return Vec::new();
    }
    let mut disc = vec![0u32; n];
    let mut low = vec![0u32; n];
    let mut parent = vec![u32::MAX; n];
    let mut sub_size = vec![1usize; n];
    let mut next_idx = vec![0usize; n];
    let mut timer = 0u32;

    // Store raw (u, v, child_sub_size, comp_id) per bridge so disconnected components resolve sizes.
    let mut raw_bridges: Vec<(u32, u32, usize, usize)> = Vec::new();
    let mut comp_sizes: Vec<usize> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();

    for start in 0..n {
        if disc[start] != 0 {
            continue;
        }
        let comp_id = comp_sizes.len();
        let mut comp_nodes = 0usize;
        timer += 1;
        disc[start] = timer;
        low[start] = timer;
        comp_nodes += 1;
        stack.push(start);

        while let Some(&u) = stack.last() {
            let nbrs = neighbors(u);
            if next_idx[u] < nbrs.len() {
                let v = nbrs[next_idx[u]] as usize;
                next_idx[u] += 1;
                if v == u || v >= n {
                    continue;
                }
                if disc[v] == 0 {
                    parent[v] = u as u32;
                    timer += 1;
                    disc[v] = timer;
                    low[v] = timer;
                    comp_nodes += 1;
                    stack.push(v);
                } else if v as u32 != parent[u] {
                    low[u] = low[u].min(disc[v]);
                }
            } else {
                stack.pop();
                let p = parent[u];
                if p != u32::MAX {
                    let pu = p as usize;
                    sub_size[pu] += sub_size[u];
                    low[pu] = low[pu].min(low[u]);
                    if low[u] > disc[pu] {
                        let a = (pu as u32).min(u as u32);
                        let b = (pu as u32).max(u as u32);
                        raw_bridges.push((a, b, sub_size[u], comp_id));
                    }
                }
            }
        }
        comp_sizes.push(comp_nodes);
    }

    let mut bridges: Vec<TarjanBridge> = raw_bridges
        .into_iter()
        .map(|(u, v, sub_sz, cid)| {
            let csz = comp_sizes[cid];
            TarjanBridge {
                u,
                v,
                small_side: sub_sz.min(csz.saturating_sub(sub_sz)),
            }
        })
        .collect();
    bridges.sort_unstable_by_key(|b| (b.u, b.v));
    bridges
}

fn find_tarjan_bridges_undirected<W>(graph: &Graph<W>) -> Vec<TarjanBridge> {
    let n = graph.num_nodes();
    if n < 2 || graph.nnz() == 0 {
        return Vec::new();
    }
    find_tarjan_bridges_with_adj(n, |u| graph.neighbors(u))
}

/// Finds all exact Tarjan cut-edges (bridges) in `graph` in iterative $O(V + E)$ time.
///
/// Directed graphs are treated as undirected simple adjacency. Returned bridges are canonicalized
/// (`u < v`) and sorted deterministically by `(u, v)`.
pub fn find_tarjan_bridges<W>(graph: &Graph<W>) -> Vec<TarjanBridge> {
    if graph.num_nodes() < 2 || graph.nnz() == 0 {
        return Vec::new();
    }
    if !graph.is_directed() {
        return find_tarjan_bridges_undirected(graph);
    }
    let Ok(undir) = canonical_unweighted_1hop(graph) else {
        return Vec::new();
    };
    find_tarjan_bridges_undirected(&undir)
}

/// Applies escape-number-gated Tarjan bridge affinity compensation to symmetric joint
/// probabilities `probs` in place.
///
/// For each Tarjan bridge $e = (u, v)$ separating smaller subtree size $s(e)$, evaluates
/// $\mathcal{B}_{\mathrm{est}}(e) = \frac{s(e)}{c_{\mathrm{cut}}(e) \ln(1 + N)}$ where
/// $c_{\mathrm{cut}}(e) = 2 N (P_{uv} / P_{\mathrm{total}})$. Only bridges with
/// $\mathcal{B}_{\mathrm{est}}(e) > b_{\mathrm{target}}$ are multiplied by
/// $\min(\mathrm{max\_mult}, \mathcal{B}_{\mathrm{est}}(e) / b_{\mathrm{target}})$, after which
/// weights are renormalized to preserve the total probability sum identically.
///
/// Guarantees bit-exact `0.0` modification on 2-edge-connected graphs (`total_bridges == 0`) or
/// whenever no bridge exceeds `b_target` (`boosted_bridges == 0`).
pub fn apply_escape_gated_bridge_compensation<W>(
    probs: &mut SparseProbabilities,
    graph: &Graph<W>,
    b_target: f64,
    max_mult: f64,
) -> CoreResult<BridgeCompReport> {
    let n = graph.num_nodes();
    if probs.num_nodes() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            probs.num_nodes(),
            "apply_escape_gated_bridge_compensation",
        ));
    }
    if !b_target.is_finite() || b_target <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "apply_escape_gated_bridge_compensation requires finite b_target > 0.0, got {b_target}"
        )));
    }
    if !max_mult.is_finite() || max_mult < 1.0 {
        return Err(CoreError::invalid_input(format!(
            "apply_escape_gated_bridge_compensation requires finite max_mult >= 1.0, got {max_mult}"
        )));
    }

    let bridges = find_tarjan_bridges(graph);
    let total_bridges = bridges.len();
    if total_bridges == 0 || probs.is_empty() {
        return Ok(BridgeCompReport {
            total_bridges,
            boosted_bridges: 0,
            max_applied_mult: 1.0,
        });
    }

    let nf = n as f64;
    let ln_n = (1.0 + nf).ln().max(1.0);
    let p_total_raw: f64 = probs.values().iter().sum();
    if !p_total_raw.is_finite() || p_total_raw <= 0.0 {
        return Ok(BridgeCompReport {
            total_bridges,
            boosted_bridges: 0,
            max_applied_mult: 1.0,
        });
    }
    let p_total = p_total_raw.max(1e-12);
    let inv_p_total = 1.0 / p_total;

    let mut bmap: HashMap<(u32, u32), usize> = HashMap::with_capacity(total_bridges);
    for b in &bridges {
        bmap.insert((b.u, b.v), b.small_side);
    }

    let old_probs = std::mem::replace(probs, SparseProbabilities::empty(0));
    let (_, indptr, indices, mut values) = old_probs.into_parts();

    let mut boosted_arcs = 0usize;
    let mut max_applied_mult = 1.0_f64;
    let mut total_w = 0.0_f64;
    for u in 0..n {
        let s = indptr[u] as usize;
        let e = indptr[u + 1] as usize;
        for pos in s..e {
            let v = indices[pos] as usize;
            let key = if u < v {
                (u as u32, v as u32)
            } else {
                (v as u32, u as u32)
            };
            if let Some(&sub_sz) = bmap.get(&key) {
                let c_cut = (2.0 * nf * (values[pos] * inv_p_total)).max(1e-9);
                let b_est = (sub_sz as f64) / (c_cut * ln_n);
                if b_est > b_target {
                    let mult = (b_est / b_target).min(max_mult);
                    values[pos] *= mult;
                    boosted_arcs += 1;
                    if mult > max_applied_mult {
                        max_applied_mult = mult;
                    }
                }
            }
            total_w += values[pos];
        }
    }

    let boosted_bridges = boosted_arcs / 2;
    if boosted_arcs > 0 && total_w > 0.0 {
        let scale = p_total_raw / total_w;
        for w in &mut values {
            *w *= scale;
        }
    }

    *probs = SparseProbabilities::from_validated_parts(n, indptr, indices, values);

    Ok(BridgeCompReport {
        total_bridges,
        boosted_bridges,
        max_applied_mult,
    })
}

/// Builds escape-number-gated Pseudo-Huber bridge tether weights aligned with `probs.indices()`.
///
/// For each Tarjan bridge $e = (u, v)$ with escape ratio $\mathcal{B}_{\mathrm{est}}(e) > b_{\mathrm{thresh}}$,
/// assigns `min(max_w, (B_est(e) - b_thresh) / b_thresh)` to its CSR entries (`0.0` elsewhere).
pub fn build_escape_tether_weights<W>(
    probs: &SparseProbabilities,
    graph: &Graph<W>,
    b_thresh: f64,
    max_w: f64,
) -> CoreResult<Vec<f32>> {
    let n = graph.num_nodes();
    if probs.num_nodes() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            probs.num_nodes(),
            "build_escape_tether_weights",
        ));
    }
    if !b_thresh.is_finite() || b_thresh <= 0.0 || !max_w.is_finite() || max_w < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "build_escape_tether_weights requires finite b_thresh > 0 and max_w >= 0, got ({b_thresh}, {max_w})"
        )));
    }
    let bridges = find_tarjan_bridges(graph);
    let mut tw = vec![0.0_f32; probs.nnz()];
    if bridges.is_empty() || max_w == 0.0 || probs.is_empty() {
        return Ok(tw);
    }

    let nf = n as f64;
    let ln_n = (1.0 + nf).ln().max(1.0);
    let p_total = probs.values().iter().sum::<f64>().max(1e-12);
    let inv_p_total = 1.0 / p_total;
    let mut bmap: HashMap<(u32, u32), usize> = HashMap::with_capacity(bridges.len());
    for b in &bridges {
        bmap.insert((b.u, b.v), b.small_side);
    }

    let indptr = probs.indptr();
    let indices = probs.indices();
    let values = probs.values();
    for u in 0..n {
        let s = indptr[u] as usize;
        let e = indptr[u + 1] as usize;
        for pos in s..e {
            let v = indices[pos] as usize;
            let key = if u < v {
                (u as u32, v as u32)
            } else {
                (v as u32, u as u32)
            };
            if let Some(&sub_sz) = bmap.get(&key) {
                let c_cut = (2.0 * nf * (values[pos] * inv_p_total)).max(1e-9);
                let b_est = (sub_sz as f64) / (c_cut * ln_n);
                if b_est > b_thresh {
                    tw[pos] = ((b_est - b_thresh) / b_thresh).min(max_w) as f32;
                }
            }
        }
    }
    Ok(tw)
}
