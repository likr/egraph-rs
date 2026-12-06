//! Pluggable bounded 1+2+3-hop directly row-normalized joint probabilities (`A_1 + w_2 A_2 + w_3 A_3`).

use egraph_core::{CoreError, CoreResult, DeterministicRng, Graph, VisitStamp};

use crate::knn::canonical_unweighted_1hop;

use super::probabilities::SparseProbabilities;
use super::scored_12hop::symmetrize_directed_rows_to_probs;

/// Configuration for pluggable bounded 1+2+3-hop row-normalized affinity construction.
///
/// Useful on sparse meshes, trees, and high-diameter graphs where explicit bounded 3-hop
/// attraction reduces global folding without modifying standard 1+2-hop pipelines.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RowNormalized123HopConfig {
    /// Relative weight $w_2 \ge 0.0$ for pure 2-hop neighbors (`default: 0.5`).
    pub w2: f64,
    /// Relative weight $w_3 \ge 0.0$ for pure 3-hop neighbors (`default: 0.157`).
    pub w3: f64,
    /// Per-vertex cap on extracted pure 2-hop neighbors (`default: 64`).
    pub max_2hop_per_node: usize,
    /// Per-vertex cap on extracted pure 3-hop neighbors (`default: 32`).
    pub max_3hop_per_node: usize,
    /// Optional explicit upper bound on intermediate bridge vertex degree (`None` = unbounded).
    pub max_bridge_degree: Option<usize>,
    /// Deterministic explicit PRNG seed (`default: 42`).
    pub seed: u64,
}

impl Default for RowNormalized123HopConfig {
    fn default() -> Self {
        Self {
            w2: 0.5,
            w3: 0.157,
            max_2hop_per_node: 64,
            max_3hop_per_node: 32,
            max_bridge_degree: None,
            seed: 42,
        }
    }
}

impl RowNormalized123HopConfig {
    /// Creates a new [`RowNormalized123HopConfig`] with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `w2`.
    pub fn with_w2(mut self, w2: f64) -> Self {
        self.w2 = w2;
        self
    }

    /// Sets `w3`.
    pub fn with_w3(mut self, w3: f64) -> Self {
        self.w3 = w3;
        self
    }

    /// Sets `max_2hop_per_node`.
    pub fn with_max_2hop_per_node(mut self, cap: usize) -> Self {
        self.max_2hop_per_node = cap;
        self
    }

    /// Sets `max_3hop_per_node`.
    pub fn with_max_3hop_per_node(mut self, cap: usize) -> Self {
        self.max_3hop_per_node = cap;
        self
    }

    /// Sets `max_bridge_degree`.
    pub fn with_max_bridge_degree(mut self, cap: Option<usize>) -> Self {
        self.max_bridge_degree = cap;
        self
    }

    /// Sets deterministic `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates all parameters fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        if !self.w2.is_finite() {
            return Err(CoreError::non_finite("RowNormalized123HopConfig::w2"));
        }
        if self.w2 < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "w2 must be >= 0.0, got {}",
                self.w2
            )));
        }
        if !self.w3.is_finite() {
            return Err(CoreError::non_finite("RowNormalized123HopConfig::w3"));
        }
        if self.w3 < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "w3 must be >= 0.0, got {}",
                self.w3
            )));
        }
        Ok(())
    }
}

/// Computes bounded directly row-normalized 1+2+3-hop joint probabilities
/// $P = \frac{1}{2N}(D_{\mathrm{row}}^{-1} A + A^\top D_{\mathrm{row}}^{-1})$ for
/// $A = A_1 + w_2 A_2 + w_3 A_3$ with exact exclusion of shorter-hop distances.
pub fn graph_123hop_row_normalized_probabilities<W>(
    graph: &Graph<W>,
    config: &RowNormalized123HopConfig,
) -> CoreResult<SparseProbabilities> {
    config.validate()?;
    let n = graph.num_nodes();
    if u32::try_from(n).is_err() {
        return Err(CoreError::invalid_csr("num_nodes exceeds u32::MAX"));
    }
    if n < 2 {
        return Ok(SparseProbabilities::empty(n));
    }

    let adj1 = canonical_unweighted_1hop(graph)?;
    let mut rng = DeterministicRng::from_seed_u64(config.seed);
    let mut stamp = VisitStamp::new(n);
    let mut hop2_buf: Vec<u32> = Vec::with_capacity(config.max_2hop_per_node.min(256));
    let mut hop3_buf: Vec<u32> = Vec::with_capacity(config.max_3hop_per_node.min(256));
    let mut bridge_buf: Vec<u32> = Vec::new();
    let mut directed_rows: Vec<Vec<(u32, f64)>> = Vec::with_capacity(n);

    for u in 0..n {
        let nbrs1 = adj1.neighbors(u);
        stamp.clear();
        stamp.mark(u);
        for &v in nbrs1 {
            stamp.mark(v as usize);
        }

        hop2_buf.clear();
        if config.max_2hop_per_node > 0 && (config.w2 > 0.0 || config.w3 > 0.0) {
            bridge_buf.clear();
            for &w in nbrs1 {
                let dw = adj1.degree(w as usize);
                if dw <= 1 {
                    continue;
                }
                if let Some(cap) = config.max_bridge_degree
                    && dw > cap
                {
                    continue;
                }
                bridge_buf.push(w);
            }
            if !bridge_buf.is_empty() {
                let pot: usize = bridge_buf
                    .iter()
                    .map(|&w| adj1.degree(w as usize) - 1)
                    .sum();
                if pot <= config.max_2hop_per_node {
                    for &w in &bridge_buf {
                        for &v in adj1.neighbors(w as usize) {
                            if stamp.visit(v as usize) {
                                hop2_buf.push(v);
                            }
                        }
                    }
                } else {
                    let draws = config.max_2hop_per_node.saturating_mul(4);
                    for _ in 0..draws {
                        if hop2_buf.len() >= config.max_2hop_per_node {
                            break;
                        }
                        let w = bridge_buf[rng.gen_range_usize(bridge_buf.len())];
                        let n_w = adj1.neighbors(w as usize);
                        let v = n_w[rng.gen_range_usize(n_w.len())];
                        if stamp.visit(v as usize) {
                            hop2_buf.push(v);
                        }
                    }
                }
            }
        }

        hop3_buf.clear();
        if config.w3 > 0.0 && config.max_3hop_per_node > 0 && !hop2_buf.is_empty() {
            bridge_buf.clear();
            for &w2 in &hop2_buf {
                let dw2 = adj1.degree(w2 as usize);
                if dw2 <= 1 {
                    continue;
                }
                if let Some(cap) = config.max_bridge_degree
                    && dw2 > cap
                {
                    continue;
                }
                bridge_buf.push(w2);
            }
            if !bridge_buf.is_empty() {
                let pot3: usize = bridge_buf
                    .iter()
                    .map(|&w2| adj1.degree(w2 as usize) - 1)
                    .sum();
                if pot3 <= config.max_3hop_per_node {
                    for &w2 in &bridge_buf {
                        for &v in adj1.neighbors(w2 as usize) {
                            if stamp.visit(v as usize) {
                                hop3_buf.push(v);
                            }
                        }
                    }
                } else {
                    let draws = config.max_3hop_per_node.saturating_mul(4);
                    for _ in 0..draws {
                        if hop3_buf.len() >= config.max_3hop_per_node {
                            break;
                        }
                        let w2 = bridge_buf[rng.gen_range_usize(bridge_buf.len())];
                        let n_w2 = adj1.neighbors(w2 as usize);
                        let v = n_w2[rng.gen_range_usize(n_w2.len())];
                        if stamp.visit(v as usize) {
                            hop3_buf.push(v);
                        }
                    }
                }
            }
        }

        let d1 = nbrs1.len() as f64;
        let d2 = if config.w2 > 0.0 {
            hop2_buf.len() as f64
        } else {
            0.0
        };
        let d3 = if config.w3 > 0.0 {
            hop3_buf.len() as f64
        } else {
            0.0
        };
        let row_sum = d1 + config.w2 * d2 + config.w3 * d3;
        let mut row = Vec::with_capacity(
            nbrs1.len()
                + if config.w2 > 0.0 { hop2_buf.len() } else { 0 }
                + if config.w3 > 0.0 { hop3_buf.len() } else { 0 },
        );
        if row_sum > 0.0 {
            let inv = 1.0 / row_sum;
            for &v in nbrs1 {
                row.push((v, inv));
            }
            if config.w2 > 0.0 {
                let v2 = config.w2 * inv;
                for &v in &hop2_buf {
                    row.push((v, v2));
                }
            }
            if config.w3 > 0.0 {
                let v3 = config.w3 * inv;
                for &v in &hop3_buf {
                    row.push((v, v3));
                }
            }
        }
        directed_rows.push(row);
    }

    symmetrize_directed_rows_to_probs(n, &directed_rows)
}
