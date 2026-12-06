//! Pluggable $O(K \cdot R \cdot |E|)$ Normalized Laplacian Chebyshev Band-Pass DoG affinity
//! reweighting transform for [`SparseProbabilities`].

use egraph_core::{CoreError, CoreResult, DeterministicRng, Graph};

use crate::knn::canonical_unweighted_1hop;

use super::probabilities::SparseProbabilities;

/// Configuration for Chebyshev Band-Pass Difference-of-Gaussians (DoG) structural affinity
/// reweighting on [`SparseProbabilities`].
///
/// Mirrors `egraph-next-core`'s `ChebyshevDogConfig` 1:1 with strictly explicit parameters.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ChebyshevDogReweightConfig {
    /// Chebyshev polynomial truncation degree $K \ge 2$ (`default: 16`).
    pub degree: usize,
    /// Number of Rademacher probe channels $R \ge 1$ (`default: 16`).
    pub num_probes: usize,
    /// Fast heat time $t_{\mathrm{short}} > 0$ (`default: 0.4`).
    pub t_short: f64,
    /// Slow diffusion time $t_{\mathrm{long}} > t_{\mathrm{short}}$ (`default: 3.5`).
    pub t_long: f64,
    /// Modulation strength $\beta \ge 0$ multiplying edge probabilities by
    /// $(1 + \beta \max(0, \cos(u, v)))$ (`default: 0.5`).
    pub reweight_beta: f64,
    /// Deterministic explicit PRNG seed (`default: 42`).
    pub seed: u64,
}

impl Default for ChebyshevDogReweightConfig {
    fn default() -> Self {
        Self {
            degree: 16,
            num_probes: 16,
            t_short: 0.4,
            t_long: 3.5,
            reweight_beta: 0.5,
            seed: 42,
        }
    }
}

impl ChebyshevDogReweightConfig {
    /// Creates a new [`ChebyshevDogReweightConfig`] initialized with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets Chebyshev polynomial `degree` (`>= 2`).
    pub fn with_degree(mut self, degree: usize) -> Self {
        self.degree = degree;
        self
    }

    /// Sets Rademacher probe count `num_probes` (`>= 1`).
    pub fn with_num_probes(mut self, num_probes: usize) -> Self {
        self.num_probes = num_probes;
        self
    }

    /// Sets fast heat time `t_short`.
    pub fn with_t_short(mut self, t_short: f64) -> Self {
        self.t_short = t_short;
        self
    }

    /// Sets slow diffusion time `t_long`.
    pub fn with_t_long(mut self, t_long: f64) -> Self {
        self.t_long = t_long;
        self
    }

    /// Sets structural boost weight `reweight_beta`.
    pub fn with_reweight_beta(mut self, reweight_beta: f64) -> Self {
        self.reweight_beta = reweight_beta;
        self
    }

    /// Sets deterministic `seed`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates all parameters fail-fast.
    pub fn validate(&self) -> CoreResult<()> {
        if self.degree < 2 {
            return Err(CoreError::invalid_input(
                "ChebyshevDogReweightConfig degree must be >= 2",
            ));
        }
        if self.num_probes == 0 {
            return Err(CoreError::invalid_input(
                "ChebyshevDogReweightConfig num_probes must be >= 1",
            ));
        }
        if !self.t_short.is_finite() || !self.t_long.is_finite() {
            return Err(CoreError::non_finite("ChebyshevDogReweightConfig::t"));
        }
        if self.t_short <= 0.0 || self.t_long <= self.t_short {
            return Err(CoreError::invalid_input(format!(
                "ChebyshevDogReweightConfig requires 0 < t_short ({}) < t_long ({})",
                self.t_short, self.t_long
            )));
        }
        if !self.reweight_beta.is_finite() {
            return Err(CoreError::non_finite(
                "ChebyshevDogReweightConfig::reweight_beta",
            ));
        }
        if self.reweight_beta < 0.0 {
            return Err(CoreError::invalid_input(format!(
                "reweight_beta must be >= 0.0, got {}",
                self.reweight_beta
            )));
        }
        Ok(())
    }
}

fn chebyshev_heat_coeffs(degree: usize, t: f64) -> Vec<f64> {
    let m = (degree + 1) * 4;
    let mut coeffs = vec![0.0_f64; degree + 1];
    let inv_m = 1.0 / (m as f64);
    for q in 0..m {
        let theta = std::f64::consts::PI * (q as f64 + 0.5) * inv_m;
        let x = theta.cos();
        let fx = (-t * (x + 1.0)).exp();
        coeffs[0] += fx;
        for (k, c) in coeffs.iter_mut().enumerate().skip(1) {
            *c += 2.0 * fx * (k as f64 * theta).cos();
        }
    }
    for c in &mut coeffs {
        *c *= inv_m;
    }
    coeffs
}

fn apply_shifted_norm_adj(
    adj1: &Graph<f64>,
    inv_sqrt_deg: &[f64],
    r_dim: usize,
    src: &[f64],
    dst: &mut [f64],
) {
    let n = adj1.num_nodes();
    for i in 0..n {
        let di = inv_sqrt_deg[i];
        let out_slice = &mut dst[i * r_dim..(i + 1) * r_dim];
        out_slice.fill(0.0);
        if di == 0.0 {
            continue;
        }
        for &j in adj1.neighbors(i) {
            let ji = j as usize;
            let mult = -di * inv_sqrt_deg[ji];
            let in_slice = &src[ji * r_dim..(ji + 1) * r_dim];
            for k in 0..r_dim {
                out_slice[k] += mult * in_slice[k];
            }
        }
    }
}

/// Applies $O(K \cdot R \cdot |E|)$ Normalized Laplacian Chebyshev Band-Pass DoG structural
/// reweighting to `probs`, returning a reweighted [`SparseProbabilities`] preserving total mass.
///
/// Matches `egraph-next-core::apply_chebyshev_dog_reweighting` mathematically.
pub fn apply_chebyshev_dog_reweighting<W>(
    graph: &Graph<W>,
    probs: &SparseProbabilities,
    config: &ChebyshevDogReweightConfig,
) -> CoreResult<SparseProbabilities> {
    config.validate()?;
    let n = graph.num_nodes();
    if probs.num_nodes() != n {
        return Err(CoreError::dimension_mismatch(
            n,
            probs.num_nodes(),
            "apply_chebyshev_dog_reweighting::probs",
        ));
    }
    if n <= 1 || probs.nnz() == 0 || config.reweight_beta == 0.0 {
        return Ok(probs.clone());
    }

    let adj1 = canonical_unweighted_1hop(graph)?;
    let inv_sqrt_deg: Vec<f64> = (0..n)
        .map(|u| {
            let d = adj1.degree(u);
            if d == 0 {
                0.0
            } else {
                (d as f64).sqrt().recip()
            }
        })
        .collect();

    let c_short = chebyshev_heat_coeffs(config.degree, config.t_short);
    let c_long = chebyshev_heat_coeffs(config.degree, config.t_long);
    let c_dog: Vec<f64> = c_short
        .iter()
        .zip(c_long.iter())
        .map(|(a, b)| a - b)
        .collect();

    let r_dim = config.num_probes;
    let mut rng = DeterministicRng::from_seed_u64(config.seed);
    let mut t_prev = vec![0.0_f64; n * r_dim];
    let mut t_curr = vec![0.0_f64; n * r_dim];
    let mut t_next = vec![0.0_f64; n * r_dim];
    let mut out = vec![0.0_f64; n * r_dim];
    let scale_probe = (r_dim as f64).sqrt().recip();

    for v in &mut t_prev {
        *v = if rng.next_u32() & 1 == 0 {
            scale_probe
        } else {
            -scale_probe
        };
    }

    for (o, &tp) in out.iter_mut().zip(t_prev.iter()) {
        *o += c_dog[0] * tp;
    }

    apply_shifted_norm_adj(&adj1, &inv_sqrt_deg, r_dim, &t_prev, &mut t_curr);
    for (o, &tc) in out.iter_mut().zip(t_curr.iter()) {
        *o += c_dog[1] * tc;
    }

    for &ck in c_dog.iter().skip(2) {
        apply_shifted_norm_adj(&adj1, &inv_sqrt_deg, r_dim, &t_curr, &mut t_next);
        for idx in 0..(n * r_dim) {
            let val = 2.0 * t_next[idx] - t_prev[idx];
            t_next[idx] = val;
            out[idx] += ck * val;
        }
        std::mem::swap(&mut t_prev, &mut t_curr);
        std::mem::swap(&mut t_curr, &mut t_next);
    }

    let mut inv_norm = vec![0.0_f64; n];
    for i in 0..n {
        let s = &out[i * r_dim..(i + 1) * r_dim];
        let n2: f64 = s.iter().map(|v| v * v).sum();
        inv_norm[i] = if n2 > 1e-24 { n2.sqrt().recip() } else { 0.0 };
    }

    let indptr = probs.indptr().to_vec();
    let indices = probs.indices().to_vec();
    let mut values = probs.values().to_vec();
    let orig_mass: f64 = values.iter().sum();

    let mut new_mass = 0.0_f64;
    for i in 0..n {
        let si = &out[i * r_dim..(i + 1) * r_dim];
        let ini = inv_norm[i];
        let start = indptr[i] as usize;
        let end = indptr[i + 1] as usize;
        for pos in start..end {
            let j = indices[pos] as usize;
            let sj = &out[j * r_dim..(j + 1) * r_dim];
            let dot: f64 = si.iter().zip(sj.iter()).map(|(a, b)| a * b).sum();
            let cos = (dot * ini * inv_norm[j]).clamp(-1.0, 1.0);
            let factor = 1.0 + config.reweight_beta * cos.max(0.0);
            values[pos] *= factor;
            new_mass += values[pos];
        }
    }

    if new_mass > 0.0 && orig_mass > 0.0 {
        let scale = orig_mass / new_mass;
        for v in &mut values {
            *v *= scale;
        }
    }

    Ok(SparseProbabilities::from_validated_parts(
        n, indptr, indices, values,
    ))
}
