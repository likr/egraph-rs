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
    /// $(1 + \beta \max(0, \cos(u, v) - \tau))$ (`default: 0.5`).
    pub reweight_beta: f64,
    /// Deterministic explicit PRNG seed (`default: 42`).
    pub seed: u64,
    /// Whether to subtract the finite-degree zero-mode leakage $p_{\mathrm{DoG},K}(0)$ from
    /// $c_{\mathrm{DoG}}[0]$ so $p_{\mathrm{DoG},K}(0) = 0$ identically (`default: true`).
    pub zero_mode_clean: bool,
    /// Optional opt-in soft cosine threshold $\tau \in [0, 1)$ subtracting $\tau$ before
    /// $\max(0, \cdot)$ (`None` disables thresholding; recommended $\tau_R = 1/\sqrt{R - 1}$).
    pub soft_threshold: Option<f64>,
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
            zero_mode_clean: true,
            soft_threshold: None,
        }
    }
}

impl ChebyshevDogReweightConfig {
    /// Creates a new [`ChebyshevDogReweightConfig`] initialized with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the recommended Rademacher soft threshold $\tau_R = 1/\sqrt{R - 1}$ (`0.0` if $R \le 1$).
    #[inline]
    pub fn recommended_soft_threshold(num_probes: usize) -> f64 {
        if num_probes > 1 {
            ((num_probes - 1) as f64).sqrt().recip()
        } else {
            0.0
        }
    }

    /// Returns whether finite-degree zero-mode removal is enabled (`default: true`).
    #[inline]
    pub fn zero_mode_clean(&self) -> bool {
        self.zero_mode_clean
    }

    /// Returns the optional soft cosine threshold `soft_threshold`.
    #[inline]
    pub fn soft_threshold(&self) -> Option<f64> {
        self.soft_threshold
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

    /// Sets whether finite-degree zero-mode leakage removal is enabled.
    pub fn with_zero_mode_clean(mut self, zero_mode_clean: bool) -> Self {
        self.zero_mode_clean = zero_mode_clean;
        self
    }

    /// Sets the opt-in soft cosine threshold `soft_threshold` (`None` or `Some(tau)` with `0 <= tau < 1`).
    pub fn with_soft_threshold(mut self, soft_threshold: Option<f64>) -> Self {
        self.soft_threshold = soft_threshold;
        self
    }

    /// Enables the recommended opt-in Rademacher soft threshold $\tau_R = 1/\sqrt{\mathrm{num\_probes} - 1}$.
    pub fn with_rademacher_soft_threshold(mut self) -> Self {
        self.soft_threshold = Some(Self::recommended_soft_threshold(self.num_probes));
        self
    }

    /// Validates configuration and sets `zero_mode_clean`, rolling back on error.
    pub fn set_zero_mode_clean(&mut self, v: bool) -> CoreResult<&mut Self> {
        let p = self.zero_mode_clean;
        self.zero_mode_clean = v;
        if let Err(e) = self.validate() {
            self.zero_mode_clean = p;
            return Err(e);
        }
        Ok(self)
    }

    /// Validates and sets `soft_threshold`, rolling back on error.
    pub fn set_soft_threshold(&mut self, v: Option<f64>) -> CoreResult<&mut Self> {
        let p = self.soft_threshold;
        self.soft_threshold = v;
        if let Err(e) = self.validate() {
            self.soft_threshold = p;
            return Err(e);
        }
        Ok(self)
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
        if let Some(tau) = self.soft_threshold {
            if !tau.is_finite() {
                return Err(CoreError::non_finite(
                    "ChebyshevDogReweightConfig::soft_threshold",
                ));
            }
            if !(0.0..1.0).contains(&tau) {
                return Err(CoreError::invalid_input(format!(
                    "soft_threshold must be in [0.0, 1.0), got {tau}"
                )));
            }
        }
        Ok(())
    }
}

#[inline]
fn chebyshev_eval_at_zero_mode(coeffs: &[f64]) -> f64 {
    coeffs
        .iter()
        .enumerate()
        .map(|(k, &c)| if k % 2 == 0 { c } else { -c })
        .sum()
}

fn chebyshev_dog_coeffs(
    degree: usize,
    t_short: f64,
    t_long: f64,
    zero_mode_clean: bool,
) -> Vec<f64> {
    let c_short = chebyshev_heat_coeffs(degree, t_short);
    let c_long = chebyshev_heat_coeffs(degree, t_long);
    let mut c_dog: Vec<f64> = c_short
        .iter()
        .zip(c_long.iter())
        .map(|(a, b)| a - b)
        .collect();
    if zero_mode_clean && !c_dog.is_empty() {
        let p_at_zero = chebyshev_eval_at_zero_mode(&c_dog);
        c_dog[0] -= p_at_zero;
    }
    c_dog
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

    let c_dog = chebyshev_dog_coeffs(
        config.degree,
        config.t_short,
        config.t_long,
        config.zero_mode_clean,
    );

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
    let tau = config.soft_threshold.unwrap_or(0.0);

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
            let factor = 1.0 + config.reweight_beta * (cos - tau).max(0.0);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perplexity::{RowNormalized12HopConfig, build_row_normalized_12hop_probabilities};

    #[test]
    fn test_t67_zero_mode_clean_default_and_soft_threshold() {
        let cfg = ChebyshevDogReweightConfig::default();
        assert!(cfg.zero_mode_clean());
        assert_eq!(cfg.soft_threshold(), None);
        assert!(
            (ChebyshevDogReweightConfig::recommended_soft_threshold(16) - 15.0_f64.sqrt().recip())
                .abs()
                < 1e-12
        );

        // Zero-mode clean polynomial evaluates to 0 at lambda = 0 (x = -1), whereas legacy leaks > 0.
        let c_clean = chebyshev_dog_coeffs(8, 0.5, 6.0, true);
        let c_raw = chebyshev_dog_coeffs(8, 0.5, 6.0, false);
        assert!(chebyshev_eval_at_zero_mode(&c_clean).abs() < 1e-14);
        assert!(chebyshev_eval_at_zero_mode(&c_raw) > 8e-4);

        // Validation rejects invalid soft_threshold values.
        assert!(
            cfg.clone()
                .with_soft_threshold(Some(-0.1))
                .validate()
                .is_err()
        );
        assert!(
            cfg.clone()
                .with_soft_threshold(Some(1.0))
                .validate()
                .is_err()
        );
        assert!(
            cfg.clone()
                .with_soft_threshold(Some(f64::NAN))
                .validate()
                .is_err()
        );

        // Barbell graph: K_6 + K_6 joined by bridge (5, 6).
        let mut edges = Vec::new();
        for off in [0u32, 6u32] {
            for u in 0..6u32 {
                for v in (u + 1)..6u32 {
                    edges.push((off + u, off + v));
                }
            }
        }
        edges.push((5, 6));
        let g = Graph::<()>::from_unweighted_edges(12, &edges, false, false).unwrap();
        let p_in = build_row_normalized_12hop_probabilities(
            &g,
            &RowNormalized12HopConfig::new().with_w2(0.0),
        )
        .unwrap();

        let p_clean = apply_chebyshev_dog_reweighting(&g, &p_in, &cfg).unwrap();
        let p_soft = apply_chebyshev_dog_reweighting(
            &g,
            &p_in,
            &cfg.clone().with_rademacher_soft_threshold(),
        )
        .unwrap();
        assert!((p_clean.values().iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((p_soft.values().iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_ne!(p_clean.values(), p_soft.values());
    }
}
