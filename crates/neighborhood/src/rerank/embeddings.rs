//! Spectral resistance and heat-diffusion coordinate embeddings over $L_{\mathrm{sym}}$.

use egraph_core::{CoreError, CoreResult, Graph, Scalar};
use egraph_linalg::smallest_sym_laplacian_eigenpairs;

/// Pure application-side helper computing heat-diffusion time $t = -\ln(p) / \lambda_k$
/// for attenuation factor $p \in (0, 1)$ and cutoff eigenvalue $\lambda_k > 0$.
pub fn estimate_diffusion_time(p: f64, lambda_k: f64) -> CoreResult<f64> {
    if !p.is_finite() {
        return Err(CoreError::non_finite("estimate_diffusion_time::p"));
    }
    if !(0.0 < p && p < 1.0) {
        return Err(CoreError::invalid_input(format!(
            "diffusion parameter p must satisfy 0 < p < 1, got {p}"
        )));
    }
    if !lambda_k.is_finite() {
        return Err(CoreError::non_finite("estimate_diffusion_time::lambda_k"));
    }
    if lambda_k <= 0.0 {
        return Err(CoreError::invalid_input(format!(
            "cutoff eigenvalue lambda_k must be > 0, got {lambda_k}"
        )));
    }
    let t = -p.ln() / lambda_k;
    if !t.is_finite() {
        return Err(CoreError::non_finite("estimate_diffusion_time::t"));
    }
    Ok(t)
}

/// Computes effective-resistance spectral embedding $X_{\mathrm{res}} = D^{-1/2} U \Lambda^{-1/2}$
/// from the smallest nontrivial eigenpairs of $L_{\mathrm{sym}}$, filtering eigenvalues
/// $\lambda \le \mathrm{eig\_eps}$.
///
/// Returns `(coords_row_major, lambdas_kept)` where `coords_row_major` has shape
/// `(graph.num_nodes(), lambdas_kept.len())`.
///
/// Reference: Onoue, Y. (2026). "Graph Drawing Stress Model with Resistance Distances."
/// *IEEE Transactions on Visualization and Computer Graphics*, 32(6), 4710–4719.
pub fn compute_resistance_embedding<W: Scalar>(
    graph: &Graph<W>,
    dim: usize,
    tol: f64,
    max_iters: usize,
    seed: u64,
    eig_eps: f64,
) -> CoreResult<(Vec<f64>, Vec<f64>)> {
    if dim == 0 {
        return Err(CoreError::invalid_input("dim must be >= 1"));
    }
    if !eig_eps.is_finite() {
        return Err(CoreError::non_finite(
            "compute_resistance_embedding::eig_eps",
        ));
    }
    if eig_eps < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "eig_eps must be >= 0, got {eig_eps}"
        )));
    }

    let n = graph.num_nodes();
    if n <= 1 {
        return Ok((Vec::new(), Vec::new()));
    }

    let eig = smallest_sym_laplacian_eigenpairs(graph, dim, tol, max_iters, seed)?;
    let kept_modes: Vec<usize> = eig
        .lambdas
        .iter()
        .enumerate()
        .filter_map(|(m, &lam)| (lam > eig_eps).then_some(m))
        .collect();
    let k_kept = kept_modes.len();
    if k_kept == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let lambdas_kept: Vec<f64> = kept_modes.iter().map(|&m| eig.lambdas[m]).collect();
    let inv_sqrt_lam: Vec<f64> = lambdas_kept.iter().map(|&lam| lam.sqrt().recip()).collect();

    let mut coords = vec![0.0_f64; n * k_kept];
    for i in 0..n {
        let d_inv = eig.inv_sqrt_deg[i];
        let out_row = &mut coords[i * k_kept..(i + 1) * k_kept];
        for (col, &m) in kept_modes.iter().enumerate() {
            out_row[col] = d_inv * eig.vectors[i * eig.num_modes + m] * inv_sqrt_lam[col];
        }
    }
    Ok((coords, lambdas_kept))
}

/// Computes heat-diffusion spectral embedding $X_{\mathrm{diff}} = D^{-1/2} U \exp(-0.5 t \Lambda)$
/// from the smallest nontrivial eigenpairs of $L_{\mathrm{sym}}$ using an explicit diffusion time
/// $t \ge 0$.
///
/// Callers that want eigenvalue-scaled diffusion times may call [`estimate_diffusion_time`]
/// explicitly. Returns `(coords_row_major, lambdas)`.
pub fn compute_diffusion_embedding<W: Scalar>(
    graph: &Graph<W>,
    dim: usize,
    t: f64,
    tol: f64,
    max_iters: usize,
    seed: u64,
) -> CoreResult<(Vec<f64>, Vec<f64>)> {
    if dim == 0 {
        return Err(CoreError::invalid_input("dim must be >= 1"));
    }
    if !t.is_finite() {
        return Err(CoreError::non_finite("compute_diffusion_embedding::t"));
    }
    if t < 0.0 {
        return Err(CoreError::invalid_input(format!(
            "diffusion time t must be >= 0, got {t}"
        )));
    }

    let n = graph.num_nodes();
    if n <= 1 {
        return Ok((Vec::new(), Vec::new()));
    }

    let eig = smallest_sym_laplacian_eigenpairs(graph, dim, tol, max_iters, seed)?;
    let lambdas: Vec<f64> = eig.lambdas.iter().map(|&lam| lam.max(0.0)).collect();
    let weights: Vec<f64> = lambdas.iter().map(|&lam| (-0.5 * t * lam).exp()).collect();

    let k_modes = eig.num_modes;
    let mut coords = vec![0.0_f64; n * k_modes];
    for i in 0..n {
        let d_inv = eig.inv_sqrt_deg[i];
        let out_row = &mut coords[i * k_modes..(i + 1) * k_modes];
        for m in 0..k_modes {
            out_row[m] = d_inv * eig.vectors[i * k_modes + m] * weights[m];
        }
    }
    Ok((coords, lambdas))
}
