use egraph_core::Graph;

use super::tests_hyperbolic_jl::make_open_grid;
use super::*;

#[test]
fn test_t44_asymmetric_cv_zero_variance_on_leaves_and_kn_and_variance_reduction() {
    // 1. Complete graph K_10 via JL mode: exact R_e = 2/10 = 0.2 with zero variance across seeds.
    let mut k10_edges = Vec::new();
    for u in 0..10u32 {
        for v in (u + 1)..10u32 {
            k10_edges.push((u, v));
        }
    }
    let k10 = Graph::<()>::from_unweighted_edges(10, &k10_edges, false, false).unwrap();
    for seed in 1..=5u64 {
        let cfg = EffectiveResistanceConfig::new()
            .with_exact(Some(false))
            .with_jl_dim(8)
            .with_seed(seed);
        let er = compute_effective_resistances(&k10, &cfg).unwrap();
        for &r in &er.effective_resistances {
            assert!((r - 0.2).abs() < 1e-11, "K10 seed={seed} got r={r}");
        }
    }

    // 2. Weighted star K_{1, 10} (all leaf edges): exact R_e = l_e = 1/w_e with zero variance.
    let star_edges: Vec<(u32, u32)> = (1..=10u32).map(|v| (0, v)).collect();
    let star_lens: Vec<f64> = (1..=10).map(|v| 0.5 * (v as f64)).collect();
    let star = Graph::from_edges(11, &star_edges, Some(&star_lens), false, false).unwrap();
    for seed in 1..=5u64 {
        let cfg = EffectiveResistanceConfig::new()
            .with_exact(Some(false))
            .with_weights_are_lengths(true)
            .with_jl_dim(8)
            .with_seed(seed);
        let er = compute_effective_resistances(&star, &cfg).unwrap();
        for (e, &r) in er.effective_resistances.iter().enumerate() {
            assert!(
                (r - er.edge_lengths[e]).abs() < 1e-11,
                "leaf edge {e} seed={seed}: got {r} vs {}",
                er.edge_lengths[e]
            );
        }
    }

    // 3. 5x5 grid: asymmetric CV is unbiased against exact L^+ and beats symmetric D^-1 CV variance.
    let g5 = make_open_grid(5, 5, false);
    let exact = compute_effective_resistances(
        &g5,
        &EffectiveResistanceConfig::new().with_exact(Some(true)),
    )
    .unwrap();
    let n_trials = 40usize;
    let mut sum_asym = vec![0.0_f64; exact.num_edges];
    let mut sq_err_asym = 0.0_f64;
    let mut sq_err_sym = 0.0_f64;

    let l_mat = super::graph_ops::build_combinatorial_laplacian_from_edges(
        exact.num_nodes,
        &exact.edge_u,
        &exact.edge_v,
        &exact.conductances,
    )
    .unwrap();
    let solver = crate::AmgPcgSolver::with_near_nullspace(
        &l_mat,
        None,
        EffectiveResistanceConfig::default().amg_config,
    )
    .unwrap();
    let mut ws = solver.new_workspace();

    for seed in 1..=(n_trials as u64) {
        let jl_cfg = EffectiveResistanceConfig::new()
            .with_exact(Some(false))
            .with_jl_dim(16)
            .with_seed(seed);
        let er_asym = compute_effective_resistances(&g5, &jl_cfg).unwrap();
        for (e, &r) in er_asym.effective_resistances.iter().enumerate() {
            sum_asym[e] += r;
            let err = r - exact.effective_resistances[e];
            sq_err_asym += err * err;
        }

        // Compute legacy symmetric Jacobi CV on the exact same JL RHS and AMG solve for paired check.
        let jl_k = 16usize;
        let (diag, b_rhs) = super::operator_eval::build_jl_rhs(
            exact.num_nodes,
            &exact.edge_u,
            &exact.edge_v,
            &exact.conductances,
            jl_k,
            seed,
        )
        .unwrap();
        let mut z = vec![0.0_f64; b_rhs.len()];
        solver.solve_batch(&b_rhs, &mut z, jl_k, &mut ws).unwrap();
        for (i, (&d, z_row)) in diag.iter().zip(z.chunks_exact_mut(jl_k)).enumerate() {
            let inv_d = 1.0 / d;
            let b_row = &b_rhs[i * jl_k..(i + 1) * jl_k];
            for c in 0..jl_k {
                z_row[c] -= b_row[c] * inv_d;
            }
        }
        for e in 0..exact.num_edges {
            let u = exact.edge_u[e] as usize;
            let v = exact.edge_v[e] as usize;
            let r_det_sym = (1.0 / diag[u] + 1.0 / diag[v]
                - 2.0 * exact.conductances[e] / (diag[u] * diag[v]))
                .max(0.0);
            let r_res_sym: f64 = (0..jl_k)
                .map(|c| {
                    let diff = z[u * jl_k + c] - z[v * jl_k + c];
                    diff * diff
                })
                .sum();
            let err = (r_det_sym + r_res_sym) - exact.effective_resistances[e];
            sq_err_sym += err * err;
        }
    }
    let var_ratio = sq_err_sym / sq_err_asym;
    assert!(
        var_ratio > 1.5,
        "expected asymmetric CV variance reduction > 1.5x on 5x5 grid, got {var_ratio:.2}x"
    );
    let mean_rel_bias: f64 = (0..exact.num_edges)
        .map(|e| (sum_asym[e] / (n_trials as f64) - exact.effective_resistances[e]).abs())
        .sum::<f64>()
        / (exact.num_edges as f64);
    assert!(
        mean_rel_bias < 0.05,
        "unbiasedness check failed: {mean_rel_bias}"
    );
}
