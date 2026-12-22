use egraph_core::{Graph, Layout2d, LayoutGenerator, LayoutNd};

use super::*;

fn axis_var(vals: &[f64]) -> f64 {
    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
    vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (vals.len() as f64)
}

#[test]
fn test_t64_cycle_k4_spectrum_3pivot_vbend_and_u_arch_vs_pivot_mds() {
    let n_c = 64usize;
    let c_edges: Vec<(u32, u32)> = (0..n_c)
        .map(|i| (i as u32, ((i + 1) % n_c) as u32))
        .collect();
    let cycle = Graph::<()>::from_unweighted_edges(n_c, &c_edges, false, false).unwrap();
    let all_pivs_c: Vec<u32> = (0..n_c as u32).collect();
    let c_lay: LayoutNd<f64> = Hde::new(&cycle)
        .with_pivots(&all_pivs_c)
        .with_output_dims(10)
        .with_tol(1e-12)
        .with_max_sweeps(200)
        .with_normalize(false)
        .generate()
        .unwrap();
    let vars: Vec<f64> = (0..10)
        .map(|d| {
            axis_var(
                &(0..n_c)
                    .map(|i| c_lay.coords()[i * 10 + d])
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let total_var: f64 = vars.iter().sum();
    let top2_share = (vars[0] + vars[1]) / total_var;
    let expected_share = 96.0 / std::f64::consts::PI.powi(4);
    assert!(
        (top2_share - expected_share).abs() < 2e-3,
        "top2={top2_share}"
    );
    assert!((vars[2] / vars[0] - 1.0 / 81.0).abs() < 1e-3);

    // 3-pivot V-bend on path vs PivotMds rank-1 line.
    let n_p = 81usize;
    let p_edges: Vec<(u32, u32)> = (0..n_p - 1).map(|i| (i as u32, (i + 1) as u32)).collect();
    let path = Graph::<()>::from_unweighted_edges(n_p, &p_edges, false, false).unwrap();
    let piv3 = [0u32, 40, 80];
    let hde_v: Layout2d<f64> = Hde::new(&path)
        .with_pivots(&piv3)
        .with_tol(1e-12)
        .with_normalize(false)
        .generate()
        .unwrap();
    let ratio_v = axis_var(hde_v.y()) / axis_var(hde_v.x());
    assert!((ratio_v - 0.125).abs() < 5e-3, "3-pivot ratio={ratio_v}");
    let pmds_v: Layout2d<f64> = PivotMds::new(&path)
        .with_pivots(&piv3)
        .with_target_std(None)
        .generate()
        .unwrap();
    assert!(axis_var(pmds_v.y()) < 1e-20);

    // All-pivot continuous Euler-Bernoulli U-arch 44.11% aspect ratio vs PivotMds rank-1.
    let all_pivs_p: Vec<u32> = (0..n_p as u32).collect();
    let hde_u: Layout2d<f64> = Hde::new(&path)
        .with_pivots(&all_pivs_p)
        .with_tol(1e-12)
        .with_max_sweeps(200)
        .with_normalize(false)
        .generate()
        .unwrap();
    let sigma_ratio = (axis_var(hde_u.y()) / axis_var(hde_u.x())).sqrt();
    assert!(
        (sigma_ratio - 0.44113344).abs() < 5e-3,
        "U-arch ratio={sigma_ratio}"
    );
    let pmds_u: Layout2d<f64> = PivotMds::new(&path)
        .with_pivots(&all_pivs_p)
        .with_target_std(None)
        .generate()
        .unwrap();
    assert!(axis_var(pmds_u.y()) < 1e-20);
}
