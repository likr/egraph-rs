use egraph_core::Graph;

use super::{
    CoseForceParams, CoseScratch, accumulate_cose_forces, apply_owner_gravity,
    compute_and_propagate_displacements,
};
use crate::compound::{CompoundHierarchy, CompoundRect};
use crate::cose::config::CoseRepulsionBackend;

#[test]
fn cose_minkowski_force_field_has_zero_closed_loop_work() {
    let g = Graph::<()>::from_unweighted_edges(2, &[(0, 1)], false, false).unwrap();
    let h = CompoundHierarchy::flat(&g);
    let params = CoseForceParams {
        ideal_edge_length: 50.0,
        edge_elasticity: 100.0,
        repulsion_strength: 4500.0,
        repulsion_range: 120.0,
        gravity_strength: 0.0,
        compound_gravity_strength: 0.0,
    };
    let mut scratch = CoseScratch::new(2);

    // Closed rectangular loop crossing diagonal y/x = hy/hx and repulsion cutoff R_rep.
    let waypoints = [
        (40.0_f64, 15.0_f64),
        (150.0, 15.0),
        (150.0, 110.0),
        (40.0, 110.0),
        (40.0, 15.0),
    ];
    let mut work = 0.0_f64;
    let steps_per_seg = 4000usize;
    for seg in waypoints.windows(2) {
        let (x0, y0) = seg[0];
        let (x1, y1) = seg[1];
        let dsx = (x1 - x0) / (steps_per_seg as f64);
        let dsy = (y1 - y0) / (steps_per_seg as f64);
        for s in 0..steps_per_seg {
            let t = ((s as f64) + 0.5) / (steps_per_seg as f64);
            let x = x0 + t * (x1 - x0);
            let y = y0 + t * (y1 - y0);
            let rects = [
                CompoundRect::new(0.0_f64, 0.0, 30.0, 10.0),
                CompoundRect::new(x, y, 20.0, 12.0),
            ];
            accumulate_cose_forces(
                &[(0, 1)],
                &[50.0],
                &h,
                &rects,
                None,
                &params,
                CoseRepulsionBackend::Exact,
                false,
                &mut scratch,
            );
            work += scratch.fx[1] * dsx + scratch.fy[1] * dsy;
        }
    }
    assert!(
        work.abs() < 1e-3,
        "expected zero curl / closed-loop work, got {work}"
    );
}

#[test]
fn cose_linear_centroid_gravity_preserves_newton_third_law_with_outlier() {
    let mut rects = vec![CompoundRect::new(0.0_f64, 0.0, 10.0, 10.0); 5];
    rects[4] = CompoundRect::new(10_000.0_f64, -5_000.0, 10.0, 10.0);
    let children = [0u32, 1, 2, 3, 4];
    let mut fx = vec![0.0_f64; 5];
    let mut fy = vec![0.0_f64; 5];
    apply_owner_gravity(&children, &rects, None, 0.4, 50.0, &mut fx, &mut fy);
    let sum_fx: f64 = fx.iter().sum();
    let sum_fy: f64 = fy.iter().sum();
    assert!(sum_fx.abs() < 1e-11, "sum_fx={sum_fx}");
    assert!(sum_fy.abs() < 1e-11, "sum_fy={sum_fy}");
}

#[test]
fn cose_post_propagation_clamp_enforces_limit_across_nested_depth() {
    // Depth-3 chain: 0 -> 1 -> 2 -> 3 (leaf 3).
    let g = Graph::<()>::from_unweighted_edges(4, &[], false, false).unwrap();
    let parents = [None, Some(0), Some(1), Some(2)];
    let flags = [true, true, true, false];
    let h = CompoundHierarchy::with_compound_flags(&g, &parents, &flags).unwrap();
    let mut scratch = CoseScratch::new(4);
    for i in 0..4 {
        scratch.fx[i] = 1000.0;
        scratch.fy[i] = 0.0;
    }
    let max_disp = compute_and_propagate_displacements(&h, None, 50.0, 100.0, 20.0, &mut scratch);
    let limit = 20.0_f64;
    assert!(max_disp <= limit + 1e-12, "max_disp={max_disp} > {limit}");
    for i in 0..4 {
        let d = scratch.disp_x[i].hypot(scratch.disp_y[i]);
        assert!(d <= limit + 1e-12, "node {i} disp={d} > {limit}");
    }
}
