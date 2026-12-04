use egraph_core::{CoreError, DeterministicRng, Layout2d};

use super::*;

#[test]
fn test_quadtree_entropy_inverse_sq_exact_and_approx_f64_f32() {
    let mut rng = DeterministicRng::from_seed_u64(4242);
    let n = 48;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    // Include exact duplicate and near-coincident points alongside random scatter.
    xs.extend_from_slice(&[0.0, 0.0, 0.4e-6, -2.5]);
    ys.extend_from_slice(&[0.0, 0.0, 0.0, 1.7]);
    while xs.len() < n {
        xs.push(rng.next_f64() * 8.0 - 4.0);
        ys.push(rng.next_f64() * 8.0 - 4.0);
    }

    let eps = 0.05_f64;
    let layout = Layout2d::from_xy(xs.clone(), ys.clone()).unwrap();
    let mut tree = ArenaQuadtree2d::new();
    tree.build(&layout).unwrap();

    let mut exact_x = vec![0.0_f64; n];
    let mut exact_y = vec![0.0_f64; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = xs[i] - xs[j];
            let dy = ys[i] - ys[j];
            let mult = 1.0 / (eps + dx * dx + dy * dy);
            exact_x[i] += mult * dx;
            exact_y[i] += mult * dy;
        }
    }

    // theta = 0.0 must match O(N^2) oracle to machine precision.
    let mut bh_x = vec![0.0_f64; n];
    let mut bh_y = vec![0.0_f64; n];
    tree.compute_entropy_repulsion_inverse_sq(0.0, eps, &mut bh_x, &mut bh_y)
        .unwrap();
    let mut bh_flat = vec![0.0_f64; n * 2];
    tree.compute_entropy_repulsion_inverse_sq_flat(0.0, eps, &mut bh_flat)
        .unwrap();
    for i in 0..n {
        assert!((bh_x[i] - exact_x[i]).abs() < 1e-11);
        assert!((bh_y[i] - exact_y[i]).abs() < 1e-11);
        assert_eq!(bh_flat[i * 2], bh_x[i]);
        assert_eq!(bh_flat[i * 2 + 1], bh_y[i]);
    }

    // theta = 0.5 accuracy check.
    tree.compute_entropy_repulsion_inverse_sq(0.5, eps, &mut bh_x, &mut bh_y)
        .unwrap();
    let mut err_sq = 0.0;
    let mut ref_sq = 0.0;
    for i in 0..n {
        let ex = bh_x[i] - exact_x[i];
        let ey = bh_y[i] - exact_y[i];
        err_sq += ex * ex + ey * ey;
        ref_sq += exact_x[i] * exact_x[i] + exact_y[i] * exact_y[i];
    }
    let rel_l2 = (err_sq / ref_sq.max(1e-12)).sqrt();
    assert!(rel_l2 < 0.03, "quadtree theta=0.5 rel_l2={rel_l2}");

    // f32 parity
    let layout32 = Layout2d::from_xy(
        xs.iter().map(|&v| v as f32).collect(),
        ys.iter().map(|&v| v as f32).collect(),
    )
    .unwrap();
    let mut tree32 = ArenaQuadtree2d::<f32>::new();
    tree32.build(&layout32).unwrap();
    let mut f32_x = vec![0.0_f32; n];
    let mut f32_y = vec![0.0_f32; n];
    tree32
        .compute_entropy_repulsion_inverse_sq(0.0, eps as f32, &mut f32_x, &mut f32_y)
        .unwrap();
    for i in 0..n {
        assert!((f64::from(f32_x[i]) - exact_x[i]).abs() < 1e-4);
        assert!((f64::from(f32_y[i]) - exact_y[i]).abs() < 1e-4);
    }
}

#[test]
fn test_quadtree_entropy_inverse_sq_edge_cases_and_validation() {
    let mut tree = ArenaQuadtree2d::<f64>::new();
    tree.build(&Layout2d::<f64>::zeros(0)).unwrap();
    tree.compute_entropy_repulsion_inverse_sq(0.5, 0.05, &mut [], &mut [])
        .unwrap();
    tree.compute_entropy_repulsion_inverse_sq_flat(0.5, 0.05, &mut [])
        .unwrap();

    tree.build(&Layout2d::from_xy(vec![1.0], vec![2.0]).unwrap())
        .unwrap();
    let mut ox = vec![9.0];
    let mut oy = vec![9.0];
    tree.compute_entropy_repulsion_inverse_sq(0.5, 0.05, &mut ox, &mut oy)
        .unwrap();
    assert_eq!(ox, vec![0.0]);
    assert_eq!(oy, vec![0.0]);

    tree.build(&Layout2d::from_xy(vec![0.0, 1.0], vec![0.0, 1.0]).unwrap())
        .unwrap();
    let mut out2 = vec![0.0; 2];
    assert!(matches!(
        tree.compute_entropy_repulsion_inverse_sq(0.5, 0.0, &mut out2, &mut [0.0; 2]),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        tree.compute_entropy_repulsion_inverse_sq(-0.1, 0.05, &mut out2, &mut [0.0; 2]),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        tree.compute_entropy_repulsion_inverse_sq(0.5, 0.05, &mut out2[..1], &mut [0.0; 2]),
        Err(CoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        tree.eval_point_entropy_inverse_sq_raw(2, 0.0, 0.05),
        Err(CoreError::IndexOutOfBounds { .. })
    ));
}
