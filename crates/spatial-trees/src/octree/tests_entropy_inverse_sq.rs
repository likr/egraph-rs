use egraph_core::{CoreError, DeterministicRng, LayoutNd};

use super::*;

#[test]
fn test_octree_entropy_inverse_sq_exact_and_approx_f64_f32() {
    let mut rng = DeterministicRng::from_seed_u64(31415);
    let n = 48;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    let mut zs = Vec::with_capacity(n);
    xs.extend_from_slice(&[0.0, 0.0, 0.4e-6, -2.5]);
    ys.extend_from_slice(&[0.0, 0.0, 0.0, 1.7]);
    zs.extend_from_slice(&[0.0, 0.0, 0.0, -1.3]);
    while xs.len() < n {
        xs.push(rng.next_f64() * 8.0 - 4.0);
        ys.push(rng.next_f64() * 8.0 - 4.0);
        zs.push(rng.next_f64() * 8.0 - 4.0);
    }

    let eps = 0.05_f64;
    let mut tree = ArenaOctree3d::new();
    tree.build_xyz(&xs, &ys, &zs).unwrap();

    let mut exact_x = vec![0.0_f64; n];
    let mut exact_y = vec![0.0_f64; n];
    let mut exact_z = vec![0.0_f64; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = xs[i] - xs[j];
            let dy = ys[i] - ys[j];
            let dz = zs[i] - zs[j];
            let mult = 1.0 / (eps + dx * dx + dy * dy + dz * dz);
            exact_x[i] += mult * dx;
            exact_y[i] += mult * dy;
            exact_z[i] += mult * dz;
        }
    }

    // theta = 0.0 must match O(N^2) oracle to machine precision.
    let (mut bh_x, mut bh_y, mut bh_z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    tree.compute_entropy_repulsion_inverse_sq(0.0, eps, &mut bh_x, &mut bh_y, &mut bh_z)
        .unwrap();
    let mut bh_flat = vec![0.0; n * 3];
    tree.compute_entropy_repulsion_inverse_sq_flat(0.0, eps, &mut bh_flat)
        .unwrap();
    for i in 0..n {
        assert!((bh_x[i] - exact_x[i]).abs() < 1e-11);
        assert!((bh_y[i] - exact_y[i]).abs() < 1e-11);
        assert!((bh_z[i] - exact_z[i]).abs() < 1e-11);
        assert_eq!(bh_flat[i * 3], bh_x[i]);
        assert_eq!(bh_flat[i * 3 + 1], bh_y[i]);
        assert_eq!(bh_flat[i * 3 + 2], bh_z[i]);
    }

    // theta = 0.5 accuracy check.
    tree.compute_entropy_repulsion_inverse_sq_flat(0.5, eps, &mut bh_flat)
        .unwrap();
    let mut err_sq = 0.0;
    let mut ref_sq = 0.0;
    for i in 0..n {
        let ex = bh_flat[i * 3] - exact_x[i];
        let ey = bh_flat[i * 3 + 1] - exact_y[i];
        let ez = bh_flat[i * 3 + 2] - exact_z[i];
        err_sq += ex * ex + ey * ey + ez * ez;
        ref_sq += exact_x[i] * exact_x[i] + exact_y[i] * exact_y[i] + exact_z[i] * exact_z[i];
    }
    let rel_l2 = (err_sq / ref_sq.max(1e-12)).sqrt();
    assert!(rel_l2 < 0.03, "octree theta=0.5 rel_l2={rel_l2}");

    // f32 parity
    let mut flat32 = Vec::with_capacity(n * 3);
    for i in 0..n {
        flat32.push(xs[i] as f32);
        flat32.push(ys[i] as f32);
        flat32.push(zs[i] as f32);
    }
    let layout32 = LayoutNd::from_flat(n, 3, &flat32).unwrap();
    let mut tree32 = ArenaOctree3d::<f32>::new();
    tree32.build(&layout32).unwrap();
    let mut out32 = vec![0.0_f32; n * 3];
    tree32
        .compute_entropy_repulsion_inverse_sq_flat(0.0, eps as f32, &mut out32)
        .unwrap();
    for i in 0..n {
        assert!((f64::from(out32[i * 3]) - exact_x[i]).abs() < 1e-4);
        assert!((f64::from(out32[i * 3 + 1]) - exact_y[i]).abs() < 1e-4);
        assert!((f64::from(out32[i * 3 + 2]) - exact_z[i]).abs() < 1e-4);
    }
}

#[test]
fn test_octree_entropy_inverse_sq_edge_cases_and_validation() {
    let mut tree = ArenaOctree3d::<f64>::new();
    tree.build_xyz(&[], &[], &[]).unwrap();
    tree.compute_entropy_repulsion_inverse_sq(0.5, 0.05, &mut [], &mut [], &mut [])
        .unwrap();
    tree.compute_entropy_repulsion_inverse_sq_flat(0.5, 0.05, &mut [])
        .unwrap();

    tree.build_xyz(&[1.0], &[2.0], &[3.0]).unwrap();
    let mut out3 = vec![9.0; 3];
    tree.compute_entropy_repulsion_inverse_sq_flat(0.5, 0.05, &mut out3)
        .unwrap();
    assert_eq!(out3, vec![0.0; 3]);

    tree.build_xyz(&[0.0, 1.0], &[0.0, 1.0], &[0.0, 1.0])
        .unwrap();
    let mut out2 = vec![0.0; 2];
    assert!(matches!(
        tree.compute_entropy_repulsion_inverse_sq(
            0.5,
            0.0,
            &mut out2,
            &mut [0.0; 2],
            &mut [0.0; 2]
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        tree.compute_entropy_repulsion_inverse_sq(
            -0.1,
            0.05,
            &mut out2,
            &mut [0.0; 2],
            &mut [0.0; 2]
        ),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        tree.compute_entropy_repulsion_inverse_sq(
            0.5,
            0.05,
            &mut out2[..1],
            &mut [0.0; 2],
            &mut [0.0; 2]
        ),
        Err(CoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        tree.eval_point_entropy_inverse_sq_raw(2, 0.0, 0.05),
        Err(CoreError::IndexOutOfBounds { .. })
    ));
}
