use super::virial_jump_dispersion::{eval_two_point_vq, find_closest_tau};
use super::*;

#[test]
fn t39_gibbs_variance_ode_two_point_dispersion_and_bridge_breaking_law() {
    // 1) Exact T39.1 Gibbs-variance ODE on bimodal pair distances (negative elasticity).
    let pairs = [(0.05_f64, 100.0_f64), (5.0_f64, 4000.0_f64)];
    let vq_gamma = |s: f64, gamma: f64| -> (f64, f64, f64) {
        let s2 = s * s;
        let (mut z, mut ey, mut ey2) = (0.0, 0.0, 0.0);
        for &(r, count) in &pairs {
            let y = 1.0 / (1.0 + s2 * r * r);
            let w = count * y.powf(gamma);
            z += w;
            ey += w * y;
            ey2 += w * y * y;
        }
        ey /= z;
        ey2 /= z;
        let var_y = ey2 - ey * ey;
        let vq = gamma * (1.0 - ey);
        let ode = (1.0 / gamma) * vq * (gamma - vq) - gamma * (1.0 + gamma) * var_y;
        (vq, ode, var_y)
    };
    let eps = 1e-6_f64;
    for gamma in [0.5_f64, 1.0, 2.0, 3.0] {
        let (_, ode, _) = vq_gamma(1.0, gamma);
        let (vp, _, _) = vq_gamma((0.5 * eps).exp(), gamma);
        let (vm, _, _) = vq_gamma((-0.5 * eps).exp(), gamma);
        let fd = (vp - vm) / (2.0 * eps);
        assert!(
            (fd - ode).abs() < 1e-7,
            "gamma={gamma}: fd={fd} vs ode={ode}"
        );
        assert!(
            ode < 0.0,
            "expected negative virial elasticity at gamma={gamma}"
        );
    }

    // 2) Two-point dispersion model captures bimodal negative virial elasticity while EulerPade fails.
    let vq_at_1 = vq_gamma(1.0, 1.0).0;
    let r2_in = 0.05 * 0.05;
    let r2_out = 25.0;
    let f1 = 100.0 / 4100.0;
    let f2 = 4000.0 / 4100.0;
    let tau = find_closest_tau(f1, r2_in, f2, r2_out, vq_at_1);
    assert!((tau - 1.0).abs() < 1e-4, "expected tau ~ 1.0, got {tau}");
    let vq2_s2 = eval_two_point_vq(4.0, f1, tau * r2_in, f2, tau * r2_out);
    let kappa_q = vq_at_1 / (1.0 - vq_at_1);
    let vq_pade_s2 = 1.0 - 1.0 / (1.0 + kappa_q * 4.0);
    assert!(
        vq2_s2 < vq_at_1,
        "2-point dispersion captures VQ(2) < VQ(1)"
    );
    assert!(vq_pade_s2 > vq_at_1, "EulerPade monotonically overshoots");

    // 3) T39.2 bridge subtree equilibrium distance scales ~sqrt(k * H) for gamma=1.
    let r_leaf = bridge_subtree_breaking_distance(1.0, 1000.0, 1e6, 1.0, 1.0 / 2000.0, 1.0);
    let r_clique = bridge_subtree_breaking_distance(10.0, 1000.0, 1e6, 1.0, 1.0 / 18181.8, 1.0);
    assert!(r_clique > r_leaf * 8.0);
}
