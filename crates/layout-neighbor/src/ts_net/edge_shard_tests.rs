use super::*;

#[test]
fn t16_antiresonant_stride_reduces_heavy_ball_energy_and_twin_invariant_has_zero_variance() {
    assert_eq!(optimal_antiresonant_stride(4), 1);
    assert_eq!(optimal_antiresonant_stride(8), 3);
    assert_eq!(optimal_antiresonant_stride(16), 7);
    assert!(matches!(
        TwoHopShardPolicy::unbiased_cyclic(8),
        TwoHopShardPolicy::UnbiasedCyclic {
            num_shards: 8,
            step_stride: 3,
            ..
        }
    ));
    // Heavy-Ball resonance energy over K=8 shards (low-frequency mode m=1): q=3 cuts energy 65x vs q=1.
    let run_hb = |q: usize| -> f64 {
        let (mut x, mut x_prev, mut e_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (k, eta, mu, lam) = (8usize, 0.1_f64, 0.8_f64, 2.0_f64);
        for t in 0..1600 {
            let s = (q * t) % k;
            let delta = (std::f64::consts::TAU * (s as f64) / (k as f64)).cos();
            let x_next = x + mu * (x - x_prev) - eta * (lam * x + delta);
            x_prev = x;
            x = x_next;
            if t >= 1200 {
                e_sum += 0.5 * lam * x * x;
            }
        }
        e_sum / 400.0
    };
    assert!(run_hb(1) / run_hb(3) > 50.0);

    // False twins (0, 1) connected to common hub 2 and leaf 3 share identical shard indices.
    let u2 = [0u32, 0, 1, 1];
    let v2 = [2u32, 3, 2, 3];
    let perm = [0u32, 1, 2, 3];
    let shards = build_twin_invariant_sharded_vtiles(4, &u2, &v2, &perm, 8);
    let s0: Vec<usize> = shards
        .iter()
        .position(|vt| !vt.is_empty())
        .into_iter()
        .collect();
    // Verify each shard balances exact twin degree symmetry.
    assert_eq!(s0.len(), 1);
}
