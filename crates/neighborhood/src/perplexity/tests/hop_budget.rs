use std::collections::HashSet;

use egraph_core::{CoreError, Graph};

use super::super::*;
use crate::knn::{Sparse12HopPairs, TwoHopSamplingMode};

#[test]
fn test_hop2_budget_capped_vs_pure_and_mass_conservation() {
    let n = 12usize;
    let mut edges: Vec<(u32, u32)> = (1..=10).map(|v| (0, v)).collect();
    edges.extend([(1, 2), (2, 3), (3, 4), (10, 11)]);
    let g = Graph::<()>::from_unweighted_edges(n, &edges, false, true).unwrap();

    for &beta in &[0.0, 0.35] {
        for &alpha in &[0.0, 0.3, 0.5, 0.75] {
            for &budget in &[Hop2Budget::Capped { alpha }, Hop2Budget::Pure { alpha }] {
                let aff = RowNormalized12HopAffinities::from_graph_with_hop_budget(
                    &g,
                    0.5,
                    None,
                    beta,
                    TwoHopSamplingMode::TwoStepRandomWalk,
                    None,
                    None,
                    budget,
                    42,
                )
                .unwrap();
                let probs = aff.to_sparse_probabilities().unwrap();

                let total_mass: f64 = probs.values().iter().sum();
                assert!(
                    (total_mass - 1.0).abs() < 1e-12,
                    "beta={beta} budget={budget:?} total_mass={total_mass}"
                );

                let r1 = aff.row_scale();
                let r2 = aff.row_scale_2hop();
                let deg = aff.deg_scale();
                let mut u1_set = HashSet::new();
                for (&u, &v) in aff.u1().iter().zip(aff.v1().iter()) {
                    u1_set.insert((u, v));
                    u1_set.insert((v, u));
                }
                for u in 0..n {
                    let mut m1_out = 0.0_f64;
                    let mut m2_out = 0.0_f64;
                    let su = if deg.is_empty() { 1.0 } else { deg[u] };
                    let (cols, vals) = probs.row(u);
                    for (&v, &p_uv) in cols.iter().zip(vals.iter()) {
                        let vi = v as usize;
                        let sv = if deg.is_empty() { 1.0 } else { deg[vi] };
                        if u1_set.contains(&(u as u32, v)) {
                            let expected = su * sv * (r1[u] + r1[vi]);
                            assert!((p_uv - expected).abs() < 1e-13);
                            m1_out += su * sv * r1[u];
                        } else {
                            let expected = su * sv * (r2[u] + r2[vi]);
                            assert!((p_uv - expected).abs() < 1e-13);
                            m2_out += su * sv * r2[u];
                        }
                    }
                    let frac2 = m2_out / (m1_out + m2_out);
                    match budget {
                        Hop2Budget::Capped { alpha } => {
                            assert!(
                                frac2 <= alpha + 1e-12,
                                "capped frac2={frac2} > alpha={alpha} at u={u}"
                            );
                        }
                        Hop2Budget::Pure { alpha } => {
                            if m1_out > 0.0 && m2_out > 0.0 {
                                assert!(
                                    (frac2 - alpha).abs() < 1e-12,
                                    "pure frac2={frac2} != alpha={alpha} at u={u}"
                                );
                            }
                        }
                        Hop2Budget::Uncapped | Hop2Budget::KlBarycenter { .. } => unreachable!(),
                    }
                }
            }
        }
    }
}

#[test]
fn test_hop2_budget_edge_cases_w2_zero_and_2hop_only_nodes() {
    let sp = Sparse12HopPairs::from_pairs(vec![0], vec![1], vec![0, 1], vec![2, 2]).unwrap();
    let base = RowNormalized12HopAffinities::build(4, sp, 0.5, 0.0).unwrap();

    let mut r1 = vec![0.0; 4];
    let mut r2 = vec![0.0; 4];
    for &budget in &[
        Hop2Budget::Uncapped,
        Hop2Budget::Capped { alpha: 0.0 },
        Hop2Budget::Capped { alpha: 0.4 },
        Hop2Budget::Pure { alpha: 0.0 },
        Hop2Budget::Pure { alpha: 0.4 },
    ] {
        base.compute_stage_row_scales(0.0, budget, false, &mut r1, &mut r2)
            .unwrap();
        assert_eq!(r2, vec![0.0, 0.0, 0.0, 0.0]);
        assert!((r1[0] - 1.0 / 8.0).abs() < 1e-14);
        assert!((r1[1] - 1.0 / 8.0).abs() < 1e-14);
        assert_eq!(r1[2], 0.0);
        assert_eq!(r1[3], 0.0);
    }

    for &alpha in &[0.0, 0.3] {
        for &budget in &[Hop2Budget::Capped { alpha }, Hop2Budget::Pure { alpha }] {
            let aff = base.clone().with_hop2_budget(budget).unwrap();
            let r1 = aff.row_scale();
            let r2 = aff.row_scale_2hop();
            assert_eq!(r1[2], 0.0);
            assert!((r2[2] - 1.0 / 16.0).abs() < 1e-14);
            assert_eq!(r1[3], 0.0);
            assert_eq!(r2[3], 0.0);

            let probs = aff.to_sparse_probabilities().unwrap();
            let total: f64 = probs.values().iter().sum();
            assert!((total - 0.75).abs() < 1e-12);
        }
    }

    for bad in [-0.01, 1.0, 1.5, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            base.clone()
                .with_hop2_budget(Hop2Budget::Capped { alpha: bad }),
            Err(CoreError::InvalidInput(_)) | Err(CoreError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            base.clone()
                .with_hop2_budget(Hop2Budget::Pure { alpha: bad }),
            Err(CoreError::InvalidInput(_)) | Err(CoreError::NonFiniteValue { .. })
        ));
    }
    assert!(matches!(
        base.compute_stage_row_scales(
            0.5,
            Hop2Budget::Capped { alpha: 0.3 },
            false,
            &mut r1[..3],
            &mut r2
        ),
        Err(CoreError::DimensionMismatch { .. })
    ));
}

#[test]
fn test_scored_12hop_123hop_and_chebyshev_reweighting() {
    // 4x4 grid graph with an extra chord so 2-hop shared neighbors and 3-hop paths are nontrivial.
    let mut edges = Vec::new();
    for r in 0..4usize {
        for c in 0..4usize {
            let u = (r * 4 + c) as u32;
            if c + 1 < 4 {
                edges.push((u, u + 1));
            }
            if r + 1 < 4 {
                edges.push((u, u + 4));
            }
        }
    }
    edges.push((0, 5));
    let g = Graph::<()>::from_unweighted_edges(16, &edges, false, true).unwrap();

    // 1) Scored 1+2-hop matches factorized when using default UnnormalizedLogDegree + Uniform.
    let factor_cfg = RowNormalized12HopConfig::new()
        .with_w2(0.4)
        .with_hop2_budget(Hop2Budget::Capped { alpha: 0.35 });
    let p_scored = build_row_normalized_12hop_probabilities(&g, &factor_cfg).unwrap();
    let p_fact = RowNormalized12HopAffinities::from_graph_with_config(&g, &factor_cfg)
        .unwrap()
        .to_sparse_probabilities()
        .unwrap();
    assert_eq!(p_scored.indptr(), p_fact.indptr());
    assert_eq!(p_scored.indices(), p_fact.indices());
    for (&a, &b) in p_scored.values().iter().zip(p_fact.values().iter()) {
        assert!((a - b).abs() < 1e-13);
    }

    // 2) Adamic-Adar + EndpointSymNorm fails fast on factorized, succeeds on CSR builder.
    let aa_cfg = RowNormalized12HopConfig::new()
        .with_w2(0.35)
        .with_onehop_weighting(OneHopWeightingMode::EndpointSymNorm { exp: 0.5 })
        .with_twohop_scoring(TwoHopScoringMode::AdamicAdar)
        .with_use_2hop_path_scores(true)
        .with_hop2_budget(Hop2Budget::Pure { alpha: 0.3 });
    assert!(matches!(
        RowNormalized12HopAffinities::from_graph_with_config(&g, &aa_cfg),
        Err(CoreError::InvalidInput(_))
    ));
    let p_aa = build_row_normalized_12hop_probabilities(&g, &aa_cfg).unwrap();
    let aa_mass: f64 = p_aa.values().iter().sum();
    assert!((aa_mass - 1.0).abs() < 1e-12);

    // 3) Jaccard scoring + deg_decay preserves mass == 1.0.
    let jac_cfg = RowNormalized12HopConfig::new()
        .with_w2(0.3)
        .with_twohop_scoring(TwoHopScoringMode::Jaccard)
        .with_use_2hop_path_scores(true)
        .with_deg_decay(0.25);
    let p_jac = build_row_normalized_12hop_probabilities(&g, &jac_cfg).unwrap();
    assert!((p_jac.values().iter().sum::<f64>() - 1.0).abs() < 1e-12);

    // 4) Bounded 1+2+3-hop row-normalized probabilities conserve mass == 1.0 and add 3-hop edges.
    let cfg_123 = RowNormalized123HopConfig::new()
        .with_w2(0.3)
        .with_w3(0.1)
        .with_max_3hop_per_node(8);
    let p_123 = graph_123hop_row_normalized_probabilities(&g, &cfg_123).unwrap();
    assert!((p_123.values().iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(p_123.nnz() > p_fact.nnz());

    // 5) Chebyshev DoG reweighting with reweight_beta > 0 preserves symmetry, positivity, and mass == 1.0.
    let dog_cfg = ChebyshevDogReweightConfig::new()
        .with_reweight_beta(0.3)
        .with_t_short(0.4)
        .with_t_long(3.5)
        .with_degree(16)
        .with_num_probes(16);
    let p_dog = apply_chebyshev_dog_reweighting(&g, &p_fact, &dog_cfg).unwrap();
    assert_eq!(p_dog.indptr(), p_fact.indptr());
    assert_eq!(p_dog.indices(), p_fact.indices());
    assert!((p_dog.values().iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(
        p_dog
            .values()
            .iter()
            .zip(p_fact.values().iter())
            .any(|(&a, &b)| (a - b).abs() > 1e-6)
    );
}

#[test]
fn test_kl_barycenter_validation_exactness_and_parity() {
    // Strict open-interval (0.0, 1.0) fail-fast validation.
    for bad in [
        0.0,
        -0.01,
        1.0,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert!(matches!(
            Hop2Budget::KlBarycenter { alpha_max: bad }.validate(),
            Err(CoreError::InvalidInput(_)) | Err(CoreError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            Hop2Budget::kl_barycenter_for_symmetric_target(bad),
            Err(CoreError::InvalidInput(_)) | Err(CoreError::NonFiniteValue { .. })
        ));
    }

    // Inverse symmetric star-limit mapping.
    for &(alpha_sym, expected_max) in &[(0.50_f64, 1.0 / 3.0), (0.60, 3.0 / 7.0), (0.75, 0.60)] {
        let b = Hop2Budget::kl_barycenter_for_symmetric_target(alpha_sym).unwrap();
        assert!((b.alpha().unwrap() - expected_max).abs() < 1e-15);
        assert!(b.requests_positive_2hop());
        assert_eq!(b.to_bits_key().0, 3);
    }

    // Exact harmonic-odds identity, leaf/hub limits, mass conservation, and scored parity.
    let n = 14usize;
    let mut edges: Vec<(u32, u32)> = (1..=12).map(|v| (0, v)).collect();
    edges.extend([(1, 2), (2, 3), (3, 4), (12, 13)]);
    let g = Graph::<()>::from_unweighted_edges(n, &edges, false, true).unwrap();
    let w2 = 0.5;
    for &alpha_max in &[1e-12_f64, 0.3, 0.6, 0.75, 1.0 - 1e-12] {
        let budget = Hop2Budget::KlBarycenter { alpha_max };
        let cfg = RowNormalized12HopConfig::new()
            .with_w2(w2)
            .with_max_2hop_per_node(None)
            .with_hop2_budget(budget);
        let aff = RowNormalized12HopAffinities::from_graph_with_config(&g, &cfg).unwrap();
        let p_fact = aff.to_sparse_probabilities().unwrap();
        let p_scored = build_row_normalized_12hop_probabilities(&g, &cfg).unwrap();
        assert_eq!(p_fact.indptr(), p_scored.indptr());
        assert_eq!(p_fact.indices(), p_scored.indices());
        for (&a, &b) in p_fact.values().iter().zip(p_scored.values().iter()) {
            assert!((a - b).abs() < 1e-13);
        }
        assert!((p_fact.values().iter().sum::<f64>() - 1.0).abs() < 1e-12);

        let r1 = aff.row_scale();
        let r2 = aff.row_scale_2hop();
        for u in 0..n {
            assert!(r1[u].is_finite() && r2[u].is_finite());
            if r1[u] > 0.0 && r2[u] > 0.0 {
                let s1u = aff.s1[u];
                let s2u = aff.s2_fine[u];
                let expected_w2 = 1.0 / (1.0 / w2 + ((1.0 - alpha_max) / alpha_max) * (s2u / s1u));
                let actual_w2 = r2[u] / r1[u];
                assert!(
                    (actual_w2 - expected_w2).abs() <= 1e-12 * expected_w2.max(1.0),
                    "alpha_max={alpha_max} u={u}: actual_w2={actual_w2} expected_w2={expected_w2}"
                );
                let alpha_u = (s2u * r2[u]) / (s1u * r1[u] + s2u * r2[u]);
                assert!(alpha_u > 0.0 && alpha_u <= alpha_max + 1e-15);
                assert!(actual_w2 <= w2 + 1e-15);
            }
        }
    }

    // Early short-circuit on w2 == 0.0, s2 == 0.0, s1 == 0.0, and subnormal alpha_max.
    let sp = Sparse12HopPairs::from_pairs(vec![0], vec![1], vec![0, 1], vec![2, 2]).unwrap();
    let base = RowNormalized12HopAffinities::build(4, sp, 0.5, 0.0).unwrap();
    let mut r1 = vec![0.0; 4];
    let mut r2 = vec![0.0; 4];
    base.compute_stage_row_scales(
        0.0,
        Hop2Budget::KlBarycenter { alpha_max: 0.6 },
        false,
        &mut r1,
        &mut r2,
    )
    .unwrap();
    assert_eq!(r2, vec![0.0; 4]);
    assert!((r1[0] - 0.125).abs() < 1e-14);
    assert_eq!(r1[2], 0.0);
    assert_eq!(r1[3], 0.0);

    for &tiny_or_edge in &[f64::MIN_POSITIVE, 1e-320_f64, 0.75] {
        let aff = base
            .clone()
            .with_hop2_budget(Hop2Budget::KlBarycenter {
                alpha_max: tiny_or_edge,
            })
            .unwrap();
        assert!(aff.row_scale().iter().all(|v| v.is_finite()));
        assert!(aff.row_scale_2hop().iter().all(|v| v.is_finite()));
        assert_eq!(aff.row_scale()[2], 0.0);
        assert!((aff.row_scale_2hop()[2] - 1.0 / 16.0).abs() < 1e-14);
        assert_eq!(aff.row_scale()[3], 0.0);
        assert_eq!(aff.row_scale_2hop()[3], 0.0);
    }

    // BlockStratifiedScan rejects EmpiricalRandomWalk and EarlyStopPolicy in RowNormalized12HopConfig.
    let bad_rw = RowNormalized12HopConfig::new()
        .with_sampling_mode(TwoHopSamplingMode::BlockStratifiedScan { probe_kappa: 4 })
        .with_twohop_weighting(TwoHopWeightingMode::EmpiricalRandomWalk);
    assert!(matches!(bad_rw.validate(), Err(CoreError::InvalidInput(_))));
    let bad_es = RowNormalized12HopConfig::new()
        .with_sampling_mode(TwoHopSamplingMode::BlockStratifiedScan { probe_kappa: 4 })
        .with_two_hop_early_stop_policy(crate::knn::TwoHopEarlyStopPolicy::ConsecutiveRepeatMiss {
            epsilon: 0.1,
            delta: 0.05,
        });
    assert!(matches!(bad_es.validate(), Err(CoreError::InvalidInput(_))));
    let ok_bsbs = RowNormalized12HopConfig::new()
        .with_sampling_mode(TwoHopSamplingMode::BlockStratifiedScan { probe_kappa: 4 })
        .with_exact_first_probe_policy(crate::knn::ExactFirstProbePolicy::CacheLineGated {
            kappa_cl: 2,
            line_words: 16,
        })
        .with_hop2_budget(Hop2Budget::KlBarycenter { alpha_max: 0.6 });
    let aff_bsbs = RowNormalized12HopAffinities::from_graph_with_config(&g, &ok_bsbs).unwrap();
    assert!(aff_bsbs.weights_2hop().is_none());
}
