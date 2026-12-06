use egraph_core::CoreError;
use egraph_neighborhood::SymmetrizationMode;
use egraph_spatial_fft::{EntropyKernel, FieldRepulsionKernel};

use super::super::{TsNetConfig, TsNetStage};

#[test]
fn test_tsnet_config_bit_exact_defaults_and_r1_accessors_rollback() {
    let def = TsNetConfig::default();
    assert_eq!(def.perplexity_c().to_bits(), 0.9_f64.to_bits());
    assert_eq!(def.min_perplexity().to_bits(), 5.0_f64.to_bits());
    assert_eq!(def.max_perplexity().to_bits(), 1200.0_f64.to_bits());
    assert_eq!(def.power().to_bits(), 2.0_f64.to_bits());
    assert_eq!(def.sigma_iters(), 50);
    assert_eq!(def.sigma_tolerance().to_bits(), 1e-5_f64.to_bits());
    assert_eq!(def.symmetrization(), SymmetrizationMode::StandardTsne);
    assert_eq!(def.stages().len(), 3);
    assert_eq!(def.learning_rate().to_bits(), 200.0_f64.to_bits());
    assert!(def.jacobi_precondition());
    assert_eq!(def.momentum().to_bits(), 0.8_f64.to_bits());
    assert_eq!(def.epsilon_r().to_bits(), 0.05_f64.to_bits());
    assert_eq!(def.repulsion_kernel(), FieldRepulsionKernel::Cauchy);
    assert_eq!(def.entropy_kernel(), EntropyKernel::InverseDistanceLinear);
    assert_eq!(def.final_lr_floor().to_bits(), 1.0_f64.to_bits());
    assert!(!def.continuous_exag_cosine());
    assert!(!def.stage3_decay_tether_to_zero());
    assert_eq!(def.alpha_update_interval(), 10);
    assert_eq!(def.min_lambda_sum().to_bits(), 1e-12_f64.to_bits());
    assert_eq!(def.seed(), 42);

    let mut cfg = def.clone();

    assert!(cfg.set_perplexity_c(0.0).is_err());
    assert_eq!(cfg.perplexity_c(), 0.9);
    cfg.set_perplexity_c(1.25).unwrap();
    assert_eq!(cfg.perplexity_c(), 1.25);

    assert!(cfg.set_min_perplexity(-1.0).is_err());
    assert_eq!(cfg.min_perplexity(), 5.0);
    cfg.set_min_perplexity(10.0).unwrap();
    assert_eq!(cfg.min_perplexity(), 10.0);

    assert!(cfg.set_max_perplexity(9.0).is_err());
    assert_eq!(cfg.max_perplexity(), 1200.0);
    cfg.set_max_perplexity(600.0).unwrap();
    assert_eq!(cfg.max_perplexity(), 600.0);

    assert!(cfg.set_power(0.0).is_err());
    assert_eq!(cfg.power(), 2.0);
    cfg.set_power(1.5).unwrap();
    assert_eq!(cfg.power(), 1.5);

    assert!(cfg.set_sigma_iters(0).is_err());
    assert_eq!(cfg.sigma_iters(), 50);
    cfg.set_sigma_iters(32).unwrap();
    assert_eq!(cfg.sigma_iters(), 32);

    assert!(cfg.set_sigma_tolerance(f64::NAN).is_err());
    assert_eq!(cfg.sigma_tolerance(), 1e-5);
    cfg.set_sigma_tolerance(1e-6).unwrap();
    assert_eq!(cfg.sigma_tolerance(), 1e-6);

    cfg.set_symmetrization(SymmetrizationMode::RowNormalized)
        .unwrap();
    assert_eq!(cfg.symmetrization(), SymmetrizationMode::RowNormalized);

    assert!(
        cfg.set_stages(vec![TsNetStage::new().with_lambda_c(-0.1)])
            .is_err()
    );
    assert_eq!(cfg.stages().len(), 3);
    cfg.set_stages(vec![TsNetStage::new().with_iterations(42)])
        .unwrap();
    assert_eq!(cfg.stages().len(), 1);

    assert!(cfg.set_learning_rate(0.0).is_err());
    assert_eq!(cfg.learning_rate(), 200.0);
    cfg.set_learning_rate(50.0).unwrap();
    assert_eq!(cfg.learning_rate(), 50.0);

    cfg.set_entropy_kernel(EntropyKernel::InverseSquaredSoftened)
        .unwrap();
    assert_eq!(cfg.entropy_kernel(), EntropyKernel::InverseSquaredSoftened);

    cfg.set_continuous_exag_cosine(true).unwrap();
    assert!(cfg.continuous_exag_cosine());
    cfg.set_stage3_decay_tether_to_zero(true).unwrap();
    assert!(cfg.stage3_decay_tether_to_zero());

    cfg.set_jacobi_precondition(false).unwrap();
    assert!(!cfg.jacobi_precondition());

    assert!(cfg.set_momentum(1.0).is_err());
    assert_eq!(cfg.momentum(), 0.8);
    cfg.set_momentum(0.5).unwrap();
    assert_eq!(cfg.momentum(), 0.5);

    assert!(cfg.set_epsilon_r(0.0).is_err());
    assert_eq!(cfg.epsilon_r(), 0.05);
    cfg.set_epsilon_r(0.1).unwrap();
    assert_eq!(cfg.epsilon_r(), 0.1);

    assert!(
        cfg.set_repulsion_kernel(FieldRepulsionKernel::GeneralizedCauchy { gamma: f64::NAN })
            .is_err()
    );
    assert_eq!(cfg.repulsion_kernel(), FieldRepulsionKernel::Cauchy);

    assert!(cfg.set_final_lr_floor(1.5).is_err());
    assert_eq!(cfg.final_lr_floor(), 1.0);
    cfg.set_final_lr_floor(0.2).unwrap();
    assert_eq!(cfg.final_lr_floor(), 0.2);

    assert!(cfg.set_alpha_update_interval(0).is_err());
    assert_eq!(cfg.alpha_update_interval(), 10);
    cfg.set_alpha_update_interval(5).unwrap();
    assert_eq!(cfg.alpha_update_interval(), 5);

    assert!(matches!(
        cfg.set_min_lambda_sum(f64::NAN),
        Err(CoreError::NonFiniteValue { .. })
    ));
    assert_eq!(cfg.min_lambda_sum(), 1e-12);
    assert!(cfg.set_min_lambda_sum(0.0).is_err());
    assert_eq!(cfg.min_lambda_sum(), 1e-12);
    assert!(cfg.set_min_lambda_sum(-1e-9).is_err());
    assert_eq!(cfg.min_lambda_sum(), 1e-12);
    cfg.set_min_lambda_sum(1e-8).unwrap();
    assert_eq!(cfg.min_lambda_sum(), 1e-8);

    cfg.set_seed(999).unwrap();
    assert_eq!(cfg.seed(), 999);
}
