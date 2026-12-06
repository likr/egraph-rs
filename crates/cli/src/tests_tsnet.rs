use clap::Parser;

use crate::args::{Cli, Commands, EntropyKernelArg, LayoutMethod};
use crate::io::CliError;
use crate::layout_exec::execute_layout;

#[test]
fn cli_parses_and_validates_tsnet_presets_and_safety_flags() {
    for (method_str, expected) in [
        ("rn-tsnet", LayoutMethod::RnTsnet),
        ("rn-tsnet-fast", LayoutMethod::RnTsnetFast),
        ("rn-tsnet-balanced", LayoutMethod::RnTsnetBalanced),
        ("rn-tsnet-drng", LayoutMethod::RnTsnetDrng),
        ("graph-tsne", LayoutMethod::GraphTsne),
        ("l-tsnet", LayoutMethod::LTsnet),
    ] {
        let parsed = Cli::try_parse_from([
            "egraph",
            "layout",
            "--dataset",
            "karate",
            "--method",
            method_str,
            "--lr-warmup-steps",
            "15",
            "--max-step-norm",
            "1.75",
            "--tsnet-entropy-kernel",
            "inverse-distance-linear",
            "--tsnet-adaptive-gains",
            "true",
        ])
        .expect("parse tsnet preset and safety flags");
        match parsed.command {
            Commands::Layout(args) => {
                assert_eq!(args.method, expected);
                assert_eq!(args.lr_warmup_steps, Some(15));
                assert_eq!(args.max_step_norm, Some(1.75));
                assert_eq!(
                    args.tsnet_entropy_kernel,
                    Some(EntropyKernelArg::InverseDistanceLinear)
                );
                assert_eq!(args.tsnet_adaptive_gains, Some(true));
            }
            _ => panic!("expected Layout command"),
        }
    }

    let parsed_bare_gains = Cli::try_parse_from([
        "egraph",
        "layout",
        "--dataset",
        "karate",
        "--method",
        "rn-tsnet-fast",
        "--tsnet-adaptive-gains",
    ])
    .expect("parse bare --tsnet-adaptive-gains");
    if let Commands::Layout(args) = parsed_bare_gains.command {
        assert_eq!(args.method, LayoutMethod::RnTsnetFast);
        assert_eq!(args.tsnet_adaptive_gains, Some(true));
    }

    for extra_flag in [
        ["--tsnet-entropy-kernel", "inverse-squared-softened"],
        ["--tsnet-adaptive-gains", "true"],
        ["--lr-warmup-steps", "10"],
    ] {
        let non_tsnet = Cli::try_parse_from([
            "egraph",
            "layout",
            "--dataset",
            "karate",
            "--method",
            "stress",
            extra_flag[0],
            extra_flag[1],
        ])
        .expect("parse non-tsnet with tsnet flag");
        if let Commands::Layout(args) = non_tsnet.command {
            let err = execute_layout(&args).expect_err("reject tsnet flag on non-tsnet method");
            assert!(matches!(err, CliError::InvalidInput(_)));
        }
    }

    for bad_norm in ["0.0", "-1.0", "NaN", "inf"] {
        let bad = Cli::try_parse_from([
            "egraph",
            "layout",
            "--dataset",
            "karate",
            "--method",
            "rn-tsnet",
            "--max-step-norm",
            bad_norm,
        ])
        .expect("parse bad max-step-norm");
        if let Commands::Layout(args) = bad.command {
            let err = execute_layout(&args).expect_err("reject invalid max-step-norm");
            assert!(matches!(err, CliError::Core(_)));
        }
    }
}
