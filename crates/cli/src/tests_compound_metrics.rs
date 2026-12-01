use std::path::PathBuf;

use clap::Parser;
use egraph::metrics::MetricTarget;

use crate::args::{Cli, Commands, FcoseQualityArg, LayoutMethod};
use crate::io::CliError;
use crate::layout_exec::execute_layout;
use crate::metrics_targets::parse_metric_targets;

#[test]
fn parse_metric_targets_parses_shape_and_degree_shape_targets() {
    let eades = parse_metric_targets(
        "srng,s-rng,s_rng,relative-neighborhood-preservation,sgg,s-gg,s_gg,gabriel-graph-preservation",
    )
    .expect("Eades 2017 srng/sgg");
    assert_eq!(
        eades,
        vec![
            MetricTarget::RelativeNeighborhoodPreservation,
            MetricTarget::GabrielGraphPreservation,
        ]
    );

    let degree_aliases = parse_metric_targets(
        "drng,d-rng,d_rng,degree-drng,DEGREE_RELATIVE_NEIGHBORHOOD_PRESERVATION,dgg,d-gg,d_gg,degree-dgg,degree_gabriel_graph_preservation",
    )
    .expect("Hong 2022 degree-aware targets");
    assert_eq!(
        degree_aliases,
        vec![
            MetricTarget::DegreeRelativeNeighborhoodPreservation,
            MetricTarget::DegreeGabrielGraphPreservation,
        ]
    );

    let constrained_aliases = parse_metric_targets(
        "dcrng,dc-rng,dc_rng,degree-constrained-relative-neighborhood-preservation,dcgg,dc-gg,dc_gg,degree_constrained_gabriel_graph_preservation",
    )
    .expect("Fang 2025 degree-constrained targets");
    assert_eq!(
        constrained_aliases,
        vec![
            MetricTarget::DegreeConstrainedRelativeNeighborhoodPreservation,
            MetricTarget::DegreeConstrainedGabrielGraphPreservation,
        ]
    );

    let err = parse_metric_targets("invalid-shape-target").expect_err("unknown shape target");
    assert!(matches!(err, CliError::InvalidInput(_)));
}

#[test]
fn cli_parses_and_validates_cose_and_fcose_flags() {
    for (method_str, expected) in [
        ("cose", LayoutMethod::Cose),
        ("fcose", LayoutMethod::Fcose),
        ("fcose-draft", LayoutMethod::FcoseDraft),
    ] {
        let parsed = Cli::try_parse_from([
            "egraph",
            "layout",
            "--dataset",
            "karate",
            "--method",
            method_str,
            "--parents-json",
            "parents.json",
            "--compound-flags-json",
            "flags.json",
            "--node-sizes-json",
            "sizes.json",
            "--seed",
            "77",
        ])
        .expect("parse cose/fcose layout flags");
        match parsed.command {
            Commands::Layout(args) => {
                assert_eq!(args.method, expected);
                assert_eq!(args.parents_json, Some(PathBuf::from("parents.json")));
                assert_eq!(args.compound_flags_json, Some(PathBuf::from("flags.json")));
                assert_eq!(args.node_sizes_json, Some(PathBuf::from("sizes.json")));
                assert_eq!(args.seed, 77);
            }
            _ => panic!("expected Layout command"),
        }
    }

    for (q_str, expected_q) in [
        ("draft", FcoseQualityArg::Draft),
        ("default", FcoseQualityArg::Default),
        ("proof", FcoseQualityArg::Proof),
    ] {
        let parsed = Cli::try_parse_from([
            "egraph",
            "layout",
            "--dataset",
            "karate",
            "--method",
            "fcose",
            "--fcose-quality",
            q_str,
            "--fcose-constraints-json",
            "constraints.json",
        ])
        .expect("parse fcose quality and constraints");
        match parsed.command {
            Commands::Layout(args) => {
                assert_eq!(args.fcose_quality, Some(expected_q));
                assert_eq!(
                    args.fcose_constraints_json,
                    Some(PathBuf::from("constraints.json"))
                );
            }
            _ => panic!("expected Layout command"),
        }
    }

    // Reject compound flags on non-compound method fail-fast.
    let bad_method = Cli::try_parse_from([
        "egraph",
        "layout",
        "--dataset",
        "karate",
        "--method",
        "stress",
        "--parents-json",
        "parents.json",
    ])
    .expect("parse stress with parents-json");
    if let Commands::Layout(args) = bad_method.command {
        let err = execute_layout(&args).expect_err("reject --parents-json on stress");
        assert!(matches!(err, CliError::InvalidInput(_)));
    }

    // Reject --fcose-constraints-json on cose.
    let bad_cose_constraints = Cli::try_parse_from([
        "egraph",
        "layout",
        "--dataset",
        "karate",
        "--method",
        "cose",
        "--fcose-constraints-json",
        "constraints.json",
    ])
    .expect("parse cose with fcose-constraints-json");
    if let Commands::Layout(args) = bad_cose_constraints.command {
        let err = execute_layout(&args).expect_err("reject --fcose-constraints-json on cose");
        assert!(matches!(err, CliError::InvalidInput(_)));
    }

    // Reject --fcose-quality proof on fcose-draft.
    let bad_draft_quality = Cli::try_parse_from([
        "egraph",
        "layout",
        "--dataset",
        "karate",
        "--method",
        "fcose-draft",
        "--fcose-quality",
        "proof",
    ])
    .expect("parse fcose-draft with proof");
    if let Commands::Layout(args) = bad_draft_quality.command {
        let err = execute_layout(&args).expect_err("reject proof quality on fcose-draft");
        assert!(matches!(err, CliError::InvalidInput(_)));
    }
}
