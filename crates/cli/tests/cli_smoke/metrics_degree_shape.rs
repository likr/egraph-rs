use std::fs;

use crate::common::{run_egraph, temp_dir};

#[test]
fn cli_metrics_degree_shape_targets_and_legacy_drng_dgg_intact() {
    let dir = temp_dir("degree_shape_metrics");
    let layout_2d_path = dir.join("karate_2d.json");
    let layout_3d_path = dir.join("karate_3d.json");

    run_egraph(&[
        "layout",
        "--dataset",
        "karate",
        "--method",
        "stress",
        "--seed",
        "42",
        "--output",
        layout_2d_path.to_str().expect("utf8 path"),
    ]);
    run_egraph(&[
        "layout",
        "--dataset",
        "karate",
        "--method",
        "stress",
        "--dims",
        "3",
        "--seed",
        "42",
        "--output",
        layout_3d_path.to_str().expect("utf8 path"),
    ]);

    let p2d = layout_2d_path.to_str().expect("utf8 path");
    let p3d = layout_3d_path.to_str().expect("utf8 path");

    // 1. Evaluate legacy S_RNG/S_GG alongside Hong 2022 dRNG/dGG and Fang 2025 dcRNG/dcGG.
    let out_all_6 = run_egraph(&[
        "metrics",
        "--dataset",
        "karate",
        "--layout",
        p2d,
        "--targets",
        "drng,dgg,degree-drng,degree-dgg,dcrng,dcgg",
    ]);
    let v: serde_json::Value = serde_json::from_str(&out_all_6).expect("parse 6 proximity metrics");
    let keys = [
        "relative_neighborhood_preservation",
        "gabriel_graph_preservation",
        "degree_relative_neighborhood_preservation",
        "degree_gabriel_graph_preservation",
        "degree_constrained_relative_neighborhood_preservation",
        "degree_constrained_gabriel_graph_preservation",
    ];
    for key in keys {
        let score = v[key]
            .as_f64()
            .unwrap_or_else(|| panic!("missing finite score for {key}: {:?}", v[key]));
        assert!(
            score.is_finite() && (0.0..=1.0).contains(&score),
            "{key} out of [0,1]: {score}"
        );
    }

    // Legacy S_RNG/S_GG remain distinct from degree-aware dRNG/dGG on karate.
    assert!(
        (v["relative_neighborhood_preservation"].as_f64().unwrap()
            - v["degree_relative_neighborhood_preservation"]
                .as_f64()
                .unwrap())
        .abs()
            > 1e-6
    );
    assert!(
        (v["gabriel_graph_preservation"].as_f64().unwrap()
            - v["degree_gabriel_graph_preservation"].as_f64().unwrap())
        .abs()
            > 1e-6
    );

    // 2. Verify alias parity across all canonical & Hong/Fang aliases.
    let out_aliases = run_egraph(&[
        "metrics",
        "--dataset",
        "karate",
        "--layout",
        p2d,
        "--targets",
        "hong-drng,hong-dgg,degree-constrained-relative-neighborhood-preservation,degree-constrained-gabriel-graph-preservation",
    ]);
    let va: serde_json::Value = serde_json::from_str(&out_aliases).expect("parse aliases");
    for key in &keys[2..] {
        let s1 = v[key].as_f64().expect("primary score");
        let s2 = va[key].as_f64().expect("alias score");
        assert!(
            (s1 - s2).abs() < 1e-12,
            "alias mismatch for {key}: {s1} vs {s2}"
        );
    }

    // 3. Long hyphenated Hong 2022 aliases match too.
    let out_long = run_egraph(&[
        "metrics",
        "--dataset",
        "karate",
        "--layout",
        p2d,
        "--targets",
        "degree-relative-neighborhood-preservation,degree-gabriel-graph-preservation",
    ]);
    let vl: serde_json::Value = serde_json::from_str(&out_long).expect("parse long aliases");
    assert!(
        (v["degree_relative_neighborhood_preservation"]
            .as_f64()
            .unwrap()
            - vl["degree_relative_neighborhood_preservation"]
                .as_f64()
                .unwrap())
        .abs()
            < 1e-12
    );
    assert!(
        (v["degree_gabriel_graph_preservation"].as_f64().unwrap()
            - vl["degree_gabriel_graph_preservation"].as_f64().unwrap())
        .abs()
            < 1e-12
    );

    // 4. Works on 3D layouts as well.
    let out_3d = run_egraph(&[
        "metrics",
        "--dataset",
        "karate",
        "--layout",
        p3d,
        "--targets",
        "degree-drng,degree-dgg,dcrng,dcgg",
    ]);
    let v3d: serde_json::Value = serde_json::from_str(&out_3d).expect("parse 3d degree metrics");
    for key in &keys[2..] {
        let score = v3d[key].as_f64().expect("3d finite score");
        assert!((0.0..=1.0).contains(&score), "3d {key}: {score}");
    }

    // 5. Unrequested degree-shape keys are omitted from JSON output.
    let out_sns = run_egraph(&[
        "metrics",
        "--dataset",
        "karate",
        "--layout",
        p2d,
        "--targets",
        "sns",
    ]);
    let vsns: serde_json::Value = serde_json::from_str(&out_sns).expect("parse sns");
    let obj = vsns.as_object().expect("json object");
    for key in &keys[2..] {
        assert!(
            obj.get(*key).is_none(),
            "expected unrequested {key} to be omitted"
        );
    }

    // 6. Help output documents legacy and new tokens clearly.
    let help = run_egraph(&["metrics", "--help"]);
    for token in [
        "drng",
        "dgg",
        "degree-drng",
        "degree-dgg",
        "dcrng",
        "dcgg",
        "S_RNG",
        "S_GG",
        "dRNG",
        "dGG",
        "dcRNG",
        "dcGG",
    ] {
        assert!(help.contains(token), "metrics --help missing {token}");
    }

    let _ = fs::remove_dir_all(&dir);
}
