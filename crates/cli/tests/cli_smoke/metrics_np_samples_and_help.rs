use std::fs;
use std::process::Command;

use crate::common::{run_egraph, temp_dir};

fn parse_json(raw: &str, ctx: &str) -> serde_json::Value {
    serde_json::from_str(raw).unwrap_or_else(|e| panic!("{ctx}: invalid json: {e}"))
}

#[test]
fn cli_help_documents_3d_np_num_samples_and_radius_flags() {
    let top_help = run_egraph(&["--help"]);
    assert_eq!(
        top_help.matches("2D, 3D, N-D, or manifold").count(),
        2,
        "expected both layout and metrics subcommands in top-level --help to mention 2D, 3D, N-D, or manifold:\n{top_help}"
    );

    let layout_help = run_egraph(&["layout", "--help"]);
    assert!(
        layout_help.contains("--dims"),
        "layout --help missing --dims"
    );
    assert!(
        layout_help.contains("--prism-radius"),
        "layout --help missing --prism-radius"
    );
    assert!(
        layout_help.contains("--overlap-radius"),
        "layout --help missing --overlap-radius"
    );
    assert!(
        layout_help.contains("Uniform node half-extent radius"),
        "layout --help missing radius description"
    );

    let metrics_help = run_egraph(&["metrics", "--help"]);
    assert!(
        metrics_help.contains("2D, 3D, N-D, or manifold"),
        "metrics --help missing 3D description:\n{metrics_help}"
    );
    assert!(
        metrics_help.contains("--num-samples"),
        "metrics --help missing --num-samples"
    );
    assert!(
        metrics_help.contains("--np-num-samples"),
        "metrics --help missing --np-num-samples"
    );
    assert!(
        metrics_help.contains("defaults to `--num-samples`"),
        "metrics --help missing fallback description for --np-num-samples:\n{metrics_help}"
    );
    assert!(
        metrics_help.contains("--overlap-radius"),
        "metrics --help missing --overlap-radius"
    );
    assert!(
        metrics_help.contains("Uniform node half-extent radius"),
        "metrics --help missing radius description"
    );
}

#[test]
fn cli_metrics_np_num_samples_overrides_only_np_budget() {
    let dir = temp_dir("metrics_np_num_samples");
    let layout_path = dir.join("lesmis_2d.json");

    run_egraph(&[
        "layout",
        "--dataset",
        "lesmis",
        "--method",
        "stress",
        "--seed",
        "42",
        "--output",
        layout_path.to_str().expect("utf8 path"),
    ]);
    let layout_arg = layout_path.to_str().expect("utf8 path");

    let run_sampled = |num_samples: &str, np_num_samples: Option<&str>| -> serde_json::Value {
        let mut args = vec![
            "metrics",
            "--dataset",
            "lesmis",
            "--layout",
            layout_arg,
            "--targets",
            "sampled-crossings,sampled-np1,sampled-np2",
            "--num-samples",
            num_samples,
            "--seed",
            "42",
        ];
        if let Some(np) = np_num_samples {
            args.extend(["--np-num-samples", np]);
        }
        let raw = run_egraph(&args);
        parse_json(&raw, "sampled metrics")
    };

    let m_cross64_np8 = run_sampled("64", Some("8"));
    let m_cross16_np8 = run_sampled("16", Some("8"));
    let m_default_8 = run_sampled("8", None);
    let m_default_64 = run_sampled("64", None);

    // Changing --num-samples while holding --np-num-samples fixed must preserve sampled_np1/np2.
    assert_eq!(m_cross64_np8["sampled_np1"], m_cross16_np8["sampled_np1"]);
    assert_eq!(m_cross64_np8["sampled_np2"], m_cross16_np8["sampled_np2"]);

    // Omitting --np-num-samples falls back to --num-samples.
    assert_eq!(m_cross64_np8["sampled_np1"], m_default_8["sampled_np1"]);
    assert_eq!(m_cross64_np8["sampled_np2"], m_default_8["sampled_np2"]);

    // Changing --np-num-samples while holding --num-samples fixed must preserve sampled_crossings.
    assert_eq!(
        m_cross64_np8["sampled_crossings"],
        m_default_64["sampled_crossings"]
    );
    assert_ne!(
        m_cross64_np8["sampled_np2"], m_default_64["sampled_np2"],
        "expected --np-num-samples 8 to differ from --num-samples 64 fallback"
    );

    // Zero --np-num-samples must fail fast via MetricConfig::validate.
    let bin = env!("CARGO_BIN_EXE_egraph");
    let bad = Command::new(bin)
        .args([
            "metrics",
            "--dataset",
            "lesmis",
            "--layout",
            layout_arg,
            "--targets",
            "sampled-np2",
            "--np-num-samples",
            "0",
        ])
        .output()
        .expect("execute egraph binary");
    assert!(!bad.status.success(), "expected --np-num-samples 0 to fail");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_3d_layout_and_metrics_with_np_num_samples_and_original_layout_guard() {
    let dir = temp_dir("metrics_3d_and_guards");
    let layout_2d_path = dir.join("karate_2d.json");
    let layout_3d_path = dir.join("karate_3d.json");

    run_egraph(&[
        "layout",
        "--dataset",
        "karate",
        "--method",
        "sgd-full",
        "--dims",
        "2",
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
        "sgd-full",
        "--dims",
        "3",
        "--seed",
        "42",
        "--output",
        layout_3d_path.to_str().expect("utf8 path"),
    ]);
    let out_3d = fs::read_to_string(&layout_3d_path).expect("read 3d layout");
    let v3 = parse_json(&out_3d, "karate 3d");
    assert_eq!(v3["dims"], 3);
    let coords_3d = v3["coords_nd"].as_array().expect("coords_nd");
    assert_eq!(coords_3d.len(), 34);
    assert_eq!(coords_3d[0].as_array().expect("row").len(), 3);

    let m3_raw = run_egraph(&[
        "metrics",
        "--dataset",
        "karate",
        "--layout",
        layout_3d_path.to_str().expect("utf8 path"),
        "--targets",
        "sns,np1,np2,sampled-np1,sampled-np2,layout-degeneracy",
        "--num-samples",
        "32",
        "--np-num-samples",
        "12",
        "--seed",
        "42",
    ]);
    let m3 = parse_json(&m3_raw, "3d metrics");
    for key in [
        "scale_normalized_stress",
        "neighborhood_preservation_1hop",
        "neighborhood_preservation_2hop",
        "sampled_np1",
        "sampled_np2",
        "layout_degeneracy",
    ] {
        assert!(m3[key].as_f64().is_some_and(f64::is_finite), "{key}");
    }

    let bin = env!("CARGO_BIN_EXE_egraph");
    let bad_orig = Command::new(bin)
        .args([
            "metrics",
            "--dataset",
            "karate",
            "--layout",
            layout_3d_path.to_str().expect("utf8 path"),
            "--original-layout",
            layout_2d_path.to_str().expect("utf8 path"),
            "--targets",
            "prism-distortion",
        ])
        .output()
        .expect("execute egraph binary");
    assert!(
        !bad_orig.status.success(),
        "expected --original-layout on 3D layout to fail"
    );
    let stderr = String::from_utf8_lossy(&bad_orig.stderr);
    assert!(
        stderr.contains("2D Euclidean"),
        "unexpected error for --original-layout on 3D layout: {stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
}
