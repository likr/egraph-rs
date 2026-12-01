use std::fs;
use std::process::Command;

use crate::common::{assert_finite_layout_json, run_egraph, temp_dir};

#[test]
fn cli_cose_and_fcose_zero_config_determinism_and_bench() {
    for (method, quality_args) in [
        ("cose", vec![]),
        ("fcose", vec![]),
        ("fcose", vec!["--fcose-quality", "draft"]),
        ("fcose", vec!["--fcose-quality", "default"]),
        ("fcose", vec!["--fcose-quality", "proof"]),
        ("fcose-draft", vec![]),
    ] {
        let mut args = vec![
            "layout",
            "--dataset",
            "karate",
            "--method",
            method,
            "--seed",
            "42",
        ];
        args.extend(quality_args.iter().copied());
        let out1 = run_egraph(&args);
        let out2 = run_egraph(&args);
        let v1: serde_json::Value = serde_json::from_str(&out1).expect("parse 1");
        let v2: serde_json::Value = serde_json::from_str(&out2).expect("parse 2");
        assert_eq!(v1["method"], method);
        assert_eq!(v1["coords"], v2["coords"], "{method}: deterministic");
        assert_finite_layout_json(&v1, 34, method);
    }

    // `fcose --fcose-quality draft` matches `fcose-draft`.
    let draft_via_flag = run_egraph(&[
        "layout",
        "--dataset",
        "karate",
        "--method",
        "fcose",
        "--fcose-quality",
        "draft",
        "--seed",
        "42",
    ]);
    let draft_via_method = run_egraph(&[
        "layout",
        "--dataset",
        "karate",
        "--method",
        "fcose-draft",
        "--seed",
        "42",
    ]);
    let vd1: serde_json::Value = serde_json::from_str(&draft_via_flag).expect("parse flag draft");
    let vd2: serde_json::Value = serde_json::from_str(&draft_via_method).expect("parse method");
    assert_eq!(vd1["coords"], vd2["coords"]);

    // `egraph bench` works zero-config for cose / fcose / fcose-draft.
    for method in ["cose", "fcose", "fcose-draft"] {
        let bench_out = run_egraph(&[
            "bench",
            "--dataset",
            "karate",
            "--method",
            method,
            "--seed",
            "42",
        ]);
        let b: serde_json::Value = serde_json::from_str(&bench_out).expect("parse bench");
        assert_eq!(b["method"], method);
        assert_eq!(b["num_nodes"], 34);
        assert!(
            b["neighborhood_preservation_2hop"]
                .as_f64()
                .is_some_and(f64::is_finite)
        );
    }

    let help = run_egraph(&["layout", "--help"]);
    for token in [
        "cose",
        "fcose",
        "fcose-draft",
        "--parents-json",
        "--compound-flags-json",
        "--node-sizes-json",
        "--fcose-constraints-json",
        "--fcose-quality",
    ] {
        assert!(help.contains(token), "layout --help missing {token}");
    }
}

#[test]
fn cli_cose_and_fcose_with_hierarchy_sizes_and_constraints() {
    let dir = temp_dir("cose_fcose_compound");
    let graph_path = dir.join("compound.json");
    let parents_path = dir.join("parents.json");
    let flags_path = dir.join("flags.json");
    let sizes_path = dir.join("sizes.json");
    let constraints_path = dir.join("constraints.json");

    // 7 nodes:
    // - 0, 1 inside compound 5
    // - 2, 3, 4 at root
    // - 5 is compound parent of 0, 1
    // - 6 is empty (childless) compound node
    fs::write(
        &graph_path,
        r#"{"num_nodes": 7, "edges": [[0, 1], [1, 2], [2, 3], [3, 4], [4, 6]]}"#,
    )
    .expect("write graph");
    fs::write(&parents_path, "[5, 5, null, null, null, null, null]").expect("write parents");
    fs::write(
        &flags_path,
        "[false, false, false, false, false, true, true]",
    )
    .expect("write flags");
    fs::write(
        &sizes_path,
        r#"{"widths": [20.0, 25.0, 30.0, 20.0, 20.0, 30.0, 40.0], "heights": [20.0, 15.0, 20.0, 25.0, 20.0, 30.0, 40.0]}"#,
    )
    .expect("write sizes");
    fs::write(
        &constraints_path,
        r#"{
            "fixed": [[2, 0.0, 0.0]],
            "horizontal_alignments": [[2, 3]],
            "vertical_alignments": [[0, 1]],
            "relative_horizontal": [[2, 3, 80.0]],
            "relative_vertical": [[3, 4, 60.0]]
        }"#,
    )
    .expect("write constraints");

    let gp = graph_path.to_str().expect("utf8");
    let pp = parents_path.to_str().expect("utf8");
    let fp = flags_path.to_str().expect("utf8");
    let sp = sizes_path.to_str().expect("utf8");
    let cp = constraints_path.to_str().expect("utf8");

    // CoSE with hierarchy + flags + node sizes.
    let cose_out = run_egraph(&[
        "layout",
        "--input",
        gp,
        "--method",
        "cose",
        "--parents-json",
        pp,
        "--compound-flags-json",
        fp,
        "--node-sizes-json",
        sp,
        "--seed",
        "42",
    ]);
    let vc: serde_json::Value = serde_json::from_str(&cose_out).expect("parse cose");
    assert_finite_layout_json(&vc, 7, "cose compound");

    // fCoSE (default, draft, proof) with hierarchy + flags + sizes + constraints.
    for (method, q_args) in [
        ("fcose", vec![]),
        ("fcose", vec!["--fcose-quality", "draft"]),
        ("fcose", vec!["--fcose-quality", "proof"]),
        ("fcose-draft", vec![]),
    ] {
        let mut args = vec![
            "layout",
            "--input",
            gp,
            "--method",
            method,
            "--parents-json",
            pp,
            "--compound-flags-json",
            fp,
            "--node-sizes-json",
            sp,
            "--fcose-constraints-json",
            cp,
            "--seed",
            "42",
        ];
        args.extend(q_args.iter().copied());
        let out = run_egraph(&args);
        let v: serde_json::Value = serde_json::from_str(&out).expect("parse fcose");
        assert_finite_layout_json(&v, 7, method);

        let xs: Vec<f64> = v["x"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_f64().unwrap())
            .collect();
        let ys: Vec<f64> = v["y"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_f64().unwrap())
            .collect();

        // Fixed node 2 at (0, 0).
        assert!((xs[2] - 0.0).abs() < 1e-6, "{method}: fixed x[2]={}", xs[2]);
        assert!((ys[2] - 0.0).abs() < 1e-6, "{method}: fixed y[2]={}", ys[2]);
        // Horizontal alignment [2, 3]: equal y.
        assert!(
            (ys[2] - ys[3]).abs() < 1e-6,
            "{method}: horiz align y[2]={} y[3]={}",
            ys[2],
            ys[3]
        );
        // Vertical alignment [0, 1]: equal x.
        assert!(
            (xs[0] - xs[1]).abs() < 1e-6,
            "{method}: vert align x[0]={} x[1]={}",
            xs[0],
            xs[1]
        );
        // Relative horizontal (2 -> 3, gap >= 80).
        assert!(
            xs[3] - xs[2] >= 80.0 - 1e-6,
            "{method}: rel_h x[3]-x[2]={}",
            xs[3] - xs[2]
        );
        // Relative vertical (3 -> 4, gap >= 60).
        assert!(
            ys[4] - ys[3] >= 60.0 - 1e-6,
            "{method}: rel_v y[4]-y[3]={}",
            ys[4] - ys[3]
        );
    }

    // Degenerate N=0 and N=1 graphs work cleanly on cose / fcose / fcose-draft.
    for (fname, body, n) in [
        ("n0.json", r#"{"num_nodes": 0, "edges": []}"#, 0usize),
        ("n1.json", r#"{"num_nodes": 1, "edges": []}"#, 1usize),
    ] {
        let p = dir.join(fname);
        fs::write(&p, body).expect("write degenerate graph");
        let ps = p.to_str().expect("utf8");
        for method in ["cose", "fcose", "fcose-draft"] {
            let out = run_egraph(&["layout", "--input", ps, "--method", method, "--seed", "42"]);
            let v: serde_json::Value = serde_json::from_str(&out).expect("parse deg");
            assert_finite_layout_json(&v, n, &format!("{fname}/{method}"));
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_cose_fcose_fail_fast_validation_guards() {
    let dir = temp_dir("cose_fcose_guards");
    let graph_path = dir.join("g.json");
    let bad_parents_len = dir.join("bad_parents_len.json");
    let bad_parents_cycle = dir.join("bad_parents_cycle.json");
    let bad_flags = dir.join("bad_flags.json");
    let bad_sizes_neg = dir.join("bad_sizes_neg.json");
    let bad_constraints_compound = dir.join("bad_constraints_compound.json");
    let parents_ok = dir.join("parents_ok.json");

    fs::write(
        &graph_path,
        r#"{"num_nodes": 4, "edges": [[0, 1], [1, 2]]}"#,
    )
    .expect("write g");
    fs::write(&parents_ok, "[3, 3, null, null]").expect("write parents_ok");
    fs::write(&bad_parents_len, "[null, null]").expect("write bad_parents_len");
    fs::write(&bad_parents_cycle, "[1, 0, null, null]").expect("write bad_parents_cycle");
    fs::write(&bad_flags, "[false, false, false, false]").expect("write bad_flags");
    fs::write(
        &bad_sizes_neg,
        r#"{"widths": [10.0, -1.0, 10.0, 10.0], "heights": [10.0, 10.0, 10.0, 10.0]}"#,
    )
    .expect("write bad_sizes_neg");
    fs::write(&bad_constraints_compound, r#"{"fixed": [[3, 0.0, 0.0]]}"#)
        .expect("write bad_constraints_compound");

    let bin = env!("CARGO_BIN_EXE_egraph");
    let gp = graph_path.to_str().expect("utf8");
    let po = parents_ok.to_str().expect("utf8");

    let bad_cases: Vec<Vec<&str>> = vec![
        vec![
            "layout",
            "--input",
            gp,
            "--method",
            "cose",
            "--parents-json",
            bad_parents_len.to_str().unwrap(),
        ],
        vec![
            "layout",
            "--input",
            gp,
            "--method",
            "cose",
            "--parents-json",
            bad_parents_cycle.to_str().unwrap(),
        ],
        vec![
            "layout",
            "--input",
            gp,
            "--method",
            "cose",
            "--parents-json",
            po,
            "--compound-flags-json",
            bad_flags.to_str().unwrap(),
        ],
        vec![
            "layout",
            "--input",
            gp,
            "--method",
            "fcose",
            "--node-sizes-json",
            bad_sizes_neg.to_str().unwrap(),
        ],
        vec![
            "layout",
            "--input",
            gp,
            "--method",
            "fcose",
            "--parents-json",
            po,
            "--fcose-constraints-json",
            bad_constraints_compound.to_str().unwrap(),
        ],
        vec![
            "layout",
            "--input",
            gp,
            "--method",
            "cose",
            "--fcose-constraints-json",
            bad_constraints_compound.to_str().unwrap(),
        ],
        vec![
            "layout",
            "--input",
            gp,
            "--method",
            "fcose-draft",
            "--fcose-quality",
            "proof",
        ],
        vec!["layout", "--input", gp, "--method", "cose", "--dims", "3"],
        vec![
            "layout",
            "--input",
            gp,
            "--method",
            "fcose",
            "--manifold",
            "torus",
        ],
    ];

    for args in bad_cases {
        let out = Command::new(bin)
            .args(&args)
            .output()
            .expect("execute egraph binary");
        assert!(
            !out.status.success(),
            "expected failure for args: {:?}",
            args
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
