use std::fs;

use crate::common::{run_egraph, temp_dir};

#[test]
fn cli_metrics_cluster_area_faithfulness_and_formats() {
    let dir = temp_dir("gcaf");
    let layout_path = dir.join("karate_layout.json");
    let cluster_path = dir.join("karate_cluster.json");
    let labels_txt_path = dir.join("karate_labels.txt");

    run_egraph(&[
        "layout",
        "--dataset",
        "karate",
        "--method",
        "tsnet-pure2hop",
        "--init",
        "pivot-mds",
        "--seed",
        "42",
        "--output",
        layout_path.to_str().expect("utf8 path"),
    ]);

    run_egraph(&[
        "cluster",
        "--dataset",
        "karate",
        "--method",
        "louvain",
        "--seed",
        "42",
        "--output",
        cluster_path.to_str().expect("utf8 path"),
    ]);
    let cluster_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&cluster_path).expect("read cluster json"))
            .expect("parse cluster json");
    let labels = cluster_json["labels"]
        .as_array()
        .expect("cluster labels array");
    assert_eq!(labels.len(), 34);

    // 1. JSON {"labels": [...]} from `egraph cluster` + `cluster-area-faithfulness` target.
    let out_json = run_egraph(&[
        "metrics",
        "--dataset",
        "karate",
        "--layout",
        layout_path.to_str().expect("utf8 path"),
        "--targets",
        "sns,cluster-area-faithfulness",
        "--labels",
        cluster_path.to_str().expect("utf8 path"),
    ]);
    let metrics_from_json: serde_json::Value =
        serde_json::from_str(&out_json).expect("parse metrics json");
    let caf_json = metrics_from_json["cluster_area_faithfulness"]
        .as_f64()
        .expect("cluster_area_faithfulness float");
    assert!((0.0..=1.0).contains(&caf_json));
    assert!(
        metrics_from_json["scale_normalized_stress"]
            .as_f64()
            .is_some()
    );
    assert!(metrics_from_json.get("layout_degeneracy_detail").is_none());
    let area_rep_json = metrics_from_json["cluster_area_report"]
        .as_object()
        .expect("cluster_area_report object");
    assert!(
        (area_rep_json["caf"].as_f64().expect("caf") - caf_json).abs() < 1e-12
            && area_rep_json["num_nodes"].as_u64() == Some(34)
            && area_rep_json["g_eff"].as_u64() == Some(12)
    );
    assert!(metrics_from_json.get("g_eff").is_none());

    // 2. Plain-text/CSV labels + `gcaf` alias must match JSON result.
    let txt_body = format!(
        "# karate community labels\n{}\n",
        labels
            .iter()
            .map(|v| v.as_u64().expect("u64 label").to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    fs::write(&labels_txt_path, txt_body).expect("write text labels");
    let out_txt = run_egraph(&[
        "metrics",
        "--dataset",
        "karate",
        "--layout",
        layout_path.to_str().expect("utf8 path"),
        "--targets",
        "gcaf",
        "--labels",
        labels_txt_path.to_str().expect("utf8 path"),
    ]);
    let metrics_from_txt: serde_json::Value =
        serde_json::from_str(&out_txt).expect("parse txt metrics json");
    let caf_txt = metrics_from_txt["cluster_area_faithfulness"]
        .as_f64()
        .expect("gcaf float");
    assert!((caf_txt - caf_json).abs() < 1e-12);

    // 3. `--targets all` remains backward-compatible without `--labels`.
    let out_all = run_egraph(&[
        "metrics",
        "--dataset",
        "karate",
        "--layout",
        layout_path.to_str().expect("utf8 path"),
        "--targets",
        "all",
    ]);
    let metrics_all: serde_json::Value =
        serde_json::from_str(&out_all).expect("parse all metrics json");
    assert!(metrics_all["cluster_area_faithfulness"].is_null());
    assert!(metrics_all.get("cluster_area_report").is_none());
    assert!(metrics_all["adjusted_patch_nig"].is_null());
    assert!(metrics_all["gcaf_detail"].is_null());
    assert!(metrics_all["scale_normalized_stress"].as_f64().is_some());
    assert!(
        metrics_all["landmark_stratified_rta"].as_f64().is_some(),
        "expected all standard metrics including landmark_stratified_rta"
    );
    let deg_all_det = metrics_all["layout_degeneracy_detail"]
        .as_object()
        .expect("layout_degeneracy_detail on --targets all");
    assert_eq!(deg_all_det["num_nodes"].as_u64(), Some(34));
    assert_eq!(deg_all_det["num_edges"].as_u64(), Some(78));
    assert!(deg_all_det["excess_duplicate_ratio"].as_f64().is_some());
    assert!(deg_all_det["near_collision_ratio"].as_f64().is_some());
    assert!(deg_all_det["bbox_width"].as_f64().is_some());
    assert!(deg_all_det["bbox_height"].as_f64().is_some());
    assert!(deg_all_det["is_bbox_degenerate"].is_boolean());
    assert!(
        !metrics_all
            .as_object()
            .expect("metrics_all object")
            .keys()
            .any(|k| k.starts_with("degeneracy_"))
    );
    for deg_key in [
        "degree_relative_neighborhood_preservation",
        "degree_gabriel_graph_preservation",
        "degree_constrained_relative_neighborhood_preservation",
        "degree_constrained_gabriel_graph_preservation",
    ] {
        assert!(
            metrics_all[deg_key].as_f64().is_some(),
            "expected {deg_key} in --targets all"
        );
    }

    // 4. `--targets all` WITH `--labels` auto-includes `gcaf` and `adjusted-patch-nig`
    // and populates `cluster_area_report` (with `gcaf_detail=null`, without flat duplicate keys).
    let out_all_comm = run_egraph(&[
        "metrics",
        "--dataset",
        "karate",
        "--layout",
        layout_path.to_str().expect("utf8 path"),
        "--targets",
        "all",
        "--labels",
        cluster_path.to_str().expect("utf8 path"),
    ]);
    let metrics_all_comm: serde_json::Value =
        serde_json::from_str(&out_all_comm).expect("parse all+comm metrics json");
    let caf_all_comm = metrics_all_comm["cluster_area_faithfulness"]
        .as_f64()
        .expect("non-null cluster_area_faithfulness for --targets all --labels");
    assert!((caf_all_comm - caf_json).abs() < 1e-12);
    assert!(
        metrics_all_comm["adjusted_patch_nig"].as_f64().is_some(),
        "expected non-null adjusted_patch_nig for --targets all --labels"
    );
    assert!(metrics_all_comm["gcaf_detail"].is_null());
    assert!(
        !metrics_all_comm
            .as_object()
            .expect("metrics_all_comm object")
            .keys()
            .any(|k| (k.starts_with("gcaf_") && k != "gcaf_detail")
                || k == "effective_boundary_r95"
                || k == "g_eff"),
        "unexpected flat duplicate G-CAF fields in metrics output"
    );
    let area_rep_all = metrics_all_comm["cluster_area_report"]
        .as_object()
        .expect("cluster_area_report on --targets all --labels");
    assert_eq!(area_rep_all["caf"].as_f64(), Some(caf_all_comm));
    assert!(area_rep_all["purity_adj"].as_f64().is_some());
    assert!(area_rep_all["prop_vis"].as_f64().is_some());
    assert!(area_rep_all["res_density"].as_f64().is_some());
    assert!(area_rep_all["res_deconv"].as_f64().is_some());
    assert!(area_rep_all["res_combined"].as_f64().is_some());
    assert!(area_rep_all["spatial_coherence"].as_f64().is_some());
    assert!(area_rep_all["in_frac"].as_f64().is_some());
    assert!(area_rep_all["num_clusters"].as_u64().is_some());
    assert_eq!(area_rep_all["effective_boundary_r95"].as_f64(), Some(2.0));
    assert_eq!(area_rep_all["g_eff"].as_u64(), Some(12));

    // 5. Explicit `--targets adjusted-patch-nig` with `--labels`.
    let out_patch_nig = run_egraph(&[
        "metrics",
        "--dataset",
        "karate",
        "--layout",
        layout_path.to_str().expect("utf8 path"),
        "--targets",
        "adjusted-patch-nig",
        "--labels",
        cluster_path.to_str().expect("utf8 path"),
    ]);
    let metrics_patch_nig: serde_json::Value =
        serde_json::from_str(&out_patch_nig).expect("parse adjusted-patch-nig metrics json");
    assert!(metrics_patch_nig["adjusted_patch_nig"].as_f64().is_some());
    assert!(
        metrics_patch_nig["cluster_area_faithfulness"].is_null(),
        "expected cluster_area_faithfulness to stay null when only adjusted-patch-nig requested"
    );

    // 6. 6 `--gcaf-*` flags + `--gcaf-detail` populate per-cluster arrays matching num_clusters.
    let out_gcaf_custom = run_egraph(&[
        "metrics",
        "--dataset",
        "karate",
        "--layout",
        layout_path.to_str().expect("utf8 path"),
        "--targets",
        "gcaf",
        "--labels",
        cluster_path.to_str().expect("utf8 path"),
        "--gcaf-g-max",
        "64",
        "--gcaf-sigma-cells",
        "0.9",
        "--gcaf-kappa",
        "8.0",
        "--gcaf-tau-frac",
        "0.2",
        "--gcaf-boundary-r95",
        "2.5",
        "--gcaf-stevens-gamma",
        "0.7",
        "--gcaf-detail",
    ]);
    let metrics_gcaf_custom: serde_json::Value =
        serde_json::from_str(&out_gcaf_custom).expect("parse custom gcaf detail json");
    let area_rep_custom = metrics_gcaf_custom["cluster_area_report"]
        .as_object()
        .expect("cluster_area_report with --gcaf-detail");
    assert_eq!(
        area_rep_custom["effective_boundary_r95"].as_f64(),
        Some(2.5)
    );
    assert_eq!(
        area_rep_custom["caf"].as_f64(),
        metrics_gcaf_custom["cluster_area_faithfulness"].as_f64()
    );
    let k_clusters = area_rep_custom["num_clusters"]
        .as_u64()
        .expect("cluster_area_report.num_clusters") as usize;
    assert!(k_clusters >= 2);
    let detail_obj = metrics_gcaf_custom["gcaf_detail"]
        .as_object()
        .expect("non-null gcaf_detail when --gcaf-detail passed");
    for arr_key in [
        "cluster_ids",
        "counts",
        "p",
        "q",
        "purity",
        "resolution",
        "res_density",
        "res_deconv",
        "caf_per_cluster",
        "coherence",
    ] {
        assert_eq!(
            detail_obj[arr_key]
                .as_array()
                .unwrap_or_else(|| panic!("expected array for gcaf_detail.{arr_key}"))
                .len(),
            k_clusters
        );
    }

    // 7. `--targets all,gcaf` and `--targets gcaf,all` with `--labels`
    // must emit both non-null `cluster_area_faithfulness` and all standard metrics.
    for combined_targets in ["all,gcaf", "gcaf,all"] {
        let out_combined = run_egraph(&[
            "metrics",
            "--dataset",
            "karate",
            "--layout",
            layout_path.to_str().expect("utf8 path"),
            "--targets",
            combined_targets,
            "--labels",
            cluster_path.to_str().expect("utf8 path"),
        ]);
        let metrics_combined: serde_json::Value =
            serde_json::from_str(&out_combined).expect("parse combined metrics json");
        let caf_combined = metrics_combined["cluster_area_faithfulness"]
            .as_f64()
            .unwrap_or_else(|| {
                panic!(
                    "expected non-null cluster_area_faithfulness for --targets {combined_targets}"
                )
            });
        assert!(
            (caf_combined - caf_json).abs() < 1e-12,
            "combined {combined_targets} gcaf ({caf_combined}) != standalone ({caf_json})"
        );
        assert!(
            metrics_combined["scale_normalized_stress"]
                .as_f64()
                .is_some()
        );
        assert!(metrics_combined["crossing_number"].as_u64().is_some());
        assert!(
            metrics_combined["neighborhood_preservation_2hop"]
                .as_f64()
                .is_some()
        );
        assert!(
            metrics_combined["landmark_stratified_rta"]
                .as_f64()
                .is_some()
        );
    }

    // 8. Bare JSON array `[...]` schema and empty `--targets ""`.
    let shifted_labels: Vec<u64> = labels
        .iter()
        .map(|v| 100_000 + v.as_u64().expect("u64 label"))
        .collect();
    let bare_arr_path = dir.join("karate_bare_labels.json");
    fs::write(
        &bare_arr_path,
        serde_json::to_string(&shifted_labels).expect("serialize bare array"),
    )
    .expect("write bare json array");
    let out_bare_arr = run_egraph(&[
        "metrics",
        "--dataset",
        "karate",
        "--layout",
        layout_path.to_str().expect("utf8 path"),
        "--targets",
        "gcaf",
        "--labels",
        bare_arr_path.to_str().expect("utf8 path"),
    ]);
    let metrics_bare_arr: serde_json::Value =
        serde_json::from_str(&out_bare_arr).expect("parse bare array metrics json");
    let caf_bare_arr = metrics_bare_arr["cluster_area_faithfulness"]
        .as_f64()
        .expect("cluster_area_faithfulness float");
    assert!((caf_bare_arr - caf_json).abs() < 1e-12);

    let out_empty_targets = run_egraph(&[
        "metrics",
        "--dataset",
        "karate",
        "--layout",
        layout_path.to_str().expect("utf8 path"),
        "--targets",
        "",
    ]);
    let metrics_empty: serde_json::Value =
        serde_json::from_str(&out_empty_targets).expect("parse empty targets json");
    assert!(metrics_empty["scale_normalized_stress"].is_null());
    assert!(metrics_empty["cluster_area_faithfulness"].is_null());

    let _ = fs::remove_dir_all(&dir);
}
