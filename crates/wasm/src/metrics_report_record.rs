//! Plain JavaScript record serialization (`toRecord`) for `MetricReport`.

use wasm_bindgen::prelude::*;

use crate::js_convert::{set_f64_prop, set_js_prop};
use crate::metrics_cluster_rta::JsClusterAreaReport;
use crate::metrics_crossings::{JsCrossingPair, JsLayoutDegeneracy};
use crate::metrics_non_euclidean_crossings::JsTorusCrossing;
use crate::metrics_report::JsMetricReport;

#[wasm_bindgen(js_class = MetricReport)]
impl JsMetricReport {
    /// Converts requested metrics into a plain JavaScript object without requiring `serde`.
    #[wasm_bindgen(js_name = toRecord)]
    pub fn to_record(&self) -> Result<js_sys::Object, JsValue> {
        let inner = self.inner();
        let obj = js_sys::Object::new();
        let b = inner.baseline_metrics();
        let entries: [(&str, Option<f64>); 58] = [
            ("scaleNormalizedStress", inner.scale_normalized_stress),
            (
                "sampledScaleNormalizedStress",
                inner.sampled_scale_normalized_stress,
            ),
            ("geodesicDistortion", inner.geodesic_distortion),
            ("crossingNumber", inner.crossing_number.map(|v| v as f64)),
            ("crossingAngle", inner.crossing_angle),
            ("sampledCrossingNumber", inner.sampled_crossing_number),
            ("crosslessness", inner.crosslessness),
            ("sampledCrosslessness", inner.sampled_crosslessness),
            (
                "torusCrossingNumber",
                inner.torus_crossing_number.map(|v| v as f64),
            ),
            (
                "neighborhoodPreservation1Hop",
                inner.neighborhood_preservation_1hop,
            ),
            (
                "neighborhoodPreservation1HopMacro",
                inner.neighborhood_preservation_1hop_macro,
            ),
            (
                "neighborhoodPreservation2Hop",
                inner.neighborhood_preservation_2hop,
            ),
            ("sampledNp1", inner.sampled_np1),
            ("sampledNp1Macro", inner.sampled_np1_macro),
            ("sampledNp2", inner.sampled_np2),
            ("gabrielGraphProperty", inner.gabriel_graph_property),
            ("nodeResolution", inner.node_resolution),
            (
                "relativeNeighborhoodPreservation",
                inner.relative_neighborhood_preservation,
            ),
            ("gabrielGraphPreservation", inner.gabriel_graph_preservation),
            (
                "degreeRelativeNeighborhoodPreservation",
                inner.degree_relative_neighborhood_preservation,
            ),
            (
                "sampledDegreeRelativeNeighborhoodPreservation",
                inner.sampled_degree_relative_neighborhood_preservation,
            ),
            (
                "degreeGabrielGraphPreservation",
                inner.degree_gabriel_graph_preservation,
            ),
            (
                "degreeConstrainedRelativeNeighborhoodPreservation",
                inner.degree_constrained_relative_neighborhood_preservation,
            ),
            (
                "degreeConstrainedGabrielGraphPreservation",
                inner.degree_constrained_gabriel_graph_preservation,
            ),
            ("aspectRatio", inner.aspect_ratio),
            ("angularResolution", inner.angular_resolution),
            ("minimumAngle", inner.minimum_angle),
            ("minimumAngleA1", inner.minimum_angle_a1),
            ("layoutDegeneracy", inner.layout_degeneracy),
            ("idealEdgeLengths", inner.ideal_edge_lengths),
            ("prismSigmaDist", inner.prism_sigma_dist),
            ("prismSigmaDisp", inner.prism_sigma_disp),
            ("adjustedPatchNig", inner.adjusted_patch_nig),
            ("clusterAreaFaithfulness", inner.cluster_area_faithfulness),
            ("landmarkStratifiedRta", inner.landmark_stratified_rta),
            (
                "distanceConsistency",
                b.and_then(|r| r.distance_consistency),
            ),
            (
                "distributionConsistency",
                b.and_then(|r| r.distribution_consistency),
            ),
            (
                "classDensityMeasure",
                b.and_then(|r| r.class_density_measure),
            ),
            (
                "histogramDensityMeasure",
                b.and_then(|r| r.histogram_density_measure),
            ),
            ("sepmeKnng", b.and_then(|r| r.sepme_knng)),
            ("sepmeRng", b.and_then(|r| r.sepme_rng)),
            ("sepmeGab", b.and_then(|r| r.sepme_gab)),
            ("sepmeGong", b.and_then(|r| r.sepme_gong)),
            ("neighborhoodHit", b.and_then(|r| r.neighborhood_hit)),
            ("silhouetteScore", b.and_then(|r| r.silhouette_score)),
            (
                "calinskiHarabaszScore",
                b.and_then(|r| r.calinski_harabasz_score),
            ),
            ("daviesBouldinScore", b.and_then(|r| r.davies_bouldin_score)),
            ("cqKmeansAri", b.and_then(|r| r.cq_kmeans_ari)),
            ("cqKmeansAmi", b.and_then(|r| r.cq_kmeans_ami)),
            ("cqHacHom", b.and_then(|r| r.cq_hac_hom)),
            ("cqHacAmi", b.and_then(|r| r.cq_hac_ami)),
            (
                "pairwiseDistanceOverlapError",
                b.and_then(|r| r.pairwise_distance_overlap_error),
            ),
            ("sprawlterNn", b.and_then(|r| r.sprawlter_nn)),
            ("norOoNni", b.and_then(|r| r.nor_oo_nni)),
            ("norSpChA", b.and_then(|r| r.nor_sp_ch_a)),
            ("norGsBbIar", b.and_then(|r| r.nor_gs_bb_iar)),
            ("norNmDmImse", b.and_then(|r| r.nor_nm_dm_imse)),
            ("norElRsd", b.and_then(|r| r.nor_el_rsd)),
        ];
        for (key, maybe_val) in entries {
            if let Some(val) = maybe_val {
                set_f64_prop(&obj, key, val)?;
            }
        }
        if let Some(pairs) = inner.crossing_edges.as_ref() {
            let arr = js_sys::Array::new_with_length(pairs.len() as u32);
            for (idx, p) in pairs.iter().enumerate() {
                arr.set(
                    idx as u32,
                    JsCrossingPair::from_inner(p.clone()).to_record()?.into(),
                );
            }
            set_js_prop(&obj, "crossingEdges", &arr.into())?;
        }
        if let Some(pairs) = inner.crossing_edges_torus.as_ref() {
            let arr = js_sys::Array::new_with_length(pairs.len() as u32);
            for (idx, p) in pairs.iter().enumerate() {
                arr.set(
                    idx as u32,
                    JsTorusCrossing::from_inner(p.clone()).to_record()?.into(),
                );
            }
            set_js_prop(&obj, "crossingEdgesTorus", &arr.into())?;
        }
        if let Some(deg) = inner.layout_degeneracy_detail.as_ref() {
            let rec = JsLayoutDegeneracy::from_inner(deg.clone()).to_record()?;
            set_js_prop(&obj, "layoutDegeneracyDetail", &rec.into())?;
        }
        if let Some(car) = inner.cluster_area_report.as_ref() {
            let rec = JsClusterAreaReport::from_report(car.clone()).to_record()?;
            set_js_prop(&obj, "clusterAreaReport", &rec.into())?;
        }
        Ok(obj)
    }
}
