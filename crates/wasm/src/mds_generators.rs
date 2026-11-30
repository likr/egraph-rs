//! WebAssembly `LayoutGenerator` class bindings for `ClassicalMds`, `PivotMds`, `Hde`, `RdMds`,
//! and `KorenSpectral` across `layout2d`, `layout3d`, and `layoutNd`.

use egraph::core::{CoreError, Layout2d, Layout3d, LayoutGenerator, LayoutNd};
use egraph::linalg::{
    ClassicalMds, ClassicalMdsConfig, Hde, HdeConfig, KorenSpectral, KorenSpectralConfig,
    PivotMdsConfig, RdMdsConfig,
};
use wasm_bindgen::prelude::*;

use crate::csr_graph::JsGraph;
use crate::enums::TargetKind;
use crate::hde::parse_hde_config;
use crate::js_convert::{
    core_err_to_js, invalid_input_err, non_finite_err, parse_non_negative_usize,
    parse_u32_sequence, unsupported_err,
};
use crate::js_options::{
    check_options_arg, get_prop, opt_bool_prop, opt_f64_prop, opt_maybe_usize_prop,
    opt_seed_prop_with_default, opt_target_kind, opt_usize_prop,
};
use crate::layout_buffers::{JsLayout2d, JsLayoutNd};
use crate::layout3d::JsLayout3d;
use crate::linalg_mds::parse_optional_target_std;
use crate::mds_eigenpairs::{
    RdMdsEigenpairsSource, parse_rd_mds_from_eigenpairs, run_rd_mds_eigenpairs, run_rd_mds_graph,
};
use crate::mds_pivot_report::{
    JsPivotMdsReportResult, PivotDistSource, run_pivot_mds_dist, run_pivot_mds_graph,
};
use crate::pivot_dist_parse::{JsPivotDistBuf, parse_pivot_distances};

fn reject_manifold_generator(cls: &str, target: TargetKind) -> Result<(), JsValue> {
    if target == TargetKind::Manifold2d {
        return Err(unsupported_err(format!(
            "{cls} only supports Euclidean targets (Layout2d, Layout3d, LayoutNd), not Manifold2d"
        )));
    }
    Ok(())
}

/// Classical MDS `LayoutGenerator` supporting `"layout2d"`, `"layout3d"`, and `"layoutNd"`.
#[wasm_bindgen(js_name = ClassicalMds)]
#[derive(Debug, Clone)]
pub struct JsClassicalMds {
    target: TargetKind,
    config: ClassicalMdsConfig,
}

#[wasm_bindgen(js_class = ClassicalMds)]
impl JsClassicalMds {
    #[wasm_bindgen(constructor)]
    pub fn new(options: &JsValue) -> Result<JsClassicalMds, JsValue> {
        let mut target = TargetKind::Layout2d;
        let mut config = ClassicalMdsConfig::default();
        if check_options_arg(options, "ClassicalMds")? {
            target = opt_target_kind(options, "MdsGenerator")?;
            reject_manifold_generator("ClassicalMds", target)?;
            config.dims = opt_maybe_usize_prop(options, "dims")?;
            config.eig_eps = opt_f64_prop(options, "eigEps", config.eig_eps)?;
            config.tol = opt_f64_prop(options, "tol", config.tol)?;
            config.max_sweeps = opt_usize_prop(options, "maxSweeps", config.max_sweeps)?;
        }
        Ok(Self { target, config })
    }

    pub fn generate(&self, graph: &JsGraph) -> Result<JsValue, JsValue> {
        match self.target {
            TargetKind::Layout2d => {
                let l = ClassicalMds::<Layout2d<f32>, f32>::from_config(
                    graph.inner(),
                    self.config.clone(),
                )
                .generate()
                .map_err(core_err_to_js)?;
                Ok(JsLayout2d::from_layout2d(&l).into())
            }
            TargetKind::Layout3d => {
                let l = ClassicalMds::<Layout3d<f32>, f32>::from_config(
                    graph.inner(),
                    self.config.clone(),
                )
                .generate()
                .map_err(core_err_to_js)?;
                Ok(JsLayout3d::from_layout3d(&l).into())
            }
            TargetKind::LayoutNd => {
                let l = ClassicalMds::<LayoutNd<f32>, f32>::from_config(
                    graph.inner(),
                    self.config.clone(),
                )
                .generate()
                .map_err(core_err_to_js)?;
                Ok(JsLayoutNd::from_inner(l).into())
            }
            TargetKind::Manifold2d => unreachable!(),
        }
    }
}

/// Core-First MaxMin PivotMDS `LayoutGenerator` supporting `"layout2d"`, `"layout3d"`, and `"layoutNd"`.
#[wasm_bindgen(js_name = PivotMds)]
#[derive(Debug, Clone)]
pub struct JsPivotMds {
    target: TargetKind,
    config: PivotMdsConfig,
    pivots: Option<Vec<u32>>,
    dist_source: Option<PivotDistSource>,
}

#[wasm_bindgen(js_class = PivotMds)]
impl JsPivotMds {
    #[wasm_bindgen(constructor)]
    pub fn new(options: &JsValue) -> Result<JsPivotMds, JsValue> {
        let mut target = TargetKind::Layout2d;
        let mut config = PivotMdsConfig::default();
        let mut pivots = None;
        if check_options_arg(options, "PivotMds")? {
            target = opt_target_kind(options, "MdsGenerator")?;
            reject_manifold_generator("PivotMds", target)?;
            config.dims = opt_maybe_usize_prop(options, "dims")?;
            config.num_pivots = opt_usize_prop(options, "numPivots", config.num_pivots)?;
            config.min_degree = opt_usize_prop(options, "minDegree", config.min_degree)?;
            config.tile_nodes = opt_usize_prop(options, "tileNodes", config.tile_nodes)?;
            config.seed = opt_seed_prop_with_default(options, config.seed)?;
            let ts_val = get_prop(options, "targetStd")?;
            if !ts_val.is_undefined() {
                config.target_std = parse_optional_target_std(&ts_val)?;
            }
            let piv_val = get_prop(options, "pivots")?;
            if !piv_val.is_undefined() && !piv_val.is_null() {
                pivots = Some(parse_u32_sequence(&piv_val, "pivots")?);
            }
        }
        config.validate().map_err(core_err_to_js)?;
        Ok(Self {
            target,
            config,
            pivots,
            dist_source: None,
        })
    }

    /// Constructs a `PivotMds` generator from a flat pivot-major `(numPivots * numNodes)`
    /// distance buffer (`Float64Array`, `Uint32Array`, `Uint16Array`, `Uint8Array`, or `number[]`).
    #[wasm_bindgen(js_name = fromPivotDistances)]
    pub fn from_pivot_distances(
        pivot_distances_kn: &JsValue,
        num_nodes: f64,
        num_pivots: f64,
        options: &JsValue,
    ) -> Result<JsPivotMds, JsValue> {
        let n = parse_non_negative_usize(num_nodes, "numNodes")?;
        let k = parse_non_negative_usize(num_pivots, "numPivots")?;
        if k == 0 {
            return Err(invalid_input_err("numPivots must be >= 1"));
        }
        let expected = k
            .checked_mul(n)
            .ok_or_else(|| invalid_input_err("pivotDistancesKn size overflow"))?;
        let buf = parse_pivot_distances(pivot_distances_kn, "pivotDistancesKn")?;
        if buf.len() != expected {
            return Err(core_err_to_js(CoreError::dimension_mismatch(
                expected,
                buf.len(),
                "PivotMds::fromPivotDistances::pivotDistancesKn",
            )));
        }
        if let JsPivotDistBuf::F64(ref vals) = buf {
            for &d in vals {
                if d.is_nan() {
                    return Err(non_finite_err(
                        "PivotMds.fromPivotDistances: pivotDistancesKn contains NaN",
                    ));
                }
                if d < 0.0 {
                    return Err(invalid_input_err(
                        "PivotMds.fromPivotDistances: pivotDistancesKn entries must be >= 0",
                    ));
                }
            }
        }
        let mut target = TargetKind::Layout2d;
        let mut config = PivotMdsConfig::default().with_num_pivots(k);
        if check_options_arg(options, "PivotMds.fromPivotDistances")? {
            target = opt_target_kind(options, "MdsGenerator")?;
            reject_manifold_generator("PivotMds", target)?;
            config.dims = opt_maybe_usize_prop(options, "dims")?;
            config.tile_nodes = opt_usize_prop(options, "tileNodes", config.tile_nodes)?;
            config.seed = opt_seed_prop_with_default(options, config.seed)?;
            let ts_val = get_prop(options, "targetStd")?;
            if !ts_val.is_undefined() {
                config.target_std = parse_optional_target_std(&ts_val)?;
            }
        }
        config.validate().map_err(core_err_to_js)?;
        Ok(Self {
            target,
            config,
            pivots: None,
            dist_source: Some(PivotDistSource {
                buf,
                num_nodes: n,
                num_pivots: k,
            }),
        })
    }

    #[wasm_bindgen(js_name = _generateGraph)]
    pub fn generate_graph(&self, graph: &JsGraph) -> Result<JsValue, JsValue> {
        let (layout, _) = self.generate_inner(Some(graph))?;
        Ok(layout.into_js())
    }

    #[wasm_bindgen(js_name = _generateDist)]
    pub fn generate_dist(&self) -> Result<JsValue, JsValue> {
        let (layout, _) = self.generate_inner(None)?;
        Ok(layout.into_js())
    }

    #[wasm_bindgen(js_name = _generateWithReportGraph)]
    pub fn generate_with_report_graph(
        &self,
        graph: &JsGraph,
    ) -> Result<JsPivotMdsReportResult, JsValue> {
        let (layout, report) = self.generate_inner(Some(graph))?;
        Ok(JsPivotMdsReportResult::new(layout, report))
    }

    #[wasm_bindgen(js_name = _generateWithReportDist)]
    pub fn generate_with_report_dist(&self) -> Result<JsPivotMdsReportResult, JsValue> {
        let (layout, report) = self.generate_inner(None)?;
        Ok(JsPivotMdsReportResult::new(layout, report))
    }
}

impl JsPivotMds {
    /// Rust-side helper for `wasm_bindgen_test` suites accepting an optional borrowed `JsGraph`.
    pub fn generate(&self, graph: Option<&JsGraph>) -> Result<JsValue, JsValue> {
        let (layout, _) = self.generate_inner(graph)?;
        Ok(layout.into_js())
    }

    /// Rust-side helper for `wasm_bindgen_test` suites accepting an optional borrowed `JsGraph`.
    pub fn generate_with_report(
        &self,
        graph: Option<&JsGraph>,
    ) -> Result<JsPivotMdsReportResult, JsValue> {
        let (layout, report) = self.generate_inner(graph)?;
        Ok(JsPivotMdsReportResult::new(layout, report))
    }

    fn generate_inner(
        &self,
        graph: Option<&JsGraph>,
    ) -> Result<
        (
            crate::mds_pivot_report::PivotMdsLayoutOut,
            egraph::linalg::PivotMdsReport,
        ),
        JsValue,
    > {
        match (&self.dist_source, graph) {
            (Some(src), None) => run_pivot_mds_dist(self.target, src, self.config.clone()),
            (Some(_), Some(_)) => Err(invalid_input_err(
                "PivotMds.fromPivotDistances().generate() does not accept a graph argument",
            )),
            (None, Some(g)) => run_pivot_mds_graph(
                self.target,
                g.inner(),
                self.pivots.as_deref(),
                self.config.clone(),
            ),
            (None, None) => Err(invalid_input_err(
                "PivotMds.generate(graph) requires a Graph argument unless constructed via PivotMds.fromPivotDistances",
            )),
        }
    }
}

/// Harel-Koren High-Dimensional Embedding (`HDE`) `LayoutGenerator` supporting
/// `"layout2d"`, `"layout3d"`, and `"layoutNd"`.
#[wasm_bindgen(js_name = Hde)]
#[derive(Debug, Clone)]
pub struct JsHde {
    target: TargetKind,
    config: HdeConfig,
    pivots: Option<Vec<u32>>,
}

#[wasm_bindgen(js_class = Hde)]
impl JsHde {
    #[wasm_bindgen(constructor)]
    pub fn new(options: &JsValue) -> Result<JsHde, JsValue> {
        let mut target = TargetKind::Layout2d;
        if check_options_arg(options, "Hde")? {
            target = opt_target_kind(options, "MdsGenerator")?;
            reject_manifold_generator("Hde", target)?;
        }
        let (config, pivots) = parse_hde_config(options, true, "Hde")?;
        Ok(Self {
            target,
            config,
            pivots,
        })
    }

    pub fn generate(&self, graph: &JsGraph) -> Result<JsValue, JsValue> {
        match self.target {
            TargetKind::Layout2d => {
                let mut generator =
                    Hde::<Layout2d<f32>, f32>::from_config(graph.inner(), self.config.clone());
                if let Some(ref p) = self.pivots {
                    generator = generator.with_pivots(p);
                }
                let l = generator.generate().map_err(core_err_to_js)?;
                Ok(JsLayout2d::from_layout2d(&l).into())
            }
            TargetKind::Layout3d => {
                let mut generator =
                    Hde::<Layout3d<f32>, f32>::from_config(graph.inner(), self.config.clone());
                if let Some(ref p) = self.pivots {
                    generator = generator.with_pivots(p);
                }
                let l = generator.generate().map_err(core_err_to_js)?;
                Ok(JsLayout3d::from_layout3d(&l).into())
            }
            TargetKind::LayoutNd => {
                let mut generator =
                    Hde::<LayoutNd<f32>, f32>::from_config(graph.inner(), self.config.clone());
                if let Some(ref p) = self.pivots {
                    generator = generator.with_pivots(p);
                }
                let l = generator.generate().map_err(core_err_to_js)?;
                Ok(JsLayoutNd::from_inner(l).into())
            }
            TargetKind::Manifold2d => unreachable!(),
        }
    }
}

/// Resistance-Distance MDS (`RdMds`, Onoue 2026) `LayoutGenerator` supporting
/// `TargetKind.Layout2d`, `TargetKind.Layout3d`, and `TargetKind.LayoutNd`.
#[wasm_bindgen(js_name = RdMds)]
#[derive(Debug, Clone)]
pub struct JsRdMds {
    target: TargetKind,
    config: RdMdsConfig,
    eigen_source: Option<RdMdsEigenpairsSource>,
}

#[wasm_bindgen(js_class = RdMds)]
impl JsRdMds {
    #[wasm_bindgen(constructor)]
    pub fn new(options: &JsValue) -> Result<JsRdMds, JsValue> {
        let mut target = TargetKind::Layout2d;
        let mut config = RdMdsConfig::default();
        if check_options_arg(options, "RdMds")? {
            target = opt_target_kind(options, "MdsGenerator")?;
            reject_manifold_generator("RdMds", target)?;
            config.dims = opt_maybe_usize_prop(options, "dims")?;
            config.eig_eps = opt_f64_prop(options, "eigEps", config.eig_eps)?;
            config.tol = opt_f64_prop(options, "tol", config.tol)?;
            config.max_iters = opt_usize_prop(options, "maxIterations", config.max_iters)?;
            config.seed = opt_seed_prop_with_default(options, config.seed)?;
            config.degree_normalize =
                opt_bool_prop(options, "degreeNormalize", config.degree_normalize)?;
            let ts_val = get_prop(options, "targetStd")?;
            if !ts_val.is_undefined() {
                config.target_std = parse_optional_target_std(&ts_val)?;
            }
        }
        Ok(Self {
            target,
            config,
            eigen_source: None,
        })
    }

    /// Constructs an `RdMds` generator from precomputed smallest nontrivial symmetric-Laplacian
    /// eigenpairs `(lambdas, vectors, invSqrtDeg?, options?)`.
    #[wasm_bindgen(js_name = fromEigenpairs)]
    pub fn from_eigenpairs(
        lambdas: &JsValue,
        vectors: &JsValue,
        inv_sqrt_deg_or_options: &JsValue,
        options: &JsValue,
    ) -> Result<JsRdMds, JsValue> {
        let (target, config, src) =
            parse_rd_mds_from_eigenpairs(lambdas, vectors, inv_sqrt_deg_or_options, options)?;
        Ok(Self {
            target,
            config,
            eigen_source: Some(src),
        })
    }

    #[wasm_bindgen(js_name = _generateGraph)]
    pub fn generate_graph(&self, graph: &JsGraph) -> Result<JsValue, JsValue> {
        self.generate_inner(Some(graph))
    }

    #[wasm_bindgen(js_name = _generateEigenpairs)]
    pub fn generate_eigenpairs(&self) -> Result<JsValue, JsValue> {
        self.generate_inner(None)
    }
}

impl JsRdMds {
    /// Rust-side helper for `wasm_bindgen_test` suites accepting an optional borrowed `JsGraph`.
    pub fn generate(&self, graph: Option<&JsGraph>) -> Result<JsValue, JsValue> {
        self.generate_inner(graph)
    }

    fn generate_inner(&self, graph: Option<&JsGraph>) -> Result<JsValue, JsValue> {
        match (&self.eigen_source, graph) {
            (Some(src), None) => run_rd_mds_eigenpairs(self.target, src, self.config.clone()),
            (Some(_), Some(_)) => Err(invalid_input_err(
                "RdMds.fromEigenpairs().generate() does not accept a graph argument",
            )),
            (None, Some(g)) => run_rd_mds_graph(self.target, g.inner(), self.config.clone()),
            (None, None) => Err(invalid_input_err(
                "RdMds.generate(graph) requires a Graph argument unless constructed via RdMds.fromEigenpairs",
            )),
        }
    }
}

/// Koren degree-normalized spectral `LayoutGenerator` supporting
/// `"layout2d"`, `"layout3d"`, and `"layoutNd"`.
#[wasm_bindgen(js_name = KorenSpectral)]
#[derive(Debug, Clone)]
pub struct JsKorenSpectral {
    target: TargetKind,
    config: KorenSpectralConfig,
}

#[wasm_bindgen(js_class = KorenSpectral)]
impl JsKorenSpectral {
    #[wasm_bindgen(constructor)]
    pub fn new(options: &JsValue) -> Result<JsKorenSpectral, JsValue> {
        let mut target = TargetKind::Layout2d;
        let mut config = KorenSpectralConfig::default();
        if check_options_arg(options, "KorenSpectral")? {
            target = opt_target_kind(options, "MdsGenerator")?;
            reject_manifold_generator("KorenSpectral", target)?;
            config.dims = opt_maybe_usize_prop(options, "dims")?;
            let ts_val = get_prop(options, "targetStd")?;
            if !ts_val.is_undefined() {
                config.target_std = parse_optional_target_std(&ts_val)?;
            }
            config.tol = opt_f64_prop(options, "tol", config.tol)?;
            config.max_iters = opt_usize_prop(options, "maxIterations", config.max_iters)?;
            config.seed = opt_seed_prop_with_default(options, config.seed)?;
        }
        if !config.tol.is_finite() || config.tol <= 0.0 {
            return Err(invalid_input_err(
                "tol must be finite and strictly positive",
            ));
        }
        if config.max_iters == 0 {
            return Err(invalid_input_err("maxIterations must be >= 1"));
        }
        Ok(Self { target, config })
    }

    pub fn generate(&self, graph: &JsGraph) -> Result<JsValue, JsValue> {
        match self.target {
            TargetKind::Layout2d => {
                let l = KorenSpectral::<Layout2d<f32>, f32>::from_config(
                    graph.inner(),
                    self.config.clone(),
                )
                .generate()
                .map_err(core_err_to_js)?;
                Ok(JsLayout2d::from_layout2d(&l).into())
            }
            TargetKind::Layout3d => {
                let l = KorenSpectral::<Layout3d<f32>, f32>::from_config(
                    graph.inner(),
                    self.config.clone(),
                )
                .generate()
                .map_err(core_err_to_js)?;
                Ok(JsLayout3d::from_layout3d(&l).into())
            }
            TargetKind::LayoutNd => {
                let l = KorenSpectral::<LayoutNd<f32>, f32>::from_config(
                    graph.inner(),
                    self.config.clone(),
                )
                .generate()
                .map_err(core_err_to_js)?;
                Ok(JsLayoutNd::from_inner(l).into())
            }
            TargetKind::Manifold2d => unreachable!(),
        }
    }
}
