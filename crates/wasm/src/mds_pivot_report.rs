//! `PivotMdsReport`, `PivotMdsReportResult`, and pivot-major execution helpers for WebAssembly `PivotMds`.

use egraph::core::{CsrGraph, Layout2d, Layout3d, LayoutNd};
use egraph::linalg::{PivotMds, PivotMdsConfig, PivotMdsReport};
use wasm_bindgen::prelude::*;

use crate::enums::TargetKind;
use crate::js_convert::{core_err_to_js, parse_non_negative_usize};
use crate::layout_buffers::{JsLayout2d, JsLayoutNd};
use crate::layout3d::JsLayout3d;
use crate::pivot_dist_parse::JsPivotDistBuf;

#[derive(Debug, Clone)]
pub(crate) struct PivotDistSource {
    pub(crate) buf: JsPivotDistBuf,
    pub(crate) num_nodes: usize,
    pub(crate) num_pivots: usize,
}

#[derive(Debug, Clone)]
pub(crate) enum PivotMdsLayoutOut {
    Dim2(Layout2d<f32>),
    Dim3(Layout3d<f32>),
    DimN(LayoutNd<f32>),
}

impl PivotMdsLayoutOut {
    pub(crate) fn into_js(self) -> JsValue {
        match self {
            Self::Dim2(l) => JsLayout2d::from_layout2d(&l).into(),
            Self::Dim3(l) => JsLayout3d::from_layout3d(&l).into(),
            Self::DimN(l) => JsLayoutNd::from_inner(l).into(),
        }
    }
}

/// Spectral summary returned by `PivotMds.generateWithReport()`.
#[wasm_bindgen(js_name = PivotMdsReport)]
#[derive(Debug, Clone, PartialEq)]
pub struct JsPivotMdsReport {
    inner: PivotMdsReport,
}

impl JsPivotMdsReport {
    pub(crate) fn from_core(inner: PivotMdsReport) -> Self {
        Self { inner }
    }
}

#[wasm_bindgen(js_class = PivotMdsReport)]
impl JsPivotMdsReport {
    /// Returns descending Gram-matrix eigenvalues of $C^T C$ (`Float64Array`).
    pub fn eigenvalues(&self) -> Vec<f64> {
        self.inner.eigenvalues.clone()
    }

    /// Returns the 2D spectral metric embeddability ratio $\rho_{2\mathrm{D}} \in [0, 1]$.
    #[wasm_bindgen(getter, js_name = embeddability2d)]
    pub fn embeddability_2d(&self) -> f64 {
        self.inner.embeddability_2d
    }

    /// Returns the fraction of positive Gram-matrix variance explained by the top `dims` modes.
    #[wasm_bindgen(js_name = explainedVarianceRatio)]
    pub fn explained_variance_ratio(&self, dims: f64) -> Result<f64, JsValue> {
        let d = parse_non_negative_usize(dims, "dims")?;
        Ok(self.inner.explained_variance_ratio(d))
    }
}

/// Combined layout and spectral report returned by `PivotMds.generateWithReport()`.
#[wasm_bindgen(js_name = PivotMdsReportResult)]
#[derive(Debug, Clone)]
pub struct JsPivotMdsReportResult {
    layout: PivotMdsLayoutOut,
    report: PivotMdsReport,
}

impl JsPivotMdsReportResult {
    pub(crate) fn new(layout: PivotMdsLayoutOut, report: PivotMdsReport) -> Self {
        Self { layout, report }
    }
}

#[wasm_bindgen(js_class = PivotMdsReportResult)]
impl JsPivotMdsReportResult {
    /// Returns the generated `Layout2d`, `Layout3d`, or `LayoutNd`.
    pub fn layout(&self) -> JsValue {
        self.layout.clone().into_js()
    }

    /// Returns the spectral `PivotMdsReport`.
    pub fn report(&self) -> JsPivotMdsReport {
        JsPivotMdsReport::from_core(self.report.clone())
    }
}

macro_rules! run_pivot_from_dist {
    ($layout_ty:ty, $src:expr, $cfg:expr) => {
        match &$src.buf {
            JsPivotDistBuf::F64(d) => PivotMds::<$layout_ty, f64>::from_pivot_distances(
                d,
                $src.num_nodes,
                $src.num_pivots,
            )
            .with_config($cfg)
            .generate_with_report(),
            JsPivotDistBuf::U32(d) => PivotMds::<$layout_ty, f64>::from_pivot_distances_u32(
                d,
                $src.num_nodes,
                $src.num_pivots,
            )
            .with_config($cfg)
            .generate_with_report(),
            JsPivotDistBuf::U16(d) => PivotMds::<$layout_ty, f64>::from_pivot_distances_u16(
                d,
                $src.num_nodes,
                $src.num_pivots,
            )
            .with_config($cfg)
            .generate_with_report(),
            JsPivotDistBuf::U8(d) => PivotMds::<$layout_ty, f64>::from_pivot_distances_u8(
                d,
                $src.num_nodes,
                $src.num_pivots,
            )
            .with_config($cfg)
            .generate_with_report(),
        }
    };
}

pub(crate) fn run_pivot_mds_graph(
    target: TargetKind,
    graph: &CsrGraph<f32>,
    pivots: Option<&[u32]>,
    cfg: PivotMdsConfig,
) -> Result<(PivotMdsLayoutOut, PivotMdsReport), JsValue> {
    match target {
        TargetKind::Layout2d => {
            let mut generator = PivotMds::<Layout2d<f32>, f32>::from_config(graph, cfg);
            if let Some(p) = pivots {
                generator = generator.with_pivots(p);
            }
            let (l, r) = generator.generate_with_report().map_err(core_err_to_js)?;
            Ok((PivotMdsLayoutOut::Dim2(l), r))
        }
        TargetKind::Layout3d => {
            let mut generator = PivotMds::<Layout3d<f32>, f32>::from_config(graph, cfg);
            if let Some(p) = pivots {
                generator = generator.with_pivots(p);
            }
            let (l, r) = generator.generate_with_report().map_err(core_err_to_js)?;
            Ok((PivotMdsLayoutOut::Dim3(l), r))
        }
        TargetKind::LayoutNd => {
            let mut generator = PivotMds::<LayoutNd<f32>, f32>::from_config(graph, cfg);
            if let Some(p) = pivots {
                generator = generator.with_pivots(p);
            }
            let (l, r) = generator.generate_with_report().map_err(core_err_to_js)?;
            Ok((PivotMdsLayoutOut::DimN(l), r))
        }
        TargetKind::Manifold2d => unreachable!(),
    }
}

pub(crate) fn run_pivot_mds_dist(
    target: TargetKind,
    src: &PivotDistSource,
    cfg: PivotMdsConfig,
) -> Result<(PivotMdsLayoutOut, PivotMdsReport), JsValue> {
    match target {
        TargetKind::Layout2d => {
            let (l, r) = run_pivot_from_dist!(Layout2d<f32>, src, cfg).map_err(core_err_to_js)?;
            Ok((PivotMdsLayoutOut::Dim2(l), r))
        }
        TargetKind::Layout3d => {
            let (l, r) = run_pivot_from_dist!(Layout3d<f32>, src, cfg).map_err(core_err_to_js)?;
            Ok((PivotMdsLayoutOut::Dim3(l), r))
        }
        TargetKind::LayoutNd => {
            let (l, r) = run_pivot_from_dist!(LayoutNd<f32>, src, cfg).map_err(core_err_to_js)?;
            Ok((PivotMdsLayoutOut::DimN(l), r))
        }
        TargetKind::Manifold2d => unreachable!(),
    }
}
