//! Space-filling curve (`SfcLayout`) layout generator bindings (`LayoutGenerator`).

use std::sync::Arc;

use egraph::core::{Graph, LayoutGenerator};
use egraph::layout::{SfcConfig, SfcLayout};
use numpy::PyArray1;
use pyo3::prelude::*;

use crate::csr_graph::PyGraph;
use crate::enums::{PyDtype, PySfcCurveKind};
use crate::errors::{core_error_to_py, invalid_input_err};
use crate::ffi_convert::{ScalarDtype, StrictF64, StrictU64, StrictUsize};
use crate::layout_buffers::PyLayout2d;

/// Community-ordered Space-Filling Curve (`SFC`) layout generator implementing `LayoutGenerator`.
///
/// Follows the space-filling curve graph layout approach of Muelder & Ma (*IEEE TVCG*, 2008),
/// precomputing a hierarchical Louvain community vertex ordering and mapping ranks injectively
/// onto a `2^k x 2^k` Hilbert or Morton (`SfcCurveKind.Hilbert` / `SfcCurveKind.Morton`) grid
/// inside `[-scale / 2, scale / 2]^2`, guaranteeing zero vertex co-location in both
/// `Dtype.Float64` and `Dtype.Float32` while releasing the Python GIL.
#[pyclass(name = "SfcLayout", module = "egraph._core")]
pub struct PySfcLayout {
    graph: Arc<Graph<f64>>,
    config: SfcConfig,
    vertex_order: Vec<u32>,
    dtype: ScalarDtype,
}

#[pymethods]
impl PySfcLayout {
    #[new]
    #[pyo3(
        signature = (graph, *, curve = None, scale = StrictF64(SfcConfig::default().scale), resolution_order = None, max_order = StrictUsize(SfcConfig::default().max_order as usize), seed = StrictU64(SfcConfig::default().seed), dtype = None),
        text_signature = "(graph, *, curve=None, scale=100.0, resolution_order=None, max_order=15, seed=42, dtype=None)"
    )]
    fn new(
        graph: &PyGraph,
        curve: Option<PySfcCurveKind>,
        scale: StrictF64,
        resolution_order: Option<StrictUsize>,
        max_order: StrictUsize,
        seed: StrictU64,
        dtype: Option<ScalarDtype>,
    ) -> PyResult<Self> {
        let parsed_curve = curve.unwrap_or(PySfcCurveKind::Hilbert).to_core();
        let dtype = dtype.unwrap_or(ScalarDtype::F64);
        let max_ord = u32::try_from(max_order.0).map_err(|_| {
            invalid_input_err(format!(
                "SfcConfig::max_order must fit u32, got {}",
                max_order.0
            ))
        })?;
        let res_order = match resolution_order {
            Some(ord) => Some(u32::try_from(ord.0).map_err(|_| {
                invalid_input_err(format!(
                    "SfcConfig::resolution_order must fit u32, got {}",
                    ord.0
                ))
            })?),
            None => None,
        };
        let cfg = SfcConfig::new()
            .with_curve(parsed_curve)
            .with_scale(scale.0)
            .with_resolution_order(res_order)
            .with_max_order(max_ord)
            .with_seed(seed.0);
        cfg.validate().map_err(core_error_to_py)?;
        let g = Arc::new(graph.inner().into_owned());
        // Validate capacity up front by generating a lightweight dry check on order / graph weights.
        if let Some(ord) = res_order {
            let total_cells = 1u64 << (2 * ord.min(31));
            if (g.num_nodes() as u64) > total_cells {
                return Err(invalid_input_err(format!(
                    "SfcConfig::resolution_order={ord} provides {total_cells} cells, insufficient for {} vertices",
                    g.num_nodes()
                )));
            }
        }
        Ok(Self {
            graph: g,
            config: cfg,
            vertex_order: Vec::new(),
            dtype,
        })
    }

    /// Generate a 2D Space-Filling Curve `Layout2d` while releasing the Python GIL.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn generate(&mut self, py: Python<'_>) -> PyResult<PyLayout2d> {
        let g = Arc::clone(&self.graph);
        let cfg = self.config.clone();
        match self.dtype {
            ScalarDtype::F64 => {
                let (layout, order) = py
                    .detach(|| {
                        let mut generator = SfcLayout::<f64, f64>::from_config(&*g, cfg);
                        let layout = generator.generate()?;
                        let order = generator.vertex_order().to_vec();
                        Ok::<_, egraph::core::CoreError>((layout, order))
                    })
                    .map_err(core_error_to_py)?;
                self.vertex_order = order;
                Ok(PyLayout2d::from_f64_layout(&layout))
            }
            ScalarDtype::F32 => {
                let (layout, order) = py
                    .detach(|| {
                        let mut generator = SfcLayout::<f32, f64>::from_config(&*g, cfg);
                        let layout = generator.generate()?;
                        let order = generator.vertex_order().to_vec();
                        Ok::<_, egraph::core::CoreError>((layout, order))
                    })
                    .map_err(core_error_to_py)?;
                self.vertex_order = order;
                Ok(PyLayout2d::from_f32_layout(&layout))
            }
        }
    }

    /// Return a `uint32` NumPy copy of the community-ordered vertex permutation along the curve.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn vertex_order<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.vertex_order)
    }

    #[getter]
    fn num_nodes(&self) -> usize {
        self.graph.num_nodes()
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.dtype.to_py()
    }

    fn __repr__(&self) -> String {
        format!(
            "SfcLayout(num_nodes={}, scale={}, dtype={})",
            self.num_nodes(),
            self.config.scale,
            self.dtype().repr_str()
        )
    }
}
