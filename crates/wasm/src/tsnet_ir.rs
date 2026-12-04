//! Affinity intermediate representation and edge-count accessors for `TsNetSolver`.

use egraph::neighborhood::SparseProbabilities;
use wasm_bindgen::prelude::*;

use crate::js_convert::{core_err_to_js, parse_non_negative_usize};
use crate::neighborhood_types::JsSparseProbabilities;
use crate::tsnet::{JsTsNetSolver, TsNetInner};

#[wasm_bindgen(js_class = TsNetSolver)]
impl JsTsNetSolver {
    /// Returns the symmetric CSR `SparseProbabilities` when backed by explicit CSR
    /// (`pure2Hop`, `fromKnn`, `fromProbabilities`, `fromGraphPartialBfs`, `lTsnet`), or
    /// `undefined` when backed by factorized 1+2-hop affinities (`fromGraphRowNormalized`,
    /// `rnTsnet`, `rnTsnetFast`, `graphTsne`).
    #[wasm_bindgen(js_name = probabilitiesCsr)]
    pub fn probabilities_csr(&self) -> Result<Option<JsSparseProbabilities>, JsValue> {
        let Some((indptr, indices, p_vals)) = (match self.inner() {
            TsNetInner::Dim2(s) => s.probabilities_csr(),
            TsNetInner::Dim3(s) => s.probabilities_csr(),
            TsNetInner::DimN(s) => s.probabilities_csr(),
            TsNetInner::Manifold(s) => s.probabilities_csr(),
        }) else {
            return Ok(None);
        };
        let n = self.num_nodes();
        let inner =
            SparseProbabilities::from_csr(n, indptr.to_vec(), indices.to_vec(), p_vals.to_vec())
                .map_err(core_err_to_js)?;
        Ok(Some(JsSparseProbabilities::from_inner(inner)))
    }

    /// Explicitly expands the solver's high-dimensional affinities into `SparseProbabilities`
    /// (for coarse-to-fine schedules, expands the full fine matrix).
    #[wasm_bindgen(js_name = toSparseProbabilities)]
    pub fn to_sparse_probabilities(&self) -> Result<JsSparseProbabilities, JsValue> {
        let inner = match self.inner() {
            TsNetInner::Dim2(s) => s.to_sparse_probabilities(),
            TsNetInner::Dim3(s) => s.to_sparse_probabilities(),
            TsNetInner::DimN(s) => s.to_sparse_probabilities(),
            TsNetInner::Manifold(s) => s.to_sparse_probabilities(),
        }
        .map_err(core_err_to_js)?;
        Ok(JsSparseProbabilities::from_inner(inner))
    }

    /// Expands the active high-dimensional affinities for `stageIdx` into `SparseProbabilities`.
    #[wasm_bindgen(js_name = toStageSparseProbabilities)]
    pub fn to_stage_sparse_probabilities(
        &self,
        stage_idx: f64,
    ) -> Result<JsSparseProbabilities, JsValue> {
        let idx = parse_non_negative_usize(stage_idx, "stageIdx")?;
        let inner = match self.inner() {
            TsNetInner::Dim2(s) => s.to_stage_sparse_probabilities(idx),
            TsNetInner::Dim3(s) => s.to_stage_sparse_probabilities(idx),
            TsNetInner::DimN(s) => s.to_stage_sparse_probabilities(idx),
            TsNetInner::Manifold(s) => s.to_stage_sparse_probabilities(idx),
        }
        .map_err(core_err_to_js)?;
        Ok(JsSparseProbabilities::from_inner(inner))
    }

    /// Returns the number of stored directed non-zero probability entries.
    #[wasm_bindgen(getter, js_name = numEdges)]
    pub fn num_edges(&self) -> usize {
        match self.inner() {
            TsNetInner::Dim2(s) => s.num_edges(),
            TsNetInner::Dim3(s) => s.num_edges(),
            TsNetInner::DimN(s) => s.num_edges(),
            TsNetInner::Manifold(s) => s.num_edges(),
        }
    }

    /// Returns the number of undirected edge pairs represented by this solver.
    #[wasm_bindgen(getter, js_name = numUndirectedEdges)]
    pub fn num_undirected_edges(&self) -> usize {
        match self.inner() {
            TsNetInner::Dim2(s) => s.num_undirected_edges(),
            TsNetInner::Dim3(s) => s.num_undirected_edges(),
            TsNetInner::DimN(s) => s.num_undirected_edges(),
            TsNetInner::Manifold(s) => s.num_undirected_edges(),
        }
    }
}
