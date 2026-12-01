//! One-shot `fCoSE` Phase I + Phase II draft layout generator (`FcoseDraftGenerator`).

use egraph_core::{CoreError, CoreResult, Graph, Layout2d, LayoutGenerator, Scalar};

use crate::compound::{
    CompoundHierarchy, CompoundNodeBounds, CompoundRect, update_compound_bounds_bottom_up,
};

use super::config::FcoseConfig;
use super::constraints::{CompiledConstraints, FcoseConstraints};
use super::procrustes::apply_phase2_procrustes_and_enforce;
use super::spectral::compute_spectral_draft;

/// One-shot `fCoSE` Phase I (compound-aware `PivotMds` spectral draft) + Phase II
/// (Orthogonal Procrustes + constraint enforcement) generator implementing [`LayoutGenerator`].
#[derive(Debug, Clone)]
pub struct FcoseDraftGenerator<S: Scalar = f64> {
    hierarchy: CompoundHierarchy,
    bounds: CompoundNodeBounds<S>,
    config: FcoseConfig<S>,
    compiled: CompiledConstraints,
    edges_simple: Vec<(u32, u32)>,
    num_nodes: usize,
    rects: Vec<CompoundRect<S>>,
}

impl<S: Scalar> FcoseDraftGenerator<S> {
    /// Constructs a validated [`FcoseDraftGenerator`] for `graph`, `hierarchy`, `bounds`,
    /// `constraints`, and `config`.
    pub fn new<W>(
        graph: &Graph<W>,
        hierarchy: CompoundHierarchy,
        bounds: CompoundNodeBounds<S>,
        constraints: FcoseConstraints<S>,
        config: FcoseConfig<S>,
    ) -> CoreResult<Self> {
        config.validate()?;
        let n = graph.num_nodes();
        if hierarchy.num_nodes() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                hierarchy.num_nodes(),
                "FcoseDraftGenerator::hierarchy",
            ));
        }
        bounds.validate()?;
        if bounds.num_nodes() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                bounds.num_nodes(),
                "FcoseDraftGenerator::bounds",
            ));
        }
        let compiled = constraints.validate_and_compile(&hierarchy)?;
        let edges_simple = graph.canonical_undirected_edges();

        Ok(Self {
            hierarchy,
            bounds,
            config,
            compiled,
            edges_simple,
            num_nodes: n,
            rects: vec![CompoundRect::zero(); n],
        })
    }

    /// Returns the most recently computed per-node bounding rectangles.
    #[inline]
    pub fn compound_bounds(&self) -> &[CompoundRect<S>] {
        &self.rects
    }

    /// Returns the expected number of vertices.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    pub(crate) fn generate_with_rects(&mut self) -> CoreResult<Layout2d<S>> {
        if self.num_nodes == 0 {
            self.rects.clear();
            return Ok(Layout2d::zeros(0));
        }
        let dummy_graph =
            Graph::<()>::from_unweighted_edges(self.num_nodes, &self.edges_simple, false, false)?;
        let (mut x, mut y, _) = compute_spectral_draft(
            &dummy_graph,
            &self.hierarchy,
            &self.bounds,
            self.config.ideal_edge_length.to_f64(),
            self.config.sampling_size,
            self.config.seed,
        )?;
        apply_phase2_procrustes_and_enforce(&self.hierarchy, &self.compiled, &mut x, &mut y)?;

        let mut sx: Vec<S> = Vec::with_capacity(self.num_nodes);
        let mut sy: Vec<S> = Vec::with_capacity(self.num_nodes);
        for i in 0..self.num_nodes {
            let vx = S::from_f64(x[i]);
            let vy = S::from_f64(y[i]);
            if !vx.is_finite() || !vy.is_finite() {
                return Err(CoreError::numerical_breakdown(
                    "FcoseDraftGenerator produced non-finite coordinates",
                ));
            }
            sx.push(vx);
            sy.push(vy);
        }
        update_compound_bounds_bottom_up(
            &self.hierarchy,
            &self.bounds,
            &mut sx,
            &mut sy,
            &mut self.rects,
        )?;
        Layout2d::from_xy(sx, sy)
    }
}

impl<S: Scalar> LayoutGenerator for FcoseDraftGenerator<S> {
    type Output = Layout2d<S>;

    fn generate(&mut self) -> CoreResult<Self::Output> {
        self.generate_with_rects()
    }
}
