//! Pluggable, zero-fallback graph-layout pipeline composition for `egraph`.
//!
//! Every stage of a layout workflow (initial layout generation, layout normalization, affinity
//! construction, optional spectral reweighting, optional metric anchoring, iterative solver +
//! typed repulsion backend, and post-layout refinement / decluttering) is configured explicitly
//! with zero silent fallbacks or runtime auto-parameter adjustment.
//!
//! Applications and hyperparameter tuners can either compose arbitrary typed stages directly via
//! [`LayoutPipeline`] or assemble declarative, inspectable 2D `tsNET` workflows via
//! [`TsNetPipelineSpec`] and [`build_tsnet_pipeline`] / [`run_tsnet_pipeline`].

mod runner;
mod spec;

use std::marker::PhantomData;

use egraph_core::{
    CoreResult, IterativeSolver, LayoutGenerator, LayoutStorage, LayoutTransform, SolverStatus,
};

pub use runner::{TsNetPipelineRun, build_tsnet_pipeline, run_tsnet_pipeline};
pub use spec::{
    AffinityStage, InitialLayoutStage, MetricAnchorStage, PostTransformStage, TsNetPipelineSpec,
};

/// Generic zero-cost composable layout pipeline chaining an initial [`LayoutGenerator`], an
/// initial [`LayoutTransform`] (for example [`crate::linalg::LayoutNormalizer`]), a primary
/// [`IterativeSolver`], and zero or more post-layout [`LayoutTransform`]s.
pub struct LayoutPipeline<G, N, S, L>
where
    L: LayoutStorage,
    G: LayoutGenerator<Output = L>,
    N: LayoutTransform<Target = L>,
    S: IterativeSolver<Target = L>,
{
    generator: G,
    normalizer: N,
    solver: S,
    post_transforms: Vec<Box<dyn LayoutTransform<Target = L>>>,
    _marker: PhantomData<L>,
}

impl<G, N, S, L> LayoutPipeline<G, N, S, L>
where
    L: LayoutStorage,
    G: LayoutGenerator<Output = L>,
    N: LayoutTransform<Target = L>,
    S: IterativeSolver<Target = L>,
{
    /// Creates a new [`LayoutPipeline`] from explicit generator, initial transform, and solver
    /// stages.
    pub fn new(generator: G, normalizer: N, solver: S) -> Self {
        Self {
            generator,
            normalizer,
            solver,
            post_transforms: Vec::new(),
            _marker: PhantomData,
        }
    }

    /// Appends a post-layout [`LayoutTransform`] executed in registration order after the primary
    /// solver finishes.
    pub fn push_post_transform<T>(mut self, transform: T) -> Self
    where
        T: LayoutTransform<Target = L> + 'static,
    {
        self.post_transforms.push(Box::new(transform));
        self
    }

    /// Generates and normalizes the initial layout, then returns `(layout, solver, post_transforms)`
    /// so callers (such as cooperative browser `requestAnimationFrame` loops) can step the solver
    /// manually before applying post-transforms.
    #[allow(clippy::type_complexity)]
    pub fn initialize(mut self) -> CoreResult<(L, S, Vec<Box<dyn LayoutTransform<Target = L>>>)> {
        let mut layout = self.generator.generate()?;
        self.normalizer.apply(&mut layout)?;
        Ok((layout, self.solver, self.post_transforms))
    }

    /// Executes the complete pipeline synchronously (generate -> normalize -> solve -> post-transforms)
    /// and returns `(layout, final_status)`.
    pub fn run(self) -> CoreResult<(L, SolverStatus)> {
        let (mut layout, mut solver, mut post_transforms) = self.initialize()?;
        let status = solver.run(&mut layout)?;
        for transform in &mut post_transforms {
            transform.apply(&mut layout)?;
        }
        Ok((layout, status))
    }
}
