//! Force-directed graph layout solvers for `egraph-rs`.

#![cfg_attr(docsrs, feature(doc_cfg))]

mod backend;
mod coarsening;
mod force_atlas2;
#[cfg(feature = "baselines")]
mod fr;
#[cfg(feature = "baselines")]
mod gem;
mod graph_edges;
#[cfg(feature = "baselines")]
mod linlog;
mod yifan_hu;

pub use backend::{BarnesHut, DefaultForceBackend, Exact, ForceBackend};
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use backend::{DefaultFrBackend, FrBackend, Grid};
pub use force_atlas2::{
    BasicForceAtlas2Kernels, ForceAtlas2AttractionParams, ForceAtlas2Config, ForceAtlas2Solver,
    ForceAtlas2StepKernels, ForceAtlas2UpdateParams, ForceRepulsion, ForceRepulsionParams,
};
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use fr::{
    BasicFrKernels, FrAttractionParams, FrRepulsion, FrStepKernels, FruchtermanReingoldConfig,
    FruchtermanReingoldSolver,
};
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use gem::{GemConfig, GemSolver};
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use linlog::{
    BasicLinLogKernels, LinLogAttractionParams, LinLogConfig, LinLogRepulsion,
    LinLogRepulsionBackend, LinLogSolver, LinLogStepKernels, LinLogUpdateParams,
};
pub use yifan_hu::{
    BasicYifanHuKernels, YifanHuAttractionParams, YifanHuConfig, YifanHuLevelCoords,
    YifanHuLevelStepOutcome, YifanHuLevelStepParams, YifanHuRepulsion, YifanHuSolver,
    YifanHuStepKernels,
};
