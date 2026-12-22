//! Single-threaded, pure-Rust composite multi-solver graph layout algorithms for `egraph-rs`.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "baselines")]
mod backbone;
#[cfg(feature = "baselines")]
mod compound;
#[cfg(feature = "baselines")]
mod cose;
#[cfg(feature = "baselines")]
mod fcose;
#[cfg(feature = "baselines")]
mod group_in_a_box;
#[cfg(feature = "baselines")]
mod sel;

#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use backbone::{
    BackboneConfig, BackboneLayoutMode, BackboneResult, BackboneSolver, SimmelianBackbonePolicy,
    extract_quadrilateral_backbone, extract_quadrilateral_backbone_unweighted,
};
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use compound::{
    CompoundHierarchy, CompoundNodeBounds, CompoundRect, augment_graph_with_cluster_parents,
};
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use cose::{CoseConfig, CosePhase, CoseRepulsionBackend, CoseSolver};
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use egraph_spatial_trees::squarified_treemap;
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use fcose::{FcoseConfig, FcoseConstraints, FcoseDraftGenerator, FcoseQuality, FcoseSolver};
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use group_in_a_box::{
    GibBox, GibBoxLayoutMode, GibIntraLayoutMode, GroupInABoxConfig, GroupInABoxSolver,
};
#[cfg(feature = "baselines")]
#[cfg_attr(docsrs, doc(cfg(feature = "baselines")))]
pub use sel::{SelConfig, SelLayoutBackend, SelLayoutSolver, SelWeightMapping};

#[cfg(all(test, not(feature = "baselines")))]
mod tests {
    #[test]
    fn baselines_disabled_by_default() {
        const { assert!(!cfg!(feature = "baselines")) };
    }
}
