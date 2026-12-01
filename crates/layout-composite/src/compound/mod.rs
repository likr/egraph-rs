//! Shared compound-graph hierarchy and rectangular node-bounds primitives for `CoSE` and `fCoSE`.

mod bounds;
mod hierarchy;

pub use bounds::{CompoundNodeBounds, CompoundRect};
pub use hierarchy::{CompoundHierarchy, augment_graph_with_cluster_parents};

pub(crate) use bounds::update_compound_bounds_bottom_up;
