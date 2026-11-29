//! Configuration structures for the target-selective metric dispatcher.

mod baseline;
mod metric;
mod metric_accessors;

pub use baseline::ClusterBaselineConfig;
pub use metric::MetricConfig;
