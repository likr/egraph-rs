//! Configuration and diagnostic summary types for regularized DoG Varadhan and pivoted
//! `RHGH` landmark table computation.

mod dog;
mod dog_accessors;
mod rhgh;

pub use dog::{DogVaradhanConfig, DogVaradhanParamEstimate, DogVaradhanStats};
pub use rhgh::{RhghLandmarkConfig, RhghLandmarkStats, RhghTopologyEstimate};
