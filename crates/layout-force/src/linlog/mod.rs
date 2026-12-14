//! True Noack (2007/2009) LinLog and generalized $(a, r)$-PolyLog energy layout solver.
//!
//! Implements Noack's $(a, r)$ energy model (Noack, 2007; Noack, 2009):
//! $$U_{(a, r)}(p) = \sum_{\{u,v\} \in E} w_{\{u,v\}} \frac{\|p_u - p_v\|^{a+1}}{a+1}
//!     - \sum_{\{u,v\} \subset V} m_u m_v \frac{\|p_u - p_v\|^{r+1}}{r+1}
//!     + U_{\text{grav}}(p)$$
//! with $a > r$ (where exponent $-1$ yields $\ln \|p_u - p_v\|$), supporting both
//! [`LinLogRepulsion::EdgeRepulsion`] ($m_u = \deg_w(u)$) and
//! [`LinLogRepulsion::NodeRepulsion`] ($m_u = 1$), mass-barycenter gravity, and
//! $O(N \log N)$ [`BarnesHut`](crate::BarnesHut) acceleration on [`Layout2d`](egraph_core::Layout2d)
//! and [`Layout3d`](egraph_core::Layout3d).

mod config;
mod config_accessors;
mod constructors;
mod dim3;
mod energy;
mod kernels;
mod kernels_attraction;
mod kernels_impl;
mod kernels_update;
mod nd;
mod quadtree;
mod repulsion;
mod repulsion_backends;
mod solver;
mod solver_accessors;
mod step2d;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_nd;

pub use config::{LinLogConfig, LinLogRepulsion};
pub use kernels::{
    BasicLinLogKernels, LinLogAttractionParams, LinLogStepKernels, LinLogUpdateParams,
};
pub use repulsion::LinLogRepulsionBackend;
pub use solver::LinLogSolver;
