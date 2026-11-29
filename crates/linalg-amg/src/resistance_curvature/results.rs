use egraph_core::{CoreResult, Graph, ManifoldKind};

use super::graph_ops::{build_canonical_graph_f32, build_canonical_graph_f64};

/// Target 2D geometry regime suggested by link resistance curvature and degree regularity.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SuggestedGeometry {
    /// Negative-curvature regime matched to the 2D Poincare hyperbolic disk.
    HyperbolicPoincare,
    /// Positive-curvature regime matched to the 2D unit sphere.
    Spherical,
    /// Flat periodic regular regime matched to the 2D flat torus.
    Torus2d,
    /// Default flat Euclidean plane.
    Euclidean,
}

impl SuggestedGeometry {
    /// Returns the canonical lowercase identifier (`"hyperbolic"`, `"spherical"`, `"torus"`, `"euclidean"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HyperbolicPoincare => "hyperbolic",
            Self::Spherical => "spherical",
            Self::Torus2d => "torus",
            Self::Euclidean => "euclidean",
        }
    }

    /// Converts a non-Euclidean suggestion to [`ManifoldKind`], returning `None` for [`SuggestedGeometry::Euclidean`].
    #[inline]
    pub const fn to_manifold_kind(self) -> Option<ManifoldKind> {
        match self {
            Self::HyperbolicPoincare => Some(ManifoldKind::HyperbolicPoincare),
            Self::Spherical => Some(ManifoldKind::Spherical),
            Self::Torus2d => Some(ManifoldKind::Torus2d),
            Self::Euclidean => None,
        }
    }
}

/// Effective resistance and Foster's theorem diagnostics for canonical simple undirected edges.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct EffectiveResistanceResult {
    /// Number of vertices in the graph.
    pub num_nodes: usize,
    /// Number of canonical undirected simple edges (`u < v`).
    pub num_edges: usize,
    /// Number of connected components (including isolated vertices).
    pub num_components: usize,
    /// Source endpoint `u < v` for each canonical edge.
    pub edge_u: Vec<u32>,
    /// Target endpoint `v > u` for each canonical edge.
    pub edge_v: Vec<u32>,
    /// Edge lengths $l_e = 1 / w_e$ for each canonical edge.
    pub edge_lengths: Vec<f64>,
    /// Edge conductances $w_e = 1 / l_e$ for each canonical edge.
    pub conductances: Vec<f64>,
    /// Effective resistance $R_e$ for each canonical edge.
    pub effective_resistances: Vec<f64>,
    /// Observed Foster sum $\sum_e w_e R_e$.
    pub foster_sum: f64,
    /// Exact theoretical Foster sum $N - c_{\mathrm{cc}}$.
    pub expected_foster: f64,
    /// Relative Foster error $|\mathrm{foster\_sum} - \mathrm{expected\_foster}| / \max(1, \mathrm{expected\_foster})$.
    pub foster_rel_err: f64,
    /// Whether the exact dense pseudoinverse path was used.
    pub used_exact: bool,
    /// Total PCG iterations across all JL RHS columns (`0` if exact or edgeless).
    pub amg_total_iterations: usize,
    /// Maximum relative PCG residual across all JL RHS columns (`0.0` if exact or edgeless).
    pub amg_max_relative_residual: f64,
    /// `true` if every JL PCG column converged (or exact / edgeless path was used).
    pub amg_all_converged: bool,
}

/// Per-iteration summary recorded during [`resistance_curvature_flow`](super::resistance_curvature_flow).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ResistanceCurvatureStep {
    /// Flow step index (`0..steps`, plus final evaluation step `steps`).
    pub step: usize,
    /// Observed Foster sum $\sum_e w_e R_e$.
    pub foster_sum: f64,
    /// Theoretical Foster sum $N - c_{\mathrm{cc}}$.
    pub expected_foster: f64,
    /// Relative Foster error.
    pub foster_rel_err: f64,
    /// Mean link resistance curvature $\bar{\kappa}_{\mathrm{res}}$.
    pub mean_link_curvature: f64,
    /// Population standard deviation of link resistance curvatures.
    pub std_link_curvature: f64,
    /// Minimum link resistance curvature.
    pub min_link_curvature: f64,
    /// Maximum link resistance curvature.
    pub max_link_curvature: f64,
    /// Mean vertex resistance curvature $\bar{p}$.
    pub mean_vertex_curvature: f64,
    /// Minimum vertex resistance curvature.
    pub min_vertex_curvature: f64,
    /// Maximum vertex resistance curvature.
    pub max_vertex_curvature: f64,
    /// Whether this step used the exact dense pseudoinverse path.
    pub used_exact: bool,
    /// Total AMG-PCG iterations across all JL columns in this step.
    pub amg_total_iterations: usize,
    /// Maximum relative residual across all JL columns in this step.
    pub amg_max_relative_residual: f64,
}

/// Final output of Devriendt-Lambiotte [`resistance_curvature_flow`](super::resistance_curvature_flow).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ResistanceCurvatureFlowResult {
    /// Number of vertices in the graph.
    pub num_nodes: usize,
    /// Number of canonical undirected simple edges (`u < v`).
    pub num_edges: usize,
    /// Number of connected components (including isolated vertices).
    pub num_components: usize,
    /// Source endpoint `u < v` for each canonical edge.
    pub edge_u: Vec<u32>,
    /// Target endpoint `v > u` for each canonical edge.
    pub edge_v: Vec<u32>,
    /// Final normalized edge lengths $l_e^*$ (mean `1.0` when `num_edges > 0`).
    pub edge_lengths: Vec<f64>,
    /// Final edge conductances $w_e^* = 1 / l_e^*$.
    pub conductances: Vec<f64>,
    /// Effective resistances $R_e^*$ evaluated at the final edge conductances $w_e^*$.
    pub effective_resistances: Vec<f64>,
    /// Vertex resistance curvatures $p_i = 1 - \frac{1}{2} \sum_{j \sim i} w_{ij} R_{ij}$ at the final state.
    pub vertex_curvatures: Vec<f64>,
    /// Link resistance curvatures $\kappa_{\mathrm{res}}(u,v) = 2(p_u + p_v)/R_{uv}$ at the final state.
    pub link_curvatures: Vec<f64>,
    /// Final Foster sum $\sum_e w_e^* R_e^*$.
    pub foster_sum: f64,
    /// Exact theoretical Foster sum $N - c_{\mathrm{cc}}$.
    pub expected_foster: f64,
    /// Final relative Foster error.
    pub foster_rel_err: f64,
    /// Mean final link curvature.
    pub mean_link_curvature: f64,
    /// Population standard deviation of final link curvatures.
    pub std_link_curvature: f64,
    /// Minimum final link curvature.
    pub min_link_curvature: f64,
    /// Maximum final link curvature.
    pub max_link_curvature: f64,
    /// Mean final vertex curvature.
    pub mean_vertex_curvature: f64,
    /// Minimum final vertex curvature.
    pub min_vertex_curvature: f64,
    /// Maximum final vertex curvature.
    pub max_vertex_curvature: f64,
    /// Whether the final evaluation used the exact dense pseudoinverse path.
    pub used_exact: bool,
    /// Total AMG-PCG iterations in the final evaluation.
    pub amg_total_iterations: usize,
    /// Maximum relative PCG residual in the final evaluation.
    pub amg_max_relative_residual: f64,
    /// `true` if every JL PCG column converged in the final evaluation.
    pub amg_all_converged: bool,
    /// Geometry regime suggested from the final curvature and degree profile.
    pub suggested_geometry: SuggestedGeometry,
    /// Diagnostics recorded at each flow step plus the final evaluation.
    pub step_history: Vec<ResistanceCurvatureStep>,
}

impl ResistanceCurvatureFlowResult {
    /// Converts [`Self::suggested_geometry`] to [`Option<ManifoldKind>`].
    #[inline]
    pub const fn suggested_manifold_kind(&self) -> Option<ManifoldKind> {
        self.suggested_geometry.to_manifold_kind()
    }

    /// Builds an undirected weighted `Graph<f64>` storing the final edge lengths $l_e^*$.
    pub fn to_length_graph(&self) -> CoreResult<Graph<f64>> {
        build_canonical_graph_f64(
            self.num_nodes,
            &self.edge_u,
            &self.edge_v,
            &self.edge_lengths,
        )
    }

    /// Builds an undirected weighted `Graph<f64>` storing the final conductances $w_e^* = 1/l_e^*$.
    pub fn to_conductance_graph(&self) -> CoreResult<Graph<f64>> {
        build_canonical_graph_f64(
            self.num_nodes,
            &self.edge_u,
            &self.edge_v,
            &self.conductances,
        )
    }

    /// Builds an undirected weighted `Graph<f32>` storing the final edge lengths $l_e^*$
    /// (clamped to strictly positive finite `f32` values).
    pub fn to_length_graph_f32(&self) -> CoreResult<Graph<f32>> {
        build_canonical_graph_f32(
            self.num_nodes,
            &self.edge_u,
            &self.edge_v,
            &self.edge_lengths,
        )
    }

    /// Builds an undirected weighted `Graph<f32>` storing the final conductances $w_e^* = 1/l_e^*$
    /// (clamped to strictly positive finite `f32` values).
    pub fn to_conductance_graph_f32(&self) -> CoreResult<Graph<f32>> {
        build_canonical_graph_f32(
            self.num_nodes,
            &self.edge_u,
            &self.edge_v,
            &self.conductances,
        )
    }
}
