use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

pub use crate::args_enums::{
    ClusterMethod, ClusterRefineArg, EntropyKernelArg, FcoseQualityArg, InitMethod, LayoutMethod,
    ManifoldArg, OverlapRemovalArg,
};

/// Top-level `egraph` CLI parser.
#[derive(Debug, Parser)]
#[command(
    name = "egraph",
    version,
    about = "Single-threaded pure-Rust graph drawing, quality metrics, clustering, and benchmarking CLI"
)]
pub struct Cli {
    /// Subcommand to execute.
    #[command(subcommand)]
    pub command: Commands,
}

/// Supported CLI subcommands.
#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Compute a 2D, 3D, N-D, or manifold graph layout and output coordinates + execution stats as JSON.
    Layout(LayoutArgs),
    /// Evaluate quality metrics on a graph and an existing 2D, 3D, N-D, or manifold JSON layout.
    Metrics(MetricsArgs),
    /// Cluster a graph using Louvain, Leiden, spectral clustering, label propagation, or K-Means++.
    Cluster(ClusterArgs),
    /// Run a reproducible layout + metrics timing benchmark.
    Bench(BenchArgs),
}

/// Arguments for `egraph layout`.
#[derive(Debug, Args)]
pub struct LayoutArgs {
    /// Input graph file (`.json`, `.mtx`, or `.csv`).
    #[arg(long, value_name = "FILE", conflicts_with = "dataset")]
    pub input: Option<PathBuf>,
    /// Embedded benchmark dataset name (see `egraph_dataset::list_datasets()`, e.g., `karate`, `lesmis`, `1138_bus`, `3elt`, `ca-GrQc`, `sierpinski3d`, `email-Eu-core`, `facebook`, `crack`).
    #[arg(long, value_name = "NAME", conflicts_with = "input")]
    pub dataset: Option<String>,
    /// Layout algorithm to execute.
    #[arg(long, value_enum, default_value_t = LayoutMethod::TsnetPure2hop)]
    pub method: LayoutMethod,
    /// Initial layout placement strategy.
    #[arg(long, value_enum, default_value_t = InitMethod::PivotMds)]
    pub init: InitMethod,
    /// Embedding dimensionality (`2` for `Layout2d`, `3` for `Layout3d`, otherwise `LayoutNd`).
    #[arg(long, default_value_t = 2)]
    pub dims: usize,
    /// Non-Euclidean manifold geometry (`none`, `hyperbolic`, `hyperbolic-lorentz`, `spherical`, `torus`).
    #[arg(long, value_enum, default_value_t = ManifoldArg::None)]
    pub manifold: ManifoldArg,
    /// Physical geodesic scale factor for manifold layouts (`> 0.0`).
    #[arg(long, default_value_t = 1.0)]
    pub manifold_scale: f64,
    /// Physical rectangular torus aspect ratio `Lx / Ly` (`> 0.0`, used with `--manifold torus`).
    #[arg(long, default_value_t = 1.0)]
    pub torus_aspect: f64,
    /// Apply optimal torus boundary auto-panning after layout (`--manifold torus` only).
    #[arg(long, default_value_t = false)]
    pub torus_auto_pan: bool,
    /// Number of SGD schedule windows for multi-window / size-optimization execution.
    #[arg(long, value_name = "COUNT")]
    pub schedule_windows: Option<usize>,
    /// Iterations per SGD schedule window (used with `--schedule-windows` or standalone).
    #[arg(long, value_name = "ITERS")]
    pub schedule_window_iters: Option<usize>,
    /// Final geodesic scale applied via `ManifoldLayout2d::rescale_geodesic` (`--manifold != none` only).
    #[arg(long, value_name = "SCALE")]
    pub manifold_rescale_final: Option<f64>,
    /// Stage-1 linear learning-rate warmup step count override for tsNET methods (`0` disables warmup).
    #[arg(long, value_name = "STEPS")]
    pub lr_warmup_steps: Option<usize>,
    /// Per-vertex step displacement norm ceiling override for tsNET methods (`> 0.0`).
    #[arg(long, value_name = "CAP", allow_negative_numbers = true)]
    pub max_step_norm: Option<f64>,
    /// C2 entropy repulsion kernel override for tsNET methods (`inverse-distance-linear`, `inverse-squared-softened`).
    #[arg(long, value_enum)]
    pub tsnet_entropy_kernel: Option<EntropyKernelArg>,
    /// Override Jacobs (1988) adaptive learning-rate gains for tsNET methods (`true` or `false`).
    #[arg(long, value_name = "BOOL", num_args = 0..=1, default_missing_value = "true")]
    pub tsnet_adaptive_gains: Option<bool>,
    /// Optional community/cluster labels file (JSON or plain-text/CSV integer list) for `gib` and `--cluster-refine` (auto-clustered via Leiden when omitted).
    #[arg(long, value_name = "FILE")]
    pub labels: Option<PathBuf>,
    /// Optional compound hierarchy parent indices JSON file (`[null, 0, ...]`, for `cose`/`fcose`/`fcose-draft`).
    #[arg(long, value_name = "PATH")]
    pub parents_json: Option<PathBuf>,
    /// Optional per-node compound flags JSON file (`[true, false, ...]`, for `cose`/`fcose`/`fcose-draft`).
    #[arg(long, value_name = "PATH")]
    pub compound_flags_json: Option<PathBuf>,
    /// Optional per-node bounding box sizes JSON file (`{"widths": [...], "heights": [...]}`, for `cose`/`fcose`/`fcose-draft`).
    #[arg(long, value_name = "PATH")]
    pub node_sizes_json: Option<PathBuf>,
    /// Optional `fCoSE` constraints JSON file (`{"fixed": [...], "horizontal_alignments": [...], "vertical_alignments": [...], "relative_horizontal": [...], "relative_vertical": [...]}`).
    #[arg(long, value_name = "PATH")]
    pub fcose_constraints_json: Option<PathBuf>,
    /// Quality preset for `fcose` / `fcose-draft` (`draft`, `default`, `proof`).
    #[arg(long, value_enum)]
    pub fcose_quality: Option<FcoseQualityArg>,
    /// Apply post-layout 2D spatial intruder refinement (`SpatialIntruderRefiner`).
    #[arg(long, default_value_t = false)]
    pub refine: bool,
    /// Post-layout cluster refinement method (`none`, `kmeans`, `hac`).
    #[arg(long, value_enum, default_value_t = ClusterRefineArg::None)]
    pub cluster_refine: ClusterRefineArg,
    /// Apply post-layout PRISM overlap removal (`PrismOverlapRemoval`, alias for `--overlap-removal prism`).
    #[arg(long, default_value_t = false, conflicts_with = "overlap_removal")]
    pub prism: bool,
    /// Post-layout node overlap removal method (`none`, `prism`, `gtree`, `forbid`, `forbid-prime`, `sparse-forbid`, `pfs-prime`, `twin-declutter`; default: `none`).
    #[arg(long, value_enum)]
    pub overlap_removal: Option<OverlapRemovalArg>,
    /// Uniform node half-extent radius (`> 0.0`) used when overlap removal (`--overlap-removal` or `--prism`) is enabled.
    #[arg(long, visible_alias = "overlap-radius", default_value_t = 0.05)]
    pub prism_radius: f64,
    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Optional output JSON file path (writes to stdout if omitted).
    #[arg(long, value_name = "FILE")]
    pub output: Option<PathBuf>,
}

/// Arguments for `egraph metrics`.
#[derive(Debug, Args)]
pub struct MetricsArgs {
    /// Input graph file (`.json`, `.mtx`, or `.csv`).
    #[arg(long, value_name = "FILE", conflicts_with = "dataset")]
    pub input: Option<PathBuf>,
    /// Embedded benchmark dataset name.
    #[arg(long, value_name = "NAME", conflicts_with = "input")]
    pub dataset: Option<String>,
    /// Input 2D, 3D, N-D, or manifold coordinates JSON file.
    #[arg(long, value_name = "FILE")]
    pub layout: PathBuf,
    /// Optional reference 2D coordinates JSON file required for `prism-distortion` and `nor-metrics`.
    #[arg(long, value_name = "FILE")]
    pub original_layout: Option<PathBuf>,
    /// Optional labels file (JSON `{"labels": [...]}` / `[...]` or plain-text/CSV integer list), required for `cluster-area-faithfulness` (`gcaf`), `adjusted-patch-nig`, and label-dependent `eval-baselines` targets (`distance-consistency`, `distribution-consistency`, `class-density-measure`, `histogram-density-measure`, `sepme-*`, `neighborhood-hit`, `silhouette-score`, `calinski-harabasz-score`, `davies-bouldin-score`, `cq-*`, `pairwise-distance-overlap-error`; `sprawlter-nn` and `nor-metrics` do not require labels).
    #[arg(long, value_name = "FILE")]
    pub labels: Option<PathBuf>,
    /// Uniform node half-extent radius (`> 0.0`) used by `sprawlter-nn` and `nor-metrics` when per-node half-extents are omitted.
    #[arg(long, default_value_t = 1.0)]
    pub overlap_radius: f64,
    /// Optional per-node rectangle half-widths file (JSON array or plain-text/CSV float list) for `sprawlter-nn` and `nor-metrics`.
    #[arg(long, value_name = "FILE")]
    pub sprawlter_half_widths: Option<PathBuf>,
    /// Optional per-node rectangle half-heights file (JSON array or plain-text/CSV float list) for `sprawlter-nn` and `nor-metrics`.
    #[arg(long, value_name = "FILE")]
    pub sprawlter_half_heights: Option<PathBuf>,
    /// Comma-separated metric targets (`sns,sampled-sns,geodesic-distortion,crossings,crossing-edges,crossing-angle,sampled-crossings,crosslessness,sampled-crosslessness,torus-crossing-number,crossing-edges-torus,np1,np2,sampled-np1,sampled-np2,gabriel,node-resolution,srng,sgg,drng,dgg,dcrng,dcgg,aspect-ratio,angular-resolution,minimum-angle,minimum-angle-a1,layout-degeneracy,ideal-edge-lengths,prism-distortion,adjusted-patch-nig,cluster-area-faithfulness,gcaf,rta,distance-consistency,distribution-consistency,class-density-measure,histogram-density-measure,sepme-knng,sepme-knng2,sepme-rng,sepme-gab,sepme-gong,neighborhood-hit,silhouette-score,calinski-harabasz-score,davies-bouldin-score,cq-kmeans-ari,cq-kmeans-ami,cq-hac-hom,cq-hac-ami,pairwise-distance-overlap-error,sprawlter-nn,nor-metrics,nor,all`; `srng`/`sgg` compute Eades et al. 2017 unweighted `S_RNG`/`S_GG`, `drng`/`dgg` compute Hong et al. 2022 `dRNG`/`dGG`, and `dcrng`/`dcgg` compute Fang et al. 2025 `dcRNG`/`dcGG`).
    #[arg(long, default_value = "sns,crossings,np1,np2")]
    pub targets: String,
    /// Number of BFS pivot sources for `sampled-sns`.
    #[arg(long, default_value_t = 64)]
    pub num_pivots: usize,
    /// Number of edge-pair / node samples for `sampled-crossings`, `sampled-crosslessness`, `sampled-np1`, and `sampled-np2` (also default for `--np-num-samples`).
    #[arg(long, default_value_t = 4096)]
    pub num_samples: usize,
    /// Optional number of vertex samples for `sampled-np1` and `sampled-np2` (defaults to `--num-samples` when omitted).
    #[arg(long, value_name = "N")]
    pub np_num_samples: Option<usize>,
    /// Ideal edge length fallback for unweighted graphs.
    #[arg(long, default_value_t = 1.0)]
    pub ideal_edge_length: f64,
    /// Deterministic RNG seed for sampled metrics.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Maximum G-CAF grid resolution along unit radius R95 (`>= 12`).
    #[arg(long, default_value_t = 128)]
    pub gcaf_g_max: usize,
    /// Gaussian splatting kernel standard deviation in grid cells for G-CAF.
    #[arg(long, default_value_t = 0.85)]
    pub gcaf_sigma_cells: f64,
    /// Over-compression / scatter-tolerance multiplier kappa for G-CAF.
    #[arg(long, default_value_t = 10.0)]
    pub gcaf_kappa: f64,
    /// Physical visibility threshold fraction tau_frac for G-CAF.
    #[arg(long, default_value_t = 0.18)]
    pub gcaf_tau_frac: f64,
    /// Radial evaluation boundary in units of R95 for G-CAF (`inf` allowed).
    #[arg(long, default_value_t = 2.0)]
    pub gcaf_boundary_r95: f64,
    /// Stevens power-law exponent gamma for G-CAF target cluster weights.
    #[arg(long, default_value_t = 1.0)]
    pub gcaf_stevens_gamma: f64,
    /// Include per-cluster G-CAF diagnostics (`gcaf_detail`) in JSON output.
    #[arg(long, default_value_t = false)]
    pub gcaf_detail: bool,
    /// Optional output JSON file path (writes to stdout if omitted).
    #[arg(long, value_name = "FILE")]
    pub output: Option<PathBuf>,
}

/// Arguments for `egraph cluster`.
#[derive(Debug, Args)]
pub struct ClusterArgs {
    /// Input graph file (`.json`, `.mtx`, or `.csv`).
    #[arg(long, value_name = "FILE", conflicts_with = "dataset")]
    pub input: Option<PathBuf>,
    /// Embedded benchmark dataset name.
    #[arg(long, value_name = "NAME", conflicts_with = "input")]
    pub dataset: Option<String>,
    /// Clustering algorithm to execute.
    #[arg(long, value_enum, default_value_t = ClusterMethod::Louvain)]
    pub method: ClusterMethod,
    /// Target number of clusters (used by `spectral` and `kmeans`).
    #[arg(long, default_value_t = 2)]
    pub k: usize,
    /// Resolution parameter gamma for `leiden-mod` and `leiden-cpm`.
    #[arg(long, default_value_t = 1.0)]
    pub resolution: f64,
    /// Randomness (temperature) parameter for Leiden refinement (`> 0.0`).
    #[arg(long, default_value_t = 0.01)]
    pub randomness: f64,
    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Optional output JSON file path (writes to stdout if omitted).
    #[arg(long, value_name = "FILE")]
    pub output: Option<PathBuf>,
}

/// Arguments for `egraph bench`.
#[derive(Debug, Args)]
pub struct BenchArgs {
    /// Input graph file (`.json`, `.mtx`, or `.csv`).
    #[arg(long, value_name = "FILE", conflicts_with = "dataset")]
    pub input: Option<PathBuf>,
    /// Embedded benchmark dataset name.
    #[arg(long, value_name = "NAME", conflicts_with = "input")]
    pub dataset: Option<String>,
    /// Layout algorithm to benchmark.
    #[arg(long, value_enum, default_value_t = LayoutMethod::TsnetPure2hop)]
    pub method: LayoutMethod,
    /// Initial layout placement strategy.
    #[arg(long, value_enum, default_value_t = InitMethod::PivotMds)]
    pub init: InitMethod,
    /// Embedding dimensionality (`2` for `Layout2d`, `3` for `Layout3d`, otherwise `LayoutNd`).
    #[arg(long, default_value_t = 2)]
    pub dims: usize,
    /// Non-Euclidean manifold geometry (`none`, `hyperbolic`, `hyperbolic-lorentz`, `spherical`, `torus`).
    #[arg(long, value_enum, default_value_t = ManifoldArg::None)]
    pub manifold: ManifoldArg,
    /// Physical geodesic scale factor for manifold layouts (`> 0.0`).
    #[arg(long, default_value_t = 1.0)]
    pub manifold_scale: f64,
    /// Physical rectangular torus aspect ratio `Lx / Ly` (`> 0.0`, used with `--manifold torus`).
    #[arg(long, default_value_t = 1.0)]
    pub torus_aspect: f64,
    /// Apply optimal torus boundary auto-panning after layout (`--manifold torus` only).
    #[arg(long, default_value_t = false)]
    pub torus_auto_pan: bool,
    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Optional output JSON file path (writes to stdout if omitted).
    #[arg(long, value_name = "FILE")]
    pub output: Option<PathBuf>,
}
