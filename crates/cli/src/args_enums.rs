use clap::ValueEnum;
use egraph::layout::EntropyKernel;
use egraph::prelude::ManifoldKind;
use serde::Serialize;

/// Supported layout algorithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LayoutMethod {
    /// Pure 1+2-Hop adaptive Fit-tsNET (`TsNetSolver::from_graph_pure_2hop`).
    #[value(name = "tsnet-pure2hop")]
    TsnetPure2hop,
    /// Canonical Row-Normalized 1+2-Hop `RN-tsNET` (`TsNetSolver::rn_tsnet`).
    #[value(name = "rn-tsnet")]
    RnTsnet,
    /// Fast coarse-to-fine Row-Normalized 1+2-Hop `RN-tsNET` (`TsNetSolver::rn_tsnet_fast`).
    #[value(name = "rn-tsnet-fast")]
    RnTsnetFast,
    /// Balanced `NP1`/`NP2`/`dRNG` Row-Normalized 1+2-Hop `RN-tsNET` (`TsNetSolver::rn_tsnet_balanced`, 4 stages with `Capped(0.75 -> 0.60)`).
    #[value(name = "rn-tsnet-balanced")]
    RnTsnetBalanced,
    /// `dRNG`-oriented Row-Normalized 1+2-Hop `RN-tsNET` (`TsNetSolver::rn_tsnet_drng`, 3 stages with `Capped(0.50)`).
    #[value(name = "rn-tsnet-drng")]
    RnTsnetDrng,
    /// Exact 1-hop row-normalized `graph t-SNE` (`w2 = 0.0`, `TsNetSolver::graph_tsne`).
    #[value(name = "graph-tsne")]
    GraphTsne,
    /// Classic two-stage Partial-BFS `L-tsNET` (`TsNetSolver::l_tsnet`).
    #[value(name = "l-tsnet")]
    LTsnet,
    /// Regularized Chebyshev DoG + 3-tier Sparse Barrier SGD (`SgdSolver::sparse_barrier_dog`).
    #[value(name = "sgd-barrier-dog")]
    SgdBarrierDog,
    /// Full all-pairs shortest-path SGD (`SgdSolver::full`); `egraph-cli` exposes single-criteria SGD presets (`sgd-full`, `sgd-ortmann`, `sgd-barrier-dog`, etc.) and does not expose multi-criteria `(SGD)^2` (`sgd2`).
    #[value(name = "sgd-full")]
    SgdFull,
    /// SNAP-tFDP streaming edge-attached negative SGD (`SnapTFdpSolver`).
    #[value(name = "sgd-snap")]
    SgdSnap,
    /// 3-tier PaCMAP-Graph SGD (`PacmapGraphSolver`).
    #[value(name = "sgd-pacmap")]
    SgdPacmap,
    /// Graph UMAP (`GuMapSolver::from_graph_dog`).
    #[value(name = "gumap")]
    Gumap,
    /// Interpolation-FFT bounded Student-t FDP (`TFdpSolver`).
    #[value(name = "tfdp")]
    Tfdp,
    /// Interpolation-FFT batch Graph UMAP (`IbUmapSolver`).
    #[value(name = "ibumap")]
    Ibumap,
    /// Barnes-Hut ForceAtlas2 (`ForceAtlas2Solver`; its `linlog_mode` follows Jacomy et al. 2014 and differs from Noack `LinLogSolver`).
    #[value(name = "fa2")]
    Fa2,
    /// Multilevel Yifan Hu (`YifanHuSolver`).
    #[value(name = "yifanhu")]
    YifanHu,
    /// Stress Majorization (`StressMajorizationSolver`).
    #[value(name = "stress")]
    Stress,
    /// Kamada-Kawai (`KamadaKawaiSolver`).
    #[value(name = "kk")]
    Kk,
    /// Noack (2007/2009) true LinLog energy-model force-directed layout (`LinLogSolver`, distinct from `ForceAtlas2Config::linlog_mode`).
    #[value(name = "linlog")]
    Linlog,
    /// Fruchterman-Reingold force-directed layout (`FruchtermanReingoldSolver`).
    #[value(name = "fr")]
    Fr,
    /// Barnes-Hut ForceAtlas2 with overlap prevention (`ForceAtlas2Solver` with `prevent_overlap = true`).
    #[value(name = "fa2-overlap")]
    Fa2Overlap,
    /// Quadrilateral Simmelian Backbone layout (`BackboneSolver`).
    #[value(name = "backbone")]
    Backbone,
    /// Group-in-a-Box clustered layout (`GroupInABoxSolver`).
    #[value(name = "gib")]
    Gib,
    /// Compound Spring Embedder (`CoseSolver`, Doğrusöz et al. 2009).
    #[value(name = "cose")]
    Cose,
    /// Fast Compound Spring Embedder (`FcoseSolver`, or `FcoseDraftGenerator` with `--fcose-quality draft`; Balcı & Doğrusöz 2022).
    #[value(name = "fcose")]
    Fcose,
    /// One-shot `fCoSE` Phase I + Phase II spectral/Procrustes draft (`FcoseDraftGenerator`).
    #[value(name = "fcose-draft")]
    FcoseDraft,
    /// High-Dimensional Embedding (`Hde`, Harel & Koren 2004).
    #[value(name = "hde")]
    Hde,
    /// Ortmann et al. (2016) sparse stress SGD (`SgdSolver::ortmann_sparse_stress`).
    #[value(name = "sgd-ortmann")]
    SgdOrtmann,
    /// Maxent-Stress layout with Barnes-Hut repulsion (`MaxentStressSolver`).
    #[value(name = "maxent")]
    Maxent,
    /// LargeVis negative-sampling SGD layout (`LargeVisSolver`).
    #[value(name = "largevis")]
    Largevis,
    /// DRGraph multilevel negative-sampling SGD layout (`DrGraphSolver`).
    #[value(name = "drgraph")]
    Drgraph,
    /// Graph-CNE InfoNCE / Neg-tSNE contrastive SGD layout (`GraphCneSolver`).
    #[value(name = "graph-cne")]
    GraphCne,
    /// Multilevel GRIP graph drawing (`GripSolver`, Gajer & Kobourov 2002).
    #[value(name = "grip")]
    Grip,
    /// GEM adaptive temperature force-directed layout (`GemSolver`, Frick et al. 1995).
    #[value(name = "gem")]
    Gem,
    /// Structural Entropy Layout with adaptive edge-weight modulation (`SelLayoutSolver`, Xue et al. 2025).
    #[value(name = "sel")]
    Sel,
    /// Canonical community-ordered Hilbert/Morton space-filling curve baseline (`SfcLayout`, Muelder & Ma (2008) proxy; guarantees zero co-location).
    #[value(name = "sfc")]
    Sfc,
}

/// Quality preset for `fCoSE` (`--fcose-quality`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum FcoseQualityArg {
    /// One-shot Phase I + II spectral/Procrustes draft (`FcoseDraftGenerator`).
    #[value(name = "draft")]
    Draft,
    /// Balanced Phase I/II + Phase III constrained CoSE (`FcoseQuality::Default`).
    #[default]
    #[value(name = "default")]
    Default,
    /// Higher-accuracy Phase I/II + Phase III constrained CoSE (`FcoseQuality::Proof`).
    #[value(name = "proof")]
    Proof,
}

/// Supported layout initialization methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum InitMethod {
    /// Normalized Core-First MaxMin PivotMDS (`PivotMds`).
    #[value(name = "pivot-mds")]
    PivotMds,
    /// Koren degree-normalized spectral initialization (`KorenSpectral`).
    #[value(name = "koren")]
    Koren,
    /// Deterministic uniform/Gaussian random initialization (`DeterministicRng`).
    #[value(name = "random")]
    Random,
}

/// Supported clustering methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ClusterMethod {
    /// Two-phase multi-level Louvain modularity maximization.
    #[value(name = "louvain")]
    Louvain,
    /// Leiden modularity maximization (`leiden` with `LeidenObjective::Modularity`).
    #[value(name = "leiden-mod")]
    LeidenMod,
    /// Leiden Constant Potts Model maximization (`leiden` with `LeidenObjective::Cpm`).
    #[value(name = "leiden-cpm")]
    LeidenCpm,
    /// Ng-Jordan-Weiss spectral clustering.
    #[value(name = "spectral")]
    Spectral,
    /// Asynchronous deterministic Label Propagation.
    #[value(name = "label-prop")]
    LabelProp,
    /// K-Means++ over normalized 2D PivotMDS coordinates.
    #[value(name = "kmeans")]
    Kmeans,
}

/// Post-layout cluster refinement strategy (`--cluster-refine`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ClusterRefineArg {
    /// No cluster refinement.
    #[default]
    #[value(name = "none")]
    None,
    /// K-Means cluster assignment refinement (`ClusterRefineMethod::Kmeans`).
    #[value(name = "kmeans")]
    Kmeans,
    /// Hierarchical Agglomerative Clustering refinement (`ClusterRefineMethod::Hac`).
    #[value(name = "hac")]
    Hac,
}

/// Post-layout node overlap removal strategy (`--overlap-removal`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum OverlapRemovalArg {
    /// No overlap removal.
    #[default]
    #[value(name = "none")]
    None,
    /// Proximity stress overlap removal (`PrismOverlapRemoval`).
    #[value(name = "prism")]
    Prism,
    /// Delaunay/KdTree GTree overlap removal (`GTreeOverlapRemoval`).
    #[value(name = "gtree")]
    Gtree,
    /// FORBID stress-based overlap removal (`ForbidVariant::Forbid`).
    #[value(name = "forbid")]
    Forbid,
    /// FORBID' stress-based overlap removal (`ForbidVariant::ForbidPrime`).
    #[value(name = "forbid-prime")]
    ForbidPrime,
    /// Sparse FORBID overlap removal (`ForbidVariant::SparseForbid`).
    #[value(name = "sparse-forbid")]
    SparseForbid,
    /// PFS' scanline node overlap removal (`PfsPrimeOverlapRemoval`).
    #[value(name = "pfs-prime")]
    PfsPrime,
    /// Spatial-hash and golden-angle Vogel spiral twin/near-twin decluttering (`TwinDeclutterer`).
    #[value(name = "twin-declutter")]
    TwinDeclutter,
}

/// Non-Euclidean manifold geometry (`--manifold`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ManifoldArg {
    /// Standard Euclidean layout (`Layout2d` / `LayoutNd`).
    #[default]
    #[value(name = "none")]
    None,
    /// Hyperbolic Poincaré open unit disk (`ManifoldKind::HyperbolicPoincare`).
    #[value(name = "hyperbolic")]
    Hyperbolic,
    /// Hyperbolic 2D Lorentz / Gans hyperboloid coordinates (`ManifoldKind::HyperbolicLorentz`).
    #[value(name = "hyperbolic-lorentz")]
    HyperbolicLorentz,
    /// Unit sphere $S^2$ (`ManifoldKind::Spherical`).
    #[value(name = "spherical")]
    Spherical,
    /// Flat 2D torus $T^2 = [0, 1)^2$ (`ManifoldKind::Torus2d`).
    #[value(name = "torus")]
    Torus,
}

impl ManifoldArg {
    /// Converts the CLI manifold option into [`ManifoldKind`], returning `None` for Euclidean mode.
    pub fn to_manifold_kind(self) -> Option<ManifoldKind> {
        match self {
            Self::None => None,
            Self::Hyperbolic => Some(ManifoldKind::HyperbolicPoincare),
            Self::HyperbolicLorentz => Some(ManifoldKind::HyperbolicLorentz),
            Self::Spherical => Some(ManifoldKind::Spherical),
            Self::Torus => Some(ManifoldKind::Torus2d),
        }
    }
}

/// C2 entropy repulsion kernel override for tsNET methods (`--tsnet-entropy-kernel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum EntropyKernelArg {
    /// Linear inverse distance kernel `1 / (r * (r + epsilon_r))` (Eq. 2).
    #[value(name = "inverse-distance-linear")]
    InverseDistanceLinear,
    /// Softened inverse squared distance kernel `1 / (epsilon_r + s^2 + r^2)` (Eq. 8).
    #[value(name = "inverse-squared-softened")]
    InverseSquaredSoftened,
}

impl EntropyKernelArg {
    /// Converts the CLI entropy kernel selector into [`EntropyKernel`].
    pub fn to_entropy_kernel(self) -> EntropyKernel {
        match self {
            Self::InverseDistanceLinear => EntropyKernel::InverseDistanceLinear,
            Self::InverseSquaredSoftened => EntropyKernel::InverseSquaredSoftened,
        }
    }
}
