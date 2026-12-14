use egraph::clustering::{LeidenConfig, leiden};
use egraph::core::{
    DeterministicRng, EuclideanLayout, Graph, IterativeSolver, Layout2d, LayoutGenerator,
    RiemannianLayout,
};
use egraph::layout::{
    BackboneConfig, BackboneSolver, DefaultForceBackend, DefaultFrBackend, DefaultMaxentBackend,
    DefaultStressStrategy, DefaultTFdpBackend, DefaultTsNetBackend, DrGraphConfig, DrGraphSolver,
    EntropyKernel, ForceAtlas2Config, ForceAtlas2Solver, ForceRepulsion, FrRepulsion,
    FruchtermanReingoldConfig, FruchtermanReingoldSolver, GemConfig, GemSolver, GraphCneConfig,
    GraphCneSolver, GripConfig, GripSolver, GroupInABoxConfig, GroupInABoxSolver, GuMapConfig,
    GuMapSolver, GuMapTarget, IbUmapConfig, IbUmapSolver, KamadaKawaiConfig, KamadaKawaiSolver,
    LargeVisConfig, LargeVisSolver, LinLogConfig, LinLogRepulsionBackend, LinLogSolver,
    MaxentRepulsion, MaxentStressConfig, MaxentStressSolver, OrtmannSparseStressConfig,
    PacmapGraphConfig, PacmapGraphSolver, SelConfig, SelLayoutSolver, SfcConfig, SfcLayout,
    SgdScheduleConfig, SgdSolver, SnapTFdpConfig, SnapTFdpSolver, SparseBarrierConfig,
    StressMajorizationConfig, StressMajorizationSolver, StressMajorizationStrategy, TFdpConfig,
    TFdpRepulsion, TFdpSolver, TFdpStepKernels, TsNetConfig, TsNetRepulsion, TsNetSolver,
    TsNetStepKernels, YifanHuConfig, YifanHuRepulsion, YifanHuSolver, l_tsnet_knn_params,
};
use egraph::linalg::{Hde, KorenSpectral, PivotMds, normalize_layout_2d};
use egraph::neighborhood::DogVaradhanConfig;

use crate::args::{InitMethod, LayoutMethod};
use crate::compound_inputs::{ResolvedCompoundInputs, run_compound_layout_method};
use crate::io::{CliError, CliResult};

/// Builds an initial 2D layout using the requested [`InitMethod`].
pub fn build_initial_layout(
    graph: &Graph<f64>,
    init: InitMethod,
    seed: u64,
) -> CliResult<Layout2d<f64>> {
    let n = graph.num_nodes();
    match init {
        InitMethod::PivotMds => Ok(PivotMds::<Layout2d<f64>>::new(graph)
            .with_seed(seed)
            .generate()?),
        InitMethod::Koren => Ok(KorenSpectral::<Layout2d<f64>>::new(graph)
            .with_target_std(Some(1.0))
            .with_tol(1e-6)
            .with_max_iters(500)
            .with_seed(seed)
            .generate()?),
        InitMethod::Random => {
            let mut rng = DeterministicRng::from_seed_u64(seed);
            let mut xs = Vec::with_capacity(n);
            let mut ys = Vec::with_capacity(n);
            for _ in 0..n {
                xs.push(rng.next_f64() * 2.0 - 1.0);
                ys.push(rng.next_f64() * 2.0 - 1.0);
            }
            let mut layout = Layout2d::from_xy(xs, ys)?;
            normalize_layout_2d(&mut layout, 1.0, seed)?;
            Ok(layout)
        }
    }
}

/// Returns `true` when `method` is backed by [`SgdSolver`].
pub fn is_sgd_solver_method(method: LayoutMethod) -> bool {
    matches!(
        method,
        LayoutMethod::SgdBarrierDog | LayoutMethod::SgdFull | LayoutMethod::SgdOrtmann
    )
}

/// Returns `true` when `method` is backed by [`TsNetSolver`].
pub fn is_tsnet_method(method: LayoutMethod) -> bool {
    matches!(
        method,
        LayoutMethod::TsnetPure2hop
            | LayoutMethod::RnTsnet
            | LayoutMethod::RnTsnetFast
            | LayoutMethod::RnTsnetBalanced
            | LayoutMethod::RnTsnetDrng
            | LayoutMethod::GraphTsne
            | LayoutMethod::LTsnet
    )
}

/// Optional CLI overrides applied to tsNET solver configurations.
#[derive(Debug, Clone, Copy, Default)]
pub struct TsNetCliOptions {
    pub lr_warmup_steps: Option<usize>,
    pub max_step_norm: Option<f64>,
    pub entropy_kernel: Option<EntropyKernel>,
    pub adaptive_gains: Option<bool>,
}

fn apply_tsnet_overrides(mut cfg: TsNetConfig, opts: TsNetCliOptions) -> CliResult<TsNetConfig> {
    if let Some(steps) = opts.lr_warmup_steps {
        cfg = cfg.with_lr_warmup_steps(steps);
    }
    if let Some(cap) = opts.max_step_norm {
        cfg = cfg.with_max_step_norm(Some(cap));
    }
    if let Some(ek) = opts.entropy_kernel {
        cfg = cfg.with_entropy_kernel(ek);
    }
    if let Some(ag) = opts.adaptive_gains {
        cfg = cfg.with_adaptive_gains(ag);
    }
    cfg.validate()?;
    Ok(cfg)
}

/// Constructs an [`SgdSolver`] for any [`SgdSolver`]-backed [`LayoutMethod`].
pub fn build_sgd_solver<L: RiemannianLayout + 'static>(
    graph: &Graph<f64>,
    method: LayoutMethod,
    seed: u64,
) -> CliResult<SgdSolver<L>> {
    match method {
        LayoutMethod::SgdBarrierDog => {
            let dog_cfg = DogVaradhanConfig::new().with_seed(seed);
            let barrier_cfg = SparseBarrierConfig::new().with_seed(seed);
            let (solver, _barrier_stats, _dog_stats) =
                SgdSolver::sparse_barrier_dog(graph, &dog_cfg, &barrier_cfg)?;
            Ok(solver)
        }
        LayoutMethod::SgdFull => Ok(SgdSolver::full(graph, SgdScheduleConfig::default(), seed)?),
        LayoutMethod::SgdOrtmann => {
            let cfg = OrtmannSparseStressConfig::new().with_seed(seed);
            Ok(SgdSolver::ortmann_sparse_stress(graph, cfg)?)
        }
        other => Err(CliError::InvalidInput(format!(
            "method {:?} is not an SgdSolver preset",
            other
        ))),
    }
}

/// Runs a Riemannian-compatible layout method on `layout` with optional tsNET overrides.
/// Returns `Ok(false)` when `method` requires a Euclidean or 2D-only solver.
pub fn run_riemannian_method_with_tsnet_cli_options<L>(
    graph: &Graph<f64>,
    layout: &mut L,
    method: LayoutMethod,
    seed: u64,
    tsnet_opts: TsNetCliOptions,
) -> CliResult<bool>
where
    L: RiemannianLayout
        + GuMapTarget
        + DefaultTsNetBackend
        + DefaultStressStrategy
        + DefaultFrBackend
        + 'static,
    <L as DefaultTsNetBackend>::Backend: TsNetRepulsion<L> + Default,
    <L as DefaultTsNetBackend>::StepKernels: TsNetStepKernels<L> + Default,
    <L as DefaultStressStrategy>::Strategy: StressMajorizationStrategy<L> + Default,
    <L as DefaultFrBackend>::Backend: FrRepulsion<L> + Default,
{
    if is_sgd_solver_method(method) {
        let mut solver = build_sgd_solver(graph, method, seed)?;
        solver.run(layout)?;
        return Ok(true);
    }
    match method {
        LayoutMethod::SgdSnap => {
            let cfg = SnapTFdpConfig::new().with_seed(seed);
            let mut solver = SnapTFdpSolver::new(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::SgdPacmap => {
            let cfg = PacmapGraphConfig::new().with_seed(seed);
            let mut solver = PacmapGraphSolver::new(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::Largevis => {
            let cfg = LargeVisConfig::new().with_seed(seed);
            let mut solver = LargeVisSolver::new(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::Drgraph => {
            let cfg = DrGraphConfig::new().with_seed(seed);
            let mut solver = DrGraphSolver::new(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::GraphCne => {
            let cfg = GraphCneConfig::new().with_seed(seed);
            let mut solver = GraphCneSolver::new(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::TsnetPure2hop => {
            let n = graph.num_nodes();
            let cfg = apply_tsnet_overrides(
                TsNetConfig::pure_2hop_for_nodes(n).with_seed(seed),
                tsnet_opts,
            )?;
            let mut solver = TsNetSolver::<L>::from_graph_pure_2hop(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::RnTsnet => {
            let n = graph.num_nodes();
            let cfg = apply_tsnet_overrides(TsNetConfig::rn_tsnet(n).with_seed(seed), tsnet_opts)?;
            let mut solver = TsNetSolver::<L>::rn_tsnet(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::RnTsnetFast => {
            let n = graph.num_nodes();
            let cfg =
                apply_tsnet_overrides(TsNetConfig::rn_tsnet_fast(n).with_seed(seed), tsnet_opts)?;
            let mut solver = TsNetSolver::<L>::rn_tsnet_fast(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::RnTsnetBalanced => {
            let n = graph.num_nodes();
            let cfg = apply_tsnet_overrides(
                TsNetConfig::rn_tsnet_balanced(n).with_seed(seed),
                tsnet_opts,
            )?;
            let mut solver = TsNetSolver::<L>::rn_tsnet_balanced(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::RnTsnetDrng => {
            let n = graph.num_nodes();
            let cfg =
                apply_tsnet_overrides(TsNetConfig::rn_tsnet_drng(n).with_seed(seed), tsnet_opts)?;
            let mut solver = TsNetSolver::<L>::rn_tsnet_drng(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::GraphTsne => {
            let n = graph.num_nodes();
            let cfg =
                apply_tsnet_overrides(TsNetConfig::graph_tsne(n).with_seed(seed), tsnet_opts)?;
            let mut solver = TsNetSolver::<L>::graph_tsne(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::LTsnet => {
            let n = graph.num_nodes();
            let (k, perp) = if n <= 1 {
                (1, 1.0)
            } else {
                l_tsnet_knn_params(n)?
            };
            let cfg = apply_tsnet_overrides(TsNetConfig::l_tsnet().with_seed(seed), tsnet_opts)?;
            let mut solver = TsNetSolver::<L>::l_tsnet(graph, k, perp, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::Gumap => {
            let dog_cfg = DogVaradhanConfig::new().with_seed(seed);
            let g_cfg = GuMapConfig::new().with_seed(seed);
            let mut solver = GuMapSolver::from_graph_dog(graph, 32, &dog_cfg, g_cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::Stress => {
            let mut solver = StressMajorizationSolver::<L>::from_graph(
                graph,
                StressMajorizationConfig::default(),
            )?;
            solver.run(layout)?;
        }
        LayoutMethod::Kk => {
            let mut solver = KamadaKawaiSolver::from_graph(graph, KamadaKawaiConfig::default())?;
            solver.run(layout)?;
        }
        LayoutMethod::Fr => {
            let cfg = FruchtermanReingoldConfig::new().with_seed(seed);
            let mut solver = FruchtermanReingoldSolver::<L>::new(graph, cfg)?;
            solver.run(layout)?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Runs a Euclidean-compatible layout method on `layout` with optional tsNET overrides.
/// Returns `Ok(false)` when `method` is `Hde` or a 2D-only solver.
pub fn run_euclidean_method_with_tsnet_cli_options<L>(
    graph: &Graph<f64>,
    layout: &mut L,
    method: LayoutMethod,
    seed: u64,
    tsnet_opts: TsNetCliOptions,
) -> CliResult<bool>
where
    L: EuclideanLayout
        + GuMapTarget
        + DefaultTsNetBackend
        + DefaultTFdpBackend
        + DefaultForceBackend
        + DefaultFrBackend
        + DefaultMaxentBackend
        + DefaultStressStrategy
        + 'static,
    <L as DefaultTsNetBackend>::Backend: TsNetRepulsion<L> + Default,
    <L as DefaultTsNetBackend>::StepKernels: TsNetStepKernels<L> + Default,
    <L as DefaultTFdpBackend>::Backend: TFdpRepulsion<L> + Default,
    <L as DefaultTFdpBackend>::StepKernels: TFdpStepKernels<L> + Default,
    <L as DefaultForceBackend>::Backend:
        ForceRepulsion<L> + LinLogRepulsionBackend<L> + YifanHuRepulsion<L> + Default,
    <L as DefaultFrBackend>::Backend: FrRepulsion<L> + Default,
    <L as DefaultMaxentBackend>::Backend: MaxentRepulsion<L> + Default,
    <L as DefaultStressStrategy>::Strategy: StressMajorizationStrategy<L> + Default,
{
    if run_riemannian_method_with_tsnet_cli_options(graph, layout, method, seed, tsnet_opts)? {
        return Ok(true);
    }
    match method {
        LayoutMethod::Tfdp => {
            let cfg = TFdpConfig::new().with_seed(seed);
            let mut solver = TFdpSolver::<L>::new(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::Fa2 => {
            let cfg = ForceAtlas2Config::new().with_seed(seed);
            let mut solver = ForceAtlas2Solver::<L>::new(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::Fa2Overlap => {
            let cfg = ForceAtlas2Config::new()
                .with_prevent_overlap(true)
                .with_seed(seed);
            let mut solver = ForceAtlas2Solver::<L>::new(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::YifanHu => {
            let cfg = YifanHuConfig::new().with_seed(seed);
            let mut solver = YifanHuSolver::<L>::new(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::Linlog => {
            let cfg = LinLogConfig::new().with_seed(seed);
            let mut solver = LinLogSolver::<L>::new(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::Maxent => {
            let cfg = MaxentStressConfig::new().with_seed(seed);
            let mut solver = MaxentStressSolver::<L>::new(graph, cfg)?;
            solver.run(layout)?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Runs the selected layout solver in-place on `layout`.
pub fn run_layout_method(
    graph: &Graph<f64>,
    layout: &mut Layout2d<f64>,
    method: LayoutMethod,
    seed: u64,
) -> CliResult<()> {
    run_layout_method_with_labels(graph, layout, method, None, seed)
}

/// Runs the selected layout solver in-place on `layout`, forwarding optional `labels`
/// (used by [`LayoutMethod::Gib`]; auto-clustered via Leiden if `None`).
pub fn run_layout_method_with_labels(
    graph: &Graph<f64>,
    layout: &mut Layout2d<f64>,
    method: LayoutMethod,
    labels: Option<&[u32]>,
    seed: u64,
) -> CliResult<()> {
    run_layout_method_with_tsnet_cli_options(
        graph,
        layout,
        method,
        labels,
        seed,
        TsNetCliOptions::default(),
    )
}

/// Runs the selected layout solver in-place on `layout`, forwarding optional `labels` and
/// optional tsNET CLI overrides.
pub fn run_layout_method_with_tsnet_cli_options(
    graph: &Graph<f64>,
    layout: &mut Layout2d<f64>,
    method: LayoutMethod,
    labels: Option<&[u32]>,
    seed: u64,
    tsnet_opts: TsNetCliOptions,
) -> CliResult<()> {
    if run_euclidean_method_with_tsnet_cli_options(graph, layout, method, seed, tsnet_opts)? {
        return Ok(());
    }
    match method {
        LayoutMethod::Ibumap => {
            let dog_cfg = DogVaradhanConfig::new().with_seed(seed);
            let cfg = IbUmapConfig::new().with_seed(seed);
            let mut solver =
                IbUmapSolver::<Layout2d<f64>>::from_graph_dog(graph, 32, &dog_cfg, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::Backbone => {
            let cfg = BackboneConfig::new().with_seed(seed);
            let mut solver = BackboneSolver::new(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::Gib => {
            let resolved_labels = match labels {
                Some(lbls) => lbls.to_vec(),
                None => {
                    let l_cfg = LeidenConfig::new().with_seed(seed);
                    leiden(graph, &l_cfg)?.labels
                }
            };
            let cfg = GroupInABoxConfig::new().with_seed(seed);
            let mut solver = GroupInABoxSolver::new(graph, &resolved_labels, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::Hde => {
            *layout = Hde::<Layout2d<f64>>::new(graph)
                .with_seed(seed)
                .generate()?;
        }
        LayoutMethod::Grip => {
            let cfg = GripConfig::new().with_seed(seed);
            let mut solver = GripSolver::new(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::Gem => {
            let cfg = GemConfig::new().with_seed(seed);
            let mut solver = GemSolver::new(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::Sel => {
            let cfg = SelConfig::new().with_seed(seed);
            let mut solver = SelLayoutSolver::new(graph, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::Sfc => {
            let cfg = SfcConfig::new().with_seed(seed);
            let mut generator = SfcLayout::<f64, f64>::from_config(graph, cfg);
            *layout = generator.generate()?;
        }
        LayoutMethod::Cose | LayoutMethod::Fcose | LayoutMethod::FcoseDraft => {
            let inputs = ResolvedCompoundInputs::flat_defaults(graph)?;
            run_compound_layout_method(graph, layout, method, None, inputs, seed)?;
        }
        other => unreachable!("unhandled 2D layout method {:?}", other),
    }
    Ok(())
}
