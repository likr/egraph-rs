use std::cell::Cell;

use egraph_core::{
    CoreError, CoreResult, Graph, IterativeSolver, Layout2d, Layout3d, LayoutNd, LayoutStorage,
    ManifoldKind, ManifoldLayout2d, MetricSpace, RiemannianLayout, SolverStatus,
};
use egraph_neighborhood::SymmetrizationMode;

use crate::backends::{Auto2d, Exact, FitFft};

use super::super::{
    DefaultTsNetBackend, TsNetConfig, TsNetRepulsion, TsNetSolver, TsNetStage, TsNetUpdateParams,
};
use super::{make_grid_graph, make_stages, seeded_layout};

#[rustfmt::skip]
const KARATE_EDGES: [(u32, u32); 78] = [
    (1,0),(1,2),(1,3),(1,7),(1,13),(1,17),(1,19),(1,21),(1,30),(0,2),(0,3),(0,4),(0,5),(0,6),
    (0,7),(0,8),(0,10),(0,11),(0,12),(0,13),(0,17),(0,19),(0,21),(0,31),(2,3),(2,7),(2,8),(2,9),
    (2,13),(2,27),(2,28),(2,32),(3,7),(3,12),(3,13),(4,6),(4,10),(5,6),(5,10),(5,16),(6,16),(8,30),
    (8,32),(8,33),(9,33),(13,33),(19,33),(25,23),(25,24),(25,31),(23,27),(23,29),(23,32),(23,33),
    (24,27),(24,31),(27,33),(28,31),(28,33),(29,26),(29,32),(29,33),(26,33),(30,32),(30,33),(31,32),
    (31,33),(32,14),(32,15),(32,18),(32,20),(32,22),(32,33),(14,33),(15,33),(18,33),(20,33),(22,33),
];

#[rustfmt::skip]
const DWT_72_EDGES: [(u32, u32); 75] = [
    (0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(5,12),(6,7),(7,8),(8,9),(9,10),(10,11),(11,13),(12,19),
    (13,25),(14,15),(15,16),(16,17),(17,18),(18,19),(19,20),(19,26),(20,21),(21,22),(22,23),(23,24),
    (24,25),(25,27),(26,33),(27,39),(28,29),(29,30),(30,31),(31,32),(32,33),(33,34),(33,40),(34,35),
    (35,36),(36,37),(37,38),(38,39),(39,41),(40,47),(41,53),(42,43),(43,44),(44,45),(45,46),(46,47),
    (47,48),(47,54),(48,49),(49,50),(50,51),(51,52),(52,53),(53,55),(54,61),(55,67),(56,57),(57,58),
    (58,59),(59,60),(60,61),(61,62),(61,68),(62,63),(63,64),(64,65),(65,66),(66,67),(67,69),(68,70),(69,71),
];

fn layout_span_xy(layout: &Layout2d<f64>) -> (f64, f64) {
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for (&x, &y) in layout.x().iter().zip(layout.y().iter()) {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    (max_x - min_x, max_y - min_y)
}

fn max_vel_2d(vel: &[f64]) -> f64 {
    vel.as_chunks::<2>()
        .0
        .iter()
        .map(|&[vx, vy]| vx.hypot(vy))
        .fold(0.0, f64::max)
}

fn max_flat_shift(a: &[f64], b: &[f64], dims: usize) -> f64 {
    a.chunks_exact(dims)
        .zip(b.chunks_exact(dims))
        .map(|(pa, pb)| {
            pa.iter()
                .zip(pb.iter())
                .fold(0.0_f64, |acc, (u, v)| acc.hypot(u - v))
        })
        .fold(0.0_f64, f64::max)
}

#[derive(Clone)]
struct CustomRiemannian3d(Vec<f64>, usize);

impl CustomRiemannian3d {
    fn new(n: usize, scale: f64) -> Self {
        let coords = (0..n)
            .flat_map(|i| {
                let a = (i as f64) * 0.7;
                [
                    scale * a.cos(),
                    scale * a.sin(),
                    scale * 0.1 * ((i % 5) as f64 - 2.0),
                ]
            })
            .collect();
        Self(coords, n)
    }
}

impl LayoutStorage for CustomRiemannian3d {
    type Scalar = f64;
    fn len(&self) -> usize {
        self.1
    }
    fn validate_finite(&self) -> CoreResult<()> {
        self.0
            .iter()
            .all(|v| v.is_finite())
            .then_some(())
            .ok_or_else(|| CoreError::non_finite("CustomRiemannian3d"))
    }
}

impl MetricSpace for CustomRiemannian3d {
    fn distance(&self, i: usize, j: usize) -> f64 {
        (0..3)
            .map(|d| (self.0[i * 3 + d] - self.0[j * 3 + d]).powi(2))
            .sum::<f64>()
            .sqrt()
    }
}

impl RiemannianLayout for CustomRiemannian3d {
    fn tangent_dim(&self) -> usize {
        3
    }
    fn log_map_into(&self, i: usize, j: usize, out: &mut [f64]) -> CoreResult<()> {
        for (d, slot) in out.iter_mut().enumerate().take(3) {
            *slot = self.0[j * 3 + d] - self.0[i * 3 + d];
        }
        Ok(())
    }
    fn exp_map(&mut self, i: usize, delta: &[f64]) -> CoreResult<()> {
        for (d, &dv) in delta.iter().enumerate().take(3) {
            self.0[i * 3 + d] += dv;
        }
        Ok(())
    }
    fn parallel_transport_into(&self, _: usize, _: &[f64], _: &mut [f64]) -> CoreResult<()> {
        Ok(())
    }
}

impl DefaultTsNetBackend for CustomRiemannian3d {
    type Backend = Exact;
}

struct SpyLrAndNormHook(Option<usize>, Cell<usize>);

impl TsNetRepulsion<Layout2d<f64>> for SpyLrAndNormHook {
    type State = Vec<f64>;
    fn validate_config(&self) -> CoreResult<()> {
        Ok(())
    }
    fn init_state(&self, _: usize, _: f64, _: bool, _: bool) -> CoreResult<Self::State> {
        Ok(Vec::new())
    }
    fn compute_repulsion(
        &self,
        _: &mut Self::State,
        _: &Layout2d<f64>,
        _: f64,
        _: bool,
        rep: &mut [f64],
        ent: &mut [f64],
    ) -> CoreResult<()> {
        rep.fill(0.0);
        ent.fill(0.0);
        Ok(())
    }
    fn try_apply_update(
        &self,
        state: &mut Self::State,
        _: &mut Layout2d<f64>,
        _: &mut [f64],
        params: &TsNetUpdateParams<'_>,
    ) -> Option<CoreResult<()>> {
        let step_idx = self.1.get();
        self.1.set(step_idx + 1);
        state.extend([params.effective_lr, params.max_step_norm.unwrap_or(-1.0)]);
        (self.0 == Some(step_idx))
            .then(|| Err(CoreError::numerical_breakdown("injected failure")))
            .or(Some(Ok(())))
    }
}

#[test]
fn test_config_presets_accessors_and_rollback_setters() {
    let p2h = TsNetConfig::pure_2hop();
    assert!(p2h.lr_warmup_steps() == 0 && p2h.max_step_norm().is_none());

    let rn = TsNetConfig::rn_tsnet();
    assert!(rn.stages().len() == 3 && rn.learning_rate().is_none() && rn.jacobi_precondition());
    assert!(rn.learning_rate_divisor() == 3.0 && rn.momentum() == 0.8);
    assert!(rn.lr_warmup_steps() == 25 && rn.max_step_norm() == Some(2.0));
    assert!(rn.symmetrization() == SymmetrizationMode::StandardTsne && rn.seed() == 42);
    rn.validate().unwrap();

    let gt = TsNetConfig::graph_tsne();
    assert!(gt.lr_warmup_steps() == 25 && gt.max_step_norm() == Some(2.0));
    assert_eq!(gt.stages(), rn.stages());
    gt.validate().unwrap();

    let lts = TsNetConfig::l_tsnet();
    assert_eq!(lts.stages().len(), 2);
    assert!(lts.stages()[0].iterations == 500 && lts.stages()[0].exaggeration == 4.0);
    assert!(lts.stages()[0].lambda_c == 0.1 && lts.stages()[0].lambda_r == 0.0);
    assert!(lts.stages()[1].iterations == 500 && lts.stages()[1].lambda_c == 0.01);
    assert!(lts.stages()[1].lambda_r == 0.6 && lts.learning_rate() == Some(200.0));
    assert!(
        !lts.jacobi_precondition() && lts.lr_warmup_steps() == 0 && lts.max_step_norm().is_none()
    );
    lts.validate().unwrap();

    let mut cfg = TsNetConfig::rn_tsnet();
    cfg.set_lr_warmup_steps(10).unwrap();
    assert_eq!(cfg.lr_warmup_steps(), 10);
    for bad_cap in [Some(0.0), Some(-1.0), Some(f64::NAN), Some(f64::INFINITY)] {
        assert!(cfg.set_max_step_norm(bad_cap).is_err());
        assert_eq!(cfg.max_step_norm(), Some(2.0));
    }
    cfg.set_max_step_norm(Some(3.5)).unwrap();
    assert_eq!(cfg.max_step_norm(), Some(3.5));
    cfg.set_max_step_norm(None).unwrap();
    assert_eq!(cfg.max_step_norm(), None);
}

#[test]
fn test_karate_and_dwt_72_rn_tsnet_convergence_and_small_n_lr_cap() {
    let karate = Graph::<()>::from_unweighted_edges(34, &KARATE_EDGES, false, false).unwrap();
    let dwt_72 = Graph::<()>::from_unweighted_edges(72, &DWT_72_EDGES, false, false).unwrap();
    for (name, graph) in [("karate", karate), ("dwt_72", dwt_72)] {
        let n = graph.num_nodes();
        let mut solver =
            TsNetSolver::<Layout2d<f64>>::rn_tsnet(&graph, TsNetConfig::rn_tsnet()).unwrap();
        assert!(solver.current_effective_lr() <= 2.0 * (n as f64));
        let mut layout = seeded_layout::<f64>(n, 0.5, 42);
        assert_eq!(solver.run(&mut layout).unwrap(), SolverStatus::Completed);
        assert!(layout.is_all_finite(), "{name} non-finite");
        assert_eq!(solver.current_effective_lr(), 0.0);
        let (sx, sy) = layout_span_xy(&layout);
        assert!(sx > 0.1 && sy > 0.1 && sx < 500.0 && sy < 500.0);
    }
}

#[test]
fn test_high_degree_hub_graph_stage1_span_bounded_under_rn_tsnet() {
    let n = 2500usize;
    let edges: Vec<(u32, u32)> = (1..1200u32)
        .map(|u| (0, u))
        .chain((1201..1850u32).map(|u| (1200, u)))
        .chain((1851..2500u32).map(|u| (1850, u)))
        .chain([(0, 1200), (1200, 1850), (1850, 0)])
        .collect();
    let graph = Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap();

    let mut init = seeded_layout::<f64>(n, 0.5, 19);
    let (xs, ys) = init.xy_mut();
    xs[0] = 0.5;
    ys[0] = 0.0;
    let (mx, my) = (
        xs.iter().sum::<f64>() / (n as f64),
        ys.iter().sum::<f64>() / (n as f64),
    );
    for i in 0..n {
        xs[i] -= mx;
        ys[i] -= my;
    }

    let unguarded = TsNetConfig::pure_2hop()
        .with_jacobi_precondition(false)
        .with_stages(make_stages(20, 0, 0, 0.0));
    let mut s_bad = TsNetSolver::<Layout2d<f64>, FitFft>::rn_tsnet_with_options_and_backend(
        &graph,
        0.0,
        Some(0),
        unguarded,
        FitFft::new(),
    )
    .unwrap();
    let mut l_bad = init.clone();
    s_bad.run_steps(&mut l_bad, 5).unwrap();
    let (bad_sx, bad_sy) = layout_span_xy(&l_bad);
    assert!(bad_sx.max(bad_sy) > 100.0, "got ({bad_sx}, {bad_sy})");

    let rn_cfg = TsNetConfig::rn_tsnet().with_stages(make_stages(20, 0, 0, 0.0));
    let mut s_rn = TsNetSolver::<Layout2d<f64>, Auto2d>::rn_tsnet(&graph, rn_cfg).unwrap();
    let mut l_rn = init;
    for step in 1..=20 {
        s_rn.step(&mut l_rn).unwrap();
        assert!(l_rn.is_all_finite(), "non-finite at step {step}");
        let (sx, sy) = layout_span_xy(&l_rn);
        assert!(sx <= 100.0 && sy <= 100.0, "step {step} span ({sx}, {sy})");
    }
}

#[test]
fn test_l_tsnet_edge_cases_and_disconnected_graphs() {
    let g = |n, e: &[(u32, u32)]| Graph::<()>::from_unweighted_edges(n, e, false, false).unwrap();
    let cfg = TsNetConfig::l_tsnet().with_stages(vec![
        TsNetStage::new()
            .with_iterations(4)
            .with_exaggeration(4.0)
            .with_lambda_c(0.1),
        TsNetStage::new()
            .with_iterations(4)
            .with_lambda_c(0.01)
            .with_lambda_r(0.6),
    ]);

    let mut s0 = TsNetSolver::<Layout2d<f64>>::l_tsnet(&g(0, &[]), cfg.clone()).unwrap();
    assert_eq!(
        s0.run(&mut Layout2d::<f64>::zeros(0)).unwrap(),
        SolverStatus::Converged
    );

    let mut s1 = TsNetSolver::<Layout2d<f64>>::l_tsnet(&g(1, &[]), cfg.clone()).unwrap();
    let mut l1 = Layout2d::from_xy(vec![1.5], vec![-2.5]).unwrap();
    assert_eq!(s1.run(&mut l1).unwrap(), SolverStatus::Converged);
    assert_eq!((l1.x(), l1.y()), (&[1.5][..], &[-2.5][..]));

    let mut s2 = TsNetSolver::<Layout2d<f64>>::l_tsnet(&g(2, &[(0, 1)]), cfg.clone()).unwrap();
    let mut l2 = seeded_layout::<f64>(2, 0.5, 5);
    assert_eq!(s2.run(&mut l2).unwrap(), SolverStatus::Completed);
    assert!(l2.is_all_finite());

    let disc = g(7, &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]);
    let mut s_disc = TsNetSolver::<Layout2d<f64>, Exact>::l_tsnet(&disc, cfg).unwrap();
    let mut l_disc = seeded_layout::<f64>(7, 0.5, 9);
    assert_eq!(s_disc.run(&mut l_disc).unwrap(), SolverStatus::Completed);
    assert!(l_disc.is_all_finite());
}

#[test]
fn test_max_step_norm_clamping_across_all_five_targets_and_hook() {
    type S2 = TsNetSolver<Layout2d<f64>, Exact>;
    type S3 = TsNetSolver<Layout3d<f64>, Exact>;
    type SNd = TsNetSolver<LayoutNd<f64>, Exact>;
    type SM = TsNetSolver<ManifoldLayout2d<f64>, Exact>;
    type SR = TsNetSolver<CustomRiemannian3d, Exact>;

    let grid = make_grid_graph(3, 3);
    let n = grid.num_nodes();
    let cap = 0.05;
    let cfg_cap = TsNetConfig::pure_2hop()
        .with_stages(make_stages(2, 0, 0, 0.0))
        .with_learning_rate(Some(500.0))
        .with_jacobi_precondition(false)
        .with_max_step_norm(Some(cap));
    let cfg_uncap = cfg_cap.clone().with_max_step_norm(None);

    let mut s2c = S2::from_graph_pure_2hop(&grid, cfg_cap.clone()).unwrap();
    let mut s2u = S2::from_graph_pure_2hop(&grid, cfg_uncap.clone()).unwrap();
    let mut l2c = seeded_layout::<f64>(n, 1.0, 13);
    let mut l2u = l2c.clone();
    s2c.step(&mut l2c).unwrap();
    s2u.step(&mut l2u).unwrap();
    assert!(max_vel_2d(s2c.space.vel_x().unwrap()) <= cap + 1e-12);
    assert!(max_vel_2d(s2u.space.vel_x().unwrap()) > cap * 2.0);

    let mut s3c = S3::from_graph_pure_2hop(&grid, cfg_cap.clone()).unwrap();
    let mut s3u = S3::from_graph_pure_2hop(&grid, cfg_uncap.clone()).unwrap();
    let l3i = Layout3d::from_xyz(
        (0..n).map(|i| (i % 3) as f64 - 1.0).collect(),
        (0..n).map(|i| (i / 3) as f64 - 1.0).collect(),
        (0..n).map(|i| ((i % 3) as f64 - 1.0) * 0.5).collect(),
    )
    .unwrap();
    let (mut l3c, mut l3u) = (l3i.clone(), l3i.clone());
    s3c.step(&mut l3c).unwrap();
    s3u.step(&mut l3u).unwrap();
    let shift3 = |l: &Layout3d<f64>| {
        (0..n)
            .map(|i| {
                (l.x()[i] - l3i.x()[i])
                    .hypot(l.y()[i] - l3i.y()[i])
                    .hypot(l.z()[i] - l3i.z()[i])
            })
            .fold(0.0_f64, f64::max)
    };
    assert!(shift3(&l3c) <= 2.0 * cap + 1e-12 && shift3(&l3u) > 2.0 * cap);

    let mut snc = SNd::from_graph_pure_2hop(&grid, cfg_cap.clone()).unwrap();
    let mut snu = SNd::from_graph_pure_2hop(&grid, cfg_uncap.clone()).unwrap();
    let lni_raw: Vec<f64> = (0..n * 4)
        .map(|k| ((k % 3) as f64) - 1.0 + 0.1 * ((k / 4) as f64 - 4.0))
        .collect();
    let lni = LayoutNd::<f64>::from_flat(n, 4, &lni_raw).unwrap();
    let (mut lnc, mut lnu) = (lni.clone(), lni.clone());
    snc.step(&mut lnc).unwrap();
    snu.step(&mut lnu).unwrap();
    assert!(max_flat_shift(lnc.coords(), lni.coords(), 4) <= 2.0 * cap + 1e-12);
    assert!(max_flat_shift(lnu.coords(), lni.coords(), 4) > 2.0 * cap);

    let mut smc = SM::from_graph_pure_2hop(&grid, cfg_cap.clone()).unwrap();
    let mut lmc =
        ManifoldLayout2d::<f64>::init(ManifoldKind::HyperbolicPoincare, n, 13, 0.3).unwrap();
    smc.step(&mut lmc).unwrap();
    assert!(max_vel_2d(smc.space.vel_x().unwrap()) <= cap + 1e-12);

    let mut src = SR::from_graph_pure_2hop(&grid, cfg_cap).unwrap();
    let mut sru = SR::from_graph_pure_2hop(&grid, cfg_uncap).unwrap();
    let lri = CustomRiemannian3d::new(n, 1.0);
    let (mut lrc, mut lru) = (lri.clone(), lri.clone());
    src.step(&mut lrc).unwrap();
    sru.step(&mut lru).unwrap();
    assert!(max_flat_shift(&lrc.0, &lri.0, 3) <= cap + 1e-12);
    assert!(max_flat_shift(&lru.0, &lri.0, 3) > cap * 2.0);

    let cfg_h = TsNetConfig::rn_tsnet()
        .with_stages(make_stages(2, 0, 0, 0.0))
        .with_max_step_norm(Some(0.25));
    let mut sh = TsNetSolver::<Layout2d<f64>, SpyLrAndNormHook>::rn_tsnet_with_backend(
        &grid,
        cfg_h,
        SpyLrAndNormHook(None, Cell::new(0)),
    )
    .unwrap();
    sh.step(&mut seeded_layout::<f64>(n, 0.5, 1)).unwrap();
    assert_eq!(sh.backend_state[1], 0.25);
}

#[test]
fn test_current_effective_lr_lifecycle_and_graph_tsne_parity() {
    type SHook = TsNetSolver<Layout2d<f64>, SpyLrAndNormHook>;
    type SExact = TsNetSolver<Layout2d<f64>, Exact>;

    let grid = make_grid_graph(4, 4);
    let n = grid.num_nodes();
    let cfg = TsNetConfig::rn_tsnet()
        .with_stages(vec![
            TsNetStage::new()
                .with_iterations(4)
                .with_exaggeration(4.0)
                .with_lambda_c(0.1),
            TsNetStage::new()
                .with_iterations(3)
                .with_lambda_c(0.0)
                .with_lambda_r(0.6),
        ])
        .with_learning_rate(Some(30.0))
        .with_lr_warmup_steps(3)
        .with_final_lr_floor(0.25);

    let mut solver =
        SHook::rn_tsnet_with_backend(&grid, cfg, SpyLrAndNormHook(None, Cell::new(0))).unwrap();
    let mut layout = seeded_layout::<f64>(n, 0.5, 21);
    let mut predicted = Vec::new();
    for _ in 0..7 {
        predicted.push(solver.current_effective_lr());
        solver.step(&mut layout).unwrap();
    }
    assert_eq!(solver.status(), SolverStatus::Completed);
    assert_eq!(solver.current_effective_lr(), 0.0);
    let actual: Vec<f64> = solver.backend_state.iter().step_by(2).copied().collect();
    for (step, (p, a)) in predicted.iter().zip(actual.iter()).enumerate() {
        assert_eq!(p.to_bits(), a.to_bits(), "step {step}: {p} vs {a}");
    }
    assert_eq!(predicted[0].to_bits(), (30.0_f64 * (1.0 / 3.0)).to_bits());
    assert_eq!(predicted[1].to_bits(), (30.0_f64 * (2.0 / 3.0)).to_bits());
    assert_eq!(predicted[2].to_bits(), 30.0_f64.to_bits());
    assert_eq!(predicted[4].to_bits(), 30.0_f64.to_bits());
    assert_eq!(predicted[6].to_bits(), 7.5_f64.to_bits());

    let mut s_fail = SHook::rn_tsnet_with_backend(
        &grid,
        TsNetConfig::rn_tsnet(),
        SpyLrAndNormHook(Some(0), Cell::new(0)),
    )
    .unwrap();
    assert!(s_fail.step(&mut layout).is_err());
    assert_eq!(s_fail.status(), SolverStatus::Failed);
    assert_eq!(s_fail.current_effective_lr(), 0.0);

    let s_zero = TsNetSolver::<Layout2d<f64>>::rn_tsnet(
        &grid,
        TsNetConfig::rn_tsnet().with_stages(Vec::new()),
    )
    .unwrap();
    assert_eq!(s_zero.status(), SolverStatus::Completed);
    assert_eq!(s_zero.current_effective_lr(), 0.0);

    let st = make_stages(5, 5, 5, 0.0);
    let s_gt =
        SExact::graph_tsne(&grid, TsNetConfig::graph_tsne().with_stages(st.clone())).unwrap();
    let s_gt_ovr =
        SExact::graph_tsne(&grid, TsNetConfig::rn_tsnet().with_stages(st.clone())).unwrap();
    let s_rn = SExact::rn_tsnet_with_options(
        &grid,
        0.0,
        Some(0),
        TsNetConfig::rn_tsnet().with_stages(st.clone()),
    )
    .unwrap();
    assert_eq!(s_gt.probabilities_csr(), s_rn.probabilities_csr());
    assert_eq!(s_gt_ovr.probabilities_csr(), s_rn.probabilities_csr());

    let s_rn_default =
        SExact::rn_tsnet(&grid, TsNetConfig::rn_tsnet().with_stages(st.clone())).unwrap();
    let s_rn_explicit = SExact::rn_tsnet_with_options(
        &grid,
        0.5,
        Some(256),
        TsNetConfig::rn_tsnet().with_stages(st.clone()),
    )
    .unwrap();
    assert_eq!(
        s_rn_default.probabilities_csr(),
        s_rn_explicit.probabilities_csr()
    );
    for bad_w2 in [-0.1, f64::NAN, f64::INFINITY] {
        assert!(
            SExact::rn_tsnet_with_options(&grid, bad_w2, None, TsNetConfig::rn_tsnet()).is_err()
        );
    }

    // Star+ring with 301 nodes (every ring node has 297 2-hop neighbors via center 0, >256)
    // verifies rn_tsnet defaults to max_2hop_per_node=Some(256) rather than Some(32) or None.
    let mut hub300_edges = Vec::new();
    for v in 1..=300u32 {
        hub300_edges.push((0, v));
        let next = if v == 300 { 1 } else { v + 1 };
        hub300_edges.push((v, next));
    }
    let hub300 = Graph::<()>::from_unweighted_edges(301, &hub300_edges, false, true).unwrap();
    let s_hub_def =
        SExact::rn_tsnet(&hub300, TsNetConfig::rn_tsnet().with_stages(st.clone())).unwrap();
    let s_hub_256 = SExact::rn_tsnet_with_options(
        &hub300,
        0.5,
        Some(256),
        TsNetConfig::rn_tsnet().with_stages(st.clone()),
    )
    .unwrap();
    let s_hub_32 = SExact::rn_tsnet_with_options(
        &hub300,
        0.5,
        Some(32),
        TsNetConfig::rn_tsnet().with_stages(st.clone()),
    )
    .unwrap();
    let s_hub_uncap =
        SExact::rn_tsnet_with_options(&hub300, 0.5, None, TsNetConfig::rn_tsnet().with_stages(st))
            .unwrap();
    assert_eq!(s_hub_def.probabilities_csr(), s_hub_256.probabilities_csr());
    assert_ne!(s_hub_def.probabilities_csr(), s_hub_32.probabilities_csr());
    assert_ne!(
        s_hub_def.probabilities_csr(),
        s_hub_uncap.probabilities_csr()
    );
}
