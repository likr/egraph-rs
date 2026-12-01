"""Python parity checks for uniform IterativeSolver.validate_target across all 32 solver classes."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from parity.common import bind_call


def _assert_err(label: str, exc_cls: type[BaseException] | tuple[type[BaseException], ...], fn: Callable[[], Any]) -> None:
    try:
        fn()
    except BaseException as exc:
        if "PanicException" in type(exc).__name__:
            raise AssertionError(f"{label} raised PanicException: {exc}") from exc
        if isinstance(exc, exc_cls):
            return
        raise AssertionError(f"{label}: expected {exc_cls}, got {type(exc).__name__}: {exc}") from exc
    raise AssertionError(f"{label}: expected error {exc_cls} but succeeded")


def run_solver_validate_target_checks(eg: Any) -> list[dict[str, Any]]:
    """Verify validate_target(layout) consistency and non-mutation across all 32 IterativeSolver classes."""
    import numpy as np

    t0 = time.perf_counter()
    g8 = eg.Graph.from_edges(8, [(i, (i + 1) % 8) for i in range(8)], directed=False, sanitize=True)
    labels8 = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.uint32)
    radii8 = np.full(8, 0.25, dtype=np.float64)

    l2_8 = eg.Layout2d.init(8, seed=42)
    l2_8_before = l2_8.coords(copy=True)
    l2_4 = eg.Layout2d.init(4, seed=42)
    l2_8_nan = eg.Layout2d.from_coords(l2_8_before)
    l2_8_nan.coords(copy=False)[0, 0] = float("nan")
    l3_8 = eg.Layout3d.init(8, seed=42)
    l3_4 = eg.Layout3d.init(4, seed=42)
    l3_8_nan = eg.Layout3d.from_coords(l3_8.coords(copy=True))
    l3_8_nan.coords(copy=False)[0, 0] = float("nan")
    lnd_8 = eg.LayoutNd.init(8, 3, seed=42)
    lnd_4 = eg.LayoutNd.init(4, 3, seed=42)
    lnd_8_nan = eg.LayoutNd.from_coords(lnd_8.coords(copy=True))
    lnd_8_nan.coords(copy=False)[0, 0] = float("nan")
    lmani_8 = eg.ManifoldLayout2d.init(eg.ManifoldKind.HyperbolicPoincare, 8, seed=42)
    lmani_4 = eg.ManifoldLayout2d.init(eg.ManifoldKind.HyperbolicPoincare, 4, seed=42)
    lmani_lor = eg.ManifoldLayout2d.init(eg.ManifoldKind.HyperbolicLorentz, 8, seed=42)
    lmani_8_nan = eg.ManifoldLayout2d.from_coords(eg.ManifoldKind.HyperbolicPoincare, lmani_8.coords(copy=True))
    lmani_8_nan.coords(copy=False)[0, 0] = float("nan")

    # 31 layout-target solvers (2D-only vs polymorphic) + 1 EdgePolylines solver (FdebSolver)
    poly_2d_factories: list[tuple[str, Callable[[], Any]]] = [
        ("DrGraphSolver", lambda: eg.DrGraphSolver(g8)),
        ("ForceAtlas2Solver", lambda: eg.ForceAtlas2Solver(g8)),
        ("FruchtermanReingoldSolver", lambda: eg.FruchtermanReingoldSolver(g8)),
        ("GraphCneSolver", lambda: eg.GraphCneSolver(g8)),
        ("GuMapSolver", lambda: eg.GuMapSolver.from_graph_dog(g8)),
        ("KamadaKawaiSolver", lambda: eg.KamadaKawaiSolver.from_graph(g8)),
        ("LargeVisSolver", lambda: eg.LargeVisSolver(g8)),
        ("LinLogSolver", lambda: eg.LinLogSolver(g8)),
        ("MaxentStressSolver", lambda: eg.MaxentStressSolver(g8)),
        ("PacmapGraphSolver", lambda: eg.PacmapGraphSolver(g8)),
        ("SgdSolver", lambda: eg.SgdSolver.full(g8)),
        ("Sgd2Solver", lambda: eg.Sgd2Solver(g8)),
        ("SnapTFdpSolver", lambda: eg.SnapTFdpSolver(g8)),
        ("StressMajorizationSolver", lambda: eg.StressMajorizationSolver.from_graph(g8)),
        ("TFdpSolver", lambda: eg.TFdpSolver(g8)),
        ("TsNetSolver", lambda: eg.TsNetSolver.pure_2hop(g8)),
        ("YifanHuSolver", lambda: eg.YifanHuSolver(g8)),
    ]
    fixed_2d_factories: list[tuple[str, Callable[[], Any]]] = [
        ("BackboneSolver", lambda: eg.BackboneSolver(g8)),
        ("ClusterRefineSolver", lambda: eg.ClusterRefineSolver(labels8)),
        ("CoseSolver", lambda: eg.CoseSolver(g8)),
        ("FcoseSolver", lambda: eg.FcoseSolver(g8)),
        ("ForbidOverlapRemoval", lambda: eg.ForbidOverlapRemoval.from_radii(radii8)),
        ("GTreeOverlapRemoval", lambda: eg.GTreeOverlapRemoval.from_radii(radii8)),
        ("GemSolver", lambda: eg.GemSolver(g8)),
        ("GripSolver", lambda: eg.GripSolver(g8)),
        ("GroupInABoxSolver", lambda: eg.GroupInABoxSolver(g8, labels8)),
        ("IbUmapSolver", lambda: eg.IbUmapSolver(g8)),
        ("PrismOverlapRemoval", lambda: eg.PrismOverlapRemoval.from_radii(radii8)),
        ("ScreenedPoissonRefiner", lambda: eg.ScreenedPoissonRefiner(8)),
        ("SelLayoutSolver", lambda: eg.SelLayoutSolver(g8)),
        ("SpatialIntruderRefiner", lambda: eg.SpatialIntruderRefiner(g8)),
    ]

    tested_classes: set[str] = set()
    for name, factory in poly_2d_factories:
        tested_classes.add(name)
        sv = factory()
        assert hasattr(sv, "validate_target"), f"{name} missing validate_target"
        assert sv.validate_target(l2_8) is None
        assert sv.status == eg.SolverStatus.Initialized and sv.iteration == 0
        assert np.array_equal(l2_8.coords(copy=True), l2_8_before)
        assert sv.run_steps(l2_8, 0) == eg.SolverStatus.Initialized
        assert sv.status == eg.SolverStatus.Initialized and sv.iteration == 0
        _assert_err(f"{name}/dim", eg.DimensionMismatchError, bind_call(sv.validate_target, l2_4))
        _assert_err(f"{name}/nan", eg.NonFiniteValueError, bind_call(sv.validate_target, l2_8_nan))
        _assert_err(f"{name}/wrong_target", eg.DimensionMismatchError, bind_call(sv.validate_target, l3_8))
        _assert_err(f"{name}/bad_obj", TypeError, bind_call(sv.validate_target, "bad"))
        assert sv.status == eg.SolverStatus.Initialized and sv.iteration == 0

    for name, factory in fixed_2d_factories:
        tested_classes.add(name)
        sv = factory()
        assert hasattr(sv, "validate_target"), f"{name} missing validate_target"
        assert sv.validate_target(l2_8) is None
        assert sv.status == eg.SolverStatus.Initialized and sv.iteration == 0
        assert np.array_equal(l2_8.coords(copy=True), l2_8_before)
        assert sv.run_steps(l2_8, 0) == eg.SolverStatus.Initialized
        assert sv.status == eg.SolverStatus.Initialized and sv.iteration == 0
        _assert_err(f"{name}/dim", eg.DimensionMismatchError, bind_call(sv.validate_target, l2_4))
        _assert_err(f"{name}/nan", eg.NonFiniteValueError, bind_call(sv.validate_target, l2_8_nan))
        _assert_err(f"{name}/wrong_target", (eg.DimensionMismatchError, TypeError), bind_call(sv.validate_target, l3_8))
        assert sv.status == eg.SolverStatus.Initialized and sv.iteration == 0

    # FdebSolver (32nd IterativeSolver) operating on EdgePolylines
    tested_classes.add("FdebSolver")
    poly8 = eg.EdgePolylines.straight_line_from_graph(g8, l2_8)
    poly4 = eg.EdgePolylines.straight_line_from_graph(eg.Graph.from_edges(4, [(0, 1), (1, 2)]), l2_4)
    poly8_3d = eg.EdgePolylines.straight_line_from_graph(g8, l3_8)
    poly8_nan = eg.EdgePolylines.straight_line_from_graph(g8, l2_8)
    poly8_nan.points(copy=False)[0, 0] = float("nan")
    fdeb = eg.FdebSolver(poly8, cycles=2, steps_per_cycle=4, minimum_edge_compatibility=0.0)
    assert fdeb.validate_target(poly8) is None
    assert fdeb.status == eg.SolverStatus.Initialized and fdeb.iteration == 0
    assert fdeb.run_steps(poly8, 0) == eg.SolverStatus.Initialized
    _assert_err("FdebSolver/dim", eg.DimensionMismatchError, bind_call(fdeb.validate_target, poly4))
    _assert_err("FdebSolver/wrong_target", eg.DimensionMismatchError, bind_call(fdeb.validate_target, poly8_3d))
    _assert_err("FdebSolver/nan", eg.NonFiniteValueError, bind_call(fdeb.validate_target, poly8_nan))
    _assert_err("FdebSolver/bad_obj", TypeError, bind_call(fdeb.validate_target, l2_8))

    assert len(tested_classes) == 32, f"expected 32 IterativeSolver classes, checked {len(tested_classes)}"

    # Multi-target validate_target checks (3D, N-D, Manifold2d locking)
    sv_3d = eg.ForceAtlas2Solver(g8, target=eg.TargetKind.Layout3d)
    assert sv_3d.validate_target(l3_8) is None
    _assert_err("fa2_3d/dim", eg.DimensionMismatchError, bind_call(sv_3d.validate_target, l3_4))
    _assert_err("fa2_3d/nan", eg.NonFiniteValueError, bind_call(sv_3d.validate_target, l3_8_nan))
    _assert_err("fa2_3d/l2", eg.DimensionMismatchError, bind_call(sv_3d.validate_target, l2_8))

    sv_nd = eg.SgdSolver.full(g8, target=eg.TargetKind.LayoutNd)
    assert sv_nd.validate_target(lnd_8) is None
    _assert_err("sgd_nd/dim", eg.DimensionMismatchError, bind_call(sv_nd.validate_target, lnd_4))
    _assert_err("sgd_nd/nan", eg.NonFiniteValueError, bind_call(sv_nd.validate_target, lnd_8_nan))
    _assert_err("sgd_nd/l2", eg.DimensionMismatchError, bind_call(sv_nd.validate_target, l2_8))

    sv_mani = eg.SgdSolver.full(g8, target=eg.TargetKind.Manifold2d)
    assert sv_mani.validate_target(lmani_8) is None
    # validate_target before step does not lock manifold kind; step locks it and validate_target enforces it afterward
    assert sv_mani.validate_target(lmani_lor) is None
    _assert_err("sgd_mani/dim", eg.DimensionMismatchError, bind_call(sv_mani.validate_target, lmani_4))
    _assert_err("sgd_mani/nan", eg.NonFiniteValueError, bind_call(sv_mani.validate_target, lmani_8_nan))
    sv_mani.step(lmani_8)
    _assert_err("sgd_mani/kind_lock", eg.UnsupportedOperationError, bind_call(sv_mani.validate_target, lmani_lor))

    return [{
        "case": "py_solver_validate_target_32",
        "status": "pass",
        "solvers_checked": len(tested_classes),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }]
