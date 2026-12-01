Initialization and Stress / Spectral Layouts
=============================================

This chapter covers deterministic coordinate initialization with ``LayoutGenerator`` classes and distance-preserving optimization using stress majorization, Kamada–Kawai, Maxent-Stress, and Stochastic Gradient Descent (SGD).

Coordinate Initialization (``LayoutGenerator``)
-----------------------------------------------

``egraph`` separates coordinate buffers (``Layout2d``, ``Layout3d``, ``LayoutNd``) from layout initializers. Each initializer implements ``generate()`` and supports ``target=TargetKind.Layout2d | TargetKind.Layout3d | TargetKind.LayoutNd`` and ``dtype=Dtype.Float64 | Dtype.Float32``:

* **Classical MDS** (:class:`egraph.ClassicalMds`, :func:`egraph.classical_mds_2d`): Exact all-pairs shortest-path MDS for small graphs (Torgerson, 1952).
* **PivotMDS** (:class:`egraph.PivotMds`, :func:`egraph.pivot_mds_init`): Scalable landmark-based MDS using MaxMin shortest-path pivots (Brandes & Pich, 2007).
* **High-Dimensional Embedding** (:class:`egraph.Hde`, :func:`egraph.hde`): Projects high-dimensional BFS distances onto principal axes (Harel & Koren, 2004).
* **Resistance-Distance MDS** (:class:`egraph.RdMds`, :func:`egraph.rd_mds`): Spectral embedding :math:`D^{-1/2} U \Lambda^{-1/2}` derived from symmetric normalized Laplacian eigenpairs, reproducing effective-resistance distances at full rank (Onoue, 2026).
* **Koren Spectral Drawing** (:class:`egraph.KorenSpectral`, :func:`egraph.koren_spectral_init`): Degree-normalized Laplacian eigenvectors (Koren, 2005).

.. testcode:: python

    import egraph as eg

    karate = eg.load_dataset("karate")
    small = eg.Graph.from_edges(8, [(i, i + 1) for i in range(7)])

    l_cmds = eg.ClassicalMds(small).generate()
    l_pmds = eg.PivotMds(karate, num_pivots=16, seed=42).generate()
    l_hde = eg.Hde(karate, dimensions=16, seed=42).generate()
    l_rdmds = eg.RdMds(karate, dims=2, seed=42).generate()
    l_koren = eg.KorenSpectral(karate, seed=42).generate()

    assert all(
        layout.is_all_finite() and layout.coords(copy=False).shape[1] == 2
        for layout in (l_cmds, l_pmds, l_hde, l_rdmds, l_koren)
    )
    print("Initialized layouts:", l_cmds.num_nodes, l_pmds.num_nodes)

.. testoutput:: python

    Initialized layouts: 8 34

Stress Majorization, Kamada–Kawai, and Maxent-Stress
----------------------------------------------------

Iterative stress solvers refine initial coordinates by minimizing weighted graph-theoretic stress:

* :class:`egraph.StressMajorizationSolver`: Supports ``backend=eg.StressMajorizationBackend.Auto | EuclideanPcg | GeodesicGradient`` (Gansner et al., 2005).
* :class:`egraph.KamadaKawaiSolver`: Spring-energy minimization suitable for small and tree-like graphs (Kamada & Kawai, 1989).
* :class:`egraph.MaxentStressSolver`: Balances stress with maximum-entropy repulsion via ``backend=eg.ForceBackend.Auto | BarnesHut | Exact`` (Gansner et al., 2013).

.. testcode:: python

    import egraph as eg

    karate = eg.load_dataset("karate")
    layout_sm = eg.pivot_mds_init(karate, num_pivots=16, seed=42)
    sm = eg.StressMajorizationSolver.from_graph(
        karate,
        backend=eg.StressMajorizationBackend.EuclideanPcg,
        max_iterations=50,
    )
    sm.run(layout_sm)

    small = eg.Graph.from_edges(6, [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5)])
    layout_kk = eg.Layout2d.init(small.num_nodes, seed=42)
    eg.KamadaKawaiSolver.from_graph(small).run(layout_kk)

    layout_mx = eg.pivot_mds_init(karate, num_pivots=16, seed=42)
    eg.MaxentStressSolver(
        karate,
        backend=eg.ForceBackend.BarnesHut,
        stages=3,
        steps_per_stage=20,
        seed=42,
    ).run(layout_mx)

    assert layout_sm.is_all_finite() and layout_kk.is_all_finite() and layout_mx.is_all_finite()
    print("Stress solvers complete, last stress finite:", sm.last_stress is not None)

.. testoutput:: python

    Stress solvers complete, last stress finite: True

Stochastic Gradient Descent (``SgdSolver``)
-------------------------------------------

:class:`egraph.SgdSolver` provides four published SGD stress variants with configurable annealing schedules via :class:`egraph.SgdScheduleKind` (``Exponential``, ``Linear``, ``Quadratic``, ``Reciprocal``, ``Constant``, ``Squared``):

* ``SgdSolver.full(graph, ...)``: Exact all-pairs shortest-path SGD (Zheng et al., 2019).
* ``SgdSolver.random_pair(graph, pairs_per_node=..., ...)``: Random-pair sparse stress SGD for larger graphs (Onoue, 2026).
* ``SgdSolver.ortmann_sparse_stress(graph, pivot_strategy=..., ...)``: Sparse pivot-based stress with :class:`egraph.OrtmannPivotStrategy` (``KmeansSp``, ``MaxminRandomSp``, ``MaxminSp``) (Ortmann et al., 2016).
* ``SgdSolver.omega(graph, embedding, *, k=..., min_dist=..., ...)``: Resistance-distance stress guided by an ``RdMds`` spectral embedding (Onoue, 2026).

.. testcode:: python

    import egraph as eg

    karate = eg.load_dataset("karate")

    # Full-stress SGD with exponential schedule
    l_full = eg.Layout2d.init(karate.num_nodes, seed=42)
    eg.SgdSolver.full(
        karate,
        iterations=40,
        schedule=eg.SgdScheduleKind.Exponential,
        seed=42,
    ).run(l_full)

    # Random-pair SGD
    l_rp = eg.Layout2d.init(karate.num_nodes, seed=42)
    eg.SgdSolver.random_pair(karate, pairs_per_node=16, iterations=40, seed=42).run(l_rp)

    # Ortmann sparse stress SGD
    l_ort = eg.pivot_mds_init(karate, num_pivots=16, seed=42)
    eg.SgdSolver.ortmann_sparse_stress(
        karate,
        num_pivots=16,
        pivot_strategy=eg.OrtmannPivotStrategy.MaxminSp,
        iterations=60,
        seed=42,
    ).run(l_ort)

    # Omega resistance-distance SGD initialized from high-dimensional RdMds embedding
    emb = eg.rd_mds(karate, dims=8, seed=42)
    l_omega = eg.Layout2d.init(karate.num_nodes, seed=42)
    eg.SgdSolver.omega(karate, emb, k=15, iterations=40, seed=42).run(l_omega)

    assert all(l.is_all_finite() for l in (l_full, l_rp, l_ort, l_omega))
    print("SGD variants complete")

.. testoutput:: python

    SGD variants complete

Cooperative Stepping
--------------------

Every iterative solver exposes ``step(layout)``, ``run_steps(layout, steps)``, and ``run(layout)`` returning :class:`egraph.SolverStatus` (``Initialized``, ``Running``, ``Converged``, ``Completed``, ``Failed``):

.. testcode:: python

    import egraph as eg

    graph = eg.Graph.from_edges(8, [(i, (i + 1) % 8) for i in range(8)])
    layout = eg.Layout2d.init(graph.num_nodes, seed=42)
    sgd = eg.SgdSolver.full(graph, iterations=20, seed=42)

    assert sgd.status == eg.SolverStatus.Initialized
    status = sgd.run_steps(layout, 5)
    assert status == eg.SolverStatus.Running and sgd.iteration == 5
    status = sgd.run(layout)
    assert status == eg.SolverStatus.Completed and sgd.is_finished
    print("Final iteration:", sgd.iteration)

.. testoutput:: python

    Final iteration: 20

Next Steps
----------

* :doc:`03_force_and_neighborhood_layouts` - Explore force-directed and neighborhood-preserving solvers
* :doc:`05_3d_and_manifold_layouts` - Run MDS and SGD on 3D, :math:`N`-D, and non-Euclidean manifolds
* :doc:`../reference/paper_mapping` - Review literature references for each solver
