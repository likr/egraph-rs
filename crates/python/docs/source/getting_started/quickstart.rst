Quick Start
===========

This guide shows how to build a ``CsrGraph``, run v6 layout solvers with typed enums, inspect zero-copy NumPy coordinates, and evaluate layout quality metrics.

Your First v6 Graph Layout (``CsrGraph`` + ``TsNetSolver.from_graph_partial_bfs``)
----------------------------------------------------------------------------------

Here is a minimal example creating a cycle graph directly from CSR arrays, initializing with PivotMDS, optimizing with ``TsNetSolver.from_graph_partial_bfs``, and evaluating quality metrics:

.. testcode:: python

    import numpy as np
    import egraph as eg

    # Create a 6-node cycle graph (0 - 1 - 2 - 3 - 4 - 5 - 0) from CSR arrays
    indptr = np.array([0, 2, 4, 6, 8, 10, 12], dtype=np.uint32)
    indices = np.array([1, 5, 0, 2, 1, 3, 2, 4, 3, 5, 4, 0], dtype=np.uint32)
    graph = eg.CsrGraph.from_csr(indptr, indices)

    # Initialize 2D layout using PivotMDS
    layout = eg.pivot_mds_init(graph, num_pivots=6, seed=42)

    # Optimize with tsNET via partial BFS k-NN graph construction
    solver = eg.TsNetSolver.from_graph_partial_bfs(
        graph,
        k=5,
        uniform_perplexity=3.0,
        backend=eg.TsNetBackend.Auto,
        stage_iterations=(30, 30, 40),
        seed=42,
    )
    solver.run(layout)

    # Access coordinates via a zero-copy NumPy view (shape: (6, 2))
    coords = layout.coords(copy=False)
    assert coords.shape == (6, 2)
    assert layout.is_all_finite()

    # Selectively evaluate SNS, NP2, and crossing number
    report = eg.evaluate_metrics(
        graph,
        layout,
        [
            eg.MetricTarget.ScaleNormalizedStress,
            eg.MetricTarget.NeighborhoodPreservation2Hop,
            eg.MetricTarget.CrossingNumber,
        ],
    )
    print("Metric keys:", sorted(report.keys()))

.. testoutput:: python

    Metric keys: ['crossing_number', 'neighborhood_preservation_2hop', 'scale_normalized_stress']

Using ``SgdSolver.ortmann_sparse_stress`` and ``TFdpSolver``
------------------------------------------------------------

You can switch solvers on the same ``CsrGraph`` and ``Layout2d`` buffer, including ``Dtype.Float32`` for large-scale memory efficiency:

.. testcode:: python

    import egraph as eg

    edges = [(i, (i + 1) % 10) for i in range(10)] + [(0, 5), (2, 7)]
    graph = eg.CsrGraph.from_edges(10, edges, directed=False, sanitize=True)

    # Ortmann Sparse Stress SGD
    layout_sgd = eg.pivot_mds_init(graph, num_pivots=6, seed=42)
    sgd = eg.SgdSolver.ortmann_sparse_stress(
        graph,
        num_pivots=8,
        pivot_strategy=eg.OrtmannPivotStrategy.MaxminSp,
        iterations=60,
        seed=42,
    )
    sgd.run(layout_sgd)
    assert layout_sgd.is_all_finite()

    # Bounded Student-t FDP with ibFFT repulsion (float32)
    layout_f32 = eg.pivot_mds_init(graph, num_pivots=6, seed=42, dtype=eg.Dtype.Float32)
    tfdp = eg.TFdpSolver(
        graph,
        alpha=0.1,
        backend=eg.FieldRepulsionBackend.IbFft,
        iterations=50,
        seed=42,
        dtype=eg.Dtype.Float32,
    )
    tfdp.run(layout_f32)
    assert layout_f32.dtype == eg.Dtype.Float32 and layout_f32.is_all_finite()
    print("Ortmann SGD & t-FDP complete")

.. testoutput:: python

    Ortmann SGD & t-FDP complete

Working with NetworkX and SciPy CSR (``egraph.interop``)
--------------------------------------------------------

In v6, use ``egraph.interop`` to convert NetworkX graphs, SciPy CSR matrices, or igraph objects directly into ``CsrGraph`` without storing Python objects in Rust:

.. testcode:: python

    import networkx as nx
    import scipy.sparse as sp
    import egraph as eg
    from egraph.interop import from_networkx, from_scipy_csr

    # Convert a NetworkX graph to CsrGraph
    nx_graph = nx.karate_club_graph()
    graph, nodes = from_networkx(nx_graph)
    assert graph.num_nodes == len(nodes) == 34

    # Or convert a SciPy CSR adjacency matrix directly
    adj = sp.csr_matrix(nx.to_scipy_sparse_array(nx_graph, format="csr", dtype=float))
    graph_sp = from_scipy_csr(adj)
    assert graph.num_edges == graph_sp.num_edges

    layout = eg.pivot_mds_init(graph, num_pivots=16, seed=42)
    eg.TsNetSolver.from_graph_partial_bfs(
        graph,
        k=15,
        uniform_perplexity=10.0,
        backend=eg.TsNetBackend.Auto,
        stage_iterations=(30, 30, 40),
        seed=42,
    ).run(layout)

    coords = layout.coords(copy=False)
    pos = {node: (float(coords[i, 0]), float(coords[i, 1])) for i, node in enumerate(nodes)}
    report = eg.evaluate_metrics(
        graph,
        layout,
        [
            eg.MetricTarget.ScaleNormalizedStress,
            eg.MetricTarget.NeighborhoodPreservation2Hop,
        ],
    )
    print("Interop nodes:", len(pos), "keys:", sorted(report.keys()))

.. testoutput:: python

    Interop nodes: 34 keys: ['neighborhood_preservation_2hop', 'scale_normalized_stress']

Cooperative Stepping
--------------------

Every v6 solver exposes ``step(layout)`` and ``run_steps(layout, steps)`` for progress tracking or incremental updates:

.. testcode:: python

    import egraph as eg

    graph = eg.CsrGraph.from_edges(8, [(i, (i + 1) % 8) for i in range(8)])
    layout = eg.pivot_mds_init(graph, num_pivots=4, seed=42)
    fa2 = eg.ForceAtlas2Solver(graph, iterations=20, seed=42)

    fa2.run_steps(layout, 10)
    assert fa2.iteration == 10 and not fa2.is_finished
    status = fa2.run(layout)
    assert fa2.is_finished and status == eg.SolverStatus.Completed
    print("Finished iterations:", fa2.iteration)

.. testoutput:: python

    Finished iterations: 20

Next Steps
----------

* :doc:`overview` - Review v6 architecture and features
* :doc:`migration_v6` - Migrate from v5 / legacy alpha APIs
* :doc:`../tutorial/index` - Follow the 7-chapter published curriculum
* :doc:`../examples/index` - Explore tsNET, t-FDP/ibUMAP/GUMAP, PRISM, FDEB, and manifold examples
* :doc:`../api/index` - Full API reference
