Examples
========

This section provides practical examples demonstrating ``egraph`` v6 published solvers, post-processing transforms, and non-Euclidean manifolds.

.. toctree::
   :maxdepth: 2

   tsnet_layouts
   unified_force_models
   prism_overlap_removal
   fdeb
   manifold_layouts

Overview
--------

Each example is self-contained and verified by Sphinx ``doctest``.

v6 Solvers & Workflows
----------------------

* :doc:`tsnet_layouts` - tsNET layouts via ``TsNetSolver.from_graph_partial_bfs``, ``from_knn``, and ``from_probabilities_with_stages`` with ``TsNetBackend``
* :doc:`unified_force_models` - ``TFdpSolver``, ``IbUmapSolver``, ``GuMapSolver``, ``SnapTFdpSolver``, ``ForceAtlas2Solver``, and ``YifanHuSolver``
* :doc:`prism_overlap_removal` - :math:`O(N \log N)` Delaunay PRISM overlap removal and ``prism_distortion``
* :doc:`fdeb` - Cooperative Force-Directed Edge Bundling (``EdgePolylines`` + ``FdebSolver``)
* :doc:`manifold_layouts` - Non-Euclidean ``ManifoldLayout2d`` (Poincaré Hyperbolic, Lorentz Hyperboloid, Spherical, Torus)

Interactive Colab Notebooks
---------------------------

For full end-to-end visual tutorials and benchmarks with ``matplotlib`` plots, see `notebooks/README.md <https://github.com/likr/egraph-rs/blob/master/notebooks/README.md>`_ or launch any of the 9 notebooks directly on Google Colab:

* **01 — Getting Started & Data Structures**: `GitHub <https://github.com/likr/egraph-rs/blob/master/notebooks/01_getting_started_and_data_structures.ipynb>`_ | `Open in Colab <https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/01_getting_started_and_data_structures.ipynb>`_
* **02 — Initialization & Stress Layouts**: `GitHub <https://github.com/likr/egraph-rs/blob/master/notebooks/02_initialization_and_stress_layouts.ipynb>`_ | `Open in Colab <https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/02_initialization_and_stress_layouts.ipynb>`_
* **03 — Neighborhood-Preserving Layouts**: `GitHub <https://github.com/likr/egraph-rs/blob/master/notebooks/03_neighborhood_preserving_layouts.ipynb>`_ | `Open in Colab <https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/03_neighborhood_preserving_layouts.ipynb>`_
* **04 — Force-Directed & Multilevel Layouts**: `GitHub <https://github.com/likr/egraph-rs/blob/master/notebooks/04_force_directed_and_multilevel_layouts.ipynb>`_ | `Open in Colab <https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/04_force_directed_and_multilevel_layouts.ipynb>`_
* **05 — Community, Clustered & DAG Layouts**: `GitHub <https://github.com/likr/egraph-rs/blob/master/notebooks/05_community_clustered_and_dag_layouts.ipynb>`_ | `Open in Colab <https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/05_community_clustered_and_dag_layouts.ipynb>`_
* **06 — Postprocessing, Overlap & Bundling**: `GitHub <https://github.com/likr/egraph-rs/blob/master/notebooks/06_postprocessing_overlap_and_bundling.ipynb>`_ | `Open in Colab <https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/06_postprocessing_overlap_and_bundling.ipynb>`_
* **07 — Non-Euclidean Manifold Layouts**: `GitHub <https://github.com/likr/egraph-rs/blob/master/notebooks/07_non_euclidean_manifold_layouts.ipynb>`_ | `Open in Colab <https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/07_non_euclidean_manifold_layouts.ipynb>`_
* **08 — Quality Metrics & Benchmarks**: `GitHub <https://github.com/likr/egraph-rs/blob/master/notebooks/08_quality_metrics_and_benchmarks.ipynb>`_ | `Open in Colab <https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/08_quality_metrics_and_benchmarks.ipynb>`_
* **09 — Spectral Diffusion & AMG Primitives**: `GitHub <https://github.com/likr/egraph-rs/blob/master/notebooks/09_spectral_diffusion_and_amg_primitives.ipynb>`_ | `Open in Colab <https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/09_spectral_diffusion_and_amg_primitives.ipynb>`_

Quick Example
-------------

.. testcode:: python

    import egraph as eg

    # Create a 4x4 grid graph via CsrGraph.from_edges
    edges = []
    for r in range(4):
        for c in range(4):
            u = r * 4 + c
            if c + 1 < 4:
                edges.append((u, u + 1))
            if r + 1 < 4:
                edges.append((u, u + 4))

    graph = eg.CsrGraph.from_edges(16, edges)
    layout = eg.pivot_mds_init(graph, num_pivots=8, seed=42)
    eg.TsNetSolver.from_graph_partial_bfs(
        graph,
        k=8,
        uniform_perplexity=8.0,
        backend=eg.TsNetBackend.Auto,
        stage_iterations=(20, 20, 30),
        seed=42,
    ).run(layout)

    report = eg.evaluate_metrics(
        graph,
        layout,
        [
            eg.MetricTarget.ScaleNormalizedStress,
            eg.MetricTarget.NeighborhoodPreservation2Hop,
            eg.MetricTarget.CrossingNumber,
        ],
    )
    assert layout.is_all_finite()
    assert 0.0 <= report["neighborhood_preservation_2hop"] <= 1.0
    print("Quick example complete")

.. testoutput:: python

    Quick example complete
