Overview
========

**egraph** is a high-performance, strictly single-threaded Python library for graph visualization and layout algorithms, powered by a pure CPU Rust core.

What is egraph v6?
------------------

egraph v6 provides a unified, zero-copy toolkit for:

* **Zero-copy CSR & SoA structures** - ``CsrGraph`` (``u32`` CSR topology + optional ``Dtype.Float64`` / ``Dtype.Float32`` weights), ``Layout2d``, ``Layout3d``, ``LayoutNd`` (``.dims``), ``ManifoldLayout2d``, and ``EdgePolylines``
* **3D / N-D spatial engine** - ``Layout3d``, ``ArenaOctree3d``, ``DynamicKdTree``, explicit ``target=TargetKind.Layout3d`` / ``TargetKind.LayoutNd`` solvers, and $N$-D quality metrics
* **Non-Euclidean geometries** - Poincaré disk (``ManifoldKind.HyperbolicPoincare``), Lorentz hyperboloid (``ManifoldKind.HyperbolicLorentz`` + ``to_poincare_layout()``), spherical surface (``ManifoldKind.Spherical``), and 2D torus (``ManifoldKind.Torus2d`` + ``torus_auto_pan()``) with physical metric scaling (``metric()``, ``scale``, ``aspect``, ``rescale_geodesic()``) and ``target=TargetKind.Manifold2d`` solvers
* **Ecosystem interoperability** - ``egraph.interop`` conversions for SciPy CSR matrices, NetworkX graphs, and python-igraph (including ``to_igraph`` and 2D/$N$-D/manifold ``to_networkx``)
* **Published layout solvers & generators** - ``StressMajorizationSolver``, ``KamadaKawaiSolver``, ``MaxentStressSolver``, ``SgdSolver`` (``full``, ``random_pair``, ``ortmann_sparse_stress``, ``omega``), ``ForceAtlas2Solver``, ``YifanHuSolver``, ``LinLogSolver``, ``FruchtermanReingoldSolver``, ``GemSolver``, ``GripSolver``, ``TsNetSolver`` (``from_graph_partial_bfs``, ``from_knn``, ``from_probabilities``, ``from_probabilities_with_stages``), ``TFdpSolver``, ``IbUmapSolver`` (``from_knn``, ``from_fuzzy_set``), ``GuMapSolver`` (``from_knn``, ``from_fuzzy_set``), ``SnapTFdpSolver``, ``LargeVisSolver``, ``DrGraphSolver``, ``GraphCneSolver``, ``BackboneSolver``, ``SelLayoutSolver``, ``GroupInABoxSolver``, ``ClusterRefineSolver``, ``LayoutGenerator`` classes (``ClassicalMds``, ``PivotMds``, ``Hde``, ``RdMds``, ``KorenSpectral``), overlap removal (``PrismOverlapRemoval``, ``GTreeOverlapRemoval``, ``ForbidOverlapRemoval``, ``PfsPrimeOverlapRemoval``), DAG layering & VPSC constraints, and ``EdgePolylines`` + ``FdebSolver``
* **Community detection & datasets** - 5 typed zero-copy Result classes (``LouvainResult``, ``LeidenResult``, ``KMeansResult``, ``LabelPropagationResult``, ``SpectralClusteringResult``), ``list_datasets``, and 7 synthetic generators
* **Selective quality evaluation (``MetricReport``) & ``EgraphError``** - ``evaluate_metrics`` with ``MetricTarget`` selectors for Scale-Normalized Stress (``SNS``), ``geodesic_distortion``, sweep-line & manifold crossings, ``NP1``/``NP2``, ``PRISM`` distortion, ``NOR``, ``sprawlter_nn``, Eades et al. (2017) ``S_RNG``/``S_GG`` (``drng_preservation``/``dgg_preservation``), cluster separation measures, and structured ``EgraphError(ValueError)`` exceptions

See :doc:`../reference/paper_mapping` for the complete algorithm-to-literature mapping across Rust, Python, and WebAssembly/TypeScript.

Key Features
------------

Zero-Copy & Single-Threaded Execution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

egraph v6 eliminates per-node host object allocations and threading non-determinism:

* **Flat CSR / SoA buffers**: ``CsrGraph`` stores compact ``u32`` arrays and ``Layout2d.coords(copy=False)`` / ``Layout3d.coords(copy=False)`` / ``LayoutNd.coords(copy=False)`` expose direct NumPy views
* **Target-checked cooperative stepping**: All iterative solvers implement ``step(target)``, ``run_steps(target, k)``, and ``run(target)`` with explicit typed ``TargetKind`` validation (``TargetKind.Layout2d``, ``TargetKind.Layout3d``, ``TargetKind.LayoutNd``, ``TargetKind.Manifold2d``) and ``SolverStatus`` progress states
* **Typed enums instead of string modes**: Every backend, target, manifold kind, dtype, schedule, and metric selector uses a native Rust-backed enum class (``TsNetBackend``, ``FieldRepulsionBackend``, ``ForceBackend``, ``FrBackend``, ``StressMajorizationBackend``, ``Dtype``, ``ManifoldKind``, ``MetricTarget``, etc.)
* **Deterministic RNG**: Seeded execution (``seed=42`` default) ensures reproducible layouts across Native Rust, Python, WebAssembly, and ``egraph-cli``

Layout Solvers
^^^^^^^^^^^^^^

* **Stress & SGD Solvers**: ``StressMajorizationSolver`` (``StressMajorizationBackend.Auto | EuclideanPcg | GeodesicGradient``), ``KamadaKawaiSolver``, ``MaxentStressSolver``, and ``SgdSolver`` (``full``, ``random_pair``, ``ortmann_sparse_stress`` with ``OrtmannPivotStrategy``, ``omega``) with ``SgdScheduleKind`` schedules
* **Force-Directed & Multilevel Solvers**: ``ForceAtlas2Solver``, ``YifanHuSolver``, ``LinLogSolver`` (``LinLogRepulsion``), ``FruchtermanReingoldSolver`` (``FrBackend.Auto | Exact | BarnesHut | Grid``), ``GemSolver``, ``GripSolver``, ``BackboneSolver``, ``SelLayoutSolver``, ``GroupInABoxSolver``, and ``ClusterRefineSolver``
* **Neighborhood & Embedding Solvers**: ``TsNetSolver`` (``from_graph_partial_bfs``, ``from_knn``, ``from_probabilities``, ``from_probabilities_with_stages`` across ``TsNetBackend.Auto | FitFft | LinearFft | BarnesHut | Exact``), ``TFdpSolver`` and ``IbUmapSolver`` (``from_knn``, ``from_fuzzy_set`` across ``FieldRepulsionBackend.Auto | IbFft | BarnesHut | Exact``), ``GuMapSolver`` (``from_knn``, ``from_fuzzy_set``), ``SnapTFdpSolver``, ``LargeVisSolver``, ``DrGraphSolver``, and ``GraphCneSolver`` (``GraphCneObjective``)
* **Initializers, Overlap Removal, Routing & Constraints**: ``ClassicalMds``, ``PivotMds``, ``Hde``, ``RdMds``, ``KorenSpectral``, ``PrismOverlapRemoval``, ``GTreeOverlapRemoval``, ``ForbidOverlapRemoval`` (``ForbidVariant.SparseForbid | Forbid | ForbidPrime``), ``PfsPrimeOverlapRemoval`` (``.apply(layout)``), ``remove_cycles``, ``transitive_reduction``, ``assign_layers`` (``LayeringMethod``), ``SeparationConstraint`` / ``project_layout_axis`` (``LayoutAxis``), and ``EdgePolylines`` + ``FdebSolver(polylines)``

Quality Metrics
^^^^^^^^^^^^^^^

Evaluate layouts selectively without wasted computation using ``evaluate_metrics`` (returning :class:`egraph.MetricReport`) with :class:`egraph.MetricTarget` selectors:

* **Scale-Normalized Stress (``SNS``) & Geodesic Distortion** - Closed-form optimal-scale stress and ``geodesic_distortion`` on manifolds
* **Edge Crossings** - Bentley-Ottmann sweep-line exact count, crossing angle, crosslessness, plus torus, spherical, and hyperbolic geodesic crossings
* **Neighborhood & Shape Preservation** - ``StaticKdTree``-accelerated 1-hop (``NP1``) and 2-hop (``NP2``), ``drng_preservation``, ``dgg_preservation``, ``gabriel_graph_property``, and ``node_resolution``
* **Cluster & Overlap Fidelity** - ``prism_distortion``, ``nor_metrics``, ``sprawlter_nn``, ``distance_consistency``, ``distribution_consistency``, ``class_density_measure``, ``histogram_density_measure``, ``sepme_*``, ``neighborhood_hit``, ``silhouette_score``, ``calinski_harabasz_score``, ``davies_bouldin_score``, ``partition_agreement``, ``cq_kmeans``, and ``cq_hac``

Next Steps
----------

* :doc:`installation` - Install egraph and optional extras
* :doc:`quickstart` - Build and run your first v6 graph layout
* :doc:`migration_v6` - Migrate from v5 / legacy alpha APIs
* :doc:`../tutorial/index` - Follow the 7-chapter step-by-step tutorial
* :doc:`../examples/index` - Explore complete v6 examples and interactive Colab notebooks
