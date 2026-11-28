Welcome to egraph documentation
===============================

**egraph** is a high-performance, strictly single-threaded Python library for graph visualization and layout algorithms, powered by pure CPU Rust (``abi3-py310``).

.. toctree::
   :maxdepth: 3
   :caption: Contents:

   getting_started/index
   tutorial/index
   api/index
   reference/paper_mapping
   examples/index

Features
--------

* Zero-copy graph and coordinate buffers (``CsrGraph``, ``Layout2d``, ``Layout3d``, ``LayoutNd``, ``ManifoldLayout2d``, ``EdgePolylines``)
* 3D and $N$-dimensional spatial engine (``Layout3d``, ``ArenaOctree3d``, ``DynamicKdTree``, explicit ``target=TargetKind.Layout3d | TargetKind.LayoutNd`` solvers, $N$-D quality metrics)
* Non-Euclidean manifold engine (Poincaré hyperbolic disk ``ManifoldKind.HyperbolicPoincare``, Lorentz hyperboloid ``ManifoldKind.HyperbolicLorentz``, sphere ``ManifoldKind.Spherical``, periodic torus ``ManifoldKind.Torus2d`` with physical metric scaling (``metric()``, ``scale``, ``aspect``, ``rescale_geodesic``), ``torus_spectral_phase_init``, ``torus_auto_pan``, ``target=TargetKind.Manifold2d`` solvers, and geodesic crossings)
* Ecosystem interoperability via ``egraph.interop`` (``scipy.sparse``, ``networkx``, ``igraph`` via ``to_igraph`` / ``to_networkx``)
* Structured ``EgraphError(ValueError)`` exception hierarchy (9 typed subclasses matching ``CoreError``), native Rust-backed enum types (``TargetKind``, ``TsNetBackend``, ``MetricTarget``, etc.), and keyword-only ``*`` hyperparameters
* Comprehensive layout, clustering, and metric suite (see :doc:`reference/paper_mapping` for full literature attribution):

  * **Stress & SGD Solvers**: ``StressMajorizationSolver``, ``KamadaKawaiSolver``, ``MaxentStressSolver``, ``SgdSolver`` (``full``, ``random_pair``, ``ortmann_sparse_stress``, ``omega``, ``sparse_barrier_dog``), and ``Sgd2Solver``
  * **Force-Directed & Multilevel Solvers**: ``ForceAtlas2Solver``, ``YifanHuSolver``, ``LinLogSolver``, ``FruchtermanReingoldSolver``, ``GemSolver``, ``GripSolver``, ``BackboneSolver``, ``SelLayoutSolver``, and ``GroupInABoxSolver``
  * **Neighborhood-Preserving & Embedding Solvers**: ``TsNetSolver`` (with ``TsNetBackend``: ``Auto``, ``FitFft``, ``LinearFft``, ``BarnesHut``, ``Exact``), ``TFdpSolver``, ``IbUmapSolver``, ``GuMapSolver``, ``SnapTFdpSolver``, ``LargeVisSolver``, ``DrGraphSolver``, ``GraphCneSolver``, and ``PacmapGraphSolver``
  * **Initializers, Overlap Removal, Edge Routing & Post-Processing**: ``LayoutGenerator`` classes (``ClassicalMds``, ``PivotMds``, ``Hde``, ``RdMds``, ``KorenSpectral``, ``CoarseBackbone``, ``SfcLayout``), ``PrismOverlapRemoval``, ``ForbidOverlapRemoval``, ``GTreeOverlapRemoval``, ``LayoutTransform`` passes (``PfsPrimeOverlapRemoval``, ``TwinDeclutterer`` ``.apply()``), ``SpatialIntruderRefiner``, ``ScreenedPoissonField2d`` / ``ScreenedPoissonRefiner``, ``EdgePolylines`` + ``FdebSolver(polylines)``, ``transitive_reduction``, DAG layering, and separation constraints

* Community detection (5 zero-copy Result classes: ``LouvainResult``, ``LeidenResult``, ``KMeansResult``, ``LabelPropagationResult``, ``SpectralClusteringResult``) and coarsening (``coarsen_graph``, ``coarse_backbone_init``)
* Selective quality metrics returning ``MetricReport`` (``evaluate_metrics``, Scale-Normalized Stress ``SNS``, ``geodesic_distortion``, sweep-line & manifold crossings, ``NP1``/``NP2``, ``PRISM`` distortion, ``G-CAF``, ``NOR``, ``sprawlter_nn``, Eades 2017 ``S_RNG``/``S_GG`` via ``drng_preservation``/``dgg_preservation``, and cluster separation baselines)
* Built-in benchmark catalog (``list_datasets``, ``dataset_catalog``), 7 synthetic graph generators, ``DijkstraWorkspace``, MDS, Laplacian builders, ``ChebyshevDogKernel``, and the companion ``egraph-cli`` tool

Indices and tables
==================

* :ref:`genindex`
* :ref:`search`
