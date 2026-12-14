Migrating to egraph v6
======================

``egraph`` v6 (``6.0.0rc5``) introduces a clean-break, strictly single-threaded, zero-copy architecture across Native Rust, Python, and WebAssembly, replacing legacy string mode selectors with native typed enum classes.

For the full side-by-side Python and WebAssembly/TypeScript before/after guide—including the ``alpha.8 -> alpha.9`` clean-break remediation and typed enum migration—see ``docs/MIGRATION_V6.md`` in the repository (`MIGRATION_V6.md on GitHub <https://github.com/likr/egraph-rs/blob/master/docs/MIGRATION_V6.md>`_).

Summary of Key Changes
----------------------

1. **Host Object Weights Removed**: ``Graph`` + ``egraph.interop`` + Host-Side Arrays

   Replace ``Graph()`` / ``DiGraph()`` node/edge Python object payloads with ``Graph.from_csr(...)``, ``Graph.from_edges(...)``, or ``egraph.interop`` helpers (``from_scipy_csr``, ``to_scipy_csr``, ``from_networkx``, ``to_networkx``, ``from_igraph``, ``to_igraph``) while keeping labels and metadata in host-side Python lists or NumPy arrays.

2. **String Mode Selectors Abolished -> Native Typed Enums**

   Replace string literals for solver targets, backends, manifolds, dtypes, schedules, and metric selectors with native Rust-backed enum classes:

   * **Before (legacy string mode)**: ``target="layout3d"``, ``backend="fit_fft"``, ``dtype="float32"``, ``targets=["sns", "np2"]``
   * **After (typed enums)**: ``target=eg.TargetKind.Layout3d``, ``backend=eg.TsNetBackend.FitFft``, ``dtype=eg.Dtype.Float32`` (or ``np.float32``), ``[eg.MetricTarget.ScaleNormalizedStress, eg.MetricTarget.NeighborhoodPreservation2Hop]``

3. **Overlap Removal**: ``OverwrapRemoval`` -> ``PrismOverlapRemoval``, ``GTreeOverlapRemoval``, ``ForbidOverlapRemoval`` & ``PfsPrimeOverlapRemoval``

   Replace legacy ``OverwrapRemoval`` with :class:`egraph.PrismOverlapRemoval` (``from_radii`` or rectangular ``half_widths`` / ``half_heights``), :class:`egraph.GTreeOverlapRemoval`, :class:`egraph.ForbidOverlapRemoval`, and :class:`egraph.PfsPrimeOverlapRemoval` (``.apply(layout)``), and evaluate fidelity with :func:`egraph.prism_distortion` or :func:`egraph.nor_metrics`.

4. **Unified tsNET**: ``TsNet`` / ``BhTsNet`` / ``FitTsNet`` / ``LTsNet`` -> ``TsNetSolver``

   Replace the four legacy tsNET classes with the unified :class:`egraph.TsNetSolver` (``from_graph_partial_bfs``, ``from_knn``, ``from_probabilities``, ``from_probabilities_with_stages``, ``pure_2hop``, ``from_graph_row_normalized``, and canonical presets ``rn_tsnet``, ``rn_tsnet_fast``, ``graph_tsne``, and ``l_tsnet``), supporting ``backend=TsNetBackend.FitFft | LinearFft | BarnesHut | Exact``, :class:`egraph.EntropyKernel`, and cooperative polymorphic ``step(layout)`` / ``run_steps(layout, k)`` / ``run(layout)`` / ``validate_target(layout)``.

5. **Stress & Selective Metrics**: ``stress`` (``NS``) -> Scale-Normalized Stress (``SNS``) / ``MetricReport``

   Replace scale-sensitive ``stress(drawing, dm)`` with :func:`egraph.scale_normalized_stress` or selective :func:`egraph.evaluate_metrics` (accepting separate ``num_samples`` crossing and ``np_num_samples`` neighborhood-preservation budgets, plus ``dGG``/``dRNG`` via :func:`egraph.degree_gabriel_graph_preservation` / :func:`egraph.degree_relative_neighborhood_preservation` and ``dcGG``/``dcRNG`` via :func:`egraph.degree_constrained_gabriel_graph_preservation` / :func:`egraph.degree_constrained_relative_neighborhood_preservation`) returning :class:`egraph.MetricReport` from :class:`egraph.MetricTarget` selectors. Passing ``original_layout`` on non-2D layouts (``Layout3d``, ``LayoutNd``, ``ManifoldLayout2d``) fails fast with :class:`egraph.UnsupportedOperationError`.

6. **Iteration Arguments, Labels & Typed Cluster Results**

   Fixed-iteration solvers standardize on ``iterations`` (replacing ``t_max``, ``total_iterations``, ``n_epochs``, ``rounds``), convergent solvers standardize on ``max_iterations`` (replacing ``max_rounds``), and multi-stage solvers use structured names (``stage_iterations``, ``steps_per_cycle``). Community detection functions accept/return unified ``labels`` via 5 typed zero-copy Result classes (:class:`egraph.LouvainResult`, :class:`egraph.LeidenResult`, :class:`egraph.KMeansResult`, :class:`egraph.LabelPropagationResult`, :class:`egraph.SpectralClusteringResult`). ``InfoMap`` is excluded from v6.

7. **3D / N-D & Non-Euclidean Manifolds**

   Replace ``DrawingEuclidean2d`` with :class:`egraph.Layout2d`, :class:`egraph.Layout3d`, or :class:`egraph.LayoutNd` (with ``.dims`` and :class:`egraph.ArenaOctree3d` for 3D Barnes–Hut repulsion), and replace ``DrawingHyperbolic2d`` / ``DrawingSpherical2d`` / ``DrawingTorus2d`` with :class:`egraph.ManifoldLayout2d` initialized with :class:`egraph.ManifoldKind` (``ManifoldKind.HyperbolicPoincare``, ``ManifoldKind.HyperbolicLorentz``, ``ManifoldKind.Spherical``, ``ManifoldKind.Torus2d``).

8. **API Freeze Contracts**: ``target=``, ``EdgePolylines``, Separated Classes, Compound Solvers & ``EgraphError``

   Pass explicit ``target=TargetKind.Layout2d | TargetKind.Layout3d | TargetKind.LayoutNd | TargetKind.Manifold2d`` when constructing solvers for non-2D spaces, use ``validate_target(layout)`` uniformly across all 32 ``IterativeSolver`` classes, construct :class:`egraph.EdgePolylines` for :class:`egraph.FdebSolver`, use separated embedding and compound classes (:class:`egraph.TFdpSolver`, :class:`egraph.IbUmapSolver`, :class:`egraph.GuMapSolver`, :class:`egraph.SnapTFdpSolver`, :class:`egraph.LargeVisSolver`, :class:`egraph.DrGraphSolver`, :class:`egraph.GraphCneSolver`, :class:`egraph.CoseSolver`, :class:`egraph.FcoseSolver`, :class:`egraph.FcoseConstraints`, :class:`egraph.CompoundHierarchy`), ``LayoutGenerator.generate()`` (:class:`egraph.PivotMds`, :class:`egraph.ClassicalMds`, :class:`egraph.Hde`, :class:`egraph.RdMds` including ``RdMds.from_eigenpairs``, :class:`egraph.KorenSpectral`, :class:`egraph.SpectralCoords`, :class:`egraph.FcoseDraftGenerator`), ``LayoutTransform.apply()`` (:class:`egraph.PfsPrimeOverlapRemoval`), keyword-only ``*`` parameters (including ``SgdSolver.omega(graph, embedding, *, k=30, min_dist=0.001, ...)``), frozen Result objects (:class:`egraph.MetricReport`, :class:`egraph.NorMetrics`, :class:`egraph.PartitionAgreement`, :class:`egraph.FieldFftStats` via ``last_fft_stats()``), and the :class:`egraph.EgraphError` exception hierarchy. (Note: ``TwoHopScoringMode.LegacyUnnorm`` was renamed to ``TwoHopScoringMode.UnnormalizedLogDegree`` in ``6.0.0rc5``, and the obsolete ``IbUmapSolver.current_rho`` dummy getter was removed earlier in v6 RC releases to match Rust and WebAssembly; see ``CHANGELOG.md`` and ``docs/MIGRATION_V6.md`` for full ``6.0.0rc5`` details.)
