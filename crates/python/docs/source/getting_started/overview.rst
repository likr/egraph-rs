Overview
========

**egraph** is a fast, deterministic, strictly single-threaded Python library for graph visualization and layout computation, powered by a pure CPU Rust core.

Mental Model: Data vs. Computation
----------------------------------

``egraph`` v6 separates **data containers** from **algorithms** so you can chain initializers, iterative solvers, post-processing passes, and quality metrics on the same zero-copy buffers without conversion overhead:

1. **Graph** (``CsrGraph``): Compact ``uint32`` Compressed Sparse Row topology with optional ``Dtype.Float64`` or ``Dtype.Float32`` edge weights. Import directly from edge lists, NumPy CSR arrays, built-in benchmark datasets, or ``egraph.interop`` (SciPy CSR, NetworkX, python-igraph).
2. **Coordinate Buffer** (``Layout2d``, ``Layout3d``, ``LayoutNd``, ``ManifoldLayout2d``, ``EdgePolylines``): Contiguous Structure-of-Arrays coordinate memory exposing zero-copy NumPy views via ``coords(copy=False)``.
3. **Layout Generator** (``generate()``): Fast one-shot algebraic or spectral initializers (``PivotMds``, ``ClassicalMds``, ``Hde``, ``RdMds``, ``KorenSpectral``, ``SfcLayout``) producing a starting layout buffer.
4. **Iterative Solver** (``step()`` / ``run_steps(k)`` / ``run()``): Cooperative solvers that refine coordinates in place—spanning stress/SGD, force-directed, neighborhood-preserving, multilevel, community/backbone, overlap removal, and edge bundling algorithms.
5. **Quality Evaluation** (``evaluate_metrics`` -> ``MetricReport``): Selective computation of published stress, neighborhood, crossing, aesthetic, overlap, and cluster-validity metrics using typed ``MetricTarget`` selectors.

Key Design Principles
---------------------

* **Zero-copy CSR / SoA buffers**: No per-node Python object allocations inside Rust inner loops; keep node labels and visual attributes in standard Python lists or NumPy arrays.
* **Strictly single-threaded & deterministic**: Explicit ``seed`` parameters (``seed=42`` default) produce reproducible layouts across Native Rust, Python, WebAssembly, and ``egraph-cli``.
* **Typed enums & fail-fast validation**: Every target space (``TargetKind``), scalar type (``Dtype``), manifold geometry (``ManifoldKind``), repulsion backend (``TsNetBackend``, ``FieldRepulsionBackend``, ``ForceBackend``, ``FrBackend``, ``StressMajorizationBackend``), schedule, and metric target uses a native Rust-backed enum class. Incompatible options raise structured ``EgraphError`` exceptions immediately.
* **2D, 3D, N-D & Non-Euclidean Support**: Pass ``target=TargetKind.Layout3d``, ``target=TargetKind.LayoutNd``, or ``target=TargetKind.Manifold2d`` to multi-space solvers to optimize on 3D Euclidean space (with ``ArenaOctree3d``), :math:`N`-D Euclidean space, or Riemannian manifolds (Poincaré disk, Lorentz hyperboloid, sphere :math:`S^2`, and periodic 2D torus).

Algorithm Families
------------------

* **Initializers**: ``ClassicalMds`` (Torgerson, 1952), ``PivotMds`` (Brandes & Pich, 2007), ``Hde`` (Harel & Koren, 2004), ``RdMds`` (Onoue, 2026), ``KorenSpectral`` (Koren, 2005), and ``SfcLayout`` (Muelder & Ma, 2008).
* **Stress & SGD**: ``StressMajorizationSolver`` (Gansner et al., 2005), ``KamadaKawaiSolver`` (Kamada & Kawai, 1989), ``MaxentStressSolver`` (Gansner et al., 2013), and ``SgdSolver`` (``full``, Zheng et al., 2019; ``ortmann_sparse_stress``, Ortmann et al., 2016; ``random_pair`` and ``omega``, Onoue, 2026).
* **Force-Directed & Multilevel**: ``ForceAtlas2Solver`` (Jacomy et al., 2014), ``YifanHuSolver`` (Hu, 2005), ``FruchtermanReingoldSolver`` (Fruchterman & Reingold, 1991), ``LinLogSolver`` (Noack, 2007), ``GemSolver`` (Frick et al., 1995), and ``GripSolver`` (Gajer & Kobourov, 2002).
* **Neighborhood-Preserving & Embeddings**: ``TsNetSolver`` (Kruiger et al., 2017; Linderman et al., 2019; Meidiana et al., 2025), ``TFdpSolver`` (Zhong et al., 2024), ``IbUmapSolver`` (Chen et al., 2026), ``GuMapSolver`` (Meidiana & Hong, 2025), ``SnapTFdpSolver`` (Chen et al., 2026), ``LargeVisSolver`` (Tang et al., 2016), ``DrGraphSolver`` (Zhu et al., 2021), and ``GraphCneSolver`` (Böhm et al., 2022; Böhm et al., 2025).
* **Community, Backbone & Constraints**: ``louvain_communities`` (Blondel et al., 2008), ``leiden_communities`` (Traag et al., 2019), ``spectral_clustering`` (Ng et al., 2001), ``label_propagation`` (Raghavan et al., 2007), ``kmeans_plus_plus`` (Arthur & Vassilvitskii, 2007), ``BackboneSolver`` (Nocaj et al., 2015), ``SelLayoutSolver`` (Xue et al., 2025), ``GroupInABoxSolver`` (Rodrigues et al., 2011; Chaturvedi et al., 2014), ``ClusterRefineSolver`` (Cai et al., 2024), DAG layering (Gansner et al., 1993), transitive reduction (Aho et al., 1972), and VPSC separation constraints (Dwyer et al., 2006).
* **Post-Processing & Edge Routing**: ``PrismOverlapRemoval`` (Gansner & Hu, 2010), ``GTreeOverlapRemoval`` (Nachmanson et al., 2016), ``ForbidOverlapRemoval`` (Giovannangeli et al., 2023), ``PfsPrimeOverlapRemoval`` (Hayashi et al., 1998), and ``EdgePolylines`` + ``FdebSolver`` (Holten & van Wijk, 2009).

For the complete one-implementation, one-paper attribution table, see :doc:`../reference/paper_mapping`. For major graph-drawing literature not yet implemented in ``egraph``, see :doc:`../reference/unimplemented_papers`.

Next Steps
----------

* :doc:`installation` - Install ``egraph`` and optional extras
* :doc:`quickstart` - Build and run your first v6 graph layout
* :doc:`migration_v6` - Migrate from v5 or earlier v6 prereleases
* :doc:`../tutorial/index` - Follow the 7-chapter step-by-step tutorial
* :doc:`../examples/index` - Explore standalone examples and interactive Colab notebooks
