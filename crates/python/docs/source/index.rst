Welcome to egraph Documentation
===============================

**egraph** is a fast, deterministic, strictly single-threaded Python library for graph drawing, layout optimization, community detection, and quality evaluation, powered by pure CPU Rust (``abi3-py310``).

.. toctree::
   :maxdepth: 3
   :caption: Contents:

   getting_started/index
   tutorial/index
   examples/index
   api/index
   reference/paper_mapping
   reference/unimplemented_papers

Where to Start
--------------

* **New to egraph?** Install the package (:doc:`getting_started/installation`), read the 5-minute :doc:`getting_started/quickstart`, and understand the core buffer/solver separation in :doc:`getting_started/overview`.
* **Learning step by step?** Follow the 7-chapter :doc:`tutorial/index` or launch the 9 interactive Google Colab notebooks (`notebooks/README.md <https://github.com/likr/egraph-rs/blob/master/notebooks/README.md>`_).
* **Want to explore interactively in your browser?** Try the single-feature WebAssembly demos (`examples/web <https://github.com/likr/egraph-rs/tree/master/examples/web>`_).
* **Looking up a specific class, enum, or function?** Browse the structured :doc:`api/index`.
* **Looking up academic references?** Consult the one-implementation, one-paper :doc:`reference/paper_mapping`, and review major graph-drawing literature not yet implemented in :doc:`reference/unimplemented_papers`.

Choosing an Algorithm
---------------------

.. list-table::
   :header-rows: 1
   :widths: 26 42 32

   * - Goal
     - Recommended Algorithms
     - Where to Learn
   * - Fast algebraic / spectral initialization
     - ``PivotMds`` (Brandes & Pich, 2007), ``ClassicalMds`` (Torgerson, 1952), ``Hde`` (Harel & Koren, 2004), ``RdMds`` (Onoue, 2026), ``KorenSpectral`` (Koren, 2005)
     - :doc:`tutorial/02_initialization_and_stress_layouts`
   * - Global distance & stress preservation
     - ``StressMajorizationSolver`` (Gansner et al., 2005), ``KamadaKawaiSolver`` (Kamada & Kawai, 1989), ``MaxentStressSolver`` (Gansner et al., 2013), ``SgdSolver`` (``full``, Zheng et al., 2019; ``ortmann_sparse_stress``, Ortmann et al., 2016; ``random_pair`` and ``omega``, Onoue, 2026)
     - :doc:`tutorial/02_initialization_and_stress_layouts`
   * - Local neighborhood preservation at scale
     - ``TsNetSolver`` (Kruiger et al., 2017; Meidiana et al., 2025), ``TFdpSolver`` (Zhong et al., 2024), ``IbUmapSolver`` (Chen et al., 2026), ``GuMapSolver`` (Meidiana & Hong, 2025), ``SnapTFdpSolver`` (Chen et al., 2026), ``LargeVisSolver`` (Tang et al., 2016), ``DrGraphSolver`` (Zhu et al., 2021), ``GraphCneSolver`` (Böhm et al., 2022; Böhm et al., 2025)
     - :doc:`tutorial/03_force_and_neighborhood_layouts`
   * - Force-directed & multilevel placement
     - ``ForceAtlas2Solver`` (Jacomy et al., 2014), ``YifanHuSolver`` (Hu, 2005), ``FruchtermanReingoldSolver`` (Fruchterman & Reingold, 1991), ``LinLogSolver`` (Noack, 2007), ``GemSolver`` (Frick et al., 1995), ``GripSolver`` (Gajer & Kobourov, 2002)
     - :doc:`tutorial/03_force_and_neighborhood_layouts`
   * - Communities, backbones & DAGs
     - ``leiden_communities`` (Traag et al., 2019), ``louvain_communities`` (Blondel et al., 2008), ``GroupInABoxSolver`` (Rodrigues et al., 2011; Chaturvedi et al., 2014), ``BackboneSolver`` (Nocaj et al., 2015), ``SelLayoutSolver`` (Xue et al., 2025), ``ClusterRefineSolver`` (Cai et al., 2024), DAG layering & VPSC
     - :doc:`tutorial/04_multilevel_community_and_constrained_layouts`
   * - 3D, :math:`N`-D & non-Euclidean spaces
     - ``Layout3d`` + ``ArenaOctree3d``, ``LayoutNd``, ``ManifoldLayout2d`` (Poincaré, Lorentz, spherical :math:`S^2`, flat 2D torus)
     - :doc:`tutorial/05_3d_and_manifold_layouts`
   * - Overlap removal & edge bundling
     - ``PrismOverlapRemoval`` (Gansner & Hu, 2010), ``GTreeOverlapRemoval`` (Nachmanson et al., 2016), ``ForbidOverlapRemoval`` (Giovannangeli et al., 2023), ``PfsPrimeOverlapRemoval`` (Hayashi et al., 1998), ``EdgePolylines`` + ``FdebSolver`` (Holten & van Wijk, 2009)
     - :doc:`tutorial/06_postprocessing_overlap_and_bundling`
   * - Layout quality evaluation
     - ``evaluate_metrics`` with ``MetricTarget`` (``SNS``, ``geodesic_distortion``, ``NP1``/``NP2``, crossings, ``S_RNG``/``S_GG``, ``DSC``, ``Silhouette``, ``NOR``, ``Sprawlter-NN``)
     - :doc:`tutorial/07_quality_evaluation_and_visualization`

Core Architecture
-----------------

* **Zero-copy buffers**: Compact ``u32`` CSR graphs (``CsrGraph``) and Structure-of-Arrays coordinate buffers (``Layout2d``, ``Layout3d``, ``LayoutNd``, ``ManifoldLayout2d``, ``EdgePolylines``) exposing zero-copy NumPy views.
* **Cooperative deterministic stepping**: Every iterative solver provides ``step()``, ``run_steps(k)``, and ``run()`` with explicit ``seed`` parameters and strictly single-threaded CPU execution.
* **Typed enums & structured errors**: Native Rust-backed enum classes (``TargetKind``, ``Dtype``, ``ManifoldKind``, ``MetricTarget``, backend enums) and the ``EgraphError(ValueError)`` exception hierarchy catch invalid configurations early.
* **Ecosystem interop**: Seamless conversion to and from SciPy CSR matrices, NetworkX, and python-igraph via ``egraph.interop``.

Indices and tables
==================

* :ref:`genindex`
* :ref:`search`
