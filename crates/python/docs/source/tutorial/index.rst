Tutorial
========

This 7-chapter tutorial series provides a structured, hands-on guide to graph visualization in ``egraph`` v6 using published algorithms, zero-copy CSR/SoA buffers, and typed enum selectors.

.. toctree::
   :maxdepth: 2

   01_graph_basics
   02_initialization_and_stress_layouts
   03_force_and_neighborhood_layouts
   04_multilevel_community_and_constrained_layouts
   05_3d_and_manifold_layouts
   06_postprocessing_overlap_and_bundling
   07_quality_evaluation_and_visualization

Learning Path
-------------

Follow these chapters in order to build your understanding:

1. **Graph Basics & Data Structures**

   :doc:`01_graph_basics` - Construct zero-copy ``CsrGraph`` objects, inspect topology, load built-in datasets, and integrate with NetworkX.

2. **Initialization & Stress / Spectral Layouts**

   :doc:`02_initialization_and_stress_layouts` - Initialize coordinates with MDS and spectral ``LayoutGenerator`` classes (``ClassicalMds``, ``PivotMds``, ``Hde``, ``RdMds``, ``KorenSpectral``) and optimize distance-preserving layouts with ``StressMajorizationSolver``, ``KamadaKawaiSolver``, ``MaxentStressSolver``, and ``SgdSolver`` (``full``, ``random_pair``, ``ortmann_sparse_stress``, ``omega``).

3. **Force-Directed & Neighborhood-Preserving Layouts**

   :doc:`03_force_and_neighborhood_layouts` - Run force-directed solvers (``ForceAtlas2Solver``, ``YifanHuSolver``, ``LinLogSolver``, ``FruchtermanReingoldSolver``, ``GemSolver``, ``GripSolver``) and neighborhood-preserving embeddings (``TsNetSolver``, ``TFdpSolver``, ``IbUmapSolver``, ``GuMapSolver``, ``SnapTFdpSolver``, ``LargeVisSolver``, ``DrGraphSolver``, ``GraphCneSolver``).

4. **Multilevel, Community & Constrained / DAG Layouts**

   :doc:`04_multilevel_community_and_constrained_layouts` - Detect communities (``louvain_communities``, ``leiden_communities``, ``spectral_clustering``, ``label_propagation``, ``kmeans_plus_plus``), build backbone/clustered layouts (``coarsen_graph``, ``BackboneSolver``, ``SelLayoutSolver``, ``GroupInABoxSolver``, ``ClusterRefineSolver``, ``squarified_treemap``), and lay out DAGs with cycle removal, transitive reduction, layering, and VPSC separation constraints.

5. **3D & Non-Euclidean Manifold Layouts**

   :doc:`05_3d_and_manifold_layouts` - Compute 3D and :math:`N`-D layouts with ``Layout3d`` (``ArenaOctree3d``) and ``LayoutNd``, and optimize non-Euclidean embeddings on Poincaré, Lorentz, spherical, and torus manifolds using ``ManifoldLayout2d`` and ``ManifoldKind``.

6. **Post-Processing: Overlap Removal & Edge Bundling**

   :doc:`06_postprocessing_overlap_and_bundling` - Eliminate node overlaps with ``PrismOverlapRemoval``, ``GTreeOverlapRemoval``, ``ForbidOverlapRemoval``, ``PfsPrimeOverlapRemoval``, and VPSC projection, and bundle edges with ``EdgePolylines`` and ``FdebSolver``.

7. **Quality Evaluation & Visualization**

   :doc:`07_quality_evaluation_and_visualization` - Evaluate layouts selectively with ``evaluate_metrics`` and ``MetricTarget``, compute stress, neighborhood, crossing, overlap, and cluster-validity metrics, and render graphs with ``matplotlib`` and ``to_networkx``.

Prerequisites
-------------

Before starting these tutorials, you should:

* Have egraph installed (see :doc:`../getting_started/installation`)
* Be familiar with basic Python and NumPy programming
* Have ``matplotlib`` and ``networkx`` installed for interoperability and visualization chapters

Next Steps
----------

After completing the tutorials:

* Explore :doc:`../examples/index` for standalone examples and interactive Colab notebooks
* Check :doc:`../reference/paper_mapping` for complete bibliographic attribution
* Consult :doc:`../api/index` for detailed API documentation
