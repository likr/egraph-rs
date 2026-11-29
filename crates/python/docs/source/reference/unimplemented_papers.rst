Major Unimplemented Graph-Drawing Literature
============================================

This reference records notable graph-drawing, dimensionality-reduction, distance-kernel, edge-routing, clustering, and layout-evaluation papers that are **not yet implemented** (or only **partially implemented**) in ``egraph``. For implemented algorithms and metrics, see :doc:`paper_mapping`.

* **One method and one paper per row**: Every row tracks a single algorithm, model, or metric alongside its authoritative publication.
* **Unified bibliographic style**: All citations follow ``Authors (YYYY). "Title." *Venue*, Vol(Issue), Pages.`` (or ``arXiv:XXXX.XXXXX.`` for preprints).
* **Status definitions**: ``Unimplemented`` indicates the core method is absent from ``egraph``; ``Partial`` indicates only a distinct building block or subset is currently shipped.

See also ``docs/UNIMPLEMENTED_PAPERS.md`` in the repository root for the standalone Markdown table.

1. Force-Directed, Multilevel & Unified Frameworks
--------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 10 30 38

   * - Method / Feature
     - Status
     - Relation to ``egraph``
     - Paper
   * - FM³ (``FMMM``) Potential-Field Multilevel Layout
     - Unimplemented
     - ``YifanHuSolver`` and ``GripSolver`` exist, but solar-system coarsening and multipole expansion are unimplemented.
     - Hachul, S., & Jünger, M. (2005). "Drawing Large Graphs with a Potential-Field-Based Multilevel Algorithm." *Graph Drawing (GD 2004)*, LNCS 3383, 285–295.
   * - ACE Algebraic Multigrid Spectral Layout
     - Unimplemented
     - ``KorenSpectral`` and ``AmgPcgSolver`` exist, but multilevel ACE eigenvector coarsening is unimplemented.
     - Koren, Y., Carmel, L., & Harel, D. (2003). "Drawing Huge Graphs by Algebraic Multigrid Optimization." *SIAM Multiscale Modeling & Simulation*, 1(4), 645–673.
   * - OpenOrd (``DrL``) Simulated-Annealing Layout
     - Unimplemented
     - Multi-stage edge-cutting simulated annealing with density-grid repulsion is unimplemented.
     - Martin, S., Brown, W. M., Klavans, R., & Boyack, K. W. (2011). "OpenOrd: An Open-Source Toolbox for Large Graph Layout." *Visualization and Data Analysis 2011*, Proc. SPIE 7868, 786806.
   * - Large Graph Layout (``LGL``)
     - Unimplemented
     - Minimum-spanning-tree progressive layout with grid-accelerated force refinement is unimplemented.
     - Adai, A. T., Date, S. V., Wieland, S. C., & Marcotte, E. M. (2004). "LGL: Creating a Map of Protein Function with an Algorithm for Visualizing Very Large Biological Networks." *Journal of Molecular Biology*, 340(1), 179–190.
   * - Taurus Unified Force Framework
     - Unimplemented
     - Force solvers are separate types rather than a unified parameterized quotient-force solver.
     - Xue, M., Wang, Z., Zhong, F., Wang, Y., Deussen, O., & Wang, Y. (2023). "Taurus: Towards a Unified Force Representation and Universal Solver for Graph Layout." *IEEE Transactions on Visualization and Computer Graphics*, 29(1), 886–895.
   * - AutoFDP Bilevel Model Selection
     - Unimplemented
     - Training-free bilevel search over force parameters targeting readability metrics is unimplemented.
     - Xue, M., Wang, Y., Wang, Z., Zhu, L., Cui, L., Chen, Y., Ding, Z., Deussen, O., & Wang, Y. (2026). "AutoFDP: Automatic Force-Based Model Selection for Multicriteria Graph Drawing." *IEEE Transactions on Visualization and Computer Graphics*, 32(2), 1554–1568.
   * - GLLA Unified Local-Adjustment Layout
     - Unimplemented
     - Unified force-directed framework supporting interactive local subgraph adjustments is unimplemented.
     - Bai, G., Yi, S., Li, Z., Sun, A., Zhang, J., Long, J., Zhou, F., & Zhao, Y. (2026). "GLLA: A Unified Force-Directed Graph Layout Framework Supporting Local Adjustments." *IEEE Transactions on Visualization and Computer Graphics*, 32(9), 7920–7935.
   * - Multilevel Maxent-Stress (``MulMent``)
     - Unimplemented
     - ``MaxentStressSolver`` is single-level; size-constrained coarsening and :math:`h`-level coarse repulsion are unimplemented.
     - Meyerhenke, H., Nöllenburg, M., & Schulz, C. (2018). "Drawing Large Graphs by Multilevel Maxent-Stress Optimization." *IEEE Transactions on Visualization and Computer Graphics*, 24(5), 1814–1827.

2. Multicriteria, Constrained & Non-Shortest-Path Stress Models
---------------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 10 30 38

   * - Method / Feature
     - Status
     - Relation to ``egraph``
     - Paper
   * - Multicriteria :math:`(\mathrm{SGD})^2`
     - Unimplemented
     - ``SgdSolver`` optimizes single-criterion distance stress; joint multi-criteria SGD is unimplemented.
     - Ahmed, R., De Luca, F., Devkota, S., Kobourov, S., & Li, M. (2022). "Multicriteria Scalable Graph Drawing via Stochastic Gradient Descent, (SGD)^2." *IEEE Transactions on Visualization and Computer Graphics*, 28(6), 2388–2399.
   * - Stress-Plus-X (``SPX``)
     - Unimplemented
     - Iterative stress optimization combined with crossing-angle or neighborhood penalties is unimplemented.
     - Devkota, S., Ahmed, R., De Luca, F., Isaacs, K. E., & Kobourov, S. (2019). "Stress-Plus-X (SPX) Graph Layout." *Graph Drawing and Network Visualization (GD 2019)*, LNCS 11904, 291–304.
   * - Local-to-Global Structures (``LGS``)
     - Unimplemented
     - Walk-count :math:`k`-NN local stress paired with logarithmic MaxEnt repulsion across scales is unimplemented.
     - Miller, J., Huroyan, V., & Kobourov, S. (2023). "Balancing between the Local and Global Structures (LGS) in Graph Embedding." *Graph Drawing and Network Visualization (GD 2023)*, LNCS 14465, 263–279.
   * - Stochastic Stress MDS (``SGD-MDS``)
     - Unimplemented
     - High-dimensional feature-matrix stochastic stress optimization bridging DR and graph drawing is unimplemented.
     - Hangan, D., Kobourov, S., & Miller, J. (2026). "Bridging Graph Drawing and Dimensionality Reduction with Stochastic Stress Optimization." arXiv:2605.00641.
   * - IPSep-CoLa Constrained Majorization
     - Partial
     - 1D/2D VPSC separation projection is implemented; the coupled ``solve_QPSC`` constrained majorization loop is unimplemented.
     - Dwyer, T., Koren, Y., & Marriott, K. (2006). "IPSEP-COLA: An Incremental Procedure for Separation Constraint Layout of Graphs." *IEEE Transactions on Visualization and Computer Graphics*, 12(5), 821–828.
   * - Constrained Stress Majorization
     - Unimplemented
     - Stress majorization with directional edge-orientation, region, and cluster-separation penalties is unimplemented.
     - Wang, Y., Wang, Y., Sun, Y., Zhu, L., Lu, K., Fu, C.-W., Sedlmair, M., Deussen, O., & Chen, B. (2018). "Revisiting Stress Majorization as a Unified Framework for Interactive Constrained Graph Visualization." *IEEE Transactions on Visualization and Computer Graphics*, 24(1), 489–499.
   * - Distance Adjustment Stress Model
     - Unimplemented
     - Iterative target-distance adjustment for reducing stress distortion on non-planar graphs is unimplemented.
     - Onoue, Y. (2024). "Distance Adjustment of a Graph Drawing Stress Model." arXiv:2403.15811.
   * - Persistent Homology Guided FDP
     - Unimplemented
     - 0D/1D persistent-homology guidance modifying attractive/repulsive forces is unimplemented.
     - Suh, A., Hajij, M., Wang, B., Scheidegger, C., & Rosen, P. (2020). "Persistent Homology Guided Force-Directed Graph Layouts." *IEEE Transactions on Visualization and Computer Graphics*, 26(1), 697–707.

3. Neighbor-Embedding, Density-Preserving & Neural Projections
--------------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 10 30 38

   * - Method / Feature
     - Status
     - Relation to ``egraph``
     - Paper
   * - SG-t-SNE & t-SNE-:math:`\Pi`
     - Unimplemented
     - Unconditional :math:`\lambda`-rescaling for sparse stochastic graphs and dual-grid/BSDB NUFFT are unimplemented.
     - Pitsianis, N., Iliopoulos, A.-S., Floros, D., & Sun, X. (2019). "Spaceland Embedding of Sparse Stochastic Graphs." *IEEE High Performance Extreme Computing Conference (HPEC 2019)*, 1–8.
   * - NNP-NET Neural t-SNE Graph Layout
     - Unimplemented
     - Neural surrogate projection for static and dynamic t-SNE graph layouts is unimplemented.
     - Hartskeerl, I., Mchedlidze, T., van Wageningen, S., Vangorp, P., & Telea, A. (2026). "NNP-NET: Accelerating t-SNE Graph Drawing for Large Static and Dynamic Graphs by Neural Networks." *IEEE Transactions on Visualization and Computer Graphics*, 32(7), 5401–5414.
   * - den-SNE & densMAP
     - Unimplemented
     - Local-radius density-preservation regularization for t-SNE and UMAP is unimplemented.
     - Narayan, A., Berger, B., & Cho, H. (2021). "Assessing Single-Cell Transcriptomic Variability through Density-Preserving Data Visualization." *Nature Biotechnology*, 39(6), 765–774.
   * - PHATE Potential Diffusion Embedding
     - Unimplemented
     - ``compute_diffusion_embedding`` provides diffusion maps, but PHATE log-potential MDS is unimplemented.
     - Moon, K. R., van Dijk, D., Wang, Z., Gigante, S., Burkhardt, D. B., Chen, W. S., Yim, K., van den Elzen, A., Hirn, M. J., Coifman, R. R., Ivanova, N. B., Wolf, G., & Krishnaswamy, S. (2019). "Visualizing Structure and Transitions in High-Dimensional Biological Data." *Nature Biotechnology*, 37(12), 1482–1492.
   * - TriMap Triplet Embedding
     - Unimplemented
     - Triplet-loss global-structure-preserving dimensionality reduction is unimplemented.
     - Amid, E., & Warmuth, M. K. (2022). "TriMap: Large-Scale Dimensionality Reduction Using Triplets." arXiv:1910.00204.
   * - PaCMAP Feature-Space Embedding
     - Unimplemented
     - Feature-space near/mid-near/further pair sampling and 3-phase dimensionality reduction for tabular data are unimplemented.
     - Wang, Y., Huang, H., Rudin, C., & Shaposhnik, Y. (2021). "Understanding How Dimension Reduction Tools Work: An Empirical Approach to Deciphering t-SNE, UMAP, TriMap, and PaCMAP for Data Visualization." *Journal of Machine Learning Research*, 22(201), 1–73.
   * - Local MDS
     - Unimplemented
     - Rank-based local neighborhood stress optimization and Trustworthiness & Continuity metrics are unimplemented.
     - Venna, J., & Kaski, S. (2006). "Local Multidimensional Scaling." *Neural Networks*, 19(6–7), 889–899.
   * - Least Square Projection (``LSP``)
     - Partial
     - ``neighborhood_hit`` is implemented, but the control-point Laplacian least-squares projection itself is unimplemented.
     - Paulovich, F. V., Nonato, L. G., Minghim, R., & Levkowitz, H. (2008). "Least Square Projection: A Fast High-Precision Multidimensional Projection Technique and Its Application to Document Mapping." *IEEE Transactions on Visualization and Computer Graphics*, 14(3), 564–575.

4. Hierarchical, Compound, Clustered, Map & Faithfulness Layouts
----------------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 10 30 38

   * - Method / Feature
     - Status
     - Relation to ``egraph``
     - Paper
   * - Sugiyama Hierarchical Framework
     - Partial
     - ``remove_cycles`` and ``assign_layers`` are implemented; crossing minimization and x-coordinate assignment are unimplemented.
     - Sugiyama, K., Tagawa, S., & Toda, M. (1981). "Methods for Visual Understanding of Hierarchical System Structures." *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-11(2), 109–125.
   * - CoSE Compound Force Layout
     - Unimplemented
     - Force-directed layout for nested compound graphs with dynamic container boxes is unimplemented.
     - Doğrusöz, U., Giral, E., Çetintaş, A., Çivril, A., & Demir, E. (2009). "A Layout Algorithm for Undirected Compound Graphs." *Information Sciences*, 179(7), 980–994.
   * - fCoSE Fast Constrained Compound Layout
     - Unimplemented
     - Spectral initialization coupled with constrained compound-graph force layout is unimplemented.
     - Balcı, H., & Doğrusöz, U. (2022). "fCoSE: A Fast Compound Graph Layout Algorithm with Constraint Support." *IEEE Transactions on Visualization and Computer Graphics*, 28(12), 4582–4593.
   * - TopoLayout Topological Multilevel Layout
     - Unimplemented
     - Decomposition into trees, biconnected components, and clusters with specialized sub-layouts is unimplemented.
     - Archambault, D., Munzner, T., & Auber, D. (2007). "TopoLayout: Multilevel Graph Layout by Topological Features." *IEEE Transactions on Visualization and Computer Graphics*, 13(2), 305–317.
   * - GMap Voronoi Geographic Map Layout
     - Unimplemented
     - Voronoi-cell cluster boundary extraction and map-coloring layout are unimplemented.
     - Gansner, E. R., Hu, Y., & Kobourov, S. G. (2010). "GMap: Drawing Graphs as Maps." *IEEE Pacific Visualization Symposium (PacificVis 2010)*, 201–208.
   * - MapSets Contiguous Region Maps
     - Unimplemented
     - Contiguous polygonal region assignment for embedded clustered graphs is unimplemented.
     - Efrat, A., Hu, Y., Kobourov, S. G., & Pupyrev, S. (2015). "MapSets: Visualizing Embedded and Clustered Graphs." *Journal of Graph Algorithms and Applications*, 19(2), 571–593.
   * - GraphMaps Multiscale Zoomable Maps
     - Unimplemented
     - Hierarchical zoom-level tile/railroad-map construction for interactive browsing is unimplemented.
     - Nachmanson, L., Prutkin, R., Lee, B., Henry Riche, N., Holroyd, A. E., & Chen, X. (2015). "GraphMaps: Browsing Large Graphs as Interactive Maps." *Graph Drawing and Network Visualization (GD 2015)*, LNCS 9411, 3–15.
   * - Treemap-Based Rapid Graph Layout
     - Unimplemented
     - ``squarified_treemap`` and ``SfcLayout`` exist, but hierarchical clustering paired with treemap vertex placement is unimplemented.
     - Muelder, C., & Ma, K.-L. (2008). "A Treemap Based Method for Rapid Layout of Large Graphs." *IEEE Pacific Visualization Symposium (PacificVis 2008)*, 231–238.
   * - GosperMap Space-Filling Hierarchy Map
     - Unimplemented
     - Gosper-curve hierarchical map regions for clustered graphs are unimplemented.
     - Auber, D., Huet, C., Lambert, A., Renoust, B., Sallaberry, A., & Saulnier, A. (2013). "GosperMap: Using a Gosper Curve for Laying Out Hierarchical Data." *IEEE Transactions on Visualization and Computer Graphics*, 19(11), 1820–1832.
   * - Enhanced Group-in-a-Box (``CD-GIB``)
     - Partial
     - ``GroupInABoxSolver`` implements squarified-treemap (``TR-GIB``) and force-directed (``FD-GIB``) modes; Chaturvedi et al.'s Croissant-Doughnut (``CD-GIB``) meta-layout is unimplemented.
     - Chaturvedi, S., Dunne, C., Ashktorab, Z., Zachariah, R., & Shneiderman, B. (2014). "Group-in-a-Box Meta-Layouts for Topological Clusters and Attribute-Based Groups: Space-Efficient Visualizations of Network Communities and Their Ties." *Computer Graphics Forum*, 33(8), 52–68.
   * - Shape-Faithful Graph Drawings
     - Unimplemented
     - Direct optimization of shape-based proximity faithfulness (:math:`S_{\mathrm{GG}}` / :math:`S_{\mathrm{RNG}}`) is unimplemented.
     - Meidiana, A., Hong, S.-H., & Eades, P. (2023). "Shape-Faithful Graph Drawings." *Graph Drawing and Network Visualization (GD 2022)*, LNCS 13764, 93–108.
   * - Connectivity-Faithful Graph Drawing
     - Unimplemented
     - Layout algorithms preserving :math:`k`-connectivity and cut-vertex structure are unimplemented.
     - Meidiana, A., Hong, S.-H., & Jing, Y. (2024). "Connectivity-Faithful Graph Drawing." *Graph Drawing and Network Visualization (GD 2024)*, LIPIcs 320, 17:1–17:17.

5. Dedicated Non-Euclidean Geodesic MDS
---------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 10 30 38

   * - Method / Feature
     - Status
     - Relation to ``egraph``
     - Paper
   * - Hyperbolic MDS (``H-MDS``)
     - Unimplemented
     - ``ManifoldLayout2d`` supports Riemannian SGD/majorization, but exact hyperbolic eigendecomposition ``H-MDS`` is unimplemented.
     - Miller, J., Kobourov, S., & Huroyan, V. (2022). "Browser-Based Hyperbolic Visualization of Graphs." *IEEE Pacific Visualization Symposium (PacificVis 2022)*, 71–80.
   * - Spherical MDS (``S-MDS``)
     - Unimplemented
     - ``ManifoldKind.Spherical`` supports Riemannian geodesic solvers, but spherical geodesic MDS with radius estimation is unimplemented.
     - Miller, J., Huroyan, V., & Kobourov, S. (2023). "Spherical Graph Drawing by Multi-Dimensional Scaling." *Graph Drawing and Network Visualization (GD 2022)*, LNCS 13764, 77–92.

6. Edge Bundling, Level-of-Detail & Density Rendering
-----------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 10 30 38

   * - Method / Feature
     - Status
     - Relation to ``egraph``
     - Paper
   * - MINGLE Multilevel Edge Bundling
     - Unimplemented
     - ``FdebSolver`` provides force-directed bundling; :math:`O(|E| \log |E|)` agglomerative bundling (``MINGLE``) is unimplemented.
     - Gansner, E. R., Hu, Y., North, S., & Scheidegger, C. (2011). "Multilevel Agglomerative Edge Bundling for Visualizing Large Graphs." *IEEE Pacific Visualization Symposium (PacificVis 2011)*, 187–194.
   * - Edge-Path Bundling
     - Unimplemented
     - Shortest-path edge routing along weighted graph spanners is unimplemented.
     - Wallinger, M., Archambault, D., Auber, D., Nöllenburg, M., & Peltonen, J. (2022). "Edge-Path Bundling: A Less Ambiguous Edge Bundling Approach." *IEEE Transactions on Visualization and Computer Graphics*, 28(1), 313–323.
   * - Interactive LOD Graph Rendering
     - Unimplemented
     - Kernel-density level-of-detail node aggregation and meta-edge abstraction are unimplemented.
     - Zinsmaier, M., Brandes, U., Deussen, O., & Strobelt, H. (2012). "Interactive Level-of-Detail Rendering of Large Graphs." *IEEE Transactions on Visualization and Computer Graphics*, 18(12), 2486–2495.
   * - Sunspot Plots
     - Unimplemented
     - Dual-scale shading combining discrete points and continuous density fields is unimplemented.
     - Trautner, T., Bolte, F., Stoppel, S., & Bruckner, S. (2020). "Sunspot Plots: Model-Based Structure Enhancement for Dense Scatter Plots." *Computer Graphics Forum*, 39(3), 551–563.
   * - Continuous Scatterplots
     - Unimplemented
     - Analytic continuous-density projection of geometric primitives is unimplemented.
     - Bachthaler, S., & Weiskopf, D. (2008). "Continuous Scatterplots." *IEEE Transactions on Visualization and Computer Graphics*, 14(6), 1428–1435.

7. Non-Shortest-Path Distances, Spectral Kernels & Community Detection
----------------------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 10 30 38

   * - Method / Feature
     - Status
     - Relation to ``egraph``
     - Paper
   * - Log-Forest / Walk Distances
     - Unimplemented
     - One-parameter graph-geodetic family interpolating between shortest-path and resistance distances is unimplemented.
     - Chebotarev, P. (2011). "A Class of Graph-Geodetic Distances Generalizing the Shortest-Path and the Resistance Distances." *Discrete Applied Mathematics*, 159(5), 295–302.
   * - Randomized Shortest Paths (``RSP``)
     - Unimplemented
     - Entropy-regularized free-energy / RSP distance family is unimplemented.
     - Kivimäki, I., Shimbo, M., & Saerens, M. (2014). "Developments in the Theory of Randomized Shortest Paths with a Comparison of Graph Node Distances." *Physica A: Statistical Mechanics and its Applications*, 393, 600–616.
   * - Biharmonic Distance
     - Unimplemented
     - Squared-inverse-eigenvalue Laplacian pseudoinverse distance :math:`L^{2+}` is unimplemented.
     - Lipman, Y., Rustamov, R. M., & Funkhouser, T. A. (2010). "Biharmonic Distance." *ACM Transactions on Graphics*, 29(3), Article 27.
   * - Geodesics in Heat (Heat Method)
     - Unimplemented
     - ``chebyshev_heat_spmv`` evaluates heat kernels, but normalized heat-gradient divergence + Poisson solve is unimplemented.
     - Crane, K., Weischedel, C., & Wardetzky, M. (2013). "Geodesics in Heat: A New Approach to Computing Distance Based on Heat Flow." *ACM Transactions on Graphics*, 32(5), Article 152.
   * - Infomap (Map Equation)
     - Unimplemented
     - Random-walk compression clustering is unimplemented (Louvain, Leiden, Spectral, and Label Propagation are provided).
     - Rosvall, M., & Bergstrom, C. T. (2008). "Maps of Random Walks on Complex Networks Reveal Community Structure." *Proceedings of the National Academy of Sciences*, 105(4), 1118–1123.
   * - Local Higher-Order Graph Clustering (``MAPPR``)
     - Unimplemented
     - Motif-conductance personalized PageRank local community detection is unimplemented.
     - Yin, H., Benson, A. R., Leskovec, J., & Gleich, D. F. (2017). "Local Higher-Order Graph Clustering." *Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD 2017)*, 555–564.

8. Quality Metrics, DR Reliability & Synthetic Benchmarks
---------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 10 30 38

   * - Method / Feature
     - Status
     - Relation to ``egraph``
     - Paper
   * - Degree-Based Shape Faithfulness (``dGG``, ``dRNG``, ``DSC``)
     - Unimplemented
     - ``drng_preservation`` and ``dgg_preservation`` implement Eades et al. (2017) unweighted :math:`S_{\mathrm{RNG}}` / :math:`S_{\mathrm{GG}}`; degree-weighted metrics are unimplemented.
     - Hong, S.-H., Meidiana, A., Wood, J., Bonilla Ataides, J. P., Eades, P., & Park, K. (2022). "dGG, dRNG, DSC: New Degree-Based Shape-Based Faithfulness Metrics for Large and Complex Graph Visualization." *IEEE Pacific Visualization Symposium (PacificVis 2022)*, 51–60.
   * - Degree-Constrained Shape Faithfulness (``dcGG``, ``dcRNG``)
     - Unimplemented
     - Degree-constrained proximity graph faithfulness metrics are unimplemented.
     - Fang, M., Balakumar, H., Hong, S.-H., & Meidiana, A. (2025). "dcGG, dcRNG: New Degree-Constrained Shape-Based Faithfulness Metrics." *IEEE Pacific Visualization Conference (PacificVis 2025)*, 30–35.
   * - Steadiness & Cohesiveness
     - Unimplemented
     - Inter-cluster false-group / missing-group projection reliability metrics are unimplemented.
     - Jeon, H., Ko, H.-K., Jo, J., Kim, Y., & Seo, J. (2022). "Measuring and Explaining the Inter-Cluster Reliability of Multidimensional Projections." *IEEE Transactions on Visualization and Computer Graphics*, 28(1), 551–561.
   * - Label-Trustworthiness & Label-Continuity (``Label-T&C``)
     - Unimplemented
     - Cluster-aware label-based DR evaluation correcting class-vs.-cluster bias is unimplemented.
     - Jeon, H., Kuo, Y.-H., Aupetit, M., Ma, K.-L., & Seo, J. (2024). "Classes Are Not Clusters: Improving Label-Based Evaluation of Dimensionality Reduction." *IEEE Transactions on Visualization and Computer Graphics*, 30(1), 781–791.
   * - ClustMe Perceptual Cluster Ranking
     - Unimplemented
     - Human-calibrated monochrome scatterplot cluster separation ranking is unimplemented (``SepMe`` baselines exist).
     - Abbas, M. M., Aupetit, M., Sedlmair, M., & Bensmail, H. (2019). "ClustMe: A Visual Quality Measure for Ranking Monochrome Scatterplots Based on Cluster Patterns." *Computer Graphics Forum*, 38(3), 225–236.
   * - Graph-Theoretic Scagnostics
     - Unimplemented
     - MST/alpha-shape/convex-hull geometric descriptors are unimplemented.
     - Wilkinson, L., Anand, A., & Grossman, R. L. (2005). "Graph-Theoretic Scagnostics." *IEEE Symposium on Information Visualization (InfoVis 2005)*, 157–164.
   * - Dynamic Graph Faithfulness Metrics
     - Unimplemented
     - Temporal stability and change-faithfulness metrics for dynamic graph sequences are unimplemented.
     - Meidiana, A., Hong, S.-H., & Eades, P. (2020). "New Quality Metrics for Dynamic Graph Drawing." *Graph Drawing and Network Visualization (GD 2020)*, LNCS 12590, 450–465.
   * - Sprawlter-NE & Sprawlter-EE
     - Partial
     - Node-node ``sprawlter_nn`` is implemented; node-edge (``Sprawlter-NE``) and edge-edge (``Sprawlter-EE``) variants are unimplemented.
     - Liu, Z., Itoh, T., Dawson, J. Q., & Munzner, T. (2020). "The Sprawlter Graph Readability Metric: Combining Sprawl and Area-Aware Clutter." *IEEE Transactions on Visualization and Computer Graphics*, 26(6), 2180–2191.
   * - LFR Community Benchmark Generator
     - Unimplemented
     - ``generate_sbm_graph`` provides SBMs, while power-law degree/community-size ``LFR`` generation is unimplemented.
     - Lancichinetti, A., Fortunato, S., & Radicchi, F. (2008). "Benchmark Graphs for Testing Community Detection Algorithms." *Physical Review E*, 78(4), 046110.
