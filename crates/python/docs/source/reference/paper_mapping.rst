Algorithm & Feature Paper Correspondence
========================================

This reference maps layout solvers, initializers, transforms, manifold geometries, clustering algorithms, linear-algebra/neighborhood primitives, spatial indices, and quality metrics in ``egraph`` to their authoritative publications across **Native Rust**, **Python**, and **WebAssembly / TypeScript**.

* **One implementation and one paper per row**: Every row maps a single implementation entry point to a single authoritative publication.
* **Unified bibliographic style**: All citations follow ``Authors (YYYY). "Title." *Venue*, Vol(Issue), Pages.`` (or ``arXiv:XXXX.XXXXX.`` for preprints).
* **Major unimplemented literature**: See :doc:`unimplemented_papers` for notable graph-drawing algorithms, distances, rendering methods, and quality metrics not yet implemented in ``egraph``.

See also ``docs/PAPER_MAPPING.md`` and ``docs/UNIMPLEMENTED_PAPERS.md`` in the repository root for the standalone Markdown tables.

1. Layout Solvers
-----------------

.. list-table::
   :header-rows: 1
   :widths: 18 16 16 16 34

   * - Implementation
     - Rust API
     - Python API
     - WASM / TS API
     - Paper
   * - Full-Stress SGD
     - ``SgdSolver::full``
     - ``SgdSolver.full``
     - ``SgdSolver.full``
     - Zheng, J. X., Pawar, S., & Goodman, D. F. M. (2019). "Graph Drawing by Stochastic Gradient Descent." *IEEE Transactions on Visualization and Computer Graphics*, 25(9), 2738–2748.
   * - Random-Pair Stress SGD
     - ``SgdSolver::random_pair``
     - ``SgdSolver.random_pair``
     - ``SgdSolver.randomPair``
     - Onoue, Y. (2026). "Graph Drawing Stress Model with Resistance Distances." *IEEE Transactions on Visualization and Computer Graphics*, 32(6), 4710–4719.
   * - Ortmann Sparse Stress SGD
     - ``SgdSolver::ortmann_sparse_stress``
     - ``SgdSolver.ortmann_sparse_stress``
     - ``SgdSolver.ortmannSparseStress``
     - Ortmann, M., Klimenta, M., & Brandes, U. (2016). "A Sparse Stress Model." *Graph Drawing and Network Visualization (GD 2016)*, LNCS 9801, 18–32.
   * - Omega Resistance-Distance SGD
     - ``SgdSolver::omega``
     - ``SgdSolver.omega``
     - ``SgdSolver.omega``
     - Onoue, Y. (2026). "Graph Drawing Stress Model with Resistance Distances." *IEEE Transactions on Visualization and Computer Graphics*, 32(6), 4710–4719.
   * - Stress Majorization
     - ``StressMajorizationSolver``
     - ``StressMajorizationSolver``
     - ``StressMajorizationSolver``
     - Gansner, E. R., Koren, Y., & North, S. C. (2005). "Graph Drawing by Stress Majorization." *Graph Drawing (GD 2004)*, LNCS 3383, 239–250.
   * - Kamada–Kawai Spring Layout
     - ``KamadaKawaiSolver``
     - ``KamadaKawaiSolver``
     - ``KamadaKawaiSolver``
     - Kamada, T., & Kawai, S. (1989). "An Algorithm for Drawing General Undirected Graphs." *Information Processing Letters*, 31(1), 7–15.
   * - Maxent-Stress Layout
     - ``MaxentStressSolver``
     - ``MaxentStressSolver``
     - ``MaxentStressSolver``
     - Gansner, E. R., Hu, Y., & North, S. (2013). "A Maxent-Stress Model for Graph Layout." *IEEE Transactions on Visualization and Computer Graphics*, 19(6), 927–940.
   * - ForceAtlas2
     - ``ForceAtlas2Solver``
     - ``ForceAtlas2Solver``
     - ``ForceAtlas2Solver``
     - Jacomy, M., Venturini, T., Heymann, S., & Bastian, M. (2014). "ForceAtlas2, a Continuous Graph Layout Algorithm for Handy Network Visualization Designed for the Gephi Software." *PLOS ONE*, 9(6), e98679.
   * - Yifan Hu Multilevel Layout
     - ``YifanHuSolver``
     - ``YifanHuSolver``
     - ``YifanHuSolver``
     - Hu, Y. (2005). "Efficient, High-Quality Force-Directed Graph Drawing." *The Mathematica Journal*, 10(1), 37–71.
   * - LinLog Energy Model
     - ``LinLogSolver``
     - ``LinLogSolver``
     - ``LinLogSolver``
     - Noack, A. (2007). "Energy Models for Graph Clustering." *Journal of Graph Algorithms and Applications*, 11(2), 453–480.
   * - Fruchterman–Reingold
     - ``FruchtermanReingoldSolver``
     - ``FruchtermanReingoldSolver``
     - ``FruchtermanReingoldSolver``
     - Fruchterman, T. M. J., & Reingold, E. M. (1991). "Graph Drawing by Force-Directed Placement." *Software: Practice and Experience*, 21(11), 1129–1164.
   * - GEM Adaptive Layout
     - ``GemSolver``
     - ``GemSolver``
     - ``GemSolver``
     - Frick, A., Ludwig, A., & Mehldau, H. (1995). "A Fast Adaptive Layout Algorithm for Undirected Graphs." *Graph Drawing (GD 1994)*, LNCS 894, 388–403.
   * - GRIP Multilevel Placement
     - ``GripSolver``
     - ``GripSolver``
     - ``GripSolver``
     - Gajer, P., & Kobourov, S. G. (2002). "GRIP: Graph Drawing with Intelligent Placement." *Journal of Graph Algorithms and Applications*, 6(3), 203–224.
   * - tsNET (Precomputed Probabilities)
     - ``TsNetSolver::from_probabilities``
     - ``TsNetSolver.from_probabilities``
     - ``TsNetSolver.fromProbabilities``
     - Kruiger, J. F., Rauber, P. E., Martins, R. M., Kerren, A., Kobourov, S., & Telea, A. C. (2017). "Graph Layouts by t-SNE." *Computer Graphics Forum*, 36(3), 283–294.
   * - tsNET (Precomputed :math:`k`-NN)
     - ``TsNetSolver::from_knn``
     - ``TsNetSolver.from_knn``
     - ``TsNetSolver.fromKnn``
     - Kruiger, J. F., Rauber, P. E., Martins, R. M., Kerren, A., Kobourov, S., & Telea, A. C. (2017). "Graph Layouts by t-SNE." *Computer Graphics Forum*, 36(3), 283–294.
   * - tsNET (Partial-BFS :math:`k`-NN)
     - ``TsNetSolver::from_graph_partial_bfs``
     - ``TsNetSolver.from_graph_partial_bfs``
     - ``TsNetSolver.fromGraphPartialBfs``
     - Meidiana, A., Hong, S.-H., & Ma, K.-L. (2025). "BH-tsNET, FIt-tsNET, L-tsNET: Fast tsNET Algorithms for Large Graph Drawing." arXiv:2509.19785.
   * - FIt-SNE Polynomial FFT Repulsion
     - ``FitFft``
     - ``TsNetBackend.FitFft``
     - ``TsNetBackend.FitFft``
     - Linderman, G. C., Rachh, M., Hoskins, J. G., Steinerberger, S., & Kluger, Y. (2019). "Fast Interpolation-Based t-SNE for Improved Visualization of Single-Cell RNA-Seq Data." *Nature Methods*, 16(3), 243–245.
   * - Linear-Time Fused FFT Repulsion (L-tsNET)
     - ``LinearFft``
     - ``TsNetBackend.LinearFft``
     - ``TsNetBackend.LinearFft``
     - Meidiana, A., Hong, S.-H., & Ma, K.-L. (2025). "BH-tsNET, FIt-tsNET, L-tsNET: Fast tsNET Algorithms for Large Graph Drawing." arXiv:2509.19785.
   * - Barnes–Hut tsNET Repulsion (BH-tsNET)
     - ``BarnesHut``
     - ``TsNetBackend.BarnesHut``
     - ``TsNetBackend.BarnesHut``
     - Meidiana, A., Hong, S.-H., & Ma, K.-L. (2025). "BH-tsNET, FIt-tsNET, L-tsNET: Fast tsNET Algorithms for Large Graph Drawing." arXiv:2509.19785.
   * - t-FDP (Bounded Student-:math:`t` Force-Directed)
     - ``TFdpSolver``
     - ``TFdpSolver``
     - ``TFdpSolver``
     - Zhong, F., Xue, M., Zhang, J., Zhang, F., Ban, R., Deussen, O., & Wang, Y. (2024). "Force-Directed Graph Layouts Revisited: A New Force Based on the t-Distribution." *IEEE Transactions on Visualization and Computer Graphics*, 30(7), 3650–3663.
   * - Interpolation-Based Field FFT (``IbFft``)
     - ``IbFft``
     - ``FieldRepulsionBackend.IbFft``
     - ``FieldRepulsionBackend.IbFft``
     - Zhong, F., Xue, M., Zhang, J., Zhang, F., Ban, R., Deussen, O., & Wang, Y. (2024). "Force-Directed Graph Layouts Revisited: A New Force Based on the t-Distribution." *IEEE Transactions on Visualization and Computer Graphics*, 30(7), 3650–3663.
   * - ibUMAP (:math:`k`-NN)
     - ``IbUmapSolver::from_knn``
     - ``IbUmapSolver.from_knn``
     - ``IbUmapSolver.fromKnn``
     - Chen, B., Xue, Y., Paetzold, P., Wang, Y., & Deussen, O. (2026). "ibUMAP: Coherent and Scalable Field Evaluation for UMAP Optimization." arXiv:2610.01445.
   * - ibUMAP (Fuzzy Simplicial Set)
     - ``IbUmapSolver::from_fuzzy_set``
     - ``IbUmapSolver.from_fuzzy_set``
     - ``IbUmapSolver.fromFuzzySet``
     - Chen, B., Xue, Y., Paetzold, P., Wang, Y., & Deussen, O. (2026). "ibUMAP: Coherent and Scalable Field Evaluation for UMAP Optimization." arXiv:2610.01445.
   * - GUMAP (:math:`k`-NN)
     - ``GuMapSolver::from_knn``
     - ``GuMapSolver.from_knn``
     - ``GuMapSolver.fromKnn``
     - Meidiana, A., & Hong, S.-H. (2025). "SS-GUMAP, SL-GUMAP, SSSL-GUMAP: Fast UMAP Algorithms for Large Graph Drawing." arXiv:2509.19703.
   * - GUMAP (Fuzzy Simplicial Set)
     - ``GuMapSolver::from_fuzzy_set``
     - ``GuMapSolver.from_fuzzy_set``
     - ``GuMapSolver.fromFuzzySet``
     - Meidiana, A., & Hong, S.-H. (2025). "SS-GUMAP, SL-GUMAP, SSSL-GUMAP: Fast UMAP Algorithms for Large Graph Drawing." arXiv:2509.19703.
   * - SNAP-tFDP (Sparse Negative Sampling)
     - ``SnapTFdpSolver``
     - ``SnapTFdpSolver``
     - ``SnapTFdpSolver``
     - Chen, X., Hou, S., Wang, Y., Xue, M., Feng, Z., Deussen, O., Huang, W., & Wang, Y. (2026). "SNAP-tFDP: Massively Scalable Graph Layouts via Sparse Negative Sampling." arXiv:2608.01907.
   * - LargeVis
     - ``LargeVisSolver``
     - ``LargeVisSolver``
     - ``LargeVisSolver``
     - Tang, J., Liu, J., Zhang, M., & Mei, Q. (2016). "Visualizing Large-Scale and High-Dimensional Data." *Proceedings of the 25th International Conference on World Wide Web (WWW 2016)*, 287–297.
   * - DRGraph
     - ``DrGraphSolver``
     - ``DrGraphSolver``
     - ``DrGraphSolver``
     - Zhu, M., Chen, W., Hu, Y., Hou, Y., Liu, L., & Zhang, K. (2021). "DRGraph: An Efficient Graph Layout Algorithm for Large-Scale Graphs by Dimensionality Reduction." *IEEE Transactions on Visualization and Computer Graphics*, 27(2), 1666–1676.
   * - Graph-CNE (InfoNCE)
     - ``GraphCneSolver`` (``GraphCneObjective::InfoNce``)
     - ``GraphCneSolver`` (``GraphCneObjective.InfoNce``)
     - ``GraphCneSolver`` (``GraphCneObjective.InfoNce``)
     - Böhm, J. N., Keute, M., Guzmán, A., Damrich, S., Draganov, A., & Kobak, D. (2025). "Node Embeddings via Neighbor Embeddings." *Transactions on Machine Learning Research*.
   * - Graph-CNE (Negative-Sampled t-SNE)
     - ``GraphCneSolver`` (``GraphCneObjective::NegTSne``)
     - ``GraphCneSolver`` (``GraphCneObjective.NegTSne``)
     - ``GraphCneSolver`` (``GraphCneObjective.NegTSne``)
     - Böhm, J. N., Berens, P., & Kobak, D. (2022). "Attraction-Repulsion Spectrum in Neighbor Embeddings." *Journal of Machine Learning Research*, 23(95), 1–32.
   * - Quadrilateral Simmelian Backbone
     - ``BackboneSolver``
     - ``BackboneSolver``
     - ``BackboneSolver``
     - Nocaj, A., Ortmann, M., & Brandes, U. (2015). "Untangling the Hairballs of Multi-Centered, Small-World Online Social Media Networks." *Journal of Graph Algorithms and Applications*, 19(2), 595–618.
   * - Structural Entropy Layout (SEL)
     - ``SelLayoutSolver``
     - ``SelLayoutSolver``
     - ``SelLayoutSolver``
     - Xue, M., Chen, L., Wei, C., Hou, S., Cui, L., Deussen, O., & Wang, Y. (2025). "Structural Entropy Based Visualization of Social Networks." *Pacific Graphics 2025 Conference Papers*, Eurographics Association.
   * - Group-in-a-Box (Squarified Treemap, ``TR-GIB``)
     - ``GroupInABoxSolver`` (``GibBoxLayoutMode::SquarifiedTreemap``)
     - ``GroupInABoxSolver`` (``GibBoxLayoutMode.SquarifiedTreemap``)
     - ``GroupInABoxSolver`` (``GibBoxLayoutMode.SquarifiedTreemap``)
     - Rodrigues, E. M., Milić-Frayling, N., Smith, M. A., Shneiderman, B., & Hansen, D. L. (2011). "Group-in-a-Box Layout for Multi-Faceted Analysis of Communities." *IEEE International Conference on Social Computing (SocialCom 2011)*, 354–361.
   * - Group-in-a-Box (Force-Directed, ``FD-GIB``)
     - ``GroupInABoxSolver`` (``GibBoxLayoutMode::ForceDirected``)
     - ``GroupInABoxSolver`` (``GibBoxLayoutMode.ForceDirected``)
     - ``GroupInABoxSolver`` (``GibBoxLayoutMode.ForceDirected``)
     - Chaturvedi, S., Dunne, C., Ashktorab, Z., Zachariah, R., & Shneiderman, B. (2014). "Group-in-a-Box Meta-Layouts for Topological Clusters and Attribute-Based Groups: Space-Efficient Visualizations of Network Communities and Their Ties." *Computer Graphics Forum*, 33(8), 52–68.
   * - Cluster-Faithful Refinement
     - ``ClusterRefineSolver``
     - ``ClusterRefineSolver``
     - ``ClusterRefineSolver``
     - Cai, S., Hong, S.-H., Meidiana, A., Eades, P., & Keim, D. (2024). "Cluster-Faithful Graph Visualization: New Metrics and Algorithms." *IEEE Pacific Visualization Conference (PacificVis 2024)*, 192–201.
   * - CoSE Compound Force Layout
     - ``CoseSolver``
     - ``CoseSolver``
     - ``CoseSolver``
     - Doğrusöz, U., Giral, E., Çetintaş, A., Çivril, A., & Demir, E. (2009). "A Layout Algorithm for Undirected Compound Graphs." *Information Sciences*, 179(7), 980–994.
   * - fCoSE Fast Constrained Compound Layout
     - ``FcoseSolver``
     - ``FcoseSolver``
     - ``FcoseSolver``
     - Balcı, H., & Doğrusöz, U. (2022). "fCoSE: A Fast Compound Graph Layout Algorithm with Constraint Support." *IEEE Transactions on Visualization and Computer Graphics*, 28(12), 4582–4593.

2. Layout Generators (Initializers)
-----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 18 16 16 16 34

   * - Implementation
     - Rust API
     - Python API
     - WASM / TS API
     - Paper
   * - Classical MDS
     - ``ClassicalMds``
     - ``ClassicalMds``
     - ``ClassicalMds``
     - Torgerson, W. S. (1952). "Multidimensional Scaling: I. Theory and Method." *Psychometrika*, 17(4), 401–419.
   * - PivotMDS
     - ``PivotMds``
     - ``PivotMds``
     - ``PivotMds``
     - Brandes, U., & Pich, C. (2007). "Eigensolver Methods for Progressive Multidimensional Scaling of Large Data." *Graph Drawing (GD 2006)*, LNCS 4372, 42–53.
   * - High-Dimensional Embedding (HDE)
     - ``Hde``
     - ``Hde``
     - ``Hde``
     - Harel, D., & Koren, Y. (2004). "Graph Drawing by High-Dimensional Embedding." *Journal of Graph Algorithms and Applications*, 8(2), 195–214.
   * - Resistance-Distance MDS (``RDMDS``)
     - ``RdMds``
     - ``RdMds``
     - ``RdMds``
     - Onoue, Y. (2026). "Graph Drawing Stress Model with Resistance Distances." *IEEE Transactions on Visualization and Computer Graphics*, 32(6), 4710–4719.
   * - Koren Spectral Drawing
     - ``KorenSpectral``
     - ``KorenSpectral``
     - ``KorenSpectral``
     - Koren, Y. (2005). "Drawing Graphs by Eigenvectors: Theory and Practice." *Computers & Mathematics with Applications*, 49(11–12), 1867–1888.
   * - Space-Filling Curve Layout
     - ``SfcLayout``
     - ``SfcLayout``
     - ``SfcLayout``
     - Muelder, C., & Ma, K.-L. (2008). "Rapid Graph Layout Using Space Filling Curves." *IEEE Transactions on Visualization and Computer Graphics*, 14(6), 1301–1308.
   * - fCoSE Spectral Draft Generator
     - ``FcoseDraftGenerator``
     - ``FcoseDraftGenerator``
     - ``FcoseDraftGenerator``
     - Balcı, H., & Doğrusöz, U. (2022). "fCoSE: A Fast Compound Graph Layout Algorithm with Constraint Support." *IEEE Transactions on Visualization and Computer Graphics*, 28(12), 4582–4593.

3. Overlap Removal, Constraints, Layering & Edge Routing
--------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 18 16 16 16 34

   * - Implementation
     - Rust API
     - Python API
     - WASM / TS API
     - Paper
   * - PRISM Overlap Removal
     - ``PrismOverlapRemoval``
     - ``PrismOverlapRemoval``
     - ``PrismOverlapRemoval``
     - Gansner, E. R., & Hu, Y. (2010). "Efficient, Proximity-Preserving Node Overlap Removal." *Journal of Graph Algorithms and Applications*, 14(1), 53–74.
   * - GTree Overlap Removal
     - ``GTreeOverlapRemoval``
     - ``GTreeOverlapRemoval``
     - ``GTreeOverlapRemoval``
     - Nachmanson, L., Nocaj, A., Bereg, S., Zhang, L., & Holroyd, A. (2016). "Node Overlap Removal by Growing a Tree." *Graph Drawing and Network Visualization (GD 2016)*, LNCS 9801, 33–43.
   * - FORBID Overlap Removal
     - ``ForbidOverlapRemoval``
     - ``ForbidOverlapRemoval``
     - ``ForbidOverlapRemoval``
     - Giovannangeli, L., Lalanne, F., Giot, R., & Bourqui, R. (2023). "FORBID: Fast Overlap Removal By stochastic gradIent Descent for Graph Drawing." *Graph Drawing and Network Visualization (GD 2022)*, LNCS 13764, 152–166.
   * - PFS' Scan-Line Overlap Removal
     - ``PfsPrimeOverlapRemoval``
     - ``PfsPrimeOverlapRemoval``
     - ``PfsPrimeOverlapRemoval``
     - Hayashi, K., Inoue, M., Masuzawa, T., & Fujiwara, H. (1998). "A Layout Adjustment Problem for Disjoint Rectangles Preserving Orthogonal Order." *Graph Drawing (GD 1998)*, LNCS 1547, 183–197.
   * - 1D VPSC Separation Constraint Projection
     - ``ConstraintProjector``
     - ``project_1d``
     - ``project1d``
     - Dwyer, T., Marriott, K., & Stuckey, P. J. (2006). "Fast Node Overlap Removal." *Graph Drawing (GD 2005)*, LNCS 3843, 153–164.
   * - 2D Rectangle No-Overlap VPSC Projection
     - ``project_rectangle_no_overlap_2d``
     - ``project_rectangle_no_overlap_2d``
     - ``projectRectangleNoOverlap2d``
     - Dwyer, T., Koren, Y., & Marriott, K. (2006). "IPSEP-COLA: An Incremental Procedure for Separation Constraint Layout of Graphs." *IEEE Transactions on Visualization and Computer Graphics*, 12(5), 821–828.
   * - DAG Cycle Removal
     - ``remove_cycles``
     - ``remove_cycles``
     - ``removeCycles``
     - Gansner, E. R., Koutsofios, E., North, S. C., & Vo, K.-P. (1993). "A Technique for Drawing Directed Graphs." *IEEE Transactions on Software Engineering*, 19(3), 214–230.
   * - DAG Network Simplex Layering
     - ``assign_layers``
     - ``assign_layers``
     - ``assignLayers``
     - Gansner, E. R., Koutsofios, E., North, S. C., & Vo, K.-P. (1993). "A Technique for Drawing Directed Graphs." *IEEE Transactions on Software Engineering*, 19(3), 214–230.
   * - DAG Transitive Reduction
     - ``transitive_reduction``
     - ``transitive_reduction``
     - ``transitiveReduction``
     - Aho, A. V., Garey, M. R., & Ullman, J. D. (1972). "The Transitive Reduction of a Directed Graph." *SIAM Journal on Computing*, 1(2), 131–137.
   * - Force-Directed Edge Bundling (``FDEB``)
     - ``FdebSolver``
     - ``FdebSolver``
     - ``FdebSolver``
     - Holten, D., & van Wijk, J. J. (2009). "Force-Directed Edge Bundling for Graph Visualization." *Computer Graphics Forum*, 28(3), 983–990.
   * - Squarified Treemap
     - ``squarified_treemap``
     - ``squarified_treemap``
     - ``squarifiedTreemap``
     - Bruls, M., Huizing, K., & van Wijk, J. J. (2000). "Squarified Treemaps." *Data Visualization 2000 (VisSym 2000)*, 33–42.

4. Non-Euclidean Manifold Geometry
----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 18 16 16 16 34

   * - Implementation
     - Rust API
     - Python API
     - WASM / TS API
     - Paper
   * - Poincaré Disk Hyperbolic Manifold
     - ``ManifoldKind::HyperbolicPoincare``
     - ``ManifoldKind.HyperbolicPoincare``
     - ``ManifoldKind.HyperbolicPoincare``
     - Nickel, M., & Kiela, D. (2017). "Poincaré Embeddings for Learning Hierarchical Representations." *Advances in Neural Information Processing Systems (NIPS 2017)*, 30, 6338–6347.
   * - Lorentz Hyperboloid Manifold
     - ``ManifoldKind::HyperbolicLorentz``
     - ``ManifoldKind.HyperbolicLorentz``
     - ``ManifoldKind.HyperbolicLorentz``
     - Nickel, M., & Kiela, D. (2018). "Learning Continuous Hierarchies in the Lorentz Model of Hyperbolic Geometry." *Proceedings of the 35th International Conference on Machine Learning (ICML 2018)*, PMLR 80, 3779–3788.
   * - Spherical :math:`S^2` Geodesic Manifold
     - ``ManifoldKind::Spherical``
     - ``ManifoldKind.Spherical``
     - ``ManifoldKind.Spherical``
     - Kobourov, S. G., & Wampler, K. (2005). "Non-Euclidean Spring Embedders." *IEEE Transactions on Visualization and Computer Graphics*, 11(6), 757–767.
   * - Flat 2D Torus Manifold
     - ``ManifoldKind::Torus2d``
     - ``ManifoldKind.Torus2d``
     - ``ManifoldKind.Torus2d``
     - Chen, K.-T., Dwyer, T., Marriott, K., & Bach, B. (2020). "DoughNets: Visualising Networks Using Torus Wrapping." *Proceedings of the 2020 CHI Conference on Human Factors in Computing Systems (CHI 2020)*, 1–11.
   * - Torus Boundary Auto-Pan
     - ``ManifoldLayout2d::torus_auto_pan``
     - ``ManifoldLayout2d.torus_auto_pan``
     - ``ManifoldLayout2d.torusAutoPan``
     - Chen, K.-T., Dwyer, T., Marriott, K., & Bach, B. (2020). "DoughNets: Visualising Networks Using Torus Wrapping." *Proceedings of the 2020 CHI Conference on Human Factors in Computing Systems (CHI 2020)*, 1–11.

5. Clustering & Community Detection
-----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 18 16 16 16 34

   * - Implementation
     - Rust API
     - Python API
     - WASM / TS API
     - Paper
   * - Louvain Modularity Community Detection
     - ``Louvain``
     - ``louvain_communities``
     - ``louvainCommunities``
     - Blondel, V. D., Guillaume, J.-L., Lambiotte, R., & Lefebvre, E. (2008). "Fast Unfolding of Communities in Large Networks." *Journal of Statistical Mechanics: Theory and Experiment*, 2008(10), P10008.
   * - Leiden Community Detection (Modularity & CPM)
     - ``Leiden``
     - ``leiden_communities``
     - ``leidenCommunities``
     - Traag, V. A., Waltman, L., & van Eck, N. J. (2019). "From Louvain to Leiden: Guaranteeing Well-Connected Communities." *Scientific Reports*, 9, 5233.
   * - Normalized Spectral Clustering
     - ``SpectralClustering``
     - ``spectral_clustering``
     - ``spectralClustering``
     - Ng, A. Y., Jordan, M. I., & Weiss, Y. (2001). "On Spectral Clustering: Analysis and an Algorithm." *Advances in Neural Information Processing Systems (NIPS 2001)*, 14, 849–856.
   * - Label Propagation
     - ``LabelPropagation``
     - ``label_propagation``
     - ``labelPropagation``
     - Raghavan, U. N., Albert, R., & Kumara, S. (2007). "Near Linear Time Algorithm to Detect Community Structures in Large-Scale Networks." *Physical Review E*, 76(3), 036106.
   * - k-Means++
     - ``KMeansPlusPlus``
     - ``kmeans_plus_plus``
     - ``kmeansPlusPlus``
     - Arthur, D., & Vassilvitskii, S. (2007). "k-means++: The Advantages of Careful Seeding." *Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA 2007)*, 1027–1035.
   * - Graph Coarsening
     - ``coarsen_graph``
     - ``coarsen_graph``
     - ``coarsenGraph``
     - Walshaw, C. (2003). "A Multilevel Algorithm for Force-Directed Graph-Drawing." *Journal of Graph Algorithms and Applications*, 7(3), 253–285.

6. Linear Algebra, Neighborhoods, Shortest Paths & Spatial Indexing
-------------------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 18 16 16 16 34

   * - Implementation
     - Rust API
     - Python API
     - WASM / TS API
     - Paper
   * - Algebraic Multigrid PCG (``AMG-PCG``)
     - ``AmgPcgSolver``
     - ``AmgPcgSolver``
     - ``AmgPcgSolver``
     - Notay, Y. (2010). "An Aggregation-Based Algebraic Multigrid Method." *Electronic Transactions on Numerical Analysis*, 37, 123–146.
   * - Graph Laplacians
     - ``laplacian``
     - ``laplacian``
     - ``laplacian``
     - von Luxburg, U. (2007). "A Tutorial on Spectral Clustering." *Statistics and Computing*, 17(4), 395–416.
   * - Diffusion Map Embedding
     - ``compute_diffusion_embedding``
     - ``compute_diffusion_embedding``
     - ``computeDiffusionEmbedding``
     - Coifman, R. R., & Lafon, S. (2006). "Diffusion Maps." *Applied and Computational Harmonic Analysis*, 21(1), 5–30.
   * - Effective-Resistance Embedding
     - ``compute_resistance_embedding``
     - ``compute_resistance_embedding``
     - ``computeResistanceEmbedding``
     - Onoue, Y. (2026). "Graph Drawing Stress Model with Resistance Distances." *IEEE Transactions on Visualization and Computer Graphics*, 32(6), 4710–4719.
   * - Effective Resistances (``JL`` + Foster)
     - ``compute_effective_resistances``
     - ``compute_effective_resistances``
     - ``computeEffectiveResistances``
     - Spielman, D. A., & Srivastava, N. (2011). "Graph Sparsification by Effective Resistances." *SIAM Journal on Computing*, 40(6), 1913–1926.
   * - Resistance Curvature Flow
     - ``resistance_curvature_flow``
     - ``resistance_curvature_flow``
     - ``resistanceCurvatureFlow``
     - Devriendt, K., & Lambiotte, R. (2022). "Discrete Curvature on Graphs from the Effective Resistance." *Journal of Physics: Complexity*, 3(2), 025008.
   * - Partial-BFS :math:`k`-NN
     - ``partial_bfs_knn``
     - ``partial_bfs_knn``
     - ``partialBfsKnn``
     - Meidiana, A., & Hong, S.-H. (2025). "SS-GUMAP, SL-GUMAP, SSSL-GUMAP: Fast UMAP Algorithms for Large Graph Drawing." arXiv:2509.19703.
   * - Conditional Entropy :math:`k`-NN Probabilities
     - ``compute_knn_probabilities``
     - ``compute_knn_probabilities``
     - ``computeKnnProbabilities``
     - van der Maaten, L., & Hinton, G. (2008). "Visualizing Data using t-SNE." *Journal of Machine Learning Research*, 9(86), 2579–2605.
   * - Fuzzy Simplicial Set
     - ``compute_fuzzy_simplicial_set``
     - ``compute_fuzzy_simplicial_set``
     - ``computeFuzzySimplicialSet``
     - McInnes, L., Healy, J., & Melville, J. (2018). "UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction." arXiv:1802.03426.
   * - UMAP :math:`(a, b)` Curve Fitting
     - ``find_ab_params``
     - ``find_ab_params``
     - ``findAbParams``
     - McInnes, L., Healy, J., & Melville, J. (2018). "UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction." arXiv:1802.03426.
   * - Row-Normalized Graph Probabilities
     - ``graph_row_normalized_probabilities``
     - ``graph_row_normalized_probabilities``
     - ``graphRowNormalizedProbabilities``
     - Böhm, J. N., Keute, M., Guzmán, A., Damrich, S., Draganov, A., & Kobak, D. (2025). "Node Embeddings via Neighbor Embeddings." *Transactions on Machine Learning Research*.
   * - Dijkstra Shortest Paths
     - ``DijkstraWorkspace``
     - ``DijkstraWorkspace``
     - ``DijkstraWorkspace``
     - Dijkstra, E. W. (1959). "A Note on Two Problems in Connexion with Graphs." *Numerische Mathematik*, 1, 269–271.
   * - Barnes–Hut Quadtree (2D)
     - ``ArenaQuadtree2d``
     - — *(internal 2D backend)*
     - — *(internal 2D backend)*
     - Barnes, J., & Hut, P. (1986). "A Hierarchical :math:`O(N \log N)` Force-Calculation Algorithm." *Nature*, 324(6096), 446–449.
   * - Barnes–Hut Octree (3D)
     - ``ArenaOctree3d``
     - ``ArenaOctree3d``
     - ``ArenaOctree3d``
     - Barnes, J., & Hut, P. (1986). "A Hierarchical :math:`O(N \log N)` Force-Calculation Algorithm." *Nature*, 324(6096), 446–449.
   * - Static :math:`k`-d Tree
     - ``StaticKdTree``
     - — *(internal spatial index)*
     - — *(internal spatial index)*
     - Bentley, J. L. (1975). "Multidimensional Binary Search Trees Used for Associative Searching." *Communications of the ACM*, 18(9), 509–517.
   * - Dynamic :math:`k`-d Tree
     - ``DynamicKdTree``
     - ``DynamicKdTree``
     - ``DynamicKdTree``
     - Bentley, J. L. (1975). "Multidimensional Binary Search Trees Used for Associative Searching." *Communications of the ACM*, 18(9), 509–517.
   * - Bentley–Ottmann Sweep-Line Crossings
     - ``SweepLineCrossings``
     - ``sweep_crossing_number``
     - ``crossingSummary`` (``.count``)
     - Bentley, J. L., & Ottmann, T. A. (1979). "Algorithms for Reporting and Counting Geometric Intersections." *IEEE Transactions on Computers*, C-28(9), 643–647.
   * - Delaunay Triangulation
     - ``Delaunay2d``
     - ``delaunay_triangulation``
     - ``delaunayToCsr``
     - Guibas, L., & Stolfi, J. (1985). "Primitives for the Manipulation of General Subdivisions and the Computation of Voronoi Diagrams." *ACM Transactions on Graphics*, 4(2), 74–123.
   * - Symmetric Jacobi Eigensolver
     - ``symmetric_eigen_jacobi``
     - ``symmetric_eigen_jacobi``
     - ``symmetricEigenJacobi``
     - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins University Press.
   * - Implicitly Restarted Lanczos Eigensolver
     - ``LanczosEigen``
     - ``smallest_laplacian_eigenpairs``
     - ``smallestLaplacianEigenpairs``
     - Sorensen, D. C. (1992). "Implicit Application of Polynomial Filters in a :math:`k`-Step Arnoldi Method." *SIAM Journal on Matrix Analysis and Applications*, 13(1), 357–385.
   * - Chebyshev Heat Kernel SpMV
     - ``ChebyshevWorkspace``
     - ``chebyshev_heat_spmv``
     - ``chebyshevHeatSpmv``
     - Hammond, D. K., Vandergheynst, P., & Gribonval, R. (2011). "Wavelets on Graphs via Spectral Graph Theory." *Applied and Computational Harmonic Analysis*, 30(2), 129–150.

7. Quality Metrics
------------------

.. list-table::
   :header-rows: 1
   :widths: 18 16 16 16 34

   * - Implementation
     - Rust API
     - Python API
     - WASM / TS API
     - Paper
   * - Scale-Normalized Stress (``SNS``)
     - ``scale_normalized_stress``
     - ``scale_normalized_stress``
     - ``scaleNormalizedStress``
     - Ahmed, R., Erten, C., Kobourov, S., Lotz, J., Miller, J., & Taraz, H. (2024). "Size Should Not Matter: Evaluating Network Visualizations with Stress." arXiv:2408.04688.
   * - Geodesic Distortion
     - ``geodesic_distortion``
     - ``geodesic_distortion``
     - ``geodesicDistortion``
     - Miller, J., Bhatia, D., & Kobourov, S. G. (2024). "State of the Art of Graph Visualization in Non-Euclidean Spaces." *Computer Graphics Forum*, 43(3), e15113.
   * - 1-Hop Neighborhood Preservation (``NP1``)
     - ``neighborhood_preservation_1hop``
     - ``neighborhood_preservation_1hop``
     - ``neighborhoodPreservation1Hop``
     - Kruiger, J. F., Rauber, P. E., Martins, R. M., Kerren, A., Kobourov, S., & Telea, A. C. (2017). "Graph Layouts by t-SNE." *Computer Graphics Forum*, 36(3), 283–294.
   * - 2-Hop Neighborhood Preservation (``NP2``)
     - ``neighborhood_preservation_2hop``
     - ``neighborhood_preservation_2hop``
     - ``neighborhoodPreservation2Hop``
     - Kruiger, J. F., Rauber, P. E., Martins, R. M., Kerren, A., Kobourov, S., & Telea, A. C. (2017). "Graph Layouts by t-SNE." *Computer Graphics Forum*, 36(3), 283–294.
   * - Relative Neighborhood Graph Preservation (``S_RNG``)
     - ``relative_neighborhood_preservation``
     - ``relative_neighborhood_preservation``
     - ``relativeNeighborhoodPreservation``
     - Eades, P., Hong, S.-H., Nguyen, A., & Klein, K. (2017). "Shape-Based Quality Metrics for Large Graph Visualization." *Journal of Graph Algorithms and Applications*, 21(1), 29–53.
   * - Gabriel Graph Preservation (``S_GG``)
     - ``gabriel_graph_preservation``
     - ``gabriel_graph_preservation``
     - ``gabrielGraphPreservation``
     - Eades, P., Hong, S.-H., Nguyen, A., & Klein, K. (2017). "Shape-Based Quality Metrics for Large Graph Visualization." *Journal of Graph Algorithms and Applications*, 21(1), 29–53.
   * - Degree-Aware Relative Neighborhood Preservation (``dRNG``)
     - ``degree_relative_neighborhood_preservation``
     - ``degree_relative_neighborhood_preservation``
     - ``degreeRelativeNeighborhoodPreservation``
     - Hong, S.-H., Meidiana, A., Wood, J., Bonilla Ataides, J. P., Eades, P., & Park, K. (2022). "dGG, dRNG, DSC: New Degree-Based Shape-Based Faithfulness Metrics for Large and Complex Graph Visualization." *IEEE Pacific Visualization Symposium (PacificVis 2022)*, 51–60.
   * - Degree-Aware Gabriel Graph Preservation (``dGG``)
     - ``degree_gabriel_graph_preservation``
     - ``degree_gabriel_graph_preservation``
     - ``degreeGabrielGraphPreservation``
     - Hong, S.-H., Meidiana, A., Wood, J., Bonilla Ataides, J. P., Eades, P., & Park, K. (2022). "dGG, dRNG, DSC: New Degree-Based Shape-Based Faithfulness Metrics for Large and Complex Graph Visualization." *IEEE Pacific Visualization Symposium (PacificVis 2022)*, 51–60.
   * - Degree-Constrained Relative Neighborhood Preservation (``dcRNG``)
     - ``degree_constrained_relative_neighborhood_preservation``
     - ``degree_constrained_relative_neighborhood_preservation``
     - ``degreeConstrainedRelativeNeighborhoodPreservation``
     - Fang, M., Balakumar, H., Hong, S.-H., & Meidiana, A. (2025). "dcGG, dcRNG: New Degree-Constrained Shape-Based Faithfulness Metrics." *IEEE Pacific Visualization Conference (PacificVis 2025)*, 30–35.
   * - Degree-Constrained Gabriel Graph Preservation (``dcGG``)
     - ``degree_constrained_gabriel_graph_preservation``
     - ``degree_constrained_gabriel_graph_preservation``
     - ``degreeConstrainedGabrielGraphPreservation``
     - Fang, M., Balakumar, H., Hong, S.-H., & Meidiana, A. (2025). "dcGG, dcRNG: New Degree-Constrained Shape-Based Faithfulness Metrics." *IEEE Pacific Visualization Conference (PacificVis 2025)*, 30–35.
   * - Gabriel Graph Property
     - ``gabriel_graph_property``
     - ``gabriel_graph_property``
     - ``gabrielGraphProperty``
     - Eades, P., Hong, S.-H., Nguyen, A., & Klein, K. (2017). "Shape-Based Quality Metrics for Large Graph Visualization." *Journal of Graph Algorithms and Applications*, 21(1), 29–53.
   * - Node Resolution
     - ``node_resolution``
     - ``node_resolution``
     - ``nodeResolution``
     - Kruiger, J. F., Rauber, P. E., Martins, R. M., Kerren, A., Kobourov, S., & Telea, A. C. (2017). "Graph Layouts by t-SNE." *Computer Graphics Forum*, 36(3), 283–294.
   * - Crosslessness
     - ``crosslessness``
     - ``crosslessness``
     - ``crosslessness``
     - Purchase, H. C. (2002). "Metrics for Graph Drawing Aesthetics." *Journal of Visual Languages & Computing*, 13(5), 501–516.
   * - Crossing Angle
     - ``crossing_angle``
     - ``crossing_angle``
     - ``crossingSummary`` (``.angleCosSqSum``)
     - Huang, W., Hong, S.-H., & Eades, P. (2008). "Effects of Crossing Angles." *IEEE Pacific Visualization Symposium (PacificVis 2008)*, 41–46.
   * - Angular Resolution
     - ``angular_resolution``
     - ``angular_resolution``
     - ``angularResolution``
     - Purchase, H. C. (2002). "Metrics for Graph Drawing Aesthetics." *Journal of Visual Languages & Computing*, 13(5), 501–516.
   * - Minimum Angle
     - ``minimum_angle``
     - ``minimum_angle``
     - ``minimumAngle``
     - Purchase, H. C. (2002). "Metrics for Graph Drawing Aesthetics." *Journal of Visual Languages & Computing*, 13(5), 501–516.
   * - Aspect Ratio
     - ``aspect_ratio``
     - ``aspect_ratio``
     - ``aspectRatio``
     - Purchase, H. C. (2002). "Metrics for Graph Drawing Aesthetics." *Journal of Visual Languages & Computing*, 13(5), 501–516.
   * - Ideal Edge Lengths
     - ``ideal_edge_lengths``
     - ``ideal_edge_lengths``
     - ``idealEdgeLengths``
     - Purchase, H. C. (2002). "Metrics for Graph Drawing Aesthetics." *Journal of Visual Languages & Computing*, 13(5), 501–516.
   * - PRISM Distortion (:math:`\sigma_{\mathrm{dist}}, \sigma_{\mathrm{disp}}`)
     - ``prism_distortion``
     - ``prism_distortion``
     - ``prismDistortion``
     - Gansner, E. R., & Hu, Y. (2010). "Efficient, Proximity-Preserving Node Overlap Removal." *Journal of Graph Algorithms and Applications*, 14(1), 53–74.
   * - Distance Consistency (``DSC``)
     - ``distance_consistency``
     - ``distance_consistency``
     - ``distanceConsistency``
     - Sips, M., Neubert, B., Lewis, J. P., & Hanrahan, P. (2009). "Selecting Good Views of High-Dimensional Data Using Class Consistency." *Computer Graphics Forum*, 28(3), 831–838.
   * - Distribution Consistency (``DC``)
     - ``distribution_consistency``
     - ``distribution_consistency``
     - ``distributionConsistency``
     - Sips, M., Neubert, B., Lewis, J. P., & Hanrahan, P. (2009). "Selecting Good Views of High-Dimensional Data Using Class Consistency." *Computer Graphics Forum*, 28(3), 831–838.
   * - Class Density Measure (``CDM``)
     - ``class_density_measure``
     - ``class_density_measure``
     - ``classDensityMeasure``
     - Tatu, A., Albuquerque, G., Eisemann, M., Schneidewind, J., Theisel, H., Magnor, M. A., & Keim, D. A. (2009). "Combining Automated Analysis and Visualization Techniques for Effective Exploration of High-Dimensional Data." *IEEE Symposium on Visual Analytics Science and Technology (VAST 2009)*, 59–66.
   * - 2D Histogram Density Measure (``2D-HDM``)
     - ``histogram_density_measure``
     - ``histogram_density_measure``
     - — *(Rust / Python)*
     - Tatu, A., Albuquerque, G., Eisemann, M., Schneidewind, J., Theisel, H., Magnor, M. A., & Keim, D. A. (2009). "Combining Automated Analysis and Visualization Techniques for Effective Exploration of High-Dimensional Data." *IEEE Symposium on Visual Analytics Science and Technology (VAST 2009)*, 59–66.
   * - SepMe :math:`k`-NN Graph (``KNNG``)
     - ``sepme_knng``
     - ``sepme_knng``
     - ``sepmeKnng``
     - Aupetit, M., & Sedlmair, M. (2016). "SepMe: 2002 New Visual Separation Measures." *IEEE Pacific Visualization Symposium (PacificVis 2016)*, 1–8.
   * - SepMe Relative Neighborhood (``RNG``)
     - ``sepme_rng``
     - ``sepme_rng``
     - ``sepmeRng``
     - Aupetit, M., & Sedlmair, M. (2016). "SepMe: 2002 New Visual Separation Measures." *IEEE Pacific Visualization Symposium (PacificVis 2016)*, 1–8.
   * - SepMe Gabriel Graph (``GAB``)
     - ``sepme_gab``
     - ``sepme_gab``
     - ``sepmeGab``
     - Aupetit, M., & Sedlmair, M. (2016). "SepMe: 2002 New Visual Separation Measures." *IEEE Pacific Visualization Symposium (PacificVis 2016)*, 1–8.
   * - SepMe :math:`\gamma`-Observable Graph (``GONG``)
     - ``sepme_gong``
     - ``sepme_gong``
     - ``sepmeGong``
     - Aupetit, M., & Sedlmair, M. (2016). "SepMe: 2002 New Visual Separation Measures." *IEEE Pacific Visualization Symposium (PacificVis 2016)*, 1–8.
   * - Neighborhood Hit (``M_NH``)
     - ``neighborhood_hit``
     - ``neighborhood_hit``
     - ``neighborhoodHit``
     - Paulovich, F. V., Nonato, L. G., Minghim, R., & Levkowitz, H. (2008). "Least Square Projection: A Fast High-Precision Multidimensional Projection Technique and Its Application to Document Mapping." *IEEE Transactions on Visualization and Computer Graphics*, 14(3), 564–575.
   * - Silhouette Score
     - ``silhouette_score``
     - ``silhouette_score``
     - ``silhouetteScore``
     - Rousseeuw, P. J. (1987). "Silhouettes: A Graphical Aid to the Interpretation and Validation of Cluster Analysis." *Journal of Computational and Applied Mathematics*, 20, 53–65.
   * - Caliński–Harabasz Index (``CH``)
     - ``calinski_harabasz_score``
     - ``calinski_harabasz_score``
     - ``calinskiHarabaszScore``
     - Caliński, T., & Harabasz, J. (1974). "A Dendrite Method for Cluster Analysis." *Communications in Statistics*, 3(1), 1–27.
   * - Davies–Bouldin Index (``DB``)
     - ``davies_bouldin_score``
     - ``davies_bouldin_score``
     - ``daviesBouldinScore``
     - Davies, D. L., & Bouldin, D. W. (1979). "A Cluster Separation Measure." *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-1(2), 224–227.
   * - Adjusted Rand Index (``ARI``)
     - ``partition_agreement`` (``.ari``)
     - ``partition_agreement`` (``.ari``)
     - ``partitionAgreement`` (``.ari``)
     - Hubert, L. J., & Arabie, P. (1985). "Comparing Partitions." *Journal of Classification*, 2(1), 193–218.
   * - Adjusted Mutual Information (``AMI``)
     - ``partition_agreement`` (``.ami``)
     - ``partition_agreement`` (``.ami``)
     - ``partitionAgreement`` (``.ami``)
     - Vinh, N. X., Epps, J., & Bailey, J. (2010). "Information Theoretic Measures for Clusterings Comparison: Variants, Properties, Normalization and Correction for Chance." *Journal of Machine Learning Research*, 11(95), 2837–2854.
   * - V-Measure (``HOM``, ``COM``, ``V``)
     - ``partition_agreement`` (``.v_measure``)
     - ``partition_agreement`` (``.v_measure``)
     - ``partitionAgreement`` (``.vMeasure``)
     - Rosenberg, A., & Hirschberg, J. (2007). "V-Measure: A Conditional Entropy-Based External Cluster Evaluation Measure." *Proceedings of the 2007 Joint Conference on Empirical Methods in Natural Language Processing and Computational Natural Language Learning (EMNLP-CoNLL 2007)*, 410–420.
   * - Fowlkes–Mallows Index (``FMI``)
     - ``partition_agreement`` (``.fmi``)
     - ``partition_agreement`` (``.fmi``)
     - ``partitionAgreement`` (``.fmi``)
     - Fowlkes, E. B., & Mallows, C. L. (1983). "A Method for Comparing Two Hierarchical Clusterings." *Journal of the American Statistical Association*, 78(383), 553–569.
   * - Cluster Quality (``CQ-kmeans``)
     - ``cq_kmeans``
     - ``cq_kmeans``
     - ``cqKmeans``
     - Meidiana, A., Hong, S.-H., Eades, P., & Keim, D. (2019). "A Quality Metric for Visualization of Clusters in Graphs." *Graph Drawing and Network Visualization (GD 2019)*, LNCS 11904, 125–138.
   * - Cluster Quality (``CQ-HAC``)
     - ``cq_hac``
     - ``cq_hac``
     - ``cqHac``
     - Cai, S., Hong, S.-H., Meidiana, A., Eades, P., & Keim, D. (2024). "Cluster-Faithful Graph Visualization: New Metrics and Algorithms." *IEEE Pacific Visualization Conference (PacificVis 2024)*, 192–201.
   * - Pairwise Distance-Overlap Error (``PDOE``)
     - ``pairwise_distance_overlap_error``
     - ``pairwise_distance_overlap_error``
     - ``pairwiseDistanceOverlapError``
     - Nocaj, A., Ortmann, M., & Brandes, U. (2015). "Untangling the Hairballs of Multi-Centered, Small-World Online Social Media Networks." *Journal of Graph Algorithms and Applications*, 19(2), 595–618.
   * - Sprawlter-NN
     - ``sprawlter_nn``
     - ``sprawlter_nn``
     - ``sprawlterNn``
     - Liu, Z., Itoh, T., Dawson, J. Q., & Munzner, T. (2020). "The Sprawlter Graph Readability Metric: Combining Sprawl and Area-Aware Clutter." *IEEE Transactions on Visualization and Computer Graphics*, 26(6), 2180–2191.
   * - Node Overlap Removal Summary (``NOR``)
     - ``nor_metrics``
     - ``nor_metrics``
     - ``norMetrics``
     - Chen, F., Piccinini, L., Poncelet, P., & Sallaberry, A. (2020). "Node Overlap Removal Algorithms: An Extended Comparative Study." *Journal of Graph Algorithms and Applications*, 24(4), 683–706.
