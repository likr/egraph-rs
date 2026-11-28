Algorithm & Feature Paper Correspondence
========================================

This reference maps implemented solvers, generators, transforms, clustering algorithms, linear-algebra primitives, and quality metrics in ``egraph`` to their literature references across **Native Rust**, **Python**, and **WebAssembly / TypeScript**, distinguishing **published peer-reviewed / preprint methods** from **`egraph-rs` original or experimental extensions**.

See also ``docs/PAPER_MAPPING.md`` in the repository root for the standalone Markdown table.

Classification
--------------

* **Published (Peer-Reviewed / Preprint)**: Implements a published algorithm or metric with bibliographic attribution below.
* **Published (Baseline Proxy)**: Inspired by a published paper, implemented as a simplified baseline proxy.
* **egraph-rs Original / Experimental (Unpublished)**: Custom algorithms, sampling heuristics, spectral/DoG pipelines, post-layout refiners, or metrics developed for ``egraph-rs`` without an external peer-reviewed publication. These remain available in the API for advanced users but are excluded from introductory tutorials and showcase demos.

Published Methods (Peer-Reviewed & Preprints)
---------------------------------------------

Layout Solvers
^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 20 18 18 18 26

   * - Algorithm / Feature
     - Rust API
     - Python API
     - WASM / TS API
     - Literature Reference
   * - Full-Stress & Random-Pair SGD
     - ``SgdSolver::full``, ``SgdSolver::random_pair``
     - ``SgdSolver.full``, ``SgdSolver.random_pair``
     - ``SgdSolver.full``, ``SgdSolver.randomPair``
     - Zheng, Pawar & Goodman (2019), *IEEE TVCG* 25(9), 2738–2748
   * - Ortmann Sparse Stress SGD
     - ``SgdSolver::ortmann_sparse_stress``
     - ``SgdSolver.ortmann_sparse_stress``
     - ``SgdSolver.ortmannSparseStress``
     - Ortmann, Klimenta & Brandes (2016), *GD 2016* / *JGAA* (2017); ``arXiv:1608.08909``
   * - Omega Resistance-Distance SGD
     - ``SgdSolver::omega``
     - ``SgdSolver.omega``
     - ``SgdSolver.omega``
     - Onoue (2025), ``arXiv:2512.21901`` (Algorithm 3)
   * - Stress Majorization
     - ``StressMajorizationSolver``
     - ``StressMajorizationSolver``
     - ``StressMajorizationSolver``
     - Gansner, Koren & North (2004), *GD 2004*, LNCS 3383, 239–250
   * - Kamada–Kawai Spring Layout
     - ``KamadaKawaiSolver``
     - ``KamadaKawaiSolver``
     - ``KamadaKawaiSolver``
     - Kamada & Kawai (1989), *Inf. Process. Lett.* 31(1), 7–15
   * - Maxent-Stress Layout
     - ``MaxentStressSolver``
     - ``MaxentStressSolver``
     - ``MaxentStressSolver``
     - Gansner, Hu & North (2013), *IEEE TVCG* 19(6), 927–940
   * - ForceAtlas2
     - ``ForceAtlas2Solver``
     - ``ForceAtlas2Solver``
     - ``ForceAtlas2Solver``
     - Jacomy et al. (2014), *PLOS ONE* 9(6), e98679
   * - Yifan Hu Multilevel Layout
     - ``YifanHuSolver``
     - ``YifanHuSolver``
     - ``YifanHuSolver``
     - Hu (2005), *Mathematica Journal* 10(1), 37–71
   * - LinLog & (a,r)-PolyLog Energy
     - ``LinLogSolver``
     - ``LinLogSolver``
     - ``LinLogSolver``
     - Noack (2007/2009), *JGAA* 11(2) & *Phys. Rev. E* 79(2)
   * - Fruchterman–Reingold
     - ``FruchtermanReingoldSolver``
     - ``FruchtermanReingoldSolver``
     - ``FruchtermanReingoldSolver``
     - Fruchterman & Reingold (1991), *Softw. Pract. Exper.* 21(11)
   * - GEM Adaptive Layout
     - ``GemSolver``
     - ``GemSolver``
     - ``GemSolver``
     - Frick, Ludwig & Mehldau (1995), *GD '94*, LNCS 894, 388–403
   * - tsNET (k-NN / Probabilities / FIt-SNE)
     - ``TsNetSolver::from_knn``, ``from_probabilities``, ``from_graph_partial_bfs``, ``FitFft``, ``LinearFft``
     - ``TsNetSolver.from_knn``, ``from_probabilities``, ``from_graph_partial_bfs``
     - ``TsNetSolver.fromKnn``, ``fromProbabilities``, ``fromGraphPartialBfs``
     - Kruiger et al. (2017), *CGF* 36(3), 283–294; Linderman et al. (2019), *Nat. Methods* 16, 243–245; Meidiana, Hong & Ma (2025), ``arXiv:2509.19785``
   * - t-FDP
     - ``TFdpSolver``
     - ``TFdpSolver``
     - ``TFdpSolver``
     - Zhong et al. (2024), *IEEE TVCG* 30(7), 3650–3663 (``arXiv:2303.03964``, 2023)
   * - ibUMAP (k-NN / Fuzzy Set)
     - ``IbUmapSolver::from_knn``, ``from_fuzzy_set``
     - ``IbUmapSolver.from_knn``, ``from_fuzzy_set``
     - ``IbUmapSolver.fromKnn``, ``fromFuzzySet``
     - Chen et al. (2026), ``arXiv:2610.01445v1``
   * - GUMAP / SL-GUMAP (k-NN / Fuzzy Set / Partial BFS)
     - ``GuMapSolver::from_knn``, ``from_fuzzy_set``, ``partial_bfs_knn``
     - ``GuMapSolver.from_knn``, ``from_fuzzy_set``, ``partial_bfs_knn``
     - ``GuMapSolver.fromKnn``, ``fromFuzzySet``, ``partialBfsKnn``
     - Meidiana & Hong (2025), ``arXiv:2509.19703``
   * - SNAP-tFDP
     - ``SnapTFdpSolver``
     - ``SnapTFdpSolver``
     - ``SnapTFdpSolver``
     - Chen et al. (2026), ``arXiv:2608.01907v1``
   * - LargeVis
     - ``LargeVisSolver``
     - ``LargeVisSolver``
     - ``LargeVisSolver``
     - Tang et al. (2016), *WWW 2016*, 287–297
   * - DRGraph
     - ``DrGraphSolver``
     - ``DrGraphSolver``
     - ``DrGraphSolver``
     - Zhu et al. (2021), *IEEE TVCG* 27(2), 1666–1676 (``arXiv:2008.07799``, 2020)
   * - Graph-CNE
     - ``GraphCneSolver``
     - ``GraphCneSolver``
     - ``GraphCneSolver``
     - Böhm et al. (2022), *JMLR* 23(95); Böhm et al. (2025)
   * - GRIP Multilevel Placement
     - ``GripSolver``
     - ``GripSolver``
     - ``GripSolver``
     - Gajer, P. & Kobourov, S. G. (2002), *JGAA* 6(3), 203–224
   * - Quadrilateral Simmelian Backbone
     - ``BackboneSolver``, ``extract_quadrilateral_backbone``
     - ``BackboneSolver``, ``extract_quadrilateral_backbone``
     - ``BackboneSolver``, ``extractQuadrilateralBackbone``
     - Nocaj, Ortmann & Brandes (2015), *JGAA* 19(2), 595–618
   * - Structural Entropy Layout (SEL)
     - ``SelLayoutSolver``
     - ``SelLayoutSolver``
     - ``SelLayoutSolver``
     - Xue et al. (2025), *CGF / Pacific Graphics 2025*
   * - Group-in-a-Box (TR-GIB / FD-GIB)
     - ``GroupInABoxSolver``
     - ``GroupInABoxSolver``
     - ``GroupInABoxSolver``
     - Rodrigues et al. (2011), *IEEE SocialCom 2011*, 354–361
   * - Cluster-Faithful Refinement
     - ``ClusterRefineSolver``, ``refine_cluster_layout``
     - ``ClusterRefineSolver``, ``refine_cluster_layout``
     - ``ClusterRefineSolver``, ``refineClusterLayout``
     - Cai et al. (2024), *IEEE PacificVis 2024*, 192–201 (``Cluster-kmeans`` / ``Cluster-HAC``)

Initializers, Constraints, Edge Routing & Manifolds
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 20 18 18 18 26

   * - Algorithm / Feature
     - Rust API
     - Python API
     - WASM / TS API
     - Literature Reference
   * - Classical MDS
     - ``ClassicalMds``
     - ``ClassicalMds``, ``classical_mds*``
     - ``ClassicalMds``, ``classicalMds*``
     - Torgerson (1952), *Psychometrika*; Kruskal & Wish (1978)
   * - PivotMDS
     - ``PivotMds``
     - ``PivotMds``, ``pivot_mds*``
     - ``PivotMds``, ``pivotMds*``
     - Brandes & Pich (2006), *GD 2006*, LNCS 4372, 42–53
   * - High-Dimensional Embedding (HDE)
     - ``Hde``
     - ``Hde``, ``hde``, ``hde_nd``
     - ``Hde``, ``hde``, ``hdeNd``
     - Harel & Koren (2002/2004), *GD 2002* / *JGAA* 2004
   * - Resistance-Distance MDS (RDMDS)
     - ``RdMds``
     - ``RdMds``, ``rd_mds``
     - ``RdMds``, ``rdMds``
     - Onoue (2025), ``arXiv:2512.21901`` (Algorithms 1–2)
   * - Koren Spectral Drawing
     - ``KorenSpectral``
     - ``KorenSpectral``, ``koren_spectral_init``
     - ``KorenSpectral``, ``korenSpectralInit``
     - Koren (2003/2005), *COCOON 2003* / *Comput. Math. Appl.* 49(11–12), 1867–1888
   * - Space-Filling Curve Proxy
     - ``SfcLayout``
     - ``SfcLayout``
     - ``SfcLayout``
     - Baseline proxy inspired by Muelder & Ma (2008), *IEEE TVCG* 14(6)
   * - PRISM Overlap Removal
     - ``PrismOverlapRemoval``
     - ``PrismOverlapRemoval``
     - ``PrismOverlapRemoval``
     - Gansner & Hu (2010), *"Efficient, Proximity-Preserving Node Overlap Removal"*, *JGAA* 14(1), 53–74
   * - GTree Overlap Removal
     - ``GTreeOverlapRemoval``
     - ``GTreeOverlapRemoval``
     - ``GTreeOverlapRemoval``
     - Nachmanson, Nocaj, Bereg, Zhang & Holroyd, A. (2016), *GD 2016*, LNCS 9801, 33–43 (*JGAA* 21(5), 857–872, 2017)
   * - FORBID Overlap Removal
     - ``ForbidOverlapRemoval``
     - ``ForbidOverlapRemoval``
     - ``ForbidOverlapRemoval``
     - Giovannangeli et al. (2023), *GD 2022*, LNCS 13764 / ``arXiv:2208.10334v2``
   * - PFS' Overlap Removal
     - ``PfsPrimeOverlapRemoval``
     - ``PfsPrimeOverlapRemoval``
     - ``PfsPrimeOverlapRemoval``
     - Misue et al. (1995); Hayashi et al. (1998), *GD '98*
   * - Separation Constraints (VPSC)
     - ``SeparationConstraint``, ``ConstraintProjector``
     - ``SeparationConstraint``, ``project_1d``, ``project_layout_axis``
     - ``SeparationConstraint``, ``project1d``, ``projectLayoutAxis``
     - Dwyer, Marriott & Stuckey (2006), *GD 2006*, LNCS 4372, 446–447; Dwyer, Koren & Marriott (2006), *IEEE TVCG* 12(5), 821–828
   * - DAG Layering & Network Simplex
     - ``assign_layers``, ``remove_cycles``, ``generate_layered_constraints``
     - ``assign_layers``, ``remove_cycles``, ``generate_layered_constraints``
     - ``assignLayers``, ``removeCycles``, ``generateLayeredConstraints``
     - Gansner et al. (1993), *IEEE TSE* 19(3), 214–230
   * - DAG Transitive Reduction
     - ``transitive_reduction*``
     - ``transitive_reduction``
     - ``transitiveReduction``
     - Aho, Garey & Ullman (1972), *SIAM J. Comput.*
   * - Force-Directed Edge Bundling (FDEB)
     - ``FdebSolver``, ``EdgePolylines``
     - ``FdebSolver``, ``EdgePolylines``
     - ``FdebSolver``, ``EdgePolylines``
     - Holten & Van Wijk (2009), *CGF* 28(3), 983–990
   * - Squarified Treemap
     - ``squarified_treemap``
     - ``squarified_treemap``
     - ``squarifiedTreemap``
     - Bruls, Huizing & van Wijk (2000), *VisSym '00*
   * - Hyperbolic (Poincaré & Lorentz)
     - ``ManifoldLayout2d`` (``HyperbolicPoincare``, ``HyperbolicLorentz``)
     - ``ManifoldLayout2d`` (``ManifoldKind``)
     - ``ManifoldLayout2d`` (``ManifoldKind``)
     - Nickel & Kiela (2017/2018); Ungar (2008)
   * - Torus Wrapping & Auto-Pan
     - ``ManifoldLayout2d`` (``Torus2d``), ``torus_auto_pan``
     - ``ManifoldLayout2d.torus_2d``, ``torus_auto_pan``
     - ``ManifoldLayout2d``, ``torusAutoPan``
     - Chen et al. (2021), *CHI 2021*

Clustering, Linear Algebra, Spatial & Quality Metrics
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 20 18 18 18 26

   * - Algorithm / Feature
     - Rust API
     - Python API
     - WASM / TS API
     - Literature Reference
   * - Louvain / Leiden / Spectral / LabelProp / k-Means++ / Coarsening
     - ``Louvain``, ``Leiden``, ``SpectralClustering``, ``LabelPropagation``, ``KMeansPlusPlus``, ``coarsen_graph``
     - ``louvain_communities``, ``leiden_communities``, ``spectral_clustering``, ``label_propagation``, ``kmeans_plus_plus``, ``coarsen_graph``
     - ``louvainCommunities``, ``leidenCommunities``, ``spectralClustering``, ``labelPropagation``, ``kmeansPlusPlus``, ``coarsenGraph``
     - Blondel et al. (2008); Traag et al. (2019); Ng et al. (2001); Raghavan et al. (2007); Arthur & Vassilvitskii (2007); Walshaw (2003)
   * - AMG-PCG / Laplacians / Spectral Embeddings / Resistance Flow
     - ``AmgPcgSolver``, ``laplacian``, ``combinatorial_laplacian``, ``symmetric_normalized_laplacian``, ``random_walk_laplacian``, ``shifted_normalized_laplacian``, ``compute_diffusion_embedding``, ``compute_resistance_embedding``, ``compute_effective_resistances``, ``resistance_curvature_flow``
     - ``AmgPcgSolver``, ``laplacian``, ``combinatorial_laplacian``, ``symmetric_normalized_laplacian``, ``random_walk_laplacian``, ``shifted_normalized_laplacian``, ``compute_diffusion_embedding``, ``compute_resistance_embedding``, ``compute_effective_resistances``, ``resistance_curvature_flow``
     - ``AmgPcgSolver``, ``laplacian``, ``combinatorialLaplacian``, ``symmetricNormalizedLaplacian``, ``randomWalkLaplacian``, ``shiftedNormalizedLaplacian``, ``computeDiffusionEmbedding``, ``computeResistanceEmbedding``, ``computeEffectiveResistances``, ``resistanceCurvatureFlow``
     - Notay (2010); von Luxburg (2007); Coifman & Lafon (2006); von Luxburg, Radl & Hein (2014); Onoue (2025); Spielman & Srivastava (2011); Devriendt & Lambiotte (2022)
   * - Neighborhood Probabilities & Fuzzy Simplicial Set
     - ``compute_knn_probabilities``, ``compute_fuzzy_simplicial_set``, ``find_ab_params``
     - ``compute_knn_probabilities``, ``compute_fuzzy_simplicial_set``, ``find_ab_params``
     - ``computeKnnProbabilities``, ``computeFuzzySimplicialSet``, ``findAbParams``
     - van der Maaten & Hinton (2008), *JMLR* 9; Kruiger et al. (2017), *CGF* 36(3); McInnes, Healy & Melville (2018), ``arXiv:1802.03426``
   * - Spatial Indexing & Crossings
     - ``ArenaQuadtree2d``, ``ArenaOctree3d``, ``StaticKdTree``, ``DynamicKdTree``, ``SweepLineCrossings``, ``Delaunay2d``
     - ``ArenaOctree3d``, ``DynamicKdTree``, ``crossing_number``, ``delaunay_triangulation``
     - ``ArenaOctree3d``, ``DynamicKdTree``, ``crossingEdges``, ``delaunayToCsr``
     - Barnes & Hut (1986); Bentley (1975); Bentley & Ottmann (1979); Bowyer–Watson (1981)
   * - Stress, Distortion & Shape Metrics
     - ``scale_normalized_stress*``, ``geodesic_distortion``, ``neighborhood_preservation_*``, ``relative_neighborhood_preservation``, ``gabriel_graph_preservation``
     - ``scale_normalized_stress*``, ``geodesic_distortion``, ``neighborhood_preservation_*``, ``drng_preservation``, ``dgg_preservation``
     - ``scaleNormalizedStress*``, ``geodesicDistortion``, ``neighborhoodPreservation*``, ``drngPreservation``, ``dggPreservation``
     - Kruskal (1964); Gansner et al. (2004); Ahmed et al. (2024), ``arXiv:2408.04688v2``; Miller et al. (2024); Kruiger et al. (2017); Eades et al. (2017)
   * - Aesthetic & Cluster Separation Metrics
     - ``crosslessness``, ``angular_resolution``, ``prism_distortion``, ``distance_consistency``, ``class_density_measure``, ``sepme_*``, ``neighborhood_hit``, ``silhouette_score``, ``partition_agreement``, ``cq_kmeans``, ``cq_hac``, ``pairwise_distance_overlap_error``, ``sprawlter_nn``, ``nor_metrics``
     - ``crosslessness``, ``angular_resolution``, ``prism_distortion``, ``distance_consistency``, ``class_density_measure``, ``sepme_*``, ``neighborhood_hit``, ``silhouette_score``, ``partition_agreement``, ``cq_kmeans``, ``cq_hac``, ``pairwise_distance_overlap_error``, ``sprawlter_nn``, ``nor_metrics``
     - ``crosslessness``, ``angularResolution``, ``prismDistortion``, ``distanceConsistency``, ``classDensityMeasure``, ``sepme*``, ``neighborhoodHit``, ``silhouetteScore``, ``partitionAgreement``, ``cqKmeans``, ``cqHac``, ``pairwiseDistanceOverlapError``, ``sprawlterNn``, ``norMetrics``
     - Purchase (2002); Gansner & Hu (2010); Sips et al. (2009); Tatu et al. (2009); Aupetit & Sedlmair (2016); Paulovich et al. (2008); Rousseeuw (1987); Hubert & Arabie (1985); Vinh et al. (2010); Rosenberg & Hirschberg (2007); Meidiana et al. (2019); Cai et al. (2024); Nocaj et al. (2015), *JGAA* 19(2) (§4.3); Liu, Z. et al. (2020), *IEEE TVCG* 26(6); Chen et al. (2020)

``egraph-rs`` Original / Experimental Extensions (Unpublished)
--------------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 18 18 18 24

   * - Feature
     - Rust API
     - Python API
     - WASM / TS API
     - Summary
   * - Pure 1+2-Hop Adaptive tsNET
     - ``TsNetSolver::from_graph_pure_2hop``
     - ``TsNetSolver.pure_2hop``
     - ``TsNetSolver.pure2Hop``
     - Exact 1+2-hop CSR + node-wise adaptive perplexity
   * - Row-Normalized 1+2-Hop tsNET
     - ``TsNetSolver::from_graph_row_normalized``
     - ``TsNetSolver.from_graph_row_normalized``
     - ``TsNetSolver.fromGraphRowNormalized``
     - Direct 1+2-hop affinity with ``TwoStepRandomWalk``
   * - Sparse Barrier DoG SGD & Streaming Negatives
     - ``SgdSolver::sparse_barrier_dog``, ``sparse_barrier_from_landmarks``, ``streaming_negatives``
     - ``SgdSolver.sparse_barrier_dog``, ``sparse_barrier_from_landmarks``, ``streaming_negatives``
     - ``SgdSolver.sparseBarrierDog``, ``sparseBarrierFromLandmarks``, ``streamingNegatives``
     - 3-tier sparse barrier SGD and streaming negatives
   * - Diagonal-Preconditioned Stress SGD
     - ``Sgd2Solver``
     - ``Sgd2Solver``
     - ``Sgd2Solver``
     - Single-criterion tangent-Hessian mini-batch stress SGD
   * - PaCMAP-Graph
     - ``PacmapGraphSolver``
     - ``PacmapGraphSolver``
     - ``PacmapGraphSolver``
     - Graph adaptation of tabular PaCMAP
   * - DoG-Varadhan GuMap & ibUMAP Constructors
     - ``GuMapSolver::from_graph_dog``, ``IbUmapSolver::new``, ``from_landmarks``
     - ``GuMapSolver.from_graph_dog``, ``IbUmapSolver``, ``from_landmarks``
     - ``GuMapSolver.fromGraphDog``, ``IbUmapSolver``, ``fromLandmarks``
     - Custom DoG Varadhan landmark constructors
   * - Regularized Chebyshev DoG & Landmarks
     - ``ChebyshevDogKernel``, ``DogVaradhanLandmarks``, ``RhghLandmarks``
     - ``ChebyshevDogKernel``, ``DogVaradhanLandmarks``, ``RhghLandmarks``
     - ``ChebyshevDogKernel``, ``DogVaradhanLandmarks``, ``RhghLandmarks``
     - PSD-projected DoG filter, anisotropic Laplacian, landmark tables
   * - 1+2-Hop CSR & Hybrid Adaptive k-NN
     - ``extract_1hop_2hop_csr``, ``build_hybrid_adaptive_knn``, ``build_rerank_knn``
     - ``extract_1hop_2hop_csr``, ``build_hybrid_adaptive_knn``, ``build_rerank_knn``
     - ``extract1hop2hopCsr``, ``buildHybridAdaptiveKnn``, ``buildRerankKnn``
     - 1+2-hop CSR extraction and coarse-to-fine k-NN reranking
   * - Post-Layout Refiners & Decluttering
     - ``SpatialIntruderRefiner``, ``ScreenedPoissonRefiner``, ``TwinDeclutterer``, ``CoarseBackbone``
     - ``SpatialIntruderRefiner``, ``ScreenedPoissonRefiner``, ``TwinDeclutterer``, ``CoarseBackbone``
     - ``SpatialIntruderRefiner``, ``ScreenedPoissonRefiner``, ``TwinDeclutterer``, ``CoarseBackbone``
     - Spatial intruder refinement, screened Poisson density field, twin decluttering, coarse backbone
   * - Custom Quality Metrics & Samplers
     - ``cluster_area_faithfulness``, ``adjusted_patch_nig``, ``landmark_stratified_rta``, ``sampled_*``, ``layout_degeneracy``
     - ``cluster_area_faithfulness``, ``adjusted_patch_nig``, ``landmark_stratified_rta``, ``sampled_*``, ``layout_degeneracy``
     - ``clusterAreaFaithfulness``, ``adjustedPatchNig``, ``landmarkStratifiedRta``, ``sampled*``, ``layoutDegeneracy``
     - G-CAF, patch NIG, landmark-stratified RTA, sampled estimators
