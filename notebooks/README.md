# `egraph` v6 Python Tutorials (Google Colab Ready)

`egraph` v6 is a **fast, deterministic, single-threaded Pure Rust** library for graph layout computation, community detection, and quality evaluation.

> [!IMPORTANT]
> **Separation of Concerns (`egraph` as a Layout Computation Engine)**  
> `egraph` v6 provides **graph data structures (`Graph`), layout representations (`Layout2d`, `Layout3d`, `LayoutNd`, `ManifoldLayout2d`, `EdgePolylines`), layout solvers, community/layering algorithms, and quality evaluation metrics (`evaluate_metrics` -> `MetricReport`)**.  
> All rendering and figure styling are performed with standard Python visualization libraries (`matplotlib`, `networkx`, `numpy`).

---

## Setup on Google Colab / Local Environments

- **Requirements**: Python `>= 3.10`, `numpy >= 1.26`
- **Google Colab**: Launch any notebook from its Colab badge below and run the first cell to install the pre-release package (`--pre` is required for v6 beta releases).

### Standard Install (NB02–NB09)

```bash
pip install -q --pre "egraph==6.0.0rc1"
```

### Install with Interop & Visualization Extras (Recommended for NB01)

To run all `NetworkX`, `SciPy`, `igraph`, and `matplotlib` interoperability examples, install the `[interop,viz]` extras:

```bash
pip install -q --pre "egraph[interop,viz]==6.0.0rc1"
```

- On Google Colab, choose **Runtime -> Run all** to execute all cells in order.

---

## Migration from v5 & Related Documentation

`egraph` v6 replaces the legacy v5 API with `Graph`, typed coordinate buffers (`Layout2d` / `Layout3d` / `LayoutNd` / `ManifoldLayout2d`), typed enums (`Dtype`, `TargetKind`, `ManifoldKind`, `MetricTarget`, solver backend enums), and unified solver interfaces (`step` / `run_steps` / `run`).

- **v5 -> v6 Migration Guide**: [`../docs/MIGRATION_V6.md`](../docs/MIGRATION_V6.md)
- **Paper Correspondence Table**: [`../docs/PAPER_MAPPING.md`](../docs/PAPER_MAPPING.md)
- **Python Documentation & API Reference (Sphinx)**: [https://egraph-py-docs.netlify.app/](https://egraph-py-docs.netlify.app/)
- **Interactive WebAssembly Demos**: [`../examples/web/`](../examples/web/)

---

## Notebook Curriculum (9 Notebooks)

The 9 notebooks walk step-by-step through the core data structures, layout families, post-processing transforms, manifolds, quality metrics, and spectral primitives of `egraph` v6:

| # | Filename | Google Colab | Topics Covered | Status |
|---|---|---|---|---|
| 01 | [`01_getting_started_and_data_structures.ipynb`](01_getting_started_and_data_structures.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/01_getting_started_and_data_structures.ipynb) | **Getting Started & Data Structures**: `Graph` (`from_edges`, `from_edge_list`, `from_csr`, `largest_connected_component`, `Dtype`), built-in datasets (`list_datasets`, `load_dataset`, `dataset_info`), synthetic generators, `parse_csr_csv`, zero-copy `Layout2d` / `Layout3d` / `LayoutNd`, `egraph.interop` (`NetworkX`, `SciPy`, `igraph`), and spatial utilities (`ArenaOctree3d`, `DynamicKdTree`, `delaunay_triangulation`, `rectangle_overlaps`) | **Ready** |
| 02 | [`02_initialization_and_stress_layouts.ipynb`](02_initialization_and_stress_layouts.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/02_initialization_and_stress_layouts.ipynb) | **Initialization & Stress Layouts**: `ClassicalMds`, `PivotMds`, `Hde`, `RdMds`, `KorenSpectral`, layout normalization, 3D `Layout3d` & `LayoutNd` (`TargetKind.Layout3d` / `TargetKind.LayoutNd`), `StressMajorizationSolver`, `KamadaKawaiSolver`, `MaxentStressSolver`, `GripSolver`, cooperative stepping (`step` / `run_steps`), `SgdScheduleKind`, and scalable `SgdSolver` variants (`full`, `ortmann_sparse_stress` with `OrtmannPivotStrategy`, `random_pair`, `omega`, `from_pairs`) | **Ready** |
| 03 | [`03_neighborhood_preserving_layouts.ipynb`](03_neighborhood_preserving_layouts.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/03_neighborhood_preserving_layouts.ipynb) | **Neighborhood-Preserving Layouts**: `partial_bfs_knn`, `compute_knn_probabilities`, `graph_row_normalized_probabilities`, `compute_fuzzy_simplicial_set`, `find_ab_params`, `TsNetSolver` (`from_graph_partial_bfs`, `from_knn`, `from_probabilities`, `from_probabilities_with_stages`, `TsNetBackend`, `InterpolationOrder`, `TsNetStage`), `TFdpSolver`, `IbUmapSolver` (`from_knn`, `from_fuzzy_set`), `GuMapSolver` (`from_knn`, `from_fuzzy_set`), `SnapTFdpSolver`, `LargeVisSolver`, `DrGraphSolver`, `GraphCneSolver` (`GraphCneObjective`), and `NP2` vs. `SNS` comparison on `dwt_1005` | **Ready** |
| 04 | [`04_force_directed_and_multilevel_layouts.ipynb`](04_force_directed_and_multilevel_layouts.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/04_force_directed_and_multilevel_layouts.ipynb) | **Force-Directed, Multilevel & Backbone Layouts**: `ForceAtlas2Solver` (`ForceBackend`, `TargetKind.Layout3d`), `FruchtermanReingoldSolver` (`FrBackend`), `LinLogSolver` (`LinLogRepulsion`), `GemSolver`, `YifanHuSolver` multilevel coarsening, `SelLayoutSolver` (`SelWeightMapping`, `SelLayoutBackend`), `extract_quadrilateral_backbone`, `BackboneSolver` (`BackboneLayoutMode`), and `qh882` benchmark | **Ready** |
| 05 | [`05_community_clustered_and_dag_layouts.ipynb`](05_community_clustered_and_dag_layouts.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/05_community_clustered_and_dag_layouts.ipynb) | **Community Detection, Coarsening, Clustered & DAG Layouts**: `louvain_communities`, `leiden_communities` (`LeidenObjective`), `label_propagation`, `spectral_clustering`, `kmeans_plus_plus`, `coarsen_graph` quotient layouts, `squarified_treemap`, `GroupInABoxSolver` (`GibBoxLayoutMode`, `GibIntraLayoutMode`), `ClusterRefineSolver` / `refine_cluster_layout` (`ClusterRefineMethod`), and DAG cycle removal, `transitive_reduction`, `assign_layers` (`LayeringMethod`), and `SeparationConstraint` projection (`LayoutAxis`) | **Ready** |
| 06 | [`06_postprocessing_overlap_and_bundling.ipynb`](06_postprocessing_overlap_and_bundling.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/06_postprocessing_overlap_and_bundling.ipynb) | **Post-Processing: Overlap Removal & Edge Bundling**: `PrismOverlapRemoval`, `PfsPrimeOverlapRemoval`, `GTreeOverlapRemoval`, `ForbidOverlapRemoval` (`ForbidVariant`), VPSC `project_rectangle_no_overlap_2d` and `SeparationConstraint`, readability & distortion evaluation (`nor_metrics`, `prism_distortion`, `sprawlter_nn`), and 2D/3D Force-Directed Edge Bundling (`EdgePolylines` + `FdebSolver`) | **Ready** |
| 07 | [`07_non_euclidean_manifold_layouts.ipynb`](07_non_euclidean_manifold_layouts.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/07_non_euclidean_manifold_layouts.ipynb) | **Non-Euclidean Manifold Layouts**: `ManifoldLayout2d` (`ManifoldKind.HyperbolicPoincare`, `HyperbolicLorentz`, `Spherical`, `Torus2d`), `poincare_*` / `lorentz_*` / `spherical_distance` / `torus_distance`, Möbius Focus+Context recentering, unified `TargetKind.Manifold2d` solvers (`SgdSolver`, `StressMajorizationSolver`, `KamadaKawaiSolver`, `FruchtermanReingoldSolver`, `TsNetSolver`, `GuMapSolver`), `torus_auto_pan`, manifold crossings & `geodesic_distortion`, and `resistance_curvature_flow` geometry classification (`SuggestedGeometry`) | **Ready** |
| 08 | [`08_quality_metrics_and_benchmarks.ipynb`](08_quality_metrics_and_benchmarks.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/08_quality_metrics_and_benchmarks.ipynb) | **Quality Metrics & Multi-Algorithm Benchmarks**: `evaluate_metrics` (`MetricTarget`, `MetricReport`), stress & BFS, crossings & angles, proximity graphs (`NP1`, `NP2`, `relative_neighborhood_preservation`, `gabriel_graph_preservation`), cluster validity (`DSC`, `DC`, `CDM`, `HDM`, `SepMe`, `neighborhood_hit`, `silhouette_score`, `partition_agreement`, `cq_kmeans`, `cq_hac`), `nor_metrics` & `sprawlter_nn`, 3D `Layout3d` / `LayoutNd` evaluation, and a 7-algorithm benchmark on `dwt_1005` and 4-cluster SBM | **Ready** |
| 09 | [`09_spectral_diffusion_and_amg_primitives.ipynb`](09_spectral_diffusion_and_amg_primitives.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/likr/egraph-rs/blob/master/notebooks/09_spectral_diffusion_and_amg_primitives.ipynb) | **Spectral Diffusion & AMG-PCG Primitives**: `CsrMatrix`, built-in Laplacians (`LaplacianKind`), `DijkstraWorkspace` / `all_pairs_dijkstra`, `smallest_laplacian_eigenpairs`, `compute_diffusion_embedding`, `compute_resistance_embedding`, $O(\lvert E \rvert)$ `chebyshev_heat_spmv` / `chebyshev_heat_spmv_matrix` vs. exact `expm(-t L_sym)`, `AmgPcgSolver` (`AmgLaplacianKind`), `compute_effective_resistances` (Foster's theorem), and `resistance_curvature_flow` | **Ready** |
