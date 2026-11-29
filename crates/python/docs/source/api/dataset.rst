Datasets & Synthetic Generators
===============================

Built-in catalog of 35 embedded literature benchmark graphs (covering the ``tsNET`` / ``DRGraph`` 20-graph suite, the ``Fast-tsNET`` / ``Fast-GUMAP`` mesh suite, SuiteSparse meshes, SNAP social/collaboration graphs, and Facebook100 ``Caltech36``), CSR CSV parser, and deterministic synthetic graph generators for Euclidean, community, DAG, and non-Euclidean topologies.

Catalog & Loaders
-----------------

.. autoclass:: egraph.DatasetInfo
   :members:
   :undoc-members:

.. autofunction:: egraph.list_datasets
.. autofunction:: egraph.dataset_catalog
.. autofunction:: egraph.dataset_info
.. autofunction:: egraph.load_dataset
.. autofunction:: egraph.parse_csr_csv

Synthetic Graph Generators
--------------------------

.. autofunction:: egraph.generate_weighted_graph
.. autofunction:: egraph.generate_layered_dag
.. autofunction:: egraph.generate_sbm_graph
.. autofunction:: egraph.generate_torus_grid
.. autofunction:: egraph.generate_spherical_icosphere
.. autofunction:: egraph.generate_spherical_grid
.. autofunction:: egraph.generate_hyperbolic_tree
