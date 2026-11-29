Datasets & Synthetic Generators
===============================

Built-in benchmark graph catalog, CSR CSV parser, and deterministic synthetic graph generators for Euclidean, community, DAG, and non-Euclidean topologies.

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
