Stress, Distortion & Proximity Preservation
===========================================

Global distance fidelity (Scale-Normalized Stress and geodesic distortion) and local neighborhood / shape-based proximity metrics.

Stress & Geodesic Distortion
----------------------------

.. autoclass:: egraph.StressEvaluation
   :members:
   :undoc-members:

.. autofunction:: egraph.scale_normalized_stress
.. autofunction:: egraph.scale_normalized_stress_detail
.. autofunction:: egraph.scale_normalized_stress_from_distances
.. autofunction:: egraph.scale_normalized_stress_from_distances_detail
.. autofunction:: egraph.scale_normalized_stress_from_pairs
.. autofunction:: egraph.geodesic_distortion

Neighborhood & Shape-Based Proximity Preservation
-------------------------------------------------

.. autofunction:: egraph.neighborhood_preservation_1hop
.. autofunction:: egraph.neighborhood_preservation_2hop
.. autofunction:: egraph.relative_neighborhood_preservation
.. autofunction:: egraph.gabriel_graph_preservation
.. autofunction:: egraph.degree_gabriel_graph_preservation
.. autofunction:: egraph.degree_gabriel_graph_edges
.. autofunction:: egraph.degree_relative_neighborhood_preservation
.. autofunction:: egraph.degree_relative_neighborhood_edges
.. autofunction:: egraph.degree_constrained_gabriel_graph_preservation
.. autofunction:: egraph.degree_constrained_gabriel_graph_edges
.. autofunction:: egraph.degree_constrained_relative_neighborhood_preservation
.. autofunction:: egraph.degree_constrained_relative_neighborhood_edges
.. autofunction:: egraph.gabriel_graph_property
.. autofunction:: egraph.gabriel_graph_edges
.. autofunction:: egraph.relative_neighborhood_edges
