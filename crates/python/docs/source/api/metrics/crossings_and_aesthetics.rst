Crossings & Classical Aesthetics
================================

Exact sweep-line and manifold edge crossing counts, crossing angles, crosslessness, angular resolution, minimum angle, aspect ratio, node resolution, and ideal edge lengths.

Summary Result Classes
----------------------

.. autoclass:: egraph.CrossingSummary
   :members:
   :undoc-members:

.. autoclass:: egraph.MinimumAngleSummary
   :members:
   :undoc-members:

Euclidean & Manifold Crossings
------------------------------

.. autofunction:: egraph.crossing_number
.. autofunction:: egraph.crossing_angle
.. autofunction:: egraph.crossing_edges
.. autofunction:: egraph.crossing_number_from_pairs
.. autofunction:: egraph.crossing_angle_from_pairs
.. autofunction:: egraph.sweep_crossing_number
.. autofunction:: egraph.sweep_crossing_angle
.. autofunction:: egraph.crosslessness
.. autofunction:: egraph.crosslessness_from_count
.. autofunction:: egraph.max_crossing_pairs
.. autofunction:: egraph.torus_crossing_number
.. autofunction:: egraph.crossing_edges_torus
.. autofunction:: egraph.spherical_crossing_number
.. autofunction:: egraph.crossing_edges_spherical
.. autofunction:: egraph.hyperbolic_crossing_number
.. autofunction:: egraph.crossing_edges_hyperbolic
.. autofunction:: egraph.crossing_summary
.. autofunction:: egraph.edge_angle

Angles, Resolution & Edge Lengths
---------------------------------

.. autofunction:: egraph.angular_resolution
.. autofunction:: egraph.minimum_angle
.. autofunction:: egraph.minimum_angle_summary
.. autofunction:: egraph.aspect_ratio
.. autofunction:: egraph.node_resolution
.. autofunction:: egraph.ideal_edge_lengths
.. autofunction:: egraph.ideal_edge_lengths_with_unit
.. autofunction:: egraph.ideal_edge_lengths_scaled
.. autofunction:: egraph.ideal_edge_lengths_from_distances
