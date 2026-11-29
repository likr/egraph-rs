DAG Layering, Separation Constraints & Treemaps
===============================================

Directed acyclic graph cycle removal, transitive reduction, layer assignment, 1D/2D VPSC separation projection, and squarified treemap packing.

DAG Layering & Reduction
------------------------

.. autoclass:: egraph.LayeringMethod
   :members:
   :undoc-members:

.. autofunction:: egraph.cycle_edges
.. autofunction:: egraph.remove_cycles
.. autofunction:: egraph.transitive_reduction
.. autofunction:: egraph.assign_layers
.. autofunction:: egraph.generate_layered_constraints

VPSC Separation Constraints & Treemap Packing
---------------------------------------------

.. autoclass:: egraph.SeparationConstraint
   :members:
   :undoc-members:

.. autofunction:: egraph.project_1d
.. autofunction:: egraph.project_layout_axis
.. autofunction:: egraph.project_rectangle_no_overlap_2d
.. autofunction:: egraph.squarified_treemap
