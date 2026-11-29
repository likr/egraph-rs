Sampled Estimators, Triplet Accuracy & Diagnostics
==================================================

Landmark-stratified relative triplet accuracy, deterministic large-graph sampled estimators for stress, crossings, and neighborhood preservation, and layout degeneracy diagnostics.

Result Classes
--------------

.. autoclass:: egraph.RtaEvaluation
   :members:
   :undoc-members:

.. autoclass:: egraph.LayoutDegeneracy
   :members:
   :undoc-members:

Landmark-Stratified Triplet Accuracy
------------------------------------

.. autofunction:: egraph.landmark_stratified_rta
.. autofunction:: egraph.landmark_stratified_rta_detail
.. autofunction:: egraph.landmark_stratified_rta_from_landmarks

Sampled Estimators & Degeneracy Diagnostics
-------------------------------------------

.. autofunction:: egraph.sampled_scale_normalized_stress
.. autofunction:: egraph.sampled_scale_normalized_stress_detail
.. autofunction:: egraph.sampled_crossing_number
.. autofunction:: egraph.sampled_crosslessness
.. autofunction:: egraph.sampled_np1
.. autofunction:: egraph.sampled_np2
.. autofunction:: egraph.layout_degeneracy
