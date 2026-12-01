Selective Evaluation (``evaluate_metrics``)
===========================================

Compute only the quality metrics you need in a single pass via :func:`egraph.evaluate_metrics`, :class:`egraph.MetricTarget`, and :class:`egraph.MetricReport` (including degree-aware ``dGG``/``dRNG`` and degree-constrained ``dcGG``/``dcRNG`` proximity targets).

Dispatcher, Targets & Report
----------------------------

.. autoclass:: egraph.MetricTarget
   :members:
   :undoc-members:

.. autoclass:: egraph.MetricReport
   :members:
   :undoc-members:

.. autofunction:: egraph.evaluate_metrics
