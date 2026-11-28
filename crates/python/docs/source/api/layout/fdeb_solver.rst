FdebSolver
==========

Cooperative Force-Directed Edge Bundling (FDEB) solver constructed from an :class:`egraph.EdgePolylines` buffer (``FdebSolver(polylines, ...)``) supporting ``EdgePolylines`` backed by ``Layout2d``, ``Layout3d``, or ``LayoutNd`` (exposed via ``target`` as ``TargetKind.Layout2d``, ``TargetKind.Layout3d``, or ``TargetKind.LayoutNd``) and stepped in place via ``step(polylines)`` / ``run_steps(polylines, steps)`` / ``run(polylines)``.

.. autoclass:: egraph.FdebSolver
   :members:
   :undoc-members:
   :show-inheritance:
