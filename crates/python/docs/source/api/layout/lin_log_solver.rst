LinLogSolver
============

Noack (2007/2009) LinLog energy-model force-directed layout solver (``LinLogSolver``) supporting ``repulsion_model=LinLogRepulsion.EdgeRepulsion`` and ``LinLogRepulsion.NodeRepulsion`` with ``backend=ForceBackend.BarnesHut | ForceBackend.Exact`` (``ForceBackend.Auto`` supported) across ``target=TargetKind.Layout2d | TargetKind.Layout3d | TargetKind.LayoutNd`` (``ForceBackend.Exact`` only on ``TargetKind.LayoutNd``).

.. autoclass:: egraph.LinLogSolver
   :members:
   :undoc-members:
   :show-inheritance:
