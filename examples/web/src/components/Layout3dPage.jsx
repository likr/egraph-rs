import { useCallback, useMemo, useState } from "react";
import { PivotMds, SolverStatus, TargetKind } from "egraph";
import { DemoControls } from "./DemoControls";
import { DemoHeader } from "./DemoHeader";
import { GraphCanvas3d } from "./GraphCanvas3d";
import { useProgressiveSolver } from "./useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

export function Layout3dPage({
  title,
  citation,
  iterative = true,
  createLayout = null,
  createSolver = null,
  extraControls = null,
  extraDeps = [],
}) {
  const [dataset, setDataset] = useState("miserables");
  const [seed, setSeed] = useState(42);
  const datasets = useMemo(() => getDatasetOptions({ maxNodes: 3000 }), []);

  const setupFn = useCallback(
    async (signal) => {
      const loaded = await loadGraph(dataset, { seed });
      if (signal.aborted) {
        loaded.graph.free();
        return null;
      }
      const graph = loaded.graph;

      const t0 = performance.now();
      let layout;
      if (createLayout) {
        layout = createLayout({ graph, numNodes: loaded.numNodes, seed });
      } else {
        const gen = new PivotMds({
          target: TargetKind.Layout3d,
          numPivots: Math.min(32, loaded.numNodes),
          seed,
          targetStd: 1.0,
        });
        layout = gen.generate(graph);
        gen.free();
      }
      const genMs = performance.now() - t0;

      const solver = createSolver ? createSolver({ graph, numNodes: loaded.numNodes, seed }) : null;

      return {
        graph,
        layout,
        solver,
        loaded,
        immediate: solver === null,
        initialElapsedMs: solver === null ? genMs : null,
        initialStatus: solver === null ? `${title} completed (${loaded.numNodes} nodes)` : undefined,
        scene: {
          coords: layout.coordsView(),
          numNodes: loaded.numNodes,
          nodes: loaded.nodes,
          links: loaded.links,
          nodeRadius: loaded.numNodes > 200 ? 3 : 5.5,
        },
      };
    },
    [createLayout, createSolver, dataset, seed, title],
  );

  const onAfterStep = useCallback(
    ({ ctx, layout, scene }) => {
      scene.coords = layout.coordsView();
      return `${title}: step ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`;
    },
    [title],
  );

  const onCompleteMetrics = useCallback(
    ({ graph, layout }) => computePublishedMetrics(graph, layout, { is3d: true, seed }),
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, seed, ...extraDeps],
  });

  return (
    <div>
      <DemoHeader
        title={title}
        targetTag="TargetKind.Layout3d"
        hint="Drag to orbit, scroll to zoom"
        citation={citation}
        status={status}
        metrics={metrics}
        elapsedMs={elapsedMs}
      />
      <DemoControls
        dataset={dataset}
        onDatasetChange={setDataset}
        datasets={datasets}
        seed={seed}
        onSeedChange={setSeed}
        playback={iterative ? playback : null}
      >
        {extraControls}
      </DemoControls>
      <GraphCanvas3d sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
