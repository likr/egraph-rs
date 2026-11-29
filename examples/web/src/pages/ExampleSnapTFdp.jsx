import { useCallback, useMemo, useState } from "react";
import { PivotMds, SnapTFdpSolver, SolverStatus, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

export function ExampleSnapTFdp() {
  const [dataset, setDataset] = useState("miserables");
  const [negativesPerEdge, setNegativesPerEdge] = useState(5);
  const [degreeBeta, setDegreeBeta] = useState(0.5);
  const [boundedAttraction, setBoundedAttraction] = useState(true);
  const [iterations, setIterations] = useState(200);
  const [seed, setSeed] = useState(42);
  const datasets = useMemo(() => getDatasetOptions(), []);

  const setupFn = useCallback(
    async (signal) => {
      const loaded = await loadGraph(dataset, { seed });
      if (signal.aborted) {
        loaded.graph.free();
        return null;
      }
      const mds = new PivotMds({
        target: TargetKind.Layout2d,
        numPivots: Math.min(32, loaded.numNodes),
        seed,
        targetStd: 1.0,
      });
      const layout = mds.generate(loaded.graph);
      mds.free();

      const solver = new SnapTFdpSolver(loaded.graph, {
        target: TargetKind.Layout2d,
        iterations,
        negativesPerEdge,
        degreeBeta,
        boundedAttraction,
        seed,
      });
      return {
        graph: loaded.graph,
        layout,
        solver,
        loaded,
        scene: {
          coords: layout.coordsView(),
          numNodes: loaded.numNodes,
          nodes: loaded.nodes,
          links: loaded.links,
          nodeRadius: loaded.numNodes > 200 ? 2.6 : 5,
        },
      };
    },
    [dataset, iterations, negativesPerEdge, degreeBeta, boundedAttraction, seed],
  );

  const onAfterStep = useCallback(({ ctx, layout, scene }) => {
    scene.coords = layout.coordsView();
    return `SNAP-tFDP: step ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`;
  }, []);

  const onCompleteMetrics = useCallback(
    ({ graph, layout }) => computePublishedMetrics(graph, layout, { seed }),
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, iterations, negativesPerEdge, degreeBeta, boundedAttraction, seed],
  });

  return (
    <div>
      <DemoHeader
        title="SNAP-tFDP (Sparse Negative Sampling)"
        targetTag="TargetKind.Layout2d"
        citation={CITATIONS.snapTFdp.full}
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
        playback={playback}
      >
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="snap-neg">
            Neg / Edge ({negativesPerEdge})
          </label>
          <input
            id="snap-neg"
            type="range"
            min="2"
            max="12"
            step="1"
            value={negativesPerEdge}
            onChange={(e) => setNegativesPerEdge(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="snap-beta">
            Degree Beta ({degreeBeta.toFixed(2)})
          </label>
          <input
            id="snap-beta"
            type="range"
            min="0"
            max="1"
            step="0.1"
            value={degreeBeta}
            onChange={(e) => setDegreeBeta(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="snap-iters">
            Iterations ({iterations})
          </label>
          <input
            id="snap-iters"
            type="range"
            min="80"
            max="400"
            step="20"
            value={iterations}
            onChange={(e) => setIterations(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1">Options</label>
          <label className="checkbox is-size-7">
            <input
              type="checkbox"
              checked={boundedAttraction}
              onChange={(e) => setBoundedAttraction(e.target.checked)}
            />{" "}
            Bounded Attraction
          </label>
        </div>
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
