import { useCallback, useMemo, useState } from "react";
import { KamadaKawaiSolver, PivotMds, SolverStatus, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

export function ExampleKamadaKawai() {
  const [dataset, setDataset] = useState("miserables");
  const [eps, setEps] = useState(1e-3);
  const [maxIterations, setMaxIterations] = useState(600);
  const [seed, setSeed] = useState(42);
  const datasets = useMemo(() => getDatasetOptions({ maxNodes: 500 }), []);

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
      const solver = KamadaKawaiSolver.fromGraph(loaded.graph, {
        target: TargetKind.Layout2d,
        eps,
        maxInnerIters: 50,
        maxIterations,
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
          nodeRadius: loaded.numNodes > 200 ? 3 : 5,
        },
      };
    },
    [dataset, eps, maxIterations, seed],
  );

  const onAfterStep = useCallback(({ ctx, layout, scene }) => {
    scene.coords = layout.coordsView();
    return `Kamada–Kawai: iteration ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`;
  }, []);

  const onCompleteMetrics = useCallback(
    ({ graph, layout }) => computePublishedMetrics(graph, layout, { seed }),
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, eps, maxIterations, seed],
  });

  return (
    <div>
      <DemoHeader
        title="Kamada–Kawai Spring Layout"
        targetTag="TargetKind.Layout2d"
        citation={CITATIONS.kamadaKawai.full}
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
          <label className="label is-small mb-1" htmlFor="kk-eps">
            Epsilon ({eps.toExponential(0)})
          </label>
          <div className="select is-small">
            <select
              id="kk-eps"
              value={eps}
              onChange={(e) => setEps(Number(e.target.value))}
            >
              <option value={1e-2}>1e-2</option>
              <option value={1e-3}>1e-3</option>
              <option value={1e-4}>1e-4</option>
            </select>
          </div>
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="kk-iters">
            Max Iters ({maxIterations})
          </label>
          <input
            id="kk-iters"
            type="range"
            min="100"
            max="1200"
            step="50"
            value={maxIterations}
            onChange={(e) => setMaxIterations(Number(e.target.value))}
          />
        </div>
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
