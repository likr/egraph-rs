import { useCallback, useMemo, useState } from "react";
import { FieldRepulsionBackend, PivotMds, SolverStatus, TFdpSolver, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

const BACKEND_OPTIONS = [
  { value: FieldRepulsionBackend.BarnesHut, label: "BarnesHut" },
  { value: FieldRepulsionBackend.IbFft, label: "IbFft" },
  { value: FieldRepulsionBackend.Exact, label: "Exact" },
  { value: FieldRepulsionBackend.Auto, label: "Auto" },
];

export function ExampleTFdp() {
  const [dataset, setDataset] = useState("miserables");
  const [backend, setBackend] = useState(FieldRepulsionBackend.BarnesHut);
  const [iterations, setIterations] = useState(200);
  const [alpha, setAlpha] = useState(0.1);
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

      const solver = new TFdpSolver(loaded.graph, {
        target: TargetKind.Layout2d,
        backend,
        iterations,
        alpha,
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
    [dataset, backend, iterations, alpha, seed],
  );

  const onAfterStep = useCallback(
    ({ ctx, layout, scene }) => {
      scene.coords = layout.coordsView();
      return `t-FDP (${FieldRepulsionBackend[backend]}): step ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`;
    },
    [backend],
  );

  const onCompleteMetrics = useCallback(
    ({ graph, layout }) => computePublishedMetrics(graph, layout, { seed }),
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, backend, iterations, alpha, seed],
  });

  return (
    <div>
      <DemoHeader
        title="t-FDP (Bounded Student-t Force-Directed)"
        targetTag="TargetKind.Layout2d"
        citation={CITATIONS.tFdp.full}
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
          <label className="label is-small mb-1" htmlFor="tfdp-backend">
            Backend
          </label>
          <div className="select is-small">
            <select
              id="tfdp-backend"
              value={backend}
              onChange={(e) => setBackend(Number(e.target.value))}
            >
              {BACKEND_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="tfdp-iters">
            Iterations ({iterations})
          </label>
          <input
            id="tfdp-iters"
            type="range"
            min="80"
            max="400"
            step="20"
            value={iterations}
            onChange={(e) => setIterations(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="tfdp-alpha">
            Alpha ({alpha.toFixed(2)})
          </label>
          <input
            id="tfdp-alpha"
            type="range"
            min="0.02"
            max="0.6"
            step="0.02"
            value={alpha}
            onChange={(e) => setAlpha(Number(e.target.value))}
          />
        </div>
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
