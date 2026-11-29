import { useCallback, useMemo, useState } from "react";
import {
  FieldRepulsionBackend,
  IbUmapSolver,
  PivotMds,
  SolverStatus,
  TargetKind,
  partialBfsKnn,
} from "egraph";
import { CITATIONS } from "../citations";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

const BACKEND_OPTIONS = [
  { value: FieldRepulsionBackend.IbFft, label: "IbFft" },
  { value: FieldRepulsionBackend.BarnesHut, label: "BarnesHut" },
  { value: FieldRepulsionBackend.Exact, label: "Exact" },
];

export function ExampleIbUmap() {
  const [dataset, setDataset] = useState("miserables");
  const [backend, setBackend] = useState(FieldRepulsionBackend.IbFft);
  const [k, setK] = useState(20);
  const [minDist, setMinDist] = useState(0.2);
  const [hubDamping, setHubDamping] = useState(true);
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

      const effK = Math.min(k, Math.max(2, loaded.numNodes - 1));
      const knn = partialBfsKnn(loaded.graph, effK, seed);
      const solver = IbUmapSolver.fromKnn(knn, {
        backend,
        iterations: 180,
        minDist,
        hubDamping,
        seed,
      });
      knn.free();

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
    [dataset, backend, k, minDist, hubDamping, seed],
  );

  const onAfterStep = useCallback(
    ({ ctx, layout, scene }) => {
      scene.coords = layout.coordsView();
      return `ibUMAP (${FieldRepulsionBackend[backend]}): epoch ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`;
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
    deps: [dataset, backend, k, minDist, hubDamping, seed],
  });

  return (
    <div>
      <DemoHeader
        title="ibUMAP (Interpolation-Based Graph UMAP)"
        targetTag="TargetKind.Layout2d"
        citation={CITATIONS.ibUmap.full}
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
          <label className="label is-small mb-1" htmlFor="ibumap-backend">
            Backend
          </label>
          <div className="select is-small">
            <select
              id="ibumap-backend"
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
          <label className="label is-small mb-1" htmlFor="ibumap-k">
            k ({k})
          </label>
          <input
            id="ibumap-k"
            type="range"
            min="6"
            max="48"
            step="2"
            value={k}
            onChange={(e) => setK(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="ibumap-mindist">
            minDist ({minDist.toFixed(2)})
          </label>
          <input
            id="ibumap-mindist"
            type="range"
            min="0.05"
            max="0.8"
            step="0.05"
            value={minDist}
            onChange={(e) => setMinDist(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1">Options</label>
          <label className="checkbox is-size-7">
            <input
              type="checkbox"
              checked={hubDamping}
              onChange={(e) => setHubDamping(e.target.checked)}
            />{" "}
            Hub Damping
          </label>
        </div>
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
