import { useCallback, useMemo, useState } from "react";
import { GuMapSolver, PivotMds, SolverStatus, TargetKind, partialBfsKnn } from "egraph";
import { CITATIONS } from "../citations";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

export function ExampleGuMap() {
  const [dataset, setDataset] = useState("miserables");
  const [k, setK] = useState(20);
  const [negativeSampleRate, setNegativeSampleRate] = useState(5);
  const [minDist, setMinDist] = useState(0.1);
  const [symmetricNegative, setSymmetricNegative] = useState(false);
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
      const solver = GuMapSolver.fromKnn(knn, {
        target: TargetKind.Layout2d,
        iterations: 150,
        negativeSampleRate,
        minDist,
        symmetricNegative,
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
    [dataset, k, negativeSampleRate, minDist, symmetricNegative, seed],
  );

  const onAfterStep = useCallback(({ ctx, layout, scene }) => {
    scene.coords = layout.coordsView();
    return `GUMAP (Partial-BFS k-NN): epoch ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`;
  }, []);

  const onCompleteMetrics = useCallback(
    ({ graph, layout }) => computePublishedMetrics(graph, layout, { seed }),
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, k, negativeSampleRate, minDist, symmetricNegative, seed],
  });

  return (
    <div>
      <DemoHeader
        title="GUMAP (Partial-BFS k-NN)"
        targetTag="TargetKind.Layout2d"
        citation={CITATIONS.gumap.full}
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
          <label className="label is-small mb-1" htmlFor="gumap-k">
            k ({k})
          </label>
          <input
            id="gumap-k"
            type="range"
            min="6"
            max="48"
            step="2"
            value={k}
            onChange={(e) => setK(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="gumap-neg">
            Neg Samples ({negativeSampleRate})
          </label>
          <input
            id="gumap-neg"
            type="range"
            min="2"
            max="12"
            step="1"
            value={negativeSampleRate}
            onChange={(e) => setNegativeSampleRate(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="gumap-mindist">
            minDist ({minDist.toFixed(2)})
          </label>
          <input
            id="gumap-mindist"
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
              checked={symmetricNegative}
              onChange={(e) => setSymmetricNegative(e.target.checked)}
            />{" "}
            Symmetric Negative
          </label>
        </div>
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
