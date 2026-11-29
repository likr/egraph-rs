import { useCallback, useMemo, useState } from "react";
import {
  EdgePolylines,
  FdebSolver,
  Layout2d,
  SgdSolver,
  SolverStatus,
  TargetKind,
} from "egraph";
import { CITATIONS } from "../citations";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

export function ExampleEdgeBundling() {
  const [dataset, setDataset] = useState("miserables");
  const [cycles, setCycles] = useState(4);
  const [stepsPerCycle, setStepsPerCycle] = useState(15);
  const [springK, setSpringK] = useState(0.1);
  const [seed, setSeed] = useState(4);
  const datasets = useMemo(() => getDatasetOptions({ maxNodes: 500 }), []);

  const setupFn = useCallback(
    async (signal) => {
      const loaded = await loadGraph(dataset, { seed });
      if (signal.aborted) {
        loaded.graph.free();
        return null;
      }
      const layout = Layout2d.init(loaded.numNodes, { seed });
      const sgd = SgdSolver.full(loaded.graph, {
        target: TargetKind.Layout2d,
        iterations: 80,
        eps: 0.1,
        seed,
      });
      sgd.run(layout);
      sgd.free();

      const polylines = EdgePolylines.straightLineFromGraph(loaded.graph, layout);
      const solver = new FdebSolver(polylines, {
        cycles,
        stepsPerCycle,
        s0: 0.08,
        springK,
      });

      return {
        graph: loaded.graph,
        layout,
        solver,
        loaded,
        extra: {
          targetBuffer: polylines,
          cleanup: () => polylines.free(),
        },
        scene: {
          coords: layout.coordsView(),
          numNodes: loaded.numNodes,
          nodes: loaded.nodes,
          links: loaded.links,
          bundled: {
            offsets: polylines.edgeOffsetsView(),
            points: polylines.pointsView(),
          },
          nodeRadius: loaded.numNodes > 200 ? 3 : 4.5,
        },
      };
    },
    [dataset, cycles, stepsPerCycle, springK, seed],
  );

  const onAfterStep = useCallback(({ ctx, solver, layout, scene, extra }) => {
    const polylines = extra.targetBuffer;
    scene.coords = layout.coordsView();
    scene.bundled = {
      offsets: polylines.edgeOffsetsView(),
      points: polylines.pointsView(),
    };
    return `FDEB cycle ${solver.currentCycle}: step ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`;
  }, []);

  const onCompleteMetrics = useCallback(
    ({ graph, layout }) => computePublishedMetrics(graph, layout, { seed }),
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, cycles, stepsPerCycle, springK, seed],
  });

  return (
    <div>
      <DemoHeader
        title="Force-Directed Edge Bundling (FDEB)"
        targetTag="EdgePolylines"
        citation={CITATIONS.edgeBundling.full}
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
          <label className="label is-small mb-1" htmlFor="fdeb-cycles">
            Cycles ({cycles})
          </label>
          <input
            id="fdeb-cycles"
            type="range"
            min="2"
            max="6"
            step="1"
            value={cycles}
            onChange={(e) => setCycles(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="fdeb-steps">
            Steps/Cycle ({stepsPerCycle})
          </label>
          <input
            id="fdeb-steps"
            type="range"
            min="8"
            max="30"
            step="2"
            value={stepsPerCycle}
            onChange={(e) => setStepsPerCycle(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="fdeb-k">
            Spring K ({springK.toFixed(2)})
          </label>
          <input
            id="fdeb-k"
            type="range"
            min="0.02"
            max="0.5"
            step="0.02"
            value={springK}
            onChange={(e) => setSpringK(Number(e.target.value))}
          />
        </div>
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
