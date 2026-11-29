import { useCallback, useMemo, useState } from "react";
import * as d3 from "d3";
import {
  BackboneLayoutMode,
  BackboneSolver,
  Layout2d,
  LeidenObjective,
  SolverStatus,
  leidenCommunities,
} from "egraph";
import { CITATIONS } from "../citations";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

const palette = d3.scaleOrdinal(d3.schemeTableau10);

export function ExampleSimmelianBackbone() {
  const [dataset, setDataset] = useState("sbm_communities");
  const [layoutMode, setLayoutMode] = useState(BackboneLayoutMode.StressMajorization);
  const [retainRatio, setRetainRatio] = useState(0.35);
  const [seed, setSeed] = useState(42);
  const datasets = useMemo(() => getDatasetOptions({ maxNodes: 1500 }), []);

  const setupFn = useCallback(
    async (signal) => {
      const loaded = await loadGraph(dataset, { colorByLeiden: false, seed });
      if (signal.aborted) {
        loaded.graph.free();
        return null;
      }
      const leiden = leidenCommunities(loaded.graph, {
        objective: LeidenObjective.Modularity,
        seed,
      });
      const labels = leiden.labels();
      const numCommunities = leiden.numCommunities;
      leiden.free();

      const coloredNodes = loaded.nodes.map((node, i) => ({
        ...node,
        group: labels[i],
        color: palette(labels[i]),
      }));

      const layout = Layout2d.init(loaded.numNodes, { seed });
      const solver = new BackboneSolver(loaded.graph, {
        retainRatio,
        layoutMode,
        iterations: 80,
        seed,
      });
      const bbRes = solver.backboneResult();
      const highlightEdges = bbRes.backboneEdges();
      const backboneEdgeCount = highlightEdges.length / 2;
      bbRes.free();

      return {
        graph: loaded.graph,
        layout,
        solver,
        loaded,
        extra: { numCommunities, backboneEdgeCount },
        scene: {
          coords: layout.coordsView(),
          numNodes: loaded.numNodes,
          nodes: coloredNodes,
          links: loaded.links,
          highlightEdges,
          nodeRadius: loaded.numNodes > 200 ? 2.8 : 5,
        },
      };
    },
    [dataset, layoutMode, retainRatio, seed],
  );

  const onAfterStep = useCallback(({ ctx, layout, scene, extra }) => {
    scene.coords = layout.coordsView();
    const totalStr = ctx.totalIterations != null ? `/${ctx.totalIterations}` : "";
    return `Simmelian Backbone (${extra.backboneEdgeCount} backbone edges): step ${ctx.iteration}${totalStr} (${SolverStatus[ctx.status]})`;
  }, []);

  const onCompleteMetrics = useCallback(
    ({ graph, layout, extra }) => {
      const base = computePublishedMetrics(graph, layout, { seed });
      return {
        ...base,
        extra: {
          "Backbone Edges": extra.backboneEdgeCount,
          Communities: extra.numCommunities,
        },
      };
    },
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, layoutMode, retainRatio, seed],
  });

  return (
    <div>
      <DemoHeader
        title="Quadrilateral Simmelian Backbone"
        targetTag="TargetKind.Layout2d"
        citation={CITATIONS.simmelianBackbone.full}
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
          <label className="label is-small mb-1" htmlFor="bb-mode">
            Layout Backend
          </label>
          <div className="select is-small">
            <select
              id="bb-mode"
              value={layoutMode}
              onChange={(e) => setLayoutMode(Number(e.target.value))}
            >
              <option value={BackboneLayoutMode.StressMajorization}>StressMajorization</option>
              <option value={BackboneLayoutMode.Sgd}>SGD</option>
            </select>
          </div>
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="bb-retain">
            Retain Ratio ({retainRatio.toFixed(2)})
          </label>
          <input
            id="bb-retain"
            type="range"
            min="0.1"
            max="0.9"
            step="0.05"
            value={retainRatio}
            onChange={(e) => setRetainRatio(Number(e.target.value))}
          />
        </div>
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
