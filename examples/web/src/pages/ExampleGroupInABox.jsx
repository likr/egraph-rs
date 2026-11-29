import { useCallback, useMemo, useState } from "react";
import * as d3 from "d3";
import {
  GibBoxLayoutMode,
  GibIntraLayoutMode,
  GroupInABoxSolver,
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

export function ExampleGroupInABox() {
  const [dataset, setDataset] = useState("sbm_communities");
  const [leidenObjective, setLeidenObjective] = useState(LeidenObjective.Modularity);
  const [boxMode, setBoxMode] = useState(GibBoxLayoutMode.SquarifiedTreemap);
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
        objective: leidenObjective,
        resolution: leidenObjective === LeidenObjective.Cpm ? 0.08 : 1.0,
        seed,
      });
      const labels = leiden.labels();
      const numCommunities = leiden.numCommunities;
      const modularity = leiden.modularity;
      leiden.free();

      const coloredNodes = loaded.nodes.map((node, i) => ({
        ...node,
        group: labels[i],
        color: palette(labels[i]),
      }));

      const layout = Layout2d.init(loaded.numNodes, { seed });
      const solver = new GroupInABoxSolver(loaded.graph, labels, {
        boxMode,
        intraMode: GibIntraLayoutMode.Fr,
        seed,
      });
      const boxes = solver.boxes();

      return {
        graph: loaded.graph,
        layout,
        solver,
        loaded,
        extra: { numCommunities, modularity },
        scene: {
          coords: layout.coordsView(),
          numNodes: loaded.numNodes,
          nodes: coloredNodes,
          links: loaded.links,
          boxes,
          nodeRadius: loaded.numNodes > 200 ? 2.8 : 5,
        },
      };
    },
    [dataset, leidenObjective, boxMode, seed],
  );

  const onAfterStep = useCallback(({ ctx, layout, scene, extra }) => {
    scene.coords = layout.coordsView();
    const totalStr = ctx.totalIterations != null ? `/${ctx.totalIterations}` : "";
    return `Group-in-a-Box (Leiden k=${extra.numCommunities}, Q=${extra.modularity.toFixed(3)}): step ${ctx.iteration}${totalStr} (${SolverStatus[ctx.status]})`;
  }, []);

  const onCompleteMetrics = useCallback(
    ({ graph, layout, extra }) => {
      const base = computePublishedMetrics(graph, layout, { seed });
      return {
        ...base,
        extra: {
          Communities: extra.numCommunities,
          Modularity: extra.modularity.toFixed(3),
        },
      };
    },
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, leidenObjective, boxMode, seed],
  });

  return (
    <div>
      <DemoHeader
        title="Group-in-a-Box (GIB)"
        targetTag="TargetKind.Layout2d"
        citation={CITATIONS.groupInABox.full}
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
          <label className="label is-small mb-1" htmlFor="gib-leiden">
            Leiden Objective
          </label>
          <div className="select is-small">
            <select
              id="gib-leiden"
              value={leidenObjective}
              onChange={(e) => setLeidenObjective(Number(e.target.value))}
            >
              <option value={LeidenObjective.Modularity}>Modularity</option>
              <option value={LeidenObjective.Cpm}>CPM</option>
            </select>
          </div>
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="gib-boxmode">
            Box Arrangement
          </label>
          <div className="select is-small">
            <select
              id="gib-boxmode"
              value={boxMode}
              onChange={(e) => setBoxMode(Number(e.target.value))}
            >
              <option value={GibBoxLayoutMode.SquarifiedTreemap}>SquarifiedTreemap</option>
              <option value={GibBoxLayoutMode.ForceDirected}>ForceDirected</option>
            </select>
          </div>
        </div>
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
