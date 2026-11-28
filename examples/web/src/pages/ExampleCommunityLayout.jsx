import { useCallback, useMemo, useState } from "react";
import * as d3 from "d3";
import {
  BackboneLayoutMode,
  BackboneSolver,
  GibBoxLayoutMode,
  GibIntraLayoutMode,
  GroupInABoxSolver,
  Layout2d,
  LeidenObjective,
  SolverStatus,
  leidenCommunities,
} from "egraph";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

const palette = d3.scaleOrdinal(d3.schemeTableau10);

export function ExampleCommunityLayout() {
  const [dataset, setDataset] = useState("sbm_communities");
  const [mode, setMode] = useState("gib");
  const [leidenObjective, setLeidenObjective] = useState(LeidenObjective.Modularity);
  const [boxMode, setBoxMode] = useState(GibBoxLayoutMode.SquarifiedTreemap);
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
      let solver;
      let boxes = null;
      let highlightEdges = null;

      if (mode === "gib") {
        solver = new GroupInABoxSolver(loaded.graph, labels, {
          boxMode,
          intraMode: GibIntraLayoutMode.Fr,
          seed,
        });
        boxes = solver.boxes();
      } else {
        solver = new BackboneSolver(loaded.graph, {
          retainRatio,
          layoutMode: BackboneLayoutMode.StressMajorization,
          iterations: 80,
          seed,
        });
        const bbRes = solver.backboneResult();
        highlightEdges = bbRes.backboneEdges();
        bbRes.free();
      }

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
          highlightEdges,
          nodeRadius: loaded.numNodes > 200 ? 2.8 : 5,
        },
      };
    },
    [dataset, mode, leidenObjective, boxMode, retainRatio, seed],
  );

  const onAfterStep = useCallback(
    ({ ctx, layout, scene, extra }) => {
      scene.coords = layout.coordsView();
      const totalStr = ctx.totalIterations != null ? `/${ctx.totalIterations}` : "";
      const title = mode === "gib" ? "Group-in-a-Box" : "Simmelian Backbone";
      return `${title} (Leiden k=${extra.numCommunities}, Q=${extra.modularity.toFixed(3)}): step ${ctx.iteration}${totalStr} (${SolverStatus[ctx.status]})`;
    },
    [mode],
  );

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
    deps: [dataset, mode, leidenObjective, boxMode, retainRatio, seed],
  });

  return (
    <div>
      <DemoHeader
        title="Community & Backbone Layouts"
        targetTag="Leiden + GIB / Backbone"
        citation="Traag et al. (2019); Rodrigues et al. (2011); Nocaj et al. (2015)"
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
          <label className="label is-small mb-1" htmlFor="comm-mode">
            Layout Mode
          </label>
          <div className="select is-small">
            <select id="comm-mode" value={mode} onChange={(e) => setMode(e.target.value)}>
              <option value="gib">Group-in-a-Box (GIB)</option>
              <option value="backbone">Quadrilateral Simmelian Backbone</option>
            </select>
          </div>
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="comm-leiden">
            Leiden Objective
          </label>
          <div className="select is-small">
            <select
              id="comm-leiden"
              value={leidenObjective}
              onChange={(e) => setLeidenObjective(Number(e.target.value))}
            >
              <option value={LeidenObjective.Modularity}>Modularity</option>
              <option value={LeidenObjective.Cpm}>CPM</option>
            </select>
          </div>
        </div>
        {mode === "gib" ? (
          <div className="control-group">
            <label className="label is-small mb-1" htmlFor="comm-boxmode">
              Box Arrangement
            </label>
            <div className="select is-small">
              <select
                id="comm-boxmode"
                value={boxMode}
                onChange={(e) => setBoxMode(Number(e.target.value))}
              >
                <option value={GibBoxLayoutMode.SquarifiedTreemap}>SquarifiedTreemap</option>
                <option value={GibBoxLayoutMode.ForceDirected}>ForceDirected</option>
              </select>
            </div>
          </div>
        ) : (
          <div className="control-group">
            <label className="label is-small mb-1" htmlFor="comm-retain">
              Retain Ratio ({retainRatio.toFixed(2)})
            </label>
            <input
              id="comm-retain"
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={retainRatio}
              onChange={(e) => setRetainRatio(Number(e.target.value))}
            />
          </div>
        )}
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
