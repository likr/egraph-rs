import { useEffect, useMemo, useRef, useState } from "react";
import {
  ClassicalMds,
  Hde,
  KorenSpectral,
  PivotMds,
  RdMds,
  TargetKind,
  normalizeLayout2d,
} from "egraph";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

const GENERATORS = [
  { id: "classical", label: "ClassicalMDS (Torgerson 1952)", maxNodes: 500 },
  { id: "pivot", label: "PivotMDS (Brandes & Pich 2006)", maxNodes: Infinity },
  { id: "hde", label: "HDE (Harel & Koren 2002)", maxNodes: Infinity },
  { id: "rdmds", label: "RDMDS (Onoue 2025)", maxNodes: Infinity },
  { id: "koren", label: "Koren Spectral (Koren 2003)", maxNodes: Infinity },
];

export function ExampleMds() {
  const sceneRef = useRef(null);
  const [dataset, setDataset] = useState("miserables");
  const [generator, setGenerator] = useState("pivot");
  const [numPivots, setNumPivots] = useState(32);
  const [seed, setSeed] = useState(42);
  const [tick, setTick] = useState(0);
  const [status, setStatus] = useState("computing...");
  const [metrics, setMetrics] = useState(null);
  const [elapsedMs, setElapsedMs] = useState(null);

  const selectedGen = GENERATORS.find((g) => g.id === generator) ?? GENERATORS[1];
  const datasets = useMemo(
    () => getDatasetOptions({ maxNodes: selectedGen.maxNodes }),
    [selectedGen.maxNodes],
  );

  const handleGeneratorChange = (nextGen) => {
    setGenerator(nextGen);
    const meta = GENERATORS.find((g) => g.id === nextGen);
    if (meta && meta.maxNodes < Infinity) {
      const allowed = getDatasetOptions({ maxNodes: meta.maxNodes });
      if (!allowed.some((d) => d.id === dataset)) {
        setDataset("miserables");
      }
    }
  };

  useEffect(() => {
    let active = true;
    let cleanupGraph = null;
    let cleanupLayout = null;
    (async () => {
      setMetrics(null);
      setElapsedMs(null);
      setStatus("computing...");
      try {
        const loaded = await loadGraph(dataset, { seed });
        if (!active) {
          loaded.graph.free();
          return;
        }
        cleanupGraph = loaded.graph;
        const t0 = performance.now();
        const effPivots = Math.min(numPivots, loaded.numNodes);
        let gen;
        if (generator === "classical") {
          gen = new ClassicalMds({ target: TargetKind.Layout2d });
        } else if (generator === "pivot") {
          gen = new PivotMds({ target: TargetKind.Layout2d, numPivots: effPivots, seed });
        } else if (generator === "hde") {
          gen = new Hde({ target: TargetKind.Layout2d, dimensions: effPivots, seed });
        } else if (generator === "rdmds") {
          gen = new RdMds({ target: TargetKind.Layout2d, seed });
        } else {
          gen = new KorenSpectral({ target: TargetKind.Layout2d, seed });
        }
        const layout = gen.generate(cleanupGraph);
        gen.free();
        cleanupLayout = layout;
        normalizeLayout2d(layout, 1.0, seed);
        const dt = performance.now() - t0;

        // Copy coordinates because layout is freed on unmount/re-run; keep scene stable
        sceneRef.current = {
          coords: layout.copyCoords(),
          numNodes: loaded.numNodes,
          nodes: loaded.nodes,
          links: loaded.links,
          nodeRadius: loaded.numNodes > 200 ? 2.6 : 5,
        };
        setElapsedMs(dt);
        setMetrics(computePublishedMetrics(cleanupGraph, layout, { seed }));
        setStatus(`${selectedGen.label} completed (${loaded.numNodes} nodes)`);
        setTick((t) => t + 1);
      } catch (err) {
        if (active) setStatus(`Error: ${err.message}`);
      } finally {
        cleanupLayout?.free();
        cleanupGraph?.free();
      }
    })();
    return () => {
      active = false;
    };
  }, [dataset, generator, numPivots, seed, selectedGen.label]);

  return (
    <div>
      <DemoHeader
        title="MDS & Spectral Layout Generators"
        targetTag="TargetKind.Layout2d"
        citation="Torgerson (1952); Harel & Koren (2002); Koren (2003); Brandes & Pich (2006); Onoue (2025)"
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
      >
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="mds-generator">
            Generator
          </label>
          <div className="select is-small">
            <select
              id="mds-generator"
              value={generator}
              onChange={(e) => handleGeneratorChange(e.target.value)}
            >
              {GENERATORS.map((g) => (
                <option key={g.id} value={g.id}>
                  {g.label}
                </option>
              ))}
            </select>
          </div>
        </div>
        {(generator === "pivot" || generator === "hde") && (
          <div className="control-group">
            <label className="label is-small mb-1" htmlFor="mds-pivots">
              Pivots ({numPivots})
            </label>
            <input
              id="mds-pivots"
              type="range"
              min="8"
              max="100"
              step="4"
              value={numPivots}
              onChange={(e) => setNumPivots(Number(e.target.value))}
            />
          </div>
        )}
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
