import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as d3 from "d3";
import {
  ManifoldKind,
  ManifoldLayout2d,
  SgdSolver,
  SolverStatus,
  TargetKind,
  runProgressive,
} from "egraph";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

export function ExampleSphericalGeometry() {
  const svgRef = useRef(null);
  const stateRef = useRef({ graph: null, manifold: null, solver: null, ac: null, loaded: null, t0: 0 });
  const [dataset, setDataset] = useState("spherical_icosphere");
  const [iterations, setIterations] = useState(80);
  const [seed, setSeed] = useState(4);
  const [restartNonce, setRestartNonce] = useState(0);
  const [rotate, setRotate] = useState([0, 0]);
  const [scene, setScene] = useState({ nodes: [], links: [] });
  const [status, setStatus] = useState("initializing...");
  const [metrics, setMetrics] = useState(null);
  const [elapsedMs, setElapsedMs] = useState(null);
  const [isRunning, setIsRunning] = useState(false);
  const [isFinished, setIsFinished] = useState(false);

  const datasets = useMemo(() => getDatasetOptions({ maxNodes: 500 }), []);
  const displayR = 500;
  const margin = 50;

  useEffect(() => {
    const drag = d3.drag().on("drag", (event) => {
      setRotate((prev) => [prev[0] - event.dx * 0.5, prev[1] - event.dy * 0.5]);
    });
    d3.select(svgRef.current).call(drag);
  }, []);

  const syncFrame = useCallback((ctx, loaded, manifold) => {
    const raw = manifold.coordsView();
    const nodes = loaded.nodes.map((node, i) => ({
      ...node,
      lon: (180 * (raw[2 * i] - Math.PI)) / Math.PI,
      lat: (180 * (Math.PI / 2 - raw[2 * i + 1])) / Math.PI,
    }));
    setScene({ nodes, links: loaded.links });
    setStatus(
      `Spherical S2 SGD: ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`,
    );
  }, []);

  const launchLoop = useCallback(
    async (st, ac) => {
      setIsRunning(true);
      try {
        await runProgressive(
          st.solver,
          st.manifold,
          (ctx) => {
            if (!ac.signal.aborted) syncFrame(ctx, st.loaded, st.manifold);
          },
          { frameBudgetMs: 10, signal: ac.signal },
        );
        if (!ac.signal.aborted) {
          setIsRunning(false);
          setIsFinished(true);
          setElapsedMs(performance.now() - st.t0);
          setMetrics(
            computePublishedMetrics(st.graph, st.manifold, {
              isManifold: true,
              manifoldKind: ManifoldKind.Spherical,
              seed,
            }),
          );
        }
      } catch (err) {
        if (err?.name !== "AbortError") {
          setIsRunning(false);
          setStatus(`Error: ${err.message}`);
        }
      }
    },
    [seed, syncFrame],
  );

  useEffect(() => {
    const ac = new AbortController();
    stateRef.current.ac = ac;
    setMetrics(null);
    setElapsedMs(null);
    setIsFinished(false);
    setIsRunning(false);
    setStatus("initializing...");

    (async () => {
      try {
        const loaded = await loadGraph(dataset, { seed });
        if (ac.signal.aborted) {
          loaded.graph.free();
          return;
        }
        const manifold = ManifoldLayout2d.spherical(loaded.numNodes);
        for (let i = 0; i < loaded.numNodes; i++) {
          const lon = (2 * Math.PI * i) / loaded.numNodes;
          const colat = Math.PI * (0.25 + 0.5 * ((i % 7) / 7));
          manifold.setPoint(i, lon, colat);
        }
        const solver = SgdSolver.full(loaded.graph, {
          target: TargetKind.Manifold2d,
          iterations,
          eps: 0.1,
          seed,
        });
        const st = stateRef.current;
        st.graph = loaded.graph;
        st.manifold = manifold;
        st.solver = solver;
        st.loaded = loaded;
        st.t0 = performance.now();
        await launchLoop(st, ac);
      } catch (err) {
        if (err?.name !== "AbortError") setStatus(`Error: ${err.message}`);
      }
    })();

    return () => {
      const st = stateRef.current;
      ac.abort();
      st.ac?.abort();
      st.ac = null;
      st.solver?.free();
      st.solver = null;
      st.manifold?.free();
      st.manifold = null;
      st.graph?.free();
      st.graph = null;
      st.loaded = null;
    };
  }, [dataset, iterations, seed, restartNonce, launchLoop]);

  const playback = {
    isRunning,
    isFinished,
    pause: () => {
      stateRef.current.ac?.abort();
      stateRef.current.ac = null;
      setIsRunning(false);
    },
    resume: () => {
      const st = stateRef.current;
      if (!st.solver || st.solver.isFinished || isRunning) return;
      const ac = new AbortController();
      st.ac = ac;
      launchLoop(st, ac);
    },
    stepOnce: () => {
      const st = stateRef.current;
      if (!st.solver || st.solver.isFinished || isRunning) return;
      const nextStatus = st.solver.step(st.manifold);
      syncFrame(
        {
          iteration: st.solver.iteration,
          totalIterations: st.solver.totalIterations,
          status: nextStatus,
        },
        st.loaded,
        st.manifold,
      );
      if (st.solver.isFinished) {
        setIsFinished(true);
        setElapsedMs(performance.now() - st.t0);
        setMetrics(
          computePublishedMetrics(st.graph, st.manifold, {
            isManifold: true,
            manifoldKind: ManifoldKind.Spherical,
            seed,
          }),
        );
      }
    },
    restart: () => setRestartNonce((n) => n + 1),
  };

  const size = (displayR + margin) * 2;
  const projection = d3
    .geoAzimuthalEquidistant()
    .rotate(rotate)
    .translate([displayR, displayR])
    .scale(155);
  const path = d3.geoPath(projection);

  return (
    <div>
      <DemoHeader
        title="Spherical S2 Manifold"
        targetTag="TargetKind.Manifold2d"
        citation="Riemannian S2 Geodesic SGD; Drag globe to rotate"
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
          <label className="label is-small mb-1" htmlFor="sph-iters">
            Iterations ({iterations})
          </label>
          <input
            id="sph-iters"
            type="range"
            min="30"
            max="200"
            step="10"
            value={iterations}
            onChange={(e) => setIterations(Number(e.target.value))}
          />
        </div>
      </DemoControls>
      <div className="graph-canvas-wrap">
        <svg ref={svgRef} style={{ cursor: "move" }} viewBox={`${-margin} ${-margin} ${size} ${size}`}>
          <g>
            <path d={path(d3.geoGraticule10())} fill="none" stroke="#888" opacity="0.3" />
            {scene.links.map((link) => {
              const s = scene.nodes[link.source];
              const t = scene.nodes[link.target];
              if (!s || !t) return null;
              return (
                <path
                  key={`${link.source}:${link.target}`}
                  d={path({
                    type: "LineString",
                    coordinates: [
                      [s.lon, s.lat],
                      [t.lon, t.lat],
                    ],
                  })}
                  fill="none"
                  stroke="#999"
                  strokeWidth={link.strokeWidth}
                  opacity="0.55"
                />
              );
            })}
            {scene.nodes.map((node) => (
              <path
                key={node.id}
                d={path({ type: "Point", coordinates: [node.lon, node.lat] })}
                fill={node.color}
                stroke="#fff"
                strokeWidth="1.5"
              >
                <title>{node.name}</title>
              </path>
            ))}
          </g>
        </svg>
      </div>
    </div>
  );
}
