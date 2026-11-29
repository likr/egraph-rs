import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as d3 from "d3";
import {
  ManifoldKind,
  ManifoldLayout2d,
  SgdScheduleKind,
  SgdSolver,
  SolverStatus,
  TargetKind,
  allPairsBfs,
  runProgressive,
  torusLayoutEdgeSegments,
  wrapTorusPoint,
} from "egraph";
import { CITATIONS } from "../citations";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

function torusShortestDelta(a, b) {
  let d = b - a;
  if (d > 0.5) d -= 1.0;
  if (d < -0.5) d += 1.0;
  return d;
}

function torusSegments(x1, y1, x2, y2, size) {
  const dx = torusShortestDelta(x1, x2);
  const dy = torusShortestDelta(y1, y2);
  const segs = [];
  for (let i = -1; i <= 1; i++) {
    for (let j = -1; j <= 1; j++) {
      const sx = (x1 + i) * size;
      const sy = (y1 + j) * size;
      const tx = (x1 + i + dx) * size;
      const ty = (y1 + j + dy) * size;
      if (
        Math.max(sx, tx) >= 0 &&
        Math.min(sx, tx) <= size &&
        Math.max(sy, ty) >= 0 &&
        Math.min(sy, ty) <= size
      ) {
        segs.push([
          [sx, sy],
          [tx, ty],
        ]);
      }
    }
  }
  return segs;
}

export function ExampleTorusGeometry() {
  const size = 1000;
  const stateRef = useRef({ graph: null, manifold: null, solver: null, ac: null, loaded: null, t0: 0 });
  const [dataset, setDataset] = useState("torus_grid");
  const [iterations, setIterations] = useState(100);
  const [autoPan, setAutoPan] = useState(true);
  const [seed, setSeed] = useState(42);
  const [restartNonce, setRestartNonce] = useState(0);
  const [scene, setScene] = useState({ nodes: [], links: [] });
  const [offset, setOffset] = useState([0, 0]);
  const [status, setStatus] = useState("initializing...");
  const [metrics, setMetrics] = useState(null);
  const [elapsedMs, setElapsedMs] = useState(null);
  const [isRunning, setIsRunning] = useState(false);
  const [isFinished, setIsFinished] = useState(false);

  const datasets = useMemo(() => getDatasetOptions({ maxNodes: 500 }), []);

  const syncFrame = useCallback((ctx, loaded, targetLayout, segCount = null) => {
    const raw = targetLayout.coordsView();
    const nodes = loaded.nodes.map((node, i) => {
      const [wx, wy] = wrapTorusPoint(raw[2 * i], raw[2 * i + 1]);
      return { ...node, tx: wx, ty: wy };
    });
    setScene({ nodes, links: loaded.links });
    const segSuffix = segCount !== null ? ` | ${segCount} wrapped segments` : "";
    setStatus(
      `Torus 2D SGD: ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})${segSuffix}`,
    );
  }, []);

  const finishLayout = useCallback(
    (finalCtx, st) => {
      setIsRunning(false);
      setIsFinished(true);
      setElapsedMs(performance.now() - st.t0);
      let metricLayout = st.manifold;
      let panned = null;
      if (autoPan) {
        panned = st.manifold.torusAutoPan(st.graph);
        const segs = torusLayoutEdgeSegments(st.graph, panned);
        syncFrame(finalCtx, st.loaded, panned, segs.length / 4);
        metricLayout = panned;
      }
      const computed = computePublishedMetrics(st.graph, metricLayout, {
        isManifold: true,
        manifoldKind: ManifoldKind.Torus2d,
        seed,
      });
      panned?.free();
      setMetrics(computed);
    },
    [autoPan, seed, syncFrame],
  );

  const launchLoop = useCallback(
    async (st, ac) => {
      setIsRunning(true);
      try {
        const finalCtx = await runProgressive(
          st.solver,
          st.manifold,
          (ctx) => {
            if (!ac.signal.aborted) syncFrame(ctx, st.loaded, st.manifold);
          },
          { frameBudgetMs: 10, signal: ac.signal },
        );
        if (!ac.signal.aborted) {
          finishLayout(finalCtx, st);
        }
      } catch (err) {
        if (err?.name !== "AbortError") {
          setIsRunning(false);
          setStatus(`Error: ${err.message}`);
        }
      }
    },
    [finishLayout, syncFrame],
  );

  useEffect(() => {
    const ac = new AbortController();
    stateRef.current.ac = ac;
    setMetrics(null);
    setElapsedMs(null);
    setIsFinished(false);
    setIsRunning(false);
    setOffset([0, 0]);
    setStatus("initializing...");

    (async () => {
      try {
        const loaded = await loadGraph(dataset, { seed });
        if (ac.signal.aborted) {
          loaded.graph.free();
          return;
        }
        // Scale target shortest-path distances to fit the unit flat torus diameter sqrt(2)/2.
        const n = loaded.numNodes;
        const bfs = allPairsBfs(loaded.graph);
        let maxDist = 0;
        for (let i = 0; i < bfs.length; i++) {
          if (Number.isFinite(bfs[i]) && bfs[i] > maxDist) maxDist = bfs[i];
        }
        const scale = maxDist > 0 ? Math.SQRT1_2 / maxDist : 0.1;
        const pairCount = (n * (n - 1)) / 2;
        const src = new Uint32Array(pairCount);
        const tgt = new Uint32Array(pairCount);
        const dij = new Float32Array(pairCount);
        const wij = new Float32Array(pairCount);
        let p = 0;
        for (let i = 0; i < n; i++) {
          const row = i * n;
          for (let j = i + 1; j < n; j++) {
            const rawD = bfs[row + j];
            if (!Number.isFinite(rawD) || rawD <= 0) continue;
            const d = rawD * scale;
            src[p] = i;
            tgt[p] = j;
            dij[p] = d;
            wij[p] = 1.0 / Math.max(d, 1e-4) ** 2;
            p++;
          }
        }
        const manifold = ManifoldLayout2d.init(ManifoldKind.Torus2d, n, { seed });
        const solver = SgdSolver.fromPairs(
          n,
          src.subarray(0, p),
          tgt.subarray(0, p),
          dij.subarray(0, p),
          {
            wij: wij.subarray(0, p),
            target: TargetKind.Manifold2d,
            iterations,
            kind: SgdScheduleKind.Linear,
            eps: 0.1,
            seed,
          },
        );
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
  }, [dataset, iterations, autoPan, seed, restartNonce, launchLoop]);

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
      const ctx = {
        iteration: st.solver.iteration,
        totalIterations: st.solver.totalIterations,
        status: nextStatus,
      };
      syncFrame(ctx, st.loaded, st.manifold);
      if (st.solver.isFinished) {
        finishLayout(ctx, st);
      }
    },
    restart: () => setRestartNonce((n) => n + 1),
  };

  const tiles = [-1, 0, 1];
  return (
    <div>
      <DemoHeader
        title="Flat 2D Torus Wrapping"
        targetTag="TargetKind.Manifold2d"
        hint="Click a node to recenter torus"
        citation={CITATIONS.torus2d.full}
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
          <label className="label is-small mb-1" htmlFor="torus-iters">
            Iterations ({iterations})
          </label>
          <input
            id="torus-iters"
            type="range"
            min="20"
            max="150"
            step="10"
            value={iterations}
            onChange={(e) => setIterations(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1">Options</label>
          <label className="checkbox is-size-7">
            <input
              type="checkbox"
              checked={autoPan}
              onChange={(e) => setAutoPan(e.target.checked)}
            />{" "}
            Auto-Pan on Finish
          </label>
        </div>
      </DemoControls>
      <div className="graph-canvas-wrap">
        <svg viewBox={`0 0 ${size} ${size}`}>
          <g>
            {scene.links.map((link) => {
              const s = scene.nodes[link.source];
              const t = scene.nodes[link.target];
              if (!s || !t) return null;
              const sx = (((s.tx - offset[0]) % 1) + 1) % 1;
              const sy = (((s.ty - offset[1]) % 1) + 1) % 1;
              const tx = (((t.tx - offset[0]) % 1) + 1) % 1;
              const ty = (((t.ty - offset[1]) % 1) + 1) % 1;
              const path = d3.path();
              for (const [[x1, y1], [x2, y2]] of torusSegments(sx, sy, tx, ty, size)) {
                path.moveTo(x1, y1);
                path.lineTo(x2, y2);
              }
              return (
                <path
                  key={`${link.source}:${link.target}`}
                  d={path.toString()}
                  fill="none"
                  stroke="#999"
                  strokeWidth="1.2"
                  opacity="0.55"
                />
              );
            })}
            {scene.nodes.map((node) => {
              const nx = (((node.tx - offset[0]) % 1) + 1) % 1;
              const ny = (((node.ty - offset[1]) % 1) + 1) % 1;
              return tiles.flatMap((i) =>
                tiles.map((j) => {
                  const px = (nx + i) * size;
                  const py = (ny + j) * size;
                  if (px < -20 || px > size + 20 || py < -20 || py > size + 20) {
                    return null;
                  }
                  return (
                    <circle
                      key={`${node.id}:${i}:${j}`}
                      className="is-clickable"
                      cx={px}
                      cy={py}
                      r="7"
                      fill={node.color}
                      stroke="#fff"
                      strokeWidth="1.4"
                      onClick={() => setOffset([node.tx - 0.5, node.ty - 0.5])}
                    >
                      <title>{node.name}</title>
                    </circle>
                  );
                }),
              );
            })}
          </g>
        </svg>
      </div>
    </div>
  );
}
