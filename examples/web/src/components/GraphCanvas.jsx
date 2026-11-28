import { useCallback, useEffect, useRef, useState } from "react";
import * as d3 from "d3";

export function drawGraphToCanvas(canvas, scene, zoomTransform = d3.zoomIdentity) {
  if (!canvas || !scene || !scene.coords || scene.numNodes === 0) {
    return null;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    return null;
  }

  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 800;
  const height = canvas.clientHeight || 560;
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  const {
    coords,
    numNodes,
    links = [],
    nodes = [],
    bundled,
    boxes,
    highlightEdges,
    worldNodeRadius = null,
    nodeRadius = 4.5,
    showLabels = false,
  } = scene;

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < numNodes; i++) {
    const x = coords[2 * i];
    const y = coords[2 * i + 1];
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  if (boxes && boxes.length > 0) {
    for (const b of boxes) {
      if (b.xMin < minX) minX = b.xMin;
      if (b.xMax > maxX) maxX = b.xMax;
      if (b.yMin < minY) minY = b.yMin;
      if (b.yMax > maxY) maxY = b.yMax;
    }
  }
  if (!Number.isFinite(minX)) {
    ctx.restore();
    return null;
  }

  const pad = 36;
  const spanX = Math.max(maxX - minX, 1e-4);
  const spanY = Math.max(maxY - minY, 1e-4);
  const baseScale = Math.min((width - 2 * pad) / spanX, (height - 2 * pad) / spanY);
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const toBaseX = (x) => width * 0.5 + (x - cx) * baseScale;
  const toBaseY = (y) => height * 0.5 + (y - cy) * baseScale;

  ctx.translate(zoomTransform.x, zoomTransform.y);
  ctx.scale(zoomTransform.k, zoomTransform.k);

  if (boxes && boxes.length > 0) {
    ctx.save();
    for (const b of boxes) {
      const bx = toBaseX(b.xMin);
      const by = toBaseY(b.yMin);
      const bw = (b.xMax - b.xMin) * baseScale;
      const bh = (b.yMax - b.yMin) * baseScale;
      ctx.fillStyle = "rgba(50, 115, 220, 0.04)";
      ctx.strokeStyle = "rgba(50, 115, 220, 0.45)";
      ctx.lineWidth = 1.2 / zoomTransform.k;
      ctx.fillRect(bx, by, bw, bh);
      ctx.strokeRect(bx, by, bw, bh);
    }
    ctx.restore();
  }

  ctx.strokeStyle = highlightEdges ? "rgba(150, 160, 175, 0.18)" : "rgba(120, 130, 145, 0.35)";
  ctx.lineWidth = (numNodes > 300 ? 0.6 : 1.1) / Math.sqrt(zoomTransform.k);

  if (bundled && bundled.offsets && bundled.points) {
    const { offsets, points } = bundled;
    const nEdges = Math.max(0, offsets.length - 1);
    for (let e = 0; e < nEdges; e++) {
      const start = offsets[e];
      const end = offsets[e + 1];
      if (end - start < 2) continue;
      ctx.beginPath();
      ctx.moveTo(toBaseX(points[2 * start]), toBaseY(points[2 * start + 1]));
      for (let p = start + 1; p < end; p++) {
        ctx.lineTo(toBaseX(points[2 * p]), toBaseY(points[2 * p + 1]));
      }
      ctx.stroke();
    }
  } else {
    ctx.beginPath();
    for (let i = 0; i < links.length; i++) {
      const { source, target } = links[i];
      ctx.moveTo(toBaseX(coords[2 * source]), toBaseY(coords[2 * source + 1]));
      ctx.lineTo(toBaseX(coords[2 * target]), toBaseY(coords[2 * target + 1]));
    }
    ctx.stroke();
  }

  if (highlightEdges && highlightEdges.length >= 2) {
    ctx.save();
    ctx.strokeStyle = "rgba(214, 51, 108, 0.78)";
    ctx.lineWidth = (numNodes > 300 ? 1.1 : 1.8) / Math.sqrt(zoomTransform.k);
    ctx.beginPath();
    for (let i = 0; i + 1 < highlightEdges.length; i += 2) {
      const u = highlightEdges[i];
      const v = highlightEdges[i + 1];
      ctx.moveTo(toBaseX(coords[2 * u]), toBaseY(coords[2 * u + 1]));
      ctx.lineTo(toBaseX(coords[2 * v]), toBaseY(coords[2 * v + 1]));
    }
    ctx.stroke();
    ctx.restore();
  }

  const r = worldNodeRadius
    ? Math.max(2, worldNodeRadius * baseScale)
    : (numNodes > 300 ? Math.min(nodeRadius, 2.6) : nodeRadius) / Math.sqrt(zoomTransform.k);

  for (let i = 0; i < numNodes; i++) {
    const sx = toBaseX(coords[2 * i]);
    const sy = toBaseY(coords[2 * i + 1]);
    if (!Number.isFinite(sx) || !Number.isFinite(sy)) continue;
    ctx.beginPath();
    ctx.arc(sx, sy, r, 0, Math.PI * 2);
    ctx.fillStyle = nodes[i]?.color ?? "#3273dc";
    ctx.fill();
    if (numNodes <= 200 || worldNodeRadius) {
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = (worldNodeRadius ? 1.2 : 1.0) / zoomTransform.k;
      ctx.stroke();
    }
    if (showLabels && nodes[i]?.name && numNodes <= 100) {
      ctx.fillStyle = "#222222";
      ctx.font = `${10 / zoomTransform.k}px sans-serif`;
      ctx.fillText(nodes[i].name, sx + r + 2 / zoomTransform.k, sy + 3 / zoomTransform.k);
    }
  }

  ctx.restore();
  return { width, height, baseScale, cx, cy, r };
}

export function GraphCanvas({ sceneRef, tick }) {
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const zoomRef = useRef(d3.zoomIdentity);
  const zoomBehaviorRef = useRef(null);
  const projRef = useRef(null);
  const [hoverInfo, setHoverInfo] = useState(null);
  const [zoomScale, setZoomScale] = useState(1);

  const redraw = useCallback(() => {
    projRef.current = drawGraphToCanvas(canvasRef.current, sceneRef.current, zoomRef.current);
  }, [sceneRef]);

  useEffect(() => {
    redraw();
  }, [tick, redraw]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const zoomBehavior = d3
      .zoom()
      .scaleExtent([0.2, 20])
      .on("zoom", (event) => {
        zoomRef.current = event.transform;
        setZoomScale(event.transform.k);
        redraw();
      });
    zoomBehaviorRef.current = zoomBehavior;
    d3.select(canvas).call(zoomBehavior);
    return () => {
      d3.select(canvas).on(".zoom", null);
    };
  }, [redraw]);

  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap || typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", redraw);
      return () => window.removeEventListener("resize", redraw);
    }
    const ro = new ResizeObserver(() => redraw());
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [redraw]);

  const handleResetView = () => {
    const canvas = canvasRef.current;
    if (!canvas || !zoomBehaviorRef.current) return;
    d3.select(canvas).call(zoomBehaviorRef.current.transform, d3.zoomIdentity);
  };

  const handleMouseMove = (event) => {
    const canvas = canvasRef.current;
    const scene = sceneRef.current;
    const proj = projRef.current;
    if (!canvas || !scene || !proj || !scene.coords) {
      setHoverInfo(null);
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const mx = event.clientX - rect.left;
    const my = event.clientY - rect.top;
    const t = zoomRef.current;
    const wx = (mx - t.x) / t.k;
    const wy = (my - t.y) / t.k;
    const { width, height, baseScale, cx, cy, r } = proj;
    const hitRadius = Math.max(8 / t.k, r + 3 / t.k);
    const hitSq = hitRadius * hitRadius;

    let bestIdx = -1;
    let bestDistSq = hitSq;
    const { coords, numNodes, nodes } = scene;
    for (let i = 0; i < numNodes; i++) {
      const bx = width * 0.5 + (coords[2 * i] - cx) * baseScale;
      const by = height * 0.5 + (coords[2 * i + 1] - cy) * baseScale;
      const dx = bx - wx;
      const dy = by - wy;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0) {
      const node = nodes[bestIdx];
      setHoverInfo({
        x: mx,
        y: my,
        name: node?.name ?? String(bestIdx),
        group: node?.group ?? 0,
        degree: node?.degree,
      });
    } else if (hoverInfo !== null) {
      setHoverInfo(null);
    }
  };

  return (
    <div ref={wrapRef} className="graph-canvas-wrap">
      <canvas
        ref={canvasRef}
        data-testid="graph-canvas"
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverInfo(null)}
      />
      <div className="canvas-overlay-controls">
        {zoomScale !== 1 && (
          <span className="tag is-light is-small">{zoomScale.toFixed(1)}x</span>
        )}
        <button
          type="button"
          className="button is-small is-light"
          onClick={handleResetView}
        >
          Reset View
        </button>
      </div>
      {hoverInfo && (
        <div
          className="canvas-tooltip"
          style={{
            left: Math.min(hoverInfo.x + 12, (wrapRef.current?.clientWidth || 800) - 180),
            top: Math.max(hoverInfo.y - 34, 8),
          }}
        >
          <strong>{hoverInfo.name}</strong>
          <span>
            Group {hoverInfo.group}
            {typeof hoverInfo.degree === "number" ? ` | deg ${hoverInfo.degree}` : ""}
          </span>
        </div>
      )}
    </div>
  );
}
