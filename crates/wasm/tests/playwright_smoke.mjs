import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import http from "node:http";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "../../..");
const pkgDir = path.join(repoRoot, "crates/wasm/pkg");
const distDir = path.join(repoRoot, "examples/web/dist");

async function loadPlaywright() {
  try {
    return await import("playwright");
  } catch {
    const localFallback = path.join(repoRoot, "examples/web/node_modules/playwright/index.mjs");
    const rootFallback = path.join(repoRoot, "node_modules/playwright/index.mjs");
    const fallback = existsSync(localFallback) ? localFallback : rootFallback;
    return await import(pathToFileURL(fallback).href);
  }
}

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".svg": "image/svg+xml",
};

function startStaticServer() {
  const server = http.createServer(async (req, res) => {
    try {
      const reqUrl = new URL(req.url, "http://127.0.0.1");
      const pathname = decodeURIComponent(reqUrl.pathname);

      let filePath = null;
      if (pathname.startsWith("/pkg/")) {
        filePath = path.join(pkgDir, pathname.slice("/pkg/".length));
      } else {
        const candidate = path.join(distDir, pathname === "/" ? "index.html" : pathname.slice(1));
        if (existsSync(candidate) && !candidate.endsWith(path.sep)) {
          filePath = candidate;
        } else {
          // SPA fallback for Vite client-side routes
          filePath = path.join(distDir, "index.html");
        }
      }

      const data = await readFile(filePath);
      const ext = path.extname(filePath);
      res.writeHead(200, { "Content-Type": MIME_TYPES[ext] ?? "application/octet-stream" });
      res.end(data);
    } catch (err) {
      res.writeHead(404);
      res.end(`Not found: ${err.message}`);
    }
  });

  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, baseUrl: `http://127.0.0.1:${addr.port}` });
    });
  });
}

async function launchBrowser(chromium) {
  const chromePath = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  try {
    return await chromium.launch({ headless: true });
  } catch (err) {
    if (process.platform === "darwin" && existsSync(chromePath)) {
      return await chromium.launch({
        headless: true,
        executablePath: chromePath,
      });
    }
    throw err;
  }
}

const { chromium } = await loadPlaywright();
const { server, baseUrl } = await startStaticServer();
const browser = await launchBrowser(chromium);

try {
  const page = await browser.newPage();
  const pageErrors = [];
  const consoleErrors = [];
  page.on("pageerror", (err) => pageErrors.push(err.message));
  page.on("console", (msg) => {
    if (msg.type() === "error") {
      consoleErrors.push(msg.text());
    }
  });

  // 1 & 2. Load crates/wasm/pkg/index.js directly in Chromium, verify memory.grow detach resilience,
  // and measure N=5,000 runProgressive per-frame work times against <= 10 ms/frame budget.
  await page.goto(`${baseUrl}/`, { waitUntil: "domcontentloaded" });

  const browserBench = await page.evaluate(async (pkgUrl) => {
    const eg = await import(pkgUrl);
    await eg.default();

    // Test 1: Layout2d, Layout3d, LayoutNd, ManifoldLayout2d & EdgePolylines views across memory.grow
    const l2 = eg.Layout2d.fromCoords(new Float32Array([1.5, -2.5, 3.25, 4.75]));
    const l3 = eg.Layout3d.fromCoords(new Float32Array([1, 2, 3, 4, 5, 6]));
    const lnd = eg.LayoutNd.fromCoords(2, 3, new Float32Array([1, 2, 3, 4, 5, 6]));
    const lm = eg.ManifoldLayout2d.fromCoords(eg.ManifoldKind.Torus2d, new Float32Array([0.1, 0.2, 0.3, 0.4]));
    const polyGraph = eg.Graph.fromEdgeList(2, new Uint32Array([0, 1]));
    const poly = eg.EdgePolylines.straightLineFromGraph(polyGraph, l3);
    const v2Before = l2.coordsView();
    const v3Before = l3.coordsView();
    const vndBefore = lnd.coordsView();
    const vmBefore = lm.coordsView();
    const poBefore = poly.edgeOffsetsView();
    const ppBefore = poly.pointsView();
    const bufBefore2 = v2Before.buffer;
    const bufBefore3 = v3Before.buffer;
    const bufBeforeNd = vndBefore.buffer;
    const bufBeforeM = vmBefore.buffer;
    const bufBeforePo = poBefore.buffer;
    const bufBeforePp = ppBefore.buffer;

    eg.wasmMemory().grow(2);

    const detached2Len = bufBefore2.byteLength;
    const detached3Len = bufBefore3.byteLength;
    const detachedNdLen = bufBeforeNd.byteLength;
    const detachedMLen = bufBeforeM.byteLength;
    const detachedPoLen = bufBeforePo.byteLength;
    const detachedPpLen = bufBeforePp.byteLength;
    const v2After = l2.coordsView();
    const v3After = l3.coordsView();
    const vndAfter = lnd.coordsView();
    const vmAfter = lm.coordsView();
    const poAfter = poly.edgeOffsetsView();
    const ppAfter = poly.pointsView();
    const l2Ok =
      detached2Len === 0 &&
      v2After.buffer.byteLength > 0 &&
      v2After[0] === 1.5 &&
      v2After[3] === 4.75;
    const l3Ok =
      detached3Len === 0 &&
      v3After.buffer.byteLength > 0 &&
      v3After[0] === 1 &&
      v3After[5] === 6;
    const lndOk =
      detachedNdLen === 0 &&
      vndAfter.buffer.byteLength > 0 &&
      vndAfter[0] === 1 &&
      vndAfter[5] === 6;
    const lmOk =
      detachedMLen === 0 &&
      vmAfter.buffer.byteLength > 0 &&
      Math.abs(vmAfter[0] - 0.1) < 1e-6 &&
      Math.abs(vmAfter[3] - 0.4) < 1e-6;
    const polyOk =
      detachedPoLen === 0 &&
      detachedPpLen === 0 &&
      poAfter.buffer.byteLength > 0 &&
      ppAfter.buffer.byteLength > 0 &&
      poAfter.length === 2 &&
      ppAfter.length === 6 &&
      ppAfter[5] === 6;

    poly.free();
    polyGraph.free();
    lm.free();
    l2.free();
    l3.free();
    lnd.free();

    // Test 2: N=5,000 (50x100 grid) runProgressive <= 10 ms/frame budget
    const rows = 50;
    const cols = 100;
    const n = rows * cols;
    const edges = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const u = r * cols + c;
        if (c + 1 < cols) edges.push(u, u + 1);
        if (r + 1 < rows) edges.push(u, u + cols);
      }
    }
    const graph = eg.Graph.fromEdgeList(n, new Uint32Array(edges), null, false, true);
    const warmLayout = eg.Layout2d.init(n, 42);
    const warmSolver = eg.SgdSolver.randomPair(graph, { pairsPerNode: 2, iterations: 24, seed: 42 });
    const totalStart = performance.now();
    await eg.runProgressive(warmSolver, warmLayout, () => {}, {
      frameBudgetMs: 6,
      maxStepsPerFrame: 8,
      stepsPerYield: 1,
    });
    const totalMs = performance.now() - totalStart;

    // Measure actual JS/WASM main-thread blocking duration per frame (excluding rAF vsync wait).
    const layout2 = eg.Layout2d.init(n, 42);
    const solver2 = eg.SgdSolver.randomPair(graph, { pairsPerNode: 2, iterations: 24, seed: 42 });
    const pureFrameTimes = [];
    let frameStart = 0;
    let activeFrame = false;
    const instrumentedSolver = {
      get isFinished() { return solver2.isFinished; },
      get iteration() { return solver2.iteration; },
      get totalIterations() { return solver2.totalIterations; },
      get status() { return solver2.status; },
      step(lay) {
        if (!activeFrame) {
          frameStart = performance.now();
          activeFrame = true;
        }
        return solver2.step(lay);
      },
    };
    const finalCtx = await eg.runProgressive(
      instrumentedSolver,
      layout2,
      () => {
        if (activeFrame) {
          pureFrameTimes.push(performance.now() - frameStart);
          activeFrame = false;
        }
      },
      { frameBudgetMs: 6, maxStepsPerFrame: 16, stepsPerYield: 1 },
    );

    const view = layout2.coordsView();
    const coordsFinite = layout2.isAllFinite() && view.length === n * 2;
    solver2.free();
    layout2.free();
    warmSolver.free();
    warmLayout.free();
    graph.free();

    const sorted = [...pureFrameTimes].sort((a, b) => a - b);
    const maxMs = sorted.length > 0 ? sorted[sorted.length - 1] : 0;
    const p95Ms = sorted.length > 0 ? sorted[Math.floor(0.95 * (sorted.length - 1))] : 0;
    const medianMs = sorted.length > 0 ? sorted[Math.floor(sorted.length / 2)] : 0;

    return {
      l2Ok,
      l3Ok,
      lndOk,
      lmOk,
      polyOk,
      n,
      totalMs,
      frames: pureFrameTimes.length,
      medianMs,
      p95Ms,
      maxMs,
      coordsFinite,
      finalStatus: finalCtx.status,
      completedStatus: eg.SolverStatus.Completed,
    };
  }, `${baseUrl}/pkg/index.js`);

  assert(browserBench.l2Ok, "Layout2d.coordsView() failed memory.grow detach recovery in Chromium");
  assert(browserBench.l3Ok, "Layout3d.coordsView() failed memory.grow detach recovery in Chromium");
  assert(browserBench.lndOk, "LayoutNd.coordsView() failed memory.grow detach recovery in Chromium");
  assert(browserBench.lmOk, "ManifoldLayout2d.coordsView() failed memory.grow detach recovery in Chromium");
  assert(browserBench.polyOk, "EdgePolylines views failed memory.grow detach recovery in Chromium");
  assert(browserBench.coordsFinite, "N=5,000 layout produced non-finite coordinates");
  assert.equal(browserBench.finalStatus, browserBench.completedStatus);
  assert(
    browserBench.maxMs <= 10.0,
    `Expected N=5,000 runProgressive frame time <= 10 ms, got max=${browserBench.maxMs.toFixed(2)} ms`,
  );

  // 3. Load built examples/web/dist/ SPA and verify all 33 single-feature demo routes render cleanly without errors
  const routeGroups = [
    {
      selector: "[data-testid='graph-canvas']",
      routes: [
        "/tsnet", "/t-fdp", "/ib-umap", "/gumap", "/snap-t-fdp",
        "/sgd-full", "/sgd-random-pair", "/sgd-ortmann", "/sgd-omega", "/stress-majorization", "/kamada-kawai", "/force-atlas2",
        "/classical-mds", "/pivot-mds", "/hde", "/rd-mds", "/koren-spectral",
        "/prism-overlap-removal", "/forbid-overlap-removal", "/gtree-overlap-removal",
        "/edge-bundling", "/group-in-a-box", "/simmelian-backbone",
      ],
    },
    {
      selector: "[data-testid='graph-canvas-3d']",
      routes: [
        "/force-atlas2-3d", "/t-fdp-3d", "/tsnet-3d", "/snap-t-fdp-3d",
        "/sgd-ortmann-3d", "/pivot-mds-3d", "/rd-mds-3d",
      ],
    },
    {
      selector: ".graph-canvas-wrap svg > g circle, .graph-canvas-wrap svg > g path",
      routes: ["/hyperbolic-geometry", "/spherical-geometry", "/torus-geometry"],
    },
  ];
  const countDrawnPixels = () =>
    page.evaluate(() => {
      const canvas = document.querySelector("[data-testid='graph-canvas']");
      const data = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
      let nonEmpty = 0;
      for (let i = 3; i < data.length; i += 4) if (data[i] > 0) nonEmpty++;
      return nonEmpty;
    });

  await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" });
  for (const href of ["/tsnet", "/sgd-full", "/pivot-mds", "/forbid-overlap-removal", "/group-in-a-box", "/force-atlas2-3d"]) {
    await page.waitForSelector(`a[href='${href}']`);
  }

  // Verify category tab filtering on Home
  await page.click("#tab-layout-3d");
  await page.waitForSelector("a[href='/force-atlas2-3d']");
  assert.equal(await page.locator("a[href='/tsnet']").count(), 0, "Expected 2D tsNET card hidden in 3D tab");
  await page.click("#tab-all");
  await page.waitForSelector("a[href='/tsnet']");

  // Verify legacy multi-feature route redirects
  for (const [legacyPath, expectedPath] of [
    ["/sgd", "/sgd-full"],
    ["/mds", "/pivot-mds"],
    ["/overlap-removal", "/prism-overlap-removal"],
    ["/community-layout", "/group-in-a-box"],
    ["/layout-3d", "/force-atlas2-3d"],
  ]) {
    await page.goto(`${baseUrl}${legacyPath}`, { waitUntil: "networkidle" });
    assert.equal(
      new URL(page.url()).pathname,
      expectedPath,
      `Expected legacy route ${legacyPath} to redirect to ${expectedPath}`,
    );
  }

  for (const { selector, routes } of routeGroups) {
    for (const route of routes) {
      await page.goto(`${baseUrl}${route}`, { waitUntil: "networkidle" });
      await page.waitForSelector(selector);
      await page.waitForTimeout(250);
      const statusText = await page.locator(".graph-status-bar").innerText();
      assert(!statusText.includes("Error:"), `Route ${route} reported status error: ${statusText}`);
      assert(!statusText.includes("NaN"), `Route ${route} reported NaN: ${statusText}`);
    }
  }

  // 4. Interactive controls smoke test on /tsnet: dataset switch + Pause/Step/Restart + metrics check
  await page.goto(`${baseUrl}/tsnet`, { waitUntil: "networkidle" });
  await page.waitForSelector("[data-testid='dataset-select']");
  await page.selectOption("[data-testid='dataset-select']", "karate_club");
  await page.waitForTimeout(150);
  const pauseBtn = page.locator("[data-testid='btn-pause']");
  if ((await pauseBtn.isVisible()) && (await pauseBtn.isEnabled())) {
    await pauseBtn.click();
    const stepBtn = page.locator("[data-testid='btn-step']");
    if (await stepBtn.isEnabled()) await stepBtn.click();
  }
  await page.locator("[data-testid='btn-restart']").click();
  await page.waitForSelector(".metrics-bar", { timeout: 25000 });
  const tsnetStatus = await page.locator(".graph-status-bar").innerText();
  const tsnetMetrics = await page.locator(".metrics-bar").innerText();
  assert(!tsnetStatus.includes("Error:") && !tsnetStatus.includes("NaN"), `Interactive /tsnet error: ${tsnetStatus}`);
  assert(!tsnetMetrics.includes("NaN") && tsnetMetrics.includes("NP2:"), `Invalid /tsnet metrics: ${tsnetMetrics}`);

  // Verify canvas actually painted non-transparent pixels after metric evaluation (guards against memory.grow view detachment)
  const tsnetDrawnPixels = await countDrawnPixels();
  assert(tsnetDrawnPixels > 200, `Expected painted pixels on /tsnet canvas after completion, got ${tsnetDrawnPixels}`);

  // 5. Interactive dataset switch smoke test on single-feature 3D page /pivot-mds-3d
  await page.goto(`${baseUrl}/pivot-mds-3d`, { waitUntil: "networkidle" });
  await page.waitForSelector("[data-testid='graph-canvas-3d']");
  await page.selectOption("[data-testid='dataset-select']", "karate_club");
  await page.waitForSelector(".metrics-bar", { timeout: 10000 });
  const layout3dStatus = await page.locator(".graph-status-bar").innerText();
  const layout3dMetrics = await page.locator(".metrics-bar").innerText();
  assert(!layout3dStatus.includes("Error:") && !layout3dStatus.includes("NaN"), `Interactive /pivot-mds-3d error: ${layout3dStatus}`);
  assert(!layout3dMetrics.includes("NaN") && layout3dMetrics.includes("NP2:"), `Invalid /pivot-mds-3d metrics: ${layout3dMetrics}`);

  // 6. Verify /sgd-full, /sgd-random-pair, /sgd-omega, /group-in-a-box, /kamada-kawai, and /t-fdp paint cleanly after metrics complete
  for (const checkRoute of ["/sgd-full", "/sgd-random-pair", "/sgd-omega", "/group-in-a-box", "/kamada-kawai", "/t-fdp"]) {
    await page.goto(`${baseUrl}${checkRoute}`, { waitUntil: "networkidle" });
    await page.waitForSelector(".metrics-bar", { timeout: 15000 });
    await page.waitForTimeout(150);
    const drawn = await countDrawnPixels();
    assert(drawn > 500, `Expected painted graph pixels on ${checkRoute} after completion, got ${drawn}`);
    if (checkRoute === "/kamada-kawai") {
      const kkText = await page.locator(".metrics-bar").innerText();
      const m = kkText.match(/Crosslessness:\s*([0-9.]+)/);
      assert(m && Number(m[1]) >= 0.7, `Expected converged Kamada-Kawai Crosslessness >= 0.70, got: ${kkText}`);
    }
  }

  // 7. Verify non-Euclidean manifold demos unfold with zero crossings on default meshes
  for (const manifoldRoute of ["/spherical-geometry", "/torus-geometry"]) {
    await page.goto(`${baseUrl}${manifoldRoute}`, { waitUntil: "networkidle" });
    await page.waitForSelector(".metrics-bar", { timeout: 15000 });
    const mText = (await page.locator(".metrics-bar").innerText()).replace(/\s+/g, " ");
    assert(
      mText.includes("Crossings: 0"),
      `Expected 0 crossings on ${manifoldRoute}, got: ${mText}`,
    );
  }

  // 8. Verify narrow mobile viewport (375x812) collapses nav into popover cleanly without horizontal overflow
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" });
  await page.waitForSelector(".menu-button");
  const mobileNav = await page.evaluate(() => ({
    overflowX: document.documentElement.scrollWidth > document.documentElement.clientWidth,
    navHeight: document.querySelector("header.site-header")?.getBoundingClientRect().height ?? 0,
    menuBtnVisible: getComputedStyle(document.querySelector(".menu-button")).display !== "none",
  }));
  assert(!mobileNav.overflowX, "Expected no horizontal overflow at 375px mobile width");
  assert(mobileNav.menuBtnVisible, "Expected Menu popover trigger visible at 375px mobile width");
  assert(mobileNav.navHeight > 0 && mobileNav.navHeight <= 72, `Expected compact single-row mobile header, got ${mobileNav.navHeight}px`);
  await page.click(".menu-button");
  await page.waitForTimeout(100);
  const popoverOpen = await page.evaluate(() =>
    document.querySelector("#site-menu")?.matches(":popover-open") ?? false,
  );
  assert(popoverOpen, "Expected #site-menu native popover to open when Menu button is clicked");

  assert.equal(pageErrors.length, 0, `Page errors in Chromium: ${pageErrors.join("; ")}`);
  assert.equal(consoleErrors.length, 0, `Console errors in Chromium: ${consoleErrors.join("; ")}`);

  console.log(
    `PLAYWRIGHT_SMOKE_OK: n=${browserBench.n}, frames=${browserBench.frames}, medianMs=${browserBench.medianMs.toFixed(3)}, p95Ms=${browserBench.p95Ms.toFixed(3)}, maxMs=${browserBench.maxMs.toFixed(3)}`,
  );
} finally {
  await browser.close();
  server.close();
}
