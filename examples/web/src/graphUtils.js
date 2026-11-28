import * as d3 from "d3";
import {
  CsrGraph,
  LeidenObjective,
  ManifoldKind,
  MetricTarget,
  evaluateMetrics,
  generateHyperbolicTree,
  generateSbmGraph,
  generateSphericalIcosphere,
  generateTorusGrid,
  hyperbolicCrossingNumber,
  leidenCommunities,
  sphericalCrossingNumber,
  torusCrossingNumber,
} from "egraph";

const palette = d3.scaleOrdinal(d3.schemeTableau10);

const DATASET_IMPORTERS = {
  karate_club: () => import("../dataset/karate_club.json"),
  florentine_families: () => import("../dataset/florentine_families.json"),
  davis_southern_women: () => import("../dataset/davis_southern_women.json"),
  hoffman_singleton: () => import("../dataset/hoffman_singleton.json"),
  tutte: () => import("../dataset/tutte.json"),
  dodecahedral: () => import("../dataset/dodecahedral.json"),
  petersen: () => import("../dataset/petersen.json"),
  les_miserables: () => import("../dataset/les_miserables.json"),
  qh882: () => import("../dataset/qh882.json"),
  dwt_1005: () => import("../dataset/dwt_1005.json"),
  "1138_bus": () => import("../dataset/1138_bus.json"),
  dwt_2680: () => import("../dataset/dwt_2680.json"),
  poli: () => import("../dataset/poli.json"),
  "3elt": () => import("../dataset/3elt.json"),
  USpowerGrid: () => import("../dataset/USpowerGrid.json"),
};

export const DATASET_CATALOG = [
  { id: "miserables", label: "Les Miserables (77 nodes, groups)", category: "small", numNodes: 77 },
  { id: "karate_club", label: "Zachary Karate Club (34 nodes)", category: "small", numNodes: 34 },
  { id: "florentine_families", label: "Florentine Families (15 nodes)", category: "small", numNodes: 15 },
  { id: "davis_southern_women", label: "Davis Southern Women (32 nodes)", category: "small", numNodes: 32 },
  { id: "hoffman_singleton", label: "Hoffman-Singleton (50 nodes)", category: "small", numNodes: 50 },
  { id: "tutte", label: "Tutte Graph (46 nodes)", category: "small", numNodes: 46 },
  { id: "dodecahedral", label: "Dodecahedral (20 nodes)", category: "small", numNodes: 20 },
  { id: "petersen", label: "Petersen Graph (10 nodes)", category: "small", numNodes: 10 },
  { id: "les_miserables", label: "Les Miserables (benchmark, 77 nodes)", category: "small", numNodes: 77 },
  { id: "dependencies", label: "Module Dependencies (351 nodes)", category: "medium", numNodes: 351 },
  { id: "qh882", label: "qh882 (882 nodes)", category: "medium", numNodes: 882 },
  { id: "dwt_1005", label: "dwt_1005 (1,005 nodes)", category: "medium", numNodes: 1005 },
  { id: "1138_bus", label: "1138_bus (1,138 nodes)", category: "medium", numNodes: 1138 },
  { id: "dwt_2680", label: "dwt_2680 (2,680 nodes)", category: "large", numNodes: 2680 },
  { id: "poli", label: "poli (3,915 nodes)", category: "large", numNodes: 3915 },
  { id: "3elt", label: "3elt (4,720 nodes)", category: "large", numNodes: 4720 },
  { id: "USpowerGrid", label: "USpowerGrid (4,941 nodes)", category: "large", numNodes: 4941 },
  { id: "sbm_communities", label: "SBM 4-Block (96 nodes)", category: "synthetic", numNodes: 96 },
  { id: "hyperbolic_tree", label: "Hyperbolic Tree (3, 4) (121 nodes)", category: "synthetic", numNodes: 121 },
  { id: "spherical_icosphere", label: "Spherical Icosphere (sub=2, 162 nodes)", category: "synthetic", numNodes: 162 },
  { id: "torus_grid", label: "Torus Grid (12x12, 144 nodes)", category: "synthetic", numNodes: 144 },
];

export function getDatasetOptions({ maxNodes = Infinity, includeSynthetic = true } = {}) {
  return DATASET_CATALOG.filter(
    (item) => item.numNodes <= maxNodes && (includeSynthetic || item.category !== "synthetic"),
  );
}

function extractCanonicalEdges(graph) {
  const numNodes = graph.numNodes();
  const indptr = graph.indptr();
  const indices = graph.indices();
  const edgePairs = [];
  const links = [];
  for (let u = 0; u < numNodes; u++) {
    for (let k = indptr[u]; k < indptr[u + 1]; k++) {
      const v = indices[k];
      if (u < v) {
        edgePairs.push(u, v);
        links.push({ source: u, target: v, value: 1, strokeWidth: 0.9 });
      }
    }
  }
  return { edges: new Uint32Array(edgePairs), links };
}

function assignCommunities(graph, existingGroups, { colorByLeiden = true, seed = 42 } = {}) {
  const numNodes = graph.numNodes();
  if (existingGroups && existingGroups.length === numNodes) {
    const distinct = new Set(existingGroups);
    return {
      labels: Uint32Array.from(existingGroups),
      numCommunities: distinct.size,
      modularity: null,
    };
  }
  if (!colorByLeiden || numNodes === 0) {
    const labels = new Uint32Array(numNodes);
    for (let i = 0; i < numNodes; i++) labels[i] = i % 10;
    return { labels, numCommunities: Math.min(numNodes, 10), modularity: null };
  }
  const leiden = leidenCommunities(graph, {
    objective: LeidenObjective.Modularity,
    seed,
  });
  try {
    const labels = leiden.labels();
    return {
      labels,
      numCommunities: leiden.numCommunities,
      modularity: leiden.modularity,
    };
  } finally {
    leiden.free();
  }
}

async function loadFetchGraph(url, { colorByLeiden = true, seed = 42 } = {}) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch dataset ${url}: ${response.status}`);
  }
  const data = await response.json();
  const idToIndex = new Map();
  const rawNames = [];
  const rawGroups = [];
  let hasAllGroups = true;

  data.nodes.forEach((node, i) => {
    idToIndex.set(node.id, i);
    rawNames.push(node.name ?? String(node.id));
    if (typeof node.group === "number") {
      rawGroups.push(node.group);
    } else {
      hasAllGroups = false;
    }
  });

  const rawEdgePairs = [];
  const rawWeights = new Map();
  for (const link of data.links) {
    const u = idToIndex.get(link.source);
    const v = idToIndex.get(link.target);
    if (u !== undefined && v !== undefined && u !== v) {
      rawEdgePairs.push(u, v);
      const key = u < v ? `${u}:${v}` : `${v}:${u}`;
      rawWeights.set(key, link.value ?? 1);
    }
  }

  const raw = CsrGraph.fromEdgeList(
    data.nodes.length,
    new Uint32Array(rawEdgePairs),
    null,
    { directed: false, sanitize: true },
  );
  const lcc = raw.largestConnectedComponent();
  const origIds = lcc.originalNodeIds();
  const graph = lcc.graph();
  lcc.free();
  raw.free();

  const { edges, links } = extractCanonicalEdges(graph);
  for (const link of links) {
    const uOrig = origIds[link.source];
    const vOrig = origIds[link.target];
    const key = uOrig < vOrig ? `${uOrig}:${vOrig}` : `${vOrig}:${uOrig}`;
    const val = rawWeights.get(key) ?? 1;
    link.value = val;
    link.strokeWidth = Math.max(0.7, Math.sqrt(val) * 0.7);
  }

  const mappedGroups = hasAllGroups ? Array.from(origIds, (idx) => rawGroups[idx]) : null;
  const { labels, numCommunities, modularity } = assignCommunities(graph, mappedGroups, {
    colorByLeiden,
    seed,
  });

  const numNodes = graph.numNodes();
  const nodes = Array.from({ length: numNodes }, (_, i) => {
    const origIdx = origIds[i];
    const group = labels[i];
    return {
      index: i,
      id: origIdx,
      name: rawNames[origIdx] ?? String(origIdx),
      group,
      color: palette(group),
      degree: graph.degree(i),
    };
  });

  return { graph, edges, nodes, links, numNodes, labels, numCommunities, modularity };
}

async function loadBundledJsonGraph(id, { colorByLeiden = true, seed = 42 } = {}) {
  const importer = DATASET_IMPORTERS[id];
  if (!importer) {
    throw new Error(`Unknown dataset: ${id}`);
  }
  const mod = await importer();
  const data = mod.default ?? mod;
  const idToIndex = new Map();
  const rawNames = [];
  data.nodes.forEach((node, i) => {
    idToIndex.set(node.id, i);
    rawNames.push(node.name ?? String(node.id));
  });

  const rawEdgePairs = [];
  for (const link of data.links) {
    const u = idToIndex.get(link.source);
    const v = idToIndex.get(link.target);
    if (u !== undefined && v !== undefined && u !== v) {
      rawEdgePairs.push(u, v);
    }
  }

  const raw = CsrGraph.fromEdgeList(
    data.nodes.length,
    new Uint32Array(rawEdgePairs),
    null,
    { directed: false, sanitize: true },
  );
  const lcc = raw.largestConnectedComponent();
  const origIds = lcc.originalNodeIds();
  const graph = lcc.graph();
  lcc.free();
  raw.free();

  const { edges, links } = extractCanonicalEdges(graph);
  const { labels, numCommunities, modularity } = assignCommunities(graph, null, {
    colorByLeiden,
    seed,
  });

  const numNodes = graph.numNodes();
  const nodes = Array.from({ length: numNodes }, (_, i) => {
    const group = labels[i];
    const origIdx = origIds[i];
    return {
      index: i,
      id: origIdx,
      name: rawNames[origIdx] ?? String(origIdx),
      group,
      color: palette(group),
      degree: graph.degree(i),
    };
  });

  return { graph, edges, nodes, links, numNodes, labels, numCommunities, modularity };
}

function buildSyntheticGraph(id, { colorByLeiden = true, seed = 42 } = {}) {
  let graph;
  let presetLabels = null;
  if (id === "sbm_communities") {
    const sbm = generateSbmGraph([24, 24, 24, 24], { pIntra: 0.28, pInter: 0.015, seed });
    graph = sbm.graph;
    presetLabels = sbm.labels;
  } else if (id === "hyperbolic_tree") {
    graph = generateHyperbolicTree(3, 4);
  } else if (id === "spherical_icosphere") {
    graph = generateSphericalIcosphere(2);
  } else if (id === "torus_grid") {
    graph = generateTorusGrid(12, 12, true);
  } else {
    throw new Error(`Unknown synthetic dataset: ${id}`);
  }

  const { edges, links } = extractCanonicalEdges(graph);
  const { labels, numCommunities, modularity } = assignCommunities(graph, presetLabels, {
    colorByLeiden,
    seed,
  });
  const numNodes = graph.numNodes();
  const nodes = Array.from({ length: numNodes }, (_, i) => {
    const group = labels[i];
    return {
      index: i,
      id: i,
      name: `v${i}`,
      group,
      color: palette(group),
      degree: graph.degree(i),
    };
  });
  return { graph, edges, nodes, links, numNodes, labels, numCommunities, modularity };
}

export async function loadGraph(datasetId, options = {}) {
  if (datasetId === "miserables") {
    return loadFetchGraph("/data/miserables.json", options);
  }
  if (datasetId === "dependencies") {
    return loadFetchGraph("/data/dependencies.json", options);
  }
  if (DATASET_IMPORTERS[datasetId]) {
    return loadBundledJsonGraph(datasetId, options);
  }
  return buildSyntheticGraph(datasetId, options);
}

export async function loadMiserablesGraph(options = {}) {
  return loadGraph("miserables", options);
}

export function computePublishedMetrics(
  graph,
  layout,
  { isManifold = false, manifoldKind = null, is3d = false, computeStress = true, seed = 42 } = {},
) {
  const numNodes = graph.numNodes();
  if (isManifold) {
    const report = evaluateMetrics(graph, layout, [MetricTarget.GeodesicDistortion], {
      numPivots: Math.min(16, numNodes),
      seed,
    });
    const geodesicDistortion = report.geodesicDistortion ?? null;
    report.free();

    let crossings = null;
    if (numNodes <= 500) {
      if (
        manifoldKind === ManifoldKind.HyperbolicPoincare ||
        manifoldKind === ManifoldKind.HyperbolicLorentz
      ) {
        crossings = hyperbolicCrossingNumber(graph, layout);
      } else if (manifoldKind === ManifoldKind.Spherical) {
        crossings = sphericalCrossingNumber(graph, layout);
      } else if (manifoldKind === ManifoldKind.Torus2d) {
        crossings = torusCrossingNumber(graph, layout);
      }
    }
    return { geodesicDistortion, crossings };
  }

  const targets = [
    MetricTarget.NeighborhoodPreservation1Hop,
    MetricTarget.NeighborhoodPreservation2Hop,
  ];
  if (computeStress && numNodes <= 1500) {
    targets.push(MetricTarget.ScaleNormalizedStress);
  }
  if (!is3d && numNodes <= 1200) {
    targets.push(MetricTarget.Crosslessness);
  }

  const report = evaluateMetrics(graph, layout, targets, { seed });
  try {
    return {
      np1: report.neighborhoodPreservation1Hop ?? null,
      np2: report.neighborhoodPreservation2Hop ?? null,
      sns: report.scaleNormalizedStress ?? null,
      crosslessness: report.crosslessness ?? null,
    };
  } finally {
    report.free();
  }
}

export function formatNumber(val, digits = 4) {
  return typeof val === "number" && Number.isFinite(val) ? val.toFixed(digits) : "n/a";
}
