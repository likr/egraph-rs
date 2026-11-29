import { useRef, useState } from "react";
import { Link } from "react-router-dom";
import { CITATIONS } from "../citations";

export const DEMO_CATEGORIES = [
  {
    id: "neighborhood",
    name: "Neighborhood Preservation",
    description:
      "Neighbor-embedding and bounded-repulsion solvers preserving local graph neighborhoods at scale.",
    demos: [
      {
        to: "/tsnet",
        title: "tsNET",
        summary:
          "Three-stage KL-divergence layout from partial-BFS k-NN with FIt-SNE, L-tsNET, Barnes–Hut, and Exact backends.",
        citation: CITATIONS.tsnet.short,
        tags: ["Layout2d", "TsNetBackend"],
      },
      {
        to: "/t-fdp",
        title: "t-FDP",
        summary:
          "Bounded Student-t force-directed placement with interpolation-based FFT repulsion.",
        citation: CITATIONS.tFdp.short,
        tags: ["Layout2d", "FieldRepulsionBackend"],
      },
      {
        to: "/ib-umap",
        title: "ibUMAP",
        summary:
          "Interpolation-based Graph UMAP from partial-BFS k-NN with optional inverse-degree hub damping.",
        citation: CITATIONS.ibUmap.short,
        tags: ["Layout2d", "FieldRepulsionBackend"],
      },
      {
        to: "/gumap",
        title: "GUMAP",
        summary:
          "Fast graph UMAP optimization via partial-BFS k-NN and fuzzy simplicial set weights.",
        citation: CITATIONS.gumap.short,
        tags: ["Layout2d", "partialBfsKnn"],
      },
      {
        to: "/snap-t-fdp",
        title: "SNAP-tFDP",
        summary:
          "Compact-memory sparse negative-sampling t-FDP with degree-weighted bounded attraction.",
        citation: CITATIONS.snapTFdp.short,
        tags: ["Layout2d", "SnapTFdpSolver"],
      },
    ],
  },
  {
    id: "stress-force",
    name: "Stress & Force-Directed",
    description:
      "Distance-preserving stress minimization and continuous force-directed layout algorithms.",
    demos: [
      {
        to: "/sgd-full",
        title: "Full-Stress SGD",
        summary:
          "All-pairs stochastic gradient descent minimizing pairwise graph-distance stress.",
        citation: CITATIONS.sgdFull.short,
        tags: ["Layout2d", "SgdSolver.full"],
      },
      {
        to: "/sgd-random-pair",
        title: "Random-Pair Stress SGD",
        summary:
          "Sparse shortest-path stress SGD combining 1-hop edges with uniformly sampled random node pairs.",
        citation: CITATIONS.sgdRandomPair.short,
        tags: ["Layout2d", "SgdSolver.randomPair"],
      },
      {
        to: "/sgd-ortmann",
        title: "Ortmann Sparse-Stress SGD",
        summary:
          "Pivot-weighted sparse stress SGD scaling to larger graphs with configurable pivot selection.",
        citation: CITATIONS.sgdOrtmann.short,
        tags: ["Layout2d", "OrtmannPivotStrategy"],
      },
      {
        to: "/sgd-omega",
        title: "Omega Resistance-Distance SGD",
        summary:
          "Resistance-distance stress optimization over 1-hop edges and randomly sampled node pairs.",
        citation: CITATIONS.sgdOmega.short,
        tags: ["Layout2d", "SgdSolver.omega"],
      },
      {
        to: "/stress-majorization",
        title: "Stress Majorization",
        summary:
          "Monotonically decreasing stress optimization with Euclidean PCG and geodesic gradient backends.",
        citation: CITATIONS.stressMajorization.short,
        tags: ["Layout2d", "StressMajorizationBackend"],
      },
      {
        to: "/kamada-kawai",
        title: "Kamada–Kawai",
        summary:
          "All-pairs shortest-path spring layout solved via iterative Newton–Raphson relaxation.",
        citation: CITATIONS.kamadaKawai.short,
        tags: ["Layout2d", "APSP"],
      },
      {
        to: "/force-atlas2",
        title: "ForceAtlas2",
        summary:
          "Continuous force-directed placement with Barnes–Hut quadtree, LinLog, and gravity modes.",
        citation: CITATIONS.forceAtlas2.short,
        tags: ["Layout2d", "ForceBackend"],
      },
    ],
  },
  {
    id: "initializers",
    name: "MDS & Spectral Initializers",
    description:
      "One-shot algebraic and spectral layout generators for fast global positioning.",
    demos: [
      {
        to: "/classical-mds",
        title: "Classical MDS",
        summary:
          "Double-centered all-pairs shortest-path eigendecomposition for exact global distance layout.",
        citation: CITATIONS.classicalMds.short,
        tags: ["Layout2d", "ClassicalMds"],
      },
      {
        to: "/pivot-mds",
        title: "PivotMDS",
        summary:
          "Linear-time landmark multidimensional scaling using MaxMin shortest-path pivots.",
        citation: CITATIONS.pivotMds.short,
        tags: ["Layout2d", "PivotMds"],
      },
      {
        to: "/hde",
        title: "High-Dimensional Embedding (HDE)",
        summary:
          "Pivot-axis high-dimensional embedding projected to 2D via principal component analysis.",
        citation: CITATIONS.hde.short,
        tags: ["Layout2d", "Hde"],
      },
      {
        to: "/rd-mds",
        title: "Resistance-Distance MDS (RDMDS)",
        summary:
          "Effective-resistance multidimensional scaling emphasizing multi-path connectivity.",
        citation: CITATIONS.rdMds.short,
        tags: ["Layout2d", "RdMds"],
      },
      {
        to: "/koren-spectral",
        title: "Koren Spectral Layout",
        summary:
          "Degree-normalized graph Laplacian eigenvectors computed via power iteration.",
        citation: CITATIONS.korenSpectral.short,
        tags: ["Layout2d", "KorenSpectral"],
      },
    ],
  },
  {
    id: "postprocessing",
    name: "Post-Processing & Community",
    description:
      "Node overlap removal, edge bundling, community box packing, and hairball backbone extraction.",
    demos: [
      {
        to: "/prism-overlap-removal",
        title: "PRISM Overlap Removal",
        summary:
          "Delaunay proximity-graph stress optimization eliminating node overlaps with low distortion.",
        citation: CITATIONS.prism.short,
        tags: ["Layout2d", "PrismOverlapRemoval"],
      },
      {
        to: "/forbid-overlap-removal",
        title: "FORBID Overlap Removal",
        summary:
          "Fast SGD overlap removal with SparseForbid, Forbid, and ForbidPrime variants.",
        citation: CITATIONS.forbid.short,
        tags: ["Layout2d", "ForbidVariant"],
      },
      {
        to: "/gtree-overlap-removal",
        title: "GTree Overlap Removal",
        summary:
          "Minimum spanning tree growth on Delaunay proximity graphs for overlap elimination.",
        citation: CITATIONS.gtree.short,
        tags: ["Layout2d", "GTreeOverlapRemoval"],
      },
      {
        to: "/edge-bundling",
        title: "Force-Directed Edge Bundling",
        summary:
          "Subdivided EdgePolylines bundled smoothly across compatible edge pairs via FDEB.",
        citation: CITATIONS.edgeBundling.short,
        tags: ["EdgePolylines", "FdebSolver"],
      },
      {
        to: "/group-in-a-box",
        title: "Group-in-a-Box (GIB)",
        summary:
          "Leiden community partitioning packed into squarified treemap or force-directed boxes.",
        citation: CITATIONS.groupInABox.short,
        tags: ["Layout2d", "GroupInABoxSolver"],
      },
      {
        to: "/simmelian-backbone",
        title: "Quadrilateral Simmelian Backbone",
        summary:
          "Sparse structural backbone extraction and untangled stress layout for dense hairballs.",
        citation: CITATIONS.simmelianBackbone.short,
        tags: ["Layout2d", "BackboneSolver"],
      },
    ],
  },
  {
    id: "layout-3d",
    name: "3D Layouts",
    description:
      "Interactive 3D orbit demos powered by Layout3d and ArenaOctree3d spatial acceleration.",
    demos: [
      {
        to: "/force-atlas2-3d",
        title: "ForceAtlas2 (3D)",
        summary:
          "3D continuous force-directed layout accelerated by ArenaOctree3d Barnes–Hut repulsion.",
        citation: CITATIONS.forceAtlas2.short,
        tags: ["Layout3d", "ArenaOctree3d"],
      },
      {
        to: "/t-fdp-3d",
        title: "t-FDP (3D)",
        summary:
          "Bounded Student-t force-directed layout in 3D with Barnes–Hut octree repulsion.",
        citation: CITATIONS.tFdp.short,
        tags: ["Layout3d", "TFdpSolver"],
      },
      {
        to: "/tsnet-3d",
        title: "tsNET (3D)",
        summary:
          "Three-stage neighbor-preserving KL-divergence optimization in 3D Euclidean space.",
        citation: CITATIONS.tsnet.short,
        tags: ["Layout3d", "TsNetSolver"],
      },
      {
        to: "/snap-t-fdp-3d",
        title: "SNAP-tFDP (3D)",
        summary:
          "Sparse negative-sampling t-FDP directly optimizing 3D coordinates.",
        citation: CITATIONS.snapTFdp.short,
        tags: ["Layout3d", "SnapTFdpSolver"],
      },
      {
        to: "/sgd-ortmann-3d",
        title: "Ortmann Sparse-Stress SGD (3D)",
        summary:
          "Pivot-weighted sparse stress SGD embedding graphs directly into 3D space.",
        citation: CITATIONS.sgdOrtmann.short,
        tags: ["Layout3d", "SgdSolver"],
      },
      {
        to: "/pivot-mds-3d",
        title: "PivotMDS (3D)",
        summary:
          "One-shot 3D landmark multidimensional scaling generator.",
        citation: CITATIONS.pivotMds.short,
        tags: ["Layout3d", "PivotMds"],
      },
      {
        to: "/rd-mds-3d",
        title: "Resistance-Distance MDS (3D)",
        summary:
          "One-shot 3D effective-resistance multidimensional scaling generator.",
        citation: CITATIONS.rdMds.short,
        tags: ["Layout3d", "RdMds"],
      },
    ],
  },
  {
    id: "manifolds",
    name: "Non-Euclidean Manifolds",
    description:
      "Riemannian exponential/logarithmic optimization and parallel transport on curved surfaces.",
    demos: [
      {
        to: "/hyperbolic-geometry",
        title: "Hyperbolic Poincaré Disk",
        summary:
          "Exponentially expanding tree and hierarchy embeddings with interactive Möbius recentering.",
        citation: CITATIONS.hyperbolicPoincare.short,
        tags: ["Manifold2d", "Poincare"],
      },
      {
        to: "/spherical-geometry",
        title: "Spherical S² Manifold",
        summary:
          "Great-circle geodesic SGD rendered with an interactive azimuthal globe projection.",
        citation: CITATIONS.sphericalS2.short,
        tags: ["Manifold2d", "Spherical"],
      },
      {
        to: "/torus-geometry",
        title: "Flat 2D Torus Wrapping",
        summary:
          "Periodic boundary layout with minimum-cut torus auto-panning and interactive origin shifting.",
        citation: CITATIONS.torus2d.short,
        tags: ["Manifold2d", "Torus2d"],
      },
    ],
  },
];

const TOTAL_DEMOS = DEMO_CATEGORIES.reduce((acc, cat) => acc + cat.demos.length, 0);

const TAB_SHORT_NAMES = {
  neighborhood: "Neighborhood",
  "stress-force": "Stress & Force",
  initializers: "MDS & Spectral",
  postprocessing: "Post-Processing",
  "layout-3d": "3D Layouts",
  manifolds: "Manifolds",
};

const TAB_ITEMS = [
  { id: "all", label: `All (${TOTAL_DEMOS})` },
  ...DEMO_CATEGORIES.map((cat) => ({
    id: cat.id,
    label: `${TAB_SHORT_NAMES[cat.id] ?? cat.name} (${cat.demos.length})`,
  })),
];

export function Home() {
  const [selectedTab, setSelectedTab] = useState("all");
  const tabRefs = useRef([]);

  const selectTabByIndex = (idx) => {
    const wrapped = (idx + TAB_ITEMS.length) % TAB_ITEMS.length;
    const nextId = TAB_ITEMS[wrapped].id;
    setSelectedTab(nextId);
    const btn = tabRefs.current[wrapped];
    if (btn) {
      btn.focus();
      btn.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  };

  const handleTabKeyDown = (e, idx) => {
    if (e.key === "ArrowRight") {
      e.preventDefault();
      selectTabByIndex(idx + 1);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      selectTabByIndex(idx - 1);
    } else if (e.key === "Home") {
      e.preventDefault();
      selectTabByIndex(0);
    } else if (e.key === "End") {
      e.preventDefault();
      selectTabByIndex(TAB_ITEMS.length - 1);
    }
  };

  const visibleCategories =
    selectedTab === "all"
      ? DEMO_CATEGORIES
      : DEMO_CATEGORIES.filter((cat) => cat.id === selectedTab);

  return (
    <div className="content">
      <div className="mb-4">
        <h1 className="title is-3 mb-2">egraph v6 WebAssembly Interactive Demos</h1>
        <p className="is-size-6 has-text-grey-dark mb-0">
          {TOTAL_DEMOS} single-feature browser demos powered by single-threaded Rust + WebAssembly,
          zero-copy <code>coordsView()</code> buffers, typed enum options, and cooperative{" "}
          <code>runProgressive()</code> execution.
        </p>
      </div>

      <div className="category-tabs-wrap mb-5">
        <div
          className="category-tablist"
          role="tablist"
          aria-label="Demo categories"
        >
          {TAB_ITEMS.map((tab, idx) => {
            const isSelected = selectedTab === tab.id;
            return (
              <button
                key={tab.id}
                ref={(el) => {
                  tabRefs.current[idx] = el;
                }}
                id={`tab-${tab.id}`}
                type="button"
                role="tab"
                aria-selected={isSelected}
                tabIndex={isSelected ? 0 : -1}
                className="category-tab"
                onClick={(e) => {
                  setSelectedTab(tab.id);
                  e.currentTarget.scrollIntoView({ block: "nearest", inline: "nearest" });
                }}
                onKeyDown={(e) => handleTabKeyDown(e, idx)}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      <div
        role="tabpanel"
        aria-labelledby={`tab-${selectedTab}`}
        className="demo-tabpanel"
      >
        {visibleCategories.map((cat) => (
          <section key={cat.id} className="mb-5">
            <h2 className="title is-5 mb-1">{cat.name}</h2>
            <p className="is-size-7 has-text-grey mb-3">{cat.description}</p>
            <div className="columns is-multiline">
              {cat.demos.map((demo) => (
                <div key={demo.to} className="column is-one-third-desktop is-half-tablet">
                  <article className="card demo-card">
                    <h3 className="demo-card-title title is-6 mb-2">
                      <Link to={demo.to} className="card-link">
                        {demo.title}
                      </Link>
                    </h3>
                    <p className="demo-card-summary is-size-7 has-text-grey-dark mb-2">
                      {demo.summary}
                    </p>
                    <p className="demo-card-citation is-size-7 has-text-grey mb-2">
                      {demo.citation}
                    </p>
                    <div className="tags mb-0">
                      {demo.tags.map((tag) => (
                        <span key={tag} className="tag is-info is-light is-small">
                          {tag}
                        </span>
                      ))}
                    </div>
                  </article>
                </div>
              ))}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
