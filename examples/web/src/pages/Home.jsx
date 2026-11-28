import { Link } from "react-router-dom";

const DEMO_CATEGORIES = [
  {
    name: "Neighborhood & Spectral",
    description:
      "Neighbor-embedding and bounded-repulsion solvers preserving local graph neighborhoods at scale.",
    demos: [
      {
        to: "/tsnet",
        title: "tsNET (Partial-BFS k-NN)",
        summary:
          "Three-stage KL-divergence layout with FIt-SNE, L-tsNET, Barnes-Hut, and Exact backends.",
        citation: "Kruiger et al. (2017); Linderman et al. (2019); Meidiana et al. (2025)",
        tags: ["Layout2d", "TsNetBackend"],
      },
      {
        to: "/t-fdp",
        title: "t-FDP",
        summary:
          "Bounded Student-t force-directed placement with interpolation-based FFT repulsion.",
        citation: "Zhong et al. (2024), IEEE TVCG",
        tags: ["Layout2d", "FieldRepulsionBackend"],
      },
      {
        to: "/ib-umap",
        title: "ibUMAP",
        summary:
          "Interpolation-based Graph UMAP from partial-BFS k-NN with optional inverse-degree hub damping.",
        citation: "Chen et al. (2026), arXiv:2610.01445v1",
        tags: ["Layout2d", "FieldRepulsionBackend"],
      },
      {
        to: "/gumap",
        title: "GUMAP / SL-GUMAP",
        summary:
          "Fast graph UMAP optimization via partial-BFS k-NN and fuzzy simplicial set weights.",
        citation: "Meidiana & Hong (2025), arXiv:2509.19703",
        tags: ["Layout2d", "partialBfsKnn"],
      },
      {
        to: "/snap-t-fdp",
        title: "SNAP-tFDP",
        summary:
          "Compact-memory sparse negative-sampling t-FDP with degree-weighted bounded attraction.",
        citation: "Chen et al. (2026), arXiv:2608.01907v1",
        tags: ["Layout2d", "SnapTFdpSolver"],
      },
    ],
  },
  {
    name: "Force & Stress",
    description:
      "Classic and modern distance-preserving, force-directed, and spectral-embedding layouts.",
    demos: [
      {
        to: "/force-atlas2",
        title: "ForceAtlas2",
        summary:
          "Continuous force-directed placement with Barnes-Hut octree/quadtree, LinLog, and gravity modes.",
        citation: "Jacomy et al. (2014), PLOS ONE",
        tags: ["Layout2d", "ForceBackend"],
      },
      {
        to: "/sgd",
        title: "Stress & Resistance SGD",
        summary:
          "Full-stress SGD, Ortmann sparse-stress SGD, and Omega resistance-distance SGD.",
        citation: "Zheng et al. (2019); Ortmann et al. (2016); Onoue (2025)",
        tags: ["Layout2d", "SgdScheduleKind"],
      },
      {
        to: "/kamada-kawai",
        title: "Kamada-Kawai",
        summary:
          "All-pairs shortest-path spring layout solved via iterative Newton-Raphson relaxation.",
        citation: "Kamada & Kawai (1989)",
        tags: ["Layout2d", "APSP"],
      },
      {
        to: "/stress-majorization",
        title: "Stress Majorization",
        summary:
          "Monotonically decreasing stress optimization with Euclidean PCG and geodesic gradient backends.",
        citation: "Gansner, Koren, & North (2004)",
        tags: ["Layout2d", "StressMajorizationBackend"],
      },
      {
        to: "/mds",
        title: "MDS & Spectral Generators",
        summary:
          "One-shot algebraic initializers: ClassicalMDS, PivotMDS, HDE, RDMDS, and Koren Spectral.",
        citation: "Torgerson (1952); Harel & Koren (2002); Koren (2003); Brandes & Pich (2006); Onoue (2025)",
        tags: ["Layout2d", "LayoutGenerator"],
      },
    ],
  },
  {
    name: "3D & Post-Processing",
    description:
      "Interactive 3D layouts, edge bundling, node overlap removal, and community-structured views.",
    demos: [
      {
        to: "/layout-3d",
        title: "3D Graph Layout",
        summary:
          "Interactive 3D orbit canvas powered by Layout3d and ArenaOctree3d across 7 solvers and generators.",
        citation: "TargetKind.Layout3d + ArenaOctree3d",
        tags: ["Layout3d", "3D Orbit"],
      },
      {
        to: "/edge-bundling",
        title: "Force-Directed Edge Bundling",
        summary:
          "Subdivided EdgePolylines bundled smoothly across compatible edge pairs via FDEB.",
        citation: "Holten & Van Wijk (2009), CGF",
        tags: ["EdgePolylines", "FdebSolver"],
      },
      {
        to: "/prism-overlap-removal",
        title: "Node Overlap Removal",
        summary:
          "Proximity-preserving overlap removal with PRISM, FORBID, and GTree plus distortion metrics.",
        citation: "Gansner & Hu (2010); Nachmanson et al. (2016); Giovannangeli et al. (2023)",
        tags: ["LayoutTransform", "ForbidVariant"],
      },
      {
        to: "/community-layout",
        title: "Community & Backbone Layouts",
        summary:
          "Leiden community detection paired with Group-in-a-Box and Quadrilateral Simmelian Backbones.",
        citation: "Traag et al. (2019); Rodrigues et al. (2011); Nocaj et al. (2015)",
        tags: ["Leiden", "GIB", "Backbone"],
      },
    ],
  },
  {
    name: "Non-Euclidean Manifolds",
    description:
      "Riemannian exponential/logarithmic optimization and parallel transport on curved surfaces.",
    demos: [
      {
        to: "/hyperbolic-geometry",
        title: "Hyperbolic Poincare Disk",
        summary:
          "Exponentially expanding tree and hierarchy embeddings with interactive Mobius recentering.",
        citation: "Nickel & Kiela (2017)",
        tags: ["Manifold2d", "Poincare"],
      },
      {
        to: "/spherical-geometry",
        title: "Spherical S2 Manifold",
        summary:
          "Great-circle geodesic SGD rendered with an interactive azimuthal globe projection.",
        citation: "Riemannian S2 Geodesics",
        tags: ["Manifold2d", "Spherical"],
      },
      {
        to: "/torus-geometry",
        title: "Flat 2D Torus Wrapping",
        summary:
          "Periodic boundary layout with minimum-cut torus auto-panning and interactive origin shifting.",
        citation: "Chen et al. (2021), CHI",
        tags: ["Manifold2d", "Torus2d"],
      },
    ],
  },
];

export function Home() {
  return (
    <div className="content">
      <div className="mb-5">
        <h1 className="title is-3 mb-2">egraph v6 WebAssembly Interactive Demos</h1>
        <p className="subtitle is-6 has-text-grey-dark mb-0">
          Single-threaded Rust + WebAssembly graph layouts using zero-copy{" "}
          <code>Layout2d.coordsView()</code> / <code>Layout3d.coordsView()</code>, typed enum
          options, and cooperative <code>runProgressive()</code> scheduling.
        </p>
      </div>

      {DEMO_CATEGORIES.map((cat) => (
        <section key={cat.name} className="mb-5">
          <h2 className="title is-5 mb-1">{cat.name}</h2>
          <p className="is-size-7 has-text-grey mb-3">{cat.description}</p>
          <div className="columns is-multiline">
            {cat.demos.map((demo) => (
              <div key={demo.to} className="column is-one-third-desktop is-half-tablet">
                <div className="card demo-card">
                  <div className="card-content">
                    <p className="title is-6 mb-2">
                      <Link to={demo.to}>{demo.title}</Link>
                    </p>
                    <p className="is-size-7 has-text-grey-dark mb-2">{demo.summary}</p>
                    <p className="is-size-7 has-text-grey mb-2">{demo.citation}</p>
                    <div className="tags mb-0">
                      {demo.tags.map((tag) => (
                        <span key={tag} className="tag is-info is-light is-small">
                          {tag}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>
      ))}
    </div>
  );
}
