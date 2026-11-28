import { createRoot } from "react-dom/client";
import { BrowserRouter as Router, Link, Route, Routes } from "react-router-dom";
import {
  ExampleCommunityLayout,
  ExampleEdgeBundling,
  ExampleForceAtlas2,
  ExampleGuMap,
  ExampleHyperbolicGeometry,
  ExampleIbUmap,
  ExampleKamadaKawai,
  ExampleLayout3d,
  ExampleMds,
  ExamplePrismOverlapRemoval,
  ExampleSgd,
  ExampleSnapTFdp,
  ExampleSphericalGeometry,
  ExampleStressMajorization,
  ExampleTFdp,
  ExampleTorus,
  ExampleTsNet,
  Home,
} from "./pages";

createRoot(document.getElementById("content")).render(
  <Router>
    <div>
      <header>
        <nav className="navbar is-primary" aria-label="main navigation">
          <div className="container">
            <div className="navbar-brand">
              <Link to="/" className="navbar-item">
                <strong>egraph v6</strong>
              </Link>
            </div>
            <div className="navbar-menu is-active">
              <div className="navbar-start">
                <Link to="/" className="navbar-item">
                  Demos
                </Link>
                <Link to="/layout-3d" className="navbar-item">
                  3D
                </Link>
                <a
                  href="https://github.com/likr/egraph-rs/blob/master/docs/PAPER_MAPPING.md"
                  className="navbar-item"
                  target="_blank"
                  rel="noreferrer"
                >
                  Paper Mapping
                </a>
                <a
                  href="https://egraph-py-docs.netlify.app/"
                  className="navbar-item"
                  target="_blank"
                  rel="noreferrer"
                >
                  Python Docs
                </a>
                <a
                  href="https://github.com/likr/egraph-rs"
                  className="navbar-item"
                  target="_blank"
                  rel="noreferrer"
                >
                  GitHub
                </a>
              </div>
            </div>
          </div>
        </nav>
      </header>
      <section className="section pt-4 pb-5">
        <div className="container">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/tsnet" element={<ExampleTsNet />} />
            <Route path="/t-fdp" element={<ExampleTFdp />} />
            <Route path="/ib-umap" element={<ExampleIbUmap />} />
            <Route path="/gumap" element={<ExampleGuMap />} />
            <Route path="/snap-t-fdp" element={<ExampleSnapTFdp />} />
            <Route path="/force-atlas2" element={<ExampleForceAtlas2 />} />
            <Route path="/sgd" element={<ExampleSgd />} />
            <Route path="/kamada-kawai" element={<ExampleKamadaKawai />} />
            <Route path="/stress-majorization" element={<ExampleStressMajorization />} />
            <Route path="/mds" element={<ExampleMds />} />
            <Route path="/layout-3d" element={<ExampleLayout3d />} />
            <Route path="/edge-bundling" element={<ExampleEdgeBundling />} />
            <Route path="/prism-overlap-removal" element={<ExamplePrismOverlapRemoval />} />
            <Route path="/overlap-removal" element={<ExamplePrismOverlapRemoval />} />
            <Route path="/community-layout" element={<ExampleCommunityLayout />} />
            <Route path="/hyperbolic-geometry" element={<ExampleHyperbolicGeometry />} />
            <Route path="/spherical-geometry" element={<ExampleSphericalGeometry />} />
            <Route path="/torus-geometry" element={<ExampleTorus />} />
          </Routes>
        </div>
      </section>
    </div>
  </Router>,
);
