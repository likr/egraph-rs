import { useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  BrowserRouter as Router,
  Link,
  Navigate,
  Route,
  Routes,
  useLocation,
} from "react-router-dom";
import {
  ExampleClassicalMds,
  ExampleEdgeBundling,
  ExampleForbidOverlapRemoval,
  ExampleForceAtlas2,
  ExampleForceAtlas23d,
  ExampleGTreeOverlapRemoval,
  ExampleGroupInABox,
  ExampleGuMap,
  ExampleHde,
  ExampleHyperbolicGeometry,
  ExampleIbUmap,
  ExampleKamadaKawai,
  ExampleKorenSpectral,
  ExamplePivotMds,
  ExamplePivotMds3d,
  ExamplePrismOverlapRemoval,
  ExampleRdMds,
  ExampleRdMds3d,
  ExampleSgdFull,
  ExampleSgdOmega,
  ExampleSgdOrtmann,
  ExampleSgdOrtmann3d,
  ExampleSgdRandomPair,
  ExampleSimmelianBackbone,
  ExampleSnapTFdp,
  ExampleSnapTFdp3d,
  ExampleSphericalGeometry,
  ExampleStressMajorization,
  ExampleTFdp,
  ExampleTFdp3d,
  ExampleTorus,
  ExampleTsNet,
  ExampleTsNet3d,
  Home,
} from "./pages";

function SiteHeader() {
  const { pathname } = useLocation();
  const isHome = pathname === "/";
  const headerRef = useRef(null);
  const innerRef = useRef(null);
  const menuRef = useRef(null);
  const lastHeaderWidthRef = useRef(0);

  useEffect(() => {
    const header = headerRef.current;
    const inner = innerRef.current;
    const menu = menuRef.current;
    if (!header || !inner || !menu) return undefined;

    const supportsPopover = Object.hasOwn(HTMLElement.prototype, "popover");

    const syncLayout = (force = false) => {
      const headerWidth = header.getBoundingClientRect().width;
      const currentlyWide = header.classList.contains("is-wide");
      // Remeasure while inline on every notification, but while collapsed only when header grew.
      if (!force && !currentlyWide && headerWidth <= lastHeaderWidthRef.current) {
        return;
      }
      lastHeaderWidthRef.current = headerWidth;

      const wasOpen = supportsPopover
        ? menu.matches(":popover-open")
        : !currentlyWide && !menu.hidden;

      header.classList.add("is-measuring");
      header.classList.add("is-wide");
      if (supportsPopover) {
        menu.removeAttribute("popover");
      } else {
        menu.hidden = false;
      }

      const fits = inner.scrollWidth <= inner.clientWidth;

      if (fits) {
        header.classList.add("is-wide");
      } else {
        header.classList.remove("is-wide");
        if (supportsPopover) {
          menu.setAttribute("popover", "auto");
          if (wasOpen) {
            try {
              menu.showPopover();
            } catch {
              // Ignore if already open or disconnected.
            }
          }
        } else {
          menu.hidden = !wasOpen;
        }
      }

      requestAnimationFrame(() => {
        header.classList.remove("is-measuring");
      });
    };

    syncLayout(true);
    const observer = new ResizeObserver(() => syncLayout(false));
    observer.observe(header);
    observer.observe(menu);
    return () => observer.disconnect();
  }, []);

  // Close collapsed mobile popover after route navigation.
  useEffect(() => {
    const menu = menuRef.current;
    const header = headerRef.current;
    if (!menu || !header || header.classList.contains("is-wide")) return;
    if (Object.hasOwn(HTMLElement.prototype, "popover")) {
      if (menu.matches(":popover-open")) {
        try {
          menu.hidePopover();
        } catch {
          // Ignore if already closed.
        }
      }
    } else {
      menu.hidden = true;
    }
  }, [pathname]);

  const handleManualMenuClick = () => {
    const menu = menuRef.current;
    if (!menu || Object.hasOwn(HTMLElement.prototype, "popover")) return;
    menu.hidden = !menu.hidden;
  };

  return (
    <header ref={headerRef} className="site-header">
      <div ref={innerRef} className="container site-header-inner">
        <Link to="/" className="site-logo">
          <strong>egraph v6</strong>
        </Link>

        <nav className="site-nav" aria-label="Primary">
          <button
            className="menu-button"
            type="button"
            popoverTarget="site-menu"
            popoverTargetAction="toggle"
            aria-controls="site-menu"
            onClick={handleManualMenuClick}
          >
            <svg
              aria-hidden="true"
              width="18"
              height="18"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
            >
              <line x1="3" y1="6" x2="21" y2="6" />
              <line x1="3" y1="12" x2="21" y2="12" />
              <line x1="3" y1="18" x2="21" y2="18" />
            </svg>
            <span>Menu</span>
          </button>

          <ul ref={menuRef} id="site-menu" className="site-menu" popover="auto">
            <li>
              <Link
                to="/"
                className="site-nav-link"
                aria-current={isHome ? "page" : undefined}
              >
                All Demos
              </Link>
            </li>
            <li>
              <a
                href="https://github.com/likr/egraph-rs/blob/master/docs/PAPER_MAPPING.md"
                className="site-nav-link"
                target="_blank"
                rel="noreferrer"
              >
                Paper Mapping
              </a>
            </li>
            <li>
              <a
                href="https://egraph-py-docs.netlify.app/"
                className="site-nav-link"
                target="_blank"
                rel="noreferrer"
              >
                Python Docs
              </a>
            </li>
            <li>
              <a
                href="https://github.com/likr/egraph-rs"
                className="site-nav-link"
                target="_blank"
                rel="noreferrer"
              >
                GitHub
              </a>
            </li>
          </ul>
        </nav>
      </div>
    </header>
  );
}

function App() {
  return (
    <Router>
      <div>
        <SiteHeader />
        <main className="section pt-4 pb-5">
          <div className="container">
            <Routes>
              <Route path="/" element={<Home />} />

              {/* Neighborhood Preservation */}
              <Route path="/tsnet" element={<ExampleTsNet />} />
              <Route path="/t-fdp" element={<ExampleTFdp />} />
              <Route path="/ib-umap" element={<ExampleIbUmap />} />
              <Route path="/gumap" element={<ExampleGuMap />} />
              <Route path="/snap-t-fdp" element={<ExampleSnapTFdp />} />

              {/* Stress & Force-Directed */}
              <Route path="/sgd-full" element={<ExampleSgdFull />} />
              <Route path="/sgd-random-pair" element={<ExampleSgdRandomPair />} />
              <Route path="/sgd-ortmann" element={<ExampleSgdOrtmann />} />
              <Route path="/sgd-omega" element={<ExampleSgdOmega />} />
              <Route path="/stress-majorization" element={<ExampleStressMajorization />} />
              <Route path="/kamada-kawai" element={<ExampleKamadaKawai />} />
              <Route path="/force-atlas2" element={<ExampleForceAtlas2 />} />

              {/* MDS & Spectral Initializers */}
              <Route path="/classical-mds" element={<ExampleClassicalMds />} />
              <Route path="/pivot-mds" element={<ExamplePivotMds />} />
              <Route path="/hde" element={<ExampleHde />} />
              <Route path="/rd-mds" element={<ExampleRdMds />} />
              <Route path="/koren-spectral" element={<ExampleKorenSpectral />} />

              {/* Post-Processing & Community */}
              <Route path="/prism-overlap-removal" element={<ExamplePrismOverlapRemoval />} />
              <Route path="/forbid-overlap-removal" element={<ExampleForbidOverlapRemoval />} />
              <Route path="/gtree-overlap-removal" element={<ExampleGTreeOverlapRemoval />} />
              <Route path="/edge-bundling" element={<ExampleEdgeBundling />} />
              <Route path="/group-in-a-box" element={<ExampleGroupInABox />} />
              <Route path="/simmelian-backbone" element={<ExampleSimmelianBackbone />} />

              {/* 3D Layouts */}
              <Route path="/force-atlas2-3d" element={<ExampleForceAtlas23d />} />
              <Route path="/t-fdp-3d" element={<ExampleTFdp3d />} />
              <Route path="/tsnet-3d" element={<ExampleTsNet3d />} />
              <Route path="/snap-t-fdp-3d" element={<ExampleSnapTFdp3d />} />
              <Route path="/sgd-ortmann-3d" element={<ExampleSgdOrtmann3d />} />
              <Route path="/pivot-mds-3d" element={<ExamplePivotMds3d />} />
              <Route path="/rd-mds-3d" element={<ExampleRdMds3d />} />

              {/* Non-Euclidean Manifolds */}
              <Route path="/hyperbolic-geometry" element={<ExampleHyperbolicGeometry />} />
              <Route path="/spherical-geometry" element={<ExampleSphericalGeometry />} />
              <Route path="/torus-geometry" element={<ExampleTorus />} />

              {/* Legacy multi-feature route redirects */}
              <Route path="/sgd" element={<Navigate to="/sgd-full" replace />} />
              <Route path="/mds" element={<Navigate to="/pivot-mds" replace />} />
              <Route
                path="/overlap-removal"
                element={<Navigate to="/prism-overlap-removal" replace />}
              />
              <Route path="/community-layout" element={<Navigate to="/group-in-a-box" replace />} />
              <Route path="/layout-3d" element={<Navigate to="/force-atlas2-3d" replace />} />
            </Routes>
          </div>
        </main>
      </div>
    </Router>
  );
}

createRoot(document.getElementById("content")).render(<App />);
