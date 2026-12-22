use std::cmp::Ordering;
use std::f64::consts::FRAC_PI_2;

use egraph_core::{CoreError, CoreResult, Graph, ManifoldKind, ManifoldLayout2d, Scalar};

use super::CrossingPair;
use super::double_double::{Dd, dd_add, dd_div, dd_mul, dd_mul_f64, dd_sub, two_diff, two_prod};
use super::geometry::extract_csr_edges;
use super::hyperbolic_sweep::sweep_poincare_arcs;

#[inline]
pub(super) fn dd_two_prod(a: f64, b: f64) -> Dd {
    let (hi, lo) = two_prod(a, b);
    Dd { hi, lo }
}

#[inline]
pub(super) fn dd_two_diff(a: f64, b: f64) -> Dd {
    let (hi, lo) = two_diff(a, b);
    Dd { hi, lo }
}

#[inline]
pub(super) fn dd_sqrt(x: Dd) -> Dd {
    if x.hi <= 0.0 || !x.hi.is_finite() {
        return Dd::ZERO;
    }
    if x.hi < 1e-290 {
        const POW2_512: f64 = f64::from_bits(((1023 + 512) as u64) << 52);
        const POW2_M256: f64 = f64::from_bits(((1023 - 256) as u64) << 52);
        let scaled = Dd {
            hi: x.hi * POW2_512,
            lo: x.lo * POW2_512,
        };
        let r0 = scaled.hi.sqrt();
        if r0 == 0.0 || !r0.is_finite() {
            return Dd::ZERO;
        }
        let r_dd = Dd::from_f64(r0);
        let s = dd_mul_f64(dd_add(r_dd, dd_div(scaled, r_dd)), 0.5);
        return Dd {
            hi: s.hi * POW2_M256,
            lo: s.lo * POW2_M256,
        };
    }
    let r0 = x.hi.sqrt();
    if r0 == 0.0 || !r0.is_finite() {
        return Dd::ZERO;
    }
    let r_dd = Dd::from_f64(r0);
    dd_mul_f64(dd_add(r_dd, dd_div(x, r_dd)), 0.5)
}

#[inline]
fn mobius_sub_dd(ax: Dd, ay: Dd, bx: Dd, by: Dd) -> Option<(Dd, Dd)> {
    let num_x = dd_sub(bx, ax);
    let num_y = dd_sub(by, ay);
    let den_r = dd_sub(Dd::ONE, dd_add(dd_mul(ax, bx), dd_mul(ay, by)));
    let den_i = dd_sub(dd_mul(ay, bx), dd_mul(ax, by));
    let den_sq = dd_add(dd_mul(den_r, den_r), dd_mul(den_i, den_i));
    if den_sq.hi <= 0.0 || !den_sq.hi.is_finite() {
        return None;
    }
    let wx = dd_div(dd_add(dd_mul(num_x, den_r), dd_mul(num_y, den_i)), den_sq);
    let wy = dd_div(dd_sub(dd_mul(num_y, den_r), dd_mul(num_x, den_i)), den_sq);
    Some((wx, wy))
}

#[inline]
fn mobius_add_dd(ax: Dd, ay: Dd, wx: Dd, wy: Dd) -> Option<(Dd, Dd)> {
    let num_x = dd_add(ax, wx);
    let num_y = dd_add(ay, wy);
    let den_r = dd_add(Dd::ONE, dd_add(dd_mul(ax, wx), dd_mul(ay, wy)));
    let den_i = dd_sub(dd_mul(ax, wy), dd_mul(ay, wx));
    let den_sq = dd_add(dd_mul(den_r, den_r), dd_mul(den_i, den_i));
    if den_sq.hi <= 0.0 || !den_sq.hi.is_finite() {
        return None;
    }
    let zx = dd_div(dd_add(dd_mul(num_x, den_r), dd_mul(num_y, den_i)), den_sq);
    let zy = dd_div(dd_sub(dd_mul(num_y, den_r), dd_mul(num_x, den_i)), den_sq);
    Some((zx, zy))
}

/// Exact 106-bit Möbius-recentering Poincaré geodesic crossing & conformal angle predicate.
///
/// Maps `a -> 0` and rotates `b -> (r_b, 0)` on the positive real axis via the holomorphic disk
/// automorphism $T_{-a}(z) = (z - a) / (1 - \bar{a} z)$, eliminating Beltrami-Klein $\epsilon^2$
/// precision collapse up to $\rho \ge 30$.
pub(super) fn mobius_cross_and_angle(
    a: (Dd, Dd),
    b: (Dd, Dd),
    c: (Dd, Dd),
    d: (Dd, Dd),
) -> Option<(f64, f64, Option<f64>, f64)> {
    let wb = mobius_sub_dd(a.0, a.1, b.0, b.1)?;
    let rb_sq = dd_add(dd_mul(wb.0, wb.0), dd_mul(wb.1, wb.1));
    let rb = dd_sqrt(rb_sq);
    if rb.hi <= 0.0 || !rb.hi.is_finite() {
        return None;
    }
    let cos_r = dd_div(wb.0, rb);
    let sin_r = dd_div(wb.1, rb);

    let wc = mobius_sub_dd(a.0, a.1, c.0, c.1)?;
    let wd = mobius_sub_dd(a.0, a.1, d.0, d.1)?;

    let ucx = dd_add(dd_mul(cos_r, wc.0), dd_mul(sin_r, wc.1));
    let ucy = dd_sub(dd_mul(cos_r, wc.1), dd_mul(sin_r, wc.0));
    let udx = dd_add(dd_mul(cos_r, wd.0), dd_mul(sin_r, wd.1));
    let udy = dd_sub(dd_mul(cos_r, wd.1), dd_mul(sin_r, wd.0));

    if (ucx.hi - udx.hi).abs() == 0.0 && (ucy.hi - udy.hi).abs() == 0.0 {
        return None;
    }

    const COLLINEAR_TOL: f64 = 1e-14;
    if ucy.hi.abs() <= COLLINEAR_TOL && udy.hi.abs() <= COLLINEAR_TOL {
        let u_lo = ucx.hi.min(udx.hi);
        let u_hi = ucx.hi.max(udx.hi);
        let ov_lo = u_lo.max(0.0);
        let ov_hi = u_hi.min(rb.hi);
        if ov_hi + COLLINEAR_TOL < ov_lo {
            return None;
        }
        let u_mid = Dd::from_f64((0.5 * (ov_lo + ov_hi)).clamp(0.0, rb.hi));
        let wx = dd_mul(u_mid, cos_r);
        let wy = dd_mul(u_mid, sin_r);
        let (xi, yi) = mobius_add_dd(a.0, a.1, wx, wy)?;
        return Some((xi.to_f64(), yi.to_f64(), Some(0.0), 1.0));
    }

    if (ucy.hi > 0.0 && udy.hi > 0.0) || (ucy.hi < 0.0 && udy.hi < 0.0) {
        return None;
    }

    let k0 = dd_sub(dd_mul(ucx, udy), dd_mul(ucy, udx));
    let sc = dd_add(Dd::ONE, dd_add(dd_mul(ucx, ucx), dd_mul(ucy, ucy)));
    let sd = dd_add(Dd::ONE, dd_add(dd_mul(udx, udx), dd_mul(udy, udy)));
    let kx = dd_sub(dd_mul(sc, udy), dd_mul(sd, ucy));
    let ky = dd_sub(dd_mul(sd, ucx), dd_mul(sc, udx));

    let disc = dd_sub(dd_mul(kx, kx), dd_mul_f64(dd_mul(k0, k0), 4.0));
    if disc.hi <= 0.0 || !disc.hi.is_finite() {
        return None;
    }
    let sq_disc = dd_sqrt(disc);
    let kx_sgn = if kx.hi >= 0.0 { 1.0 } else { -1.0 };
    let denom_x = dd_add(kx, dd_mul_f64(sq_disc, kx_sgn));
    let x_star = if denom_x.is_zero() {
        Dd::ZERO
    } else {
        dd_div(dd_mul_f64(k0, 2.0), denom_x)
    };

    let tol_x = 1e-14 * rb.hi.max(1e-15);
    if x_star.hi < -tol_x || x_star.hi > rb.hi + tol_x {
        return None;
    }

    let ky_abs = ky.hi.abs();
    let perp = sq_disc.hi;
    if ky_abs == 0.0 && perp == 0.0 {
        return None;
    }
    let acute = perp.atan2(ky_abs).min(FRAC_PI_2);
    let cos_val = (ky_abs / ky_abs.hypot(perp)).clamp(0.0, 1.0);
    let cos_sq = cos_val * cos_val;

    let wx = dd_mul(x_star, cos_r);
    let wy = dd_mul(x_star, sin_r);
    let (xi, yi) = mobius_add_dd(a.0, a.1, wx, wy)?;
    Some((
        xi.to_f64(),
        yi.to_f64(),
        Some(if acute == 0.0 { 0.0 } else { acute }),
        if cos_sq == 0.0 { 0.0 } else { cos_sq },
    ))
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PoincareEdge {
    pub(super) u: u32,
    pub(super) v: u32,
    pub(super) p: (Dd, Dd),
    pub(super) q: (Dd, Dd),
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PoincareArc {
    pub(super) id: usize,
    pub(super) edge_id: usize,
    pub(super) u: u32,
    pub(super) v: u32,
    pub(super) x1: f64,
    pub(super) y1: f64,
    pub(super) x2: f64,
    pub(super) y2: f64,
    pub(super) k0: Dd,
    pub(super) kx: Dd,
    pub(super) ky: Dd,
    pub(super) branch_sign: f64,
    pub(super) is_vertical: bool,
}

impl PoincareArc {
    #[inline]
    pub(super) fn shares_endpoint(&self, other: &Self) -> bool {
        self.edge_id == other.edge_id
            || self.u == other.u
            || self.u == other.v
            || self.v == other.u
            || self.v == other.v
    }

    /// Evaluates the exact 106-bit DD $y(x)$ on this x-monotone Poincaré geodesic sub-arc.
    pub(super) fn y_at_dd(&self, x: f64) -> Dd {
        if x <= self.x1 {
            return Dd::from_f64(self.y1);
        }
        if x >= self.x2 {
            return Dd::from_f64(self.y2);
        }
        if self.y1 == self.y2 && self.k0.is_zero() {
            return Dd::from_f64(self.y1);
        }
        let dx = dd_two_diff(self.x2, self.x1);
        if dx.is_zero() {
            return Dd::from_f64(0.5 * (self.y1 + self.y2));
        }
        let t = dd_div(dd_two_diff(x, self.x1), dx);
        let y_lin = dd_add(
            Dd::from_f64(self.y1),
            dd_mul(t, dd_two_diff(self.y2, self.y1)),
        );
        if self.k0.is_zero() || self.branch_sign == 0.0 {
            return y_lin;
        }
        let x_dd = Dd::from_f64(x);
        let r2_plus_1 = dd_add(Dd::ONE, dd_add(dd_two_prod(x, x), dd_mul(y_lin, y_lin)));
        let f_val = dd_sub(
            dd_sub(dd_mul(self.k0, r2_plus_1), dd_mul(self.kx, x_dd)),
            dd_mul(self.ky, y_lin),
        );
        let b = dd_sub(dd_mul(dd_mul_f64(self.k0, 2.0), y_lin), self.ky);
        let disc = dd_sub(dd_mul(b, b), dd_mul_f64(dd_mul(self.k0, f_val), 4.0));
        let sq = if disc.hi > 0.0 {
            dd_sqrt(disc)
        } else {
            Dd::ZERO
        };
        let denom = dd_add(b, dd_mul_f64(sq, self.branch_sign));
        if denom.is_zero() {
            return y_lin;
        }
        dd_add(y_lin, dd_div(dd_mul_f64(f_val, -2.0), denom))
    }

    /// Evaluates $dy/dx$ at `(x, y)` using $F_x + F_y y' = 0$.
    /// Returns `(num, den)` representing `num / den` with `den >= 0`.
    pub(super) fn slope_components(&self, x: f64, y: Dd) -> (f64, f64) {
        if self.k0.is_zero() || self.branch_sign == 0.0 {
            let dx = self.x2 - self.x1;
            let dy = self.y2 - self.y1;
            return (dy, dx.max(0.0));
        }
        let fx = dd_sub(dd_mul(dd_mul_f64(self.k0, 2.0), Dd::from_f64(x)), self.kx);
        let fy = dd_sub(dd_mul(dd_mul_f64(self.k0, 2.0), y), self.ky);
        // dy/dx = -fx / fy; normalize denominator sign positive.
        if fy.hi >= 0.0 {
            (-fx.hi, fy.hi)
        } else {
            (fx.hi, -fy.hi)
        }
    }

    pub(super) fn cmp_slope_at(&self, other: &Self, x: f64, ya: Dd, yb: Dd) -> Ordering {
        let (na, da) = self.slope_components(x, ya);
        let (nb, db) = other.slope_components(x, yb);
        if da == 0.0 && db == 0.0 {
            let sa = if self.branch_sign != 0.0 {
                self.branch_sign
            } else {
                na.signum()
            };
            let sb = if other.branch_sign != 0.0 {
                other.branch_sign
            } else {
                nb.signum()
            };
            return sa.total_cmp(&sb);
        }
        if da == 0.0 {
            let s = if self.branch_sign != 0.0 {
                self.branch_sign
            } else {
                na.signum()
            };
            return if s >= 0.0 {
                Ordering::Greater
            } else {
                Ordering::Less
            };
        }
        if db == 0.0 {
            let s = if other.branch_sign != 0.0 {
                other.branch_sign
            } else {
                nb.signum()
            };
            return if s >= 0.0 {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        let lhs = na * db;
        let rhs = nb * da;
        lhs.total_cmp(&rhs)
    }
}

#[derive(Debug, Clone, Copy)]
struct GeodesicCoeffs {
    k0: Dd,
    kx: Dd,
    ky: Dd,
}

fn push_monotone_arc(
    arcs: &mut Vec<PoincareArc>,
    (edge_id, u, v): (usize, u32, u32),
    a: (f64, f64),
    b: (f64, f64),
    coeffs: GeodesicCoeffs,
    branch_sign: f64,
) {
    let ((x1, y1), (x2, y2)) = if a.0 < b.0 || (a.0 == b.0 && a.1 <= b.1) {
        (a, b)
    } else {
        (b, a)
    };
    let is_vertical = x1 == x2;
    let id = arcs.len();
    arcs.push(PoincareArc {
        id,
        edge_id,
        u,
        v,
        x1,
        y1,
        x2,
        y2,
        k0: coeffs.k0,
        kx: coeffs.kx,
        ky: coeffs.ky,
        branch_sign,
        is_vertical,
    });
}

fn clamp_poincare_dd(px: Dd, py: Dd, max_r: f64) -> (Dd, Dd) {
    let r2 = dd_add(dd_mul(px, px), dd_mul(py, py));
    let r = dd_sqrt(r2);
    if r.hi > max_r && r.hi.is_finite() && r.hi > 0.0 {
        let scale = dd_div(Dd::from_f64(max_r), r);
        (dd_mul(px, scale), dd_mul(py, scale))
    } else {
        (px, py)
    }
}

fn lorentz_to_poincare_dd(x: f64, y: f64, max_r: f64) -> (Dd, Dd) {
    if x == 0.0 && y == 0.0 {
        return (Dd::ZERO, Dd::ZERO);
    }
    let m = x.abs().max(y.abs());
    if m > 1e140 {
        let sx = x / m;
        let sy = y / m;
        let sr = dd_sqrt(dd_add(dd_two_prod(sx, sx), dd_two_prod(sy, sy)));
        let ux = dd_div(Dd::from_f64(sx), sr);
        let uy = dd_div(Dd::from_f64(sy), sr);
        return clamp_poincare_dd(ux, uy, max_r);
    }
    let r2 = dd_add(dd_two_prod(x, x), dd_two_prod(y, y));
    let t = dd_sqrt(dd_add(Dd::ONE, r2));
    let denom = dd_add(Dd::ONE, t);
    let px = dd_div(Dd::from_f64(x), denom);
    let py = dd_div(Dd::from_f64(y), denom);
    clamp_poincare_dd(px, py, max_r)
}

fn extract_poincare_data<W, S: Scalar>(
    graph: &Graph<W>,
    layout: &ManifoldLayout2d<S>,
) -> CoreResult<(Vec<PoincareEdge>, Vec<PoincareArc>)> {
    layout.validate_finite()?;
    let eps = layout.poincare_eps();
    let max_r = 1.0 - eps;
    let n = layout.len();
    let mut poincare_pts_dd = Vec::with_capacity(n);
    match layout.kind() {
        ManifoldKind::HyperbolicPoincare => {
            for (&x, &y) in layout.x().iter().zip(layout.y().iter()) {
                poincare_pts_dd.push(clamp_poincare_dd(
                    Dd::from_f64(x.to_f64()),
                    Dd::from_f64(y.to_f64()),
                    max_r,
                ));
            }
        }
        ManifoldKind::HyperbolicLorentz => {
            for (&x, &y) in layout.x().iter().zip(layout.y().iter()) {
                poincare_pts_dd.push(lorentz_to_poincare_dd(x.to_f64(), y.to_f64(), max_r));
            }
        }
        _ => {
            return Err(CoreError::unsupported(
                "hyperbolic crossings require HyperbolicPoincare or HyperbolicLorentz",
            ));
        }
    };

    let raw_edges = extract_csr_edges(graph);
    let mut edges = Vec::with_capacity(raw_edges.len());
    let mut arcs = Vec::with_capacity(raw_edges.len());

    for (edge_id, &(u, v)) in raw_edges.iter().enumerate() {
        let p_dd = poincare_pts_dd[u as usize];
        let q_dd = poincare_pts_dd[v as usize];
        edges.push(PoincareEdge {
            u,
            v,
            p: p_dd,
            q: q_dd,
        });
        let p = (p_dd.0.to_f64(), p_dd.1.to_f64());
        let q = (q_dd.0.to_f64(), q_dd.1.to_f64());
        if u == v || (p_dd.0 == q_dd.0 && p_dd.1 == q_dd.1) {
            continue;
        }

        let k0 = dd_sub(dd_mul(p_dd.0, q_dd.1), dd_mul(p_dd.1, q_dd.0));
        let sp = dd_add(
            Dd::ONE,
            dd_add(dd_mul(p_dd.0, p_dd.0), dd_mul(p_dd.1, p_dd.1)),
        );
        let sq = dd_add(
            Dd::ONE,
            dd_add(dd_mul(q_dd.0, q_dd.0), dd_mul(q_dd.1, q_dd.1)),
        );
        let kx = dd_sub(dd_mul(sp, q_dd.1), dd_mul(sq, p_dd.1));
        let ky = dd_sub(dd_mul(sq, p_dd.0), dd_mul(sp, q_dd.0));

        let coeffs = GeodesicCoeffs { k0, kx, ky };

        if k0.is_zero() {
            push_monotone_arc(&mut arcs, (edge_id, u, v), p, q, coeffs, 0.0);
            continue;
        }

        let fy_p = dd_sub(dd_mul_f64(k0, 2.0 * p.1), ky);
        let fy_q = dd_sub(dd_mul_f64(k0, 2.0 * q.1), ky);
        let opp_sides = (fy_p.hi > 0.0 && fy_q.hi < 0.0) || (fy_p.hi < 0.0 && fy_q.hi > 0.0);

        let mut split_done = false;
        if opp_sides && kx.hi != 0.0 {
            let y_v = dd_div(ky, dd_mul_f64(k0, 2.0));
            let rhs = dd_mul(k0, dd_sub(Dd::ONE, dd_mul(y_v, y_v)));
            let disc_x = dd_sub(dd_mul(kx, kx), dd_mul_f64(dd_mul(k0, rhs), 4.0));
            if disc_x.hi > 0.0 {
                let sq_dx = dd_sqrt(disc_x);
                let kx_sgn = if kx.hi >= 0.0 { 1.0 } else { -1.0 };
                let x_v = dd_div(dd_mul_f64(rhs, 2.0), dd_add(kx, dd_mul_f64(sq_dx, kx_sgn)));
                let xv_f = x_v.to_f64();
                let yv_f = y_v.to_f64();
                if xv_f.is_finite()
                    && yv_f.is_finite()
                    && xv_f.hypot(yv_f) < 1.0
                    && (xv_f < p.0.min(q.0) || xv_f > p.0.max(q.0))
                {
                    push_monotone_arc(
                        &mut arcs,
                        (edge_id, u, v),
                        p,
                        (xv_f, yv_f),
                        coeffs,
                        fy_p.hi.signum(),
                    );
                    push_monotone_arc(
                        &mut arcs,
                        (edge_id, u, v),
                        (xv_f, yv_f),
                        q,
                        coeffs,
                        fy_q.hi.signum(),
                    );
                    split_done = true;
                }
            }
        }

        if !split_done {
            let branch_sign = if fy_p.hi.abs() >= fy_q.hi.abs() {
                if fy_p.hi == 0.0 {
                    0.0
                } else {
                    fy_p.hi.signum()
                }
            } else {
                fy_q.hi.signum()
            };
            push_monotone_arc(&mut arcs, (edge_id, u, v), p, q, coeffs, branch_sign);
        }
    }

    Ok((edges, arcs))
}

/// Counts exact hyperbolic geodesic crossings on [`ManifoldKind::HyperbolicPoincare`] and
/// [`ManifoldKind::HyperbolicLorentz`] (via `to_poincare_layout`) in $O((|E|+K)\log|E|)$ time.
///
/// Uses direct Poincaré geodesic arc sweeping and 106-bit Möbius-recentering orthogonal-circle
/// predicates without Beltrami-Klein projection, preserving full precision up to $\rho = 30$.
pub fn hyperbolic_crossing_number<W, S: Scalar>(
    graph: &Graph<W>,
    layout: &ManifoldLayout2d<S>,
) -> CoreResult<usize> {
    let (edges, arcs) = extract_poincare_data(graph, layout)?;
    Ok(sweep_poincare_arcs(&edges, &arcs).len())
}

/// Finds all hyperbolic geodesic crossing pairs on [`ManifoldKind::HyperbolicPoincare`] and
/// [`ManifoldKind::HyperbolicLorentz`], sorted by `(edge_a, edge_b)` with conformal Poincaré
/// tangent intersection angles.
pub fn crossing_edges_hyperbolic<W, S: Scalar>(
    graph: &Graph<W>,
    layout: &ManifoldLayout2d<S>,
) -> CoreResult<Vec<CrossingPair>> {
    let (edges, arcs) = extract_poincare_data(graph, layout)?;
    Ok(sweep_poincare_arcs(&edges, &arcs))
}
