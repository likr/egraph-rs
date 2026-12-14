use egraph_core::{
    CoreError, CoreResult, EuclideanLayout, EuclideanStorageRef, ForceBufferMut, Scalar,
};

use crate::backends::Exact;

use super::repulsion::TFdpRepulsion;
use super::repulsion_impls::ExactTFdpState;

impl<L: EuclideanLayout> TFdpRepulsion<L> for Exact {
    type State = ExactTFdpState;

    fn validate(&self) -> CoreResult<()> {
        self.validate()
    }

    fn init_state(&self, _num_nodes: usize) -> CoreResult<Self::State> {
        Ok(ExactTFdpState)
    }

    fn compute_repulsion(
        &self,
        _state: &mut Self::State,
        layout: &L,
        gamma: f64,
        mut rep_out: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = layout.len();
        let dims = layout.dims();
        rep_out.validate_shape(n, dims, "Exact::compute_repulsion(TFdp)")?;
        if n < 2 || dims == 0 {
            rep_out.zero_fill();
            return Ok(());
        }

        match (layout.as_euclidean_storage(), rep_out) {
            (EuclideanStorageRef::Soa2d { x, y }, ForceBufferMut::Soa2d { x: fx, y: fy }) => {
                for i in 0..n {
                    let xi = x[i].to_f64();
                    let yi = y[i].to_f64();
                    let (mut sfx, mut sfy) = (0.0_f64, 0.0_f64);
                    for j in 0..n {
                        if j == i {
                            continue;
                        }
                        let dx = xi - x[j].to_f64();
                        let dy = yi - y[j].to_f64();
                        let d2 = dx * dx + dy * dy;
                        let k = 1.0 / (1.0 + d2).powf(gamma);
                        sfx += k * dx;
                        sfy += k * dy;
                    }
                    fx[i] = sfx;
                    fy[i] = sfy;
                }
            }
            (EuclideanStorageRef::Soa2d { x, y }, ForceBufferMut::Interleaved { values, .. }) => {
                for i in 0..n {
                    let xi = x[i].to_f64();
                    let yi = y[i].to_f64();
                    let (mut fx, mut fy) = (0.0_f64, 0.0_f64);
                    for j in 0..n {
                        if j == i {
                            continue;
                        }
                        let dx = xi - x[j].to_f64();
                        let dy = yi - y[j].to_f64();
                        let d2 = dx * dx + dy * dy;
                        let k = 1.0 / (1.0 + d2).powf(gamma);
                        fx += k * dx;
                        fy += k * dy;
                    }
                    values[2 * i] = fx;
                    values[2 * i + 1] = fy;
                }
            }
            (
                EuclideanStorageRef::Soa3d { x, y, z },
                ForceBufferMut::Soa3d {
                    x: fx,
                    y: fy,
                    z: fz,
                },
            ) => {
                for i in 0..n {
                    let (xi, yi, zi) = (x[i].to_f64(), y[i].to_f64(), z[i].to_f64());
                    let (mut sfx, mut sfy, mut sfz) = (0.0_f64, 0.0_f64, 0.0_f64);
                    for j in 0..n {
                        if j == i {
                            continue;
                        }
                        let dx = xi - x[j].to_f64();
                        let dy = yi - y[j].to_f64();
                        let dz = zi - z[j].to_f64();
                        let d2 = dx * dx + dy * dy + dz * dz;
                        let k = 1.0 / (1.0 + d2).powf(gamma);
                        sfx += k * dx;
                        sfy += k * dy;
                        sfz += k * dz;
                    }
                    fx[i] = sfx;
                    fy[i] = sfy;
                    fz[i] = sfz;
                }
            }
            (
                EuclideanStorageRef::Soa3d { x, y, z },
                ForceBufferMut::Interleaved { values, .. },
            ) => {
                for i in 0..n {
                    let (xi, yi, zi) = (x[i].to_f64(), y[i].to_f64(), z[i].to_f64());
                    let (mut fx, mut fy, mut fz) = (0.0_f64, 0.0_f64, 0.0_f64);
                    for j in 0..n {
                        if j == i {
                            continue;
                        }
                        let dx = xi - x[j].to_f64();
                        let dy = yi - y[j].to_f64();
                        let dz = zi - z[j].to_f64();
                        let d2 = dx * dx + dy * dy + dz * dz;
                        let k = 1.0 / (1.0 + d2).powf(gamma);
                        fx += k * dx;
                        fy += k * dy;
                        fz += k * dz;
                    }
                    values[3 * i] = fx;
                    values[3 * i + 1] = fy;
                    values[3 * i + 2] = fz;
                }
            }
            (
                EuclideanStorageRef::FlatNd {
                    coords,
                    num_nodes,
                    dims: nd_dims,
                },
                ForceBufferMut::Interleaved { values, .. },
            ) => {
                for i in 0..num_nodes {
                    let i_base = i * nd_dims;
                    values[i_base..i_base + nd_dims].fill(0.0);
                    for j in 0..num_nodes {
                        if j == i {
                            continue;
                        }
                        let j_base = j * nd_dims;
                        let mut d2 = 0.0_f64;
                        for d in 0..nd_dims {
                            let diff = coords[i_base + d].to_f64() - coords[j_base + d].to_f64();
                            d2 += diff * diff;
                        }
                        let k = 1.0 / (1.0 + d2).powf(gamma);
                        for d in 0..nd_dims {
                            let diff = coords[i_base + d].to_f64() - coords[j_base + d].to_f64();
                            values[i_base + d] += k * diff;
                        }
                    }
                }
            }
            _ => {
                return Err(CoreError::invalid_input(
                    "Exact::compute_repulsion(TFdp) buffer layout mismatch",
                ));
            }
        }
        Ok(())
    }
}
