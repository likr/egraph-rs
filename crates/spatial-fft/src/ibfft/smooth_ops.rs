use egraph_core::{CoreError, CoreResult, EuclideanLayout, EuclideanStorageRef, Layout2d, Scalar};

use crate::fft::Complex64;
use crate::smooth_fft::SmoothFft2dWorkspace;

use super::IbFft2d;

impl<S: Scalar> IbFft2d<S> {
    /// Smooth `{2, 3, 5}`-grid variant of [`IbFft2d::prepare`] using [`SmoothFft2dWorkspace`].
    pub fn prepare_smooth(
        &mut self,
        ws: &mut SmoothFft2dWorkspace,
        layout: &Layout2d<S>,
    ) -> CoreResult<u64> {
        self.prepare_xy_smooth(ws, layout.x(), layout.y())
    }

    /// Smooth `{2, 3, 5}`-grid variant of [`IbFft2d::prepare_euclidean`] using
    /// [`SmoothFft2dWorkspace`].
    pub fn prepare_euclidean_smooth<L: EuclideanLayout<Scalar = S> + ?Sized>(
        &mut self,
        ws: &mut SmoothFft2dWorkspace,
        layout: &L,
    ) -> CoreResult<u64> {
        match layout.as_euclidean_storage() {
            EuclideanStorageRef::Soa2d { x, y } => self.prepare_xy_smooth(ws, x, y),
            EuclideanStorageRef::FlatNd {
                coords,
                num_nodes,
                dims: 2,
            } => {
                let mut sx = std::mem::take(&mut self.scratch_x);
                let mut sy = std::mem::take(&mut self.scratch_y);
                let res = crate::deinterleave_flat_2d(
                    coords,
                    num_nodes,
                    &mut sx,
                    &mut sy,
                    "IbFft2d::prepare_euclidean_smooth",
                )
                .and_then(|()| self.prepare_xy_smooth(ws, &sx, &sy));
                self.scratch_x = sx;
                self.scratch_y = sy;
                res
            }
            EuclideanStorageRef::Soa3d { .. } => Err(CoreError::dimension_mismatch(
                2,
                3,
                "IbFft2d::prepare_euclidean_smooth",
            )),
            EuclideanStorageRef::FlatNd { dims, .. } => Err(CoreError::dimension_mismatch(
                2,
                dims,
                "IbFft2d::prepare_euclidean_smooth",
            )),
        }
    }

    /// Smooth `{2, 3, 5}`-grid variant of [`IbFft2d::prepare_xy`] using [`SmoothFft2dWorkspace`].
    pub fn prepare_xy_smooth(
        &mut self,
        ws: &mut SmoothFft2dWorkspace,
        xs: &[S],
        ys: &[S],
    ) -> CoreResult<u64> {
        let Some(spec) =
            self.prepare_g_dual_spec_mode(xs, ys, "IbFft2d::prepare_xy_smooth", true)?
        else {
            return Ok(0);
        };

        let pad_len = spec.pad_nx * spec.pad_ny;
        self.grid_1_fft.resize(pad_len, Complex64::ZERO);
        self.grid_1_fft.fill(Complex64::ZERO);
        self.grid_xy_fft.resize(pad_len, Complex64::ZERO);
        self.grid_xy_fft.fill(Complex64::ZERO);
        self.kernel_buf.resize(pad_len, Complex64::ZERO);
        self.conv_buf.resize(pad_len, Complex64::ZERO);

        self.scatter_g_dual(&spec);

        ws.fft_2d_pruned_forward(&mut self.grid_1_fft, spec.pad_nx, spec.pad_ny, spec.ny)?;
        ws.fft_2d_pruned_forward(&mut self.grid_xy_fft, spec.pad_nx, spec.pad_ny, spec.ny)?;
        Ok(2)
    }

    /// Smooth `{2, 3, 5}`-grid variant of [`IbFft2d::evaluate_isotropic_kernel`] using
    /// [`SmoothFft2dWorkspace`].
    pub fn evaluate_isotropic_kernel_smooth<F>(
        &mut self,
        ws: &mut SmoothFft2dWorkspace,
        kernel_fn: F,
        out_phi_1: &mut [S],
        out_force_x: &mut [S],
        out_force_y: &mut [S],
    ) -> CoreResult<()>
    where
        F: Fn(f64) -> f64,
    {
        let n = self.num_points;
        if out_phi_1.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                out_phi_1.len(),
                "IbFft2d::evaluate_isotropic_kernel_smooth::out_phi_1",
            ));
        }
        if out_force_x.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                out_force_x.len(),
                "IbFft2d::evaluate_isotropic_kernel_smooth::out_force_x",
            ));
        }
        if out_force_y.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                out_force_y.len(),
                "IbFft2d::evaluate_isotropic_kernel_smooth::out_force_y",
            ));
        }
        if n < 2 {
            out_phi_1.fill(S::ZERO);
            out_force_x.fill(S::ZERO);
            out_force_y.fill(S::ZERO);
            return Ok(());
        }

        let spec = self
            .spec
            .as_ref()
            .expect("spec must exist when num_points >= 2")
            .clone();
        let pad_nx = spec.pad_nx;
        let pad_ny = spec.pad_ny;

        for v in 0..pad_ny {
            let dy = if v < spec.ny {
                v as f64 * spec.hy
            } else {
                (v as f64 - pad_ny as f64) * spec.hy
            };
            let dy_sq = dy * dy;
            let row = v * pad_nx;
            for u in 0..pad_nx {
                let dx = if u < spec.nx {
                    u as f64 * spec.hx
                } else {
                    (u as f64 - pad_nx as f64) * spec.hx
                };
                self.kernel_buf[row + u] = Complex64::new(kernel_fn(dx * dx + dy_sq), 0.0);
            }
        }
        ws.fft_2d(&mut self.kernel_buf, pad_nx, pad_ny, false)?;

        for (dst, (&g1, &kf)) in self
            .conv_buf
            .iter_mut()
            .zip(self.grid_1_fft.iter().zip(self.kernel_buf.iter()))
        {
            *dst = g1.scale(kf.re);
        }
        ws.fft_2d_pruned_inverse(&mut self.conv_buf, pad_nx, pad_ny, spec.nx, spec.ny)?;
        self.gather_g_dual_re_f64(&spec, &self.conv_buf, |_pos, orig_idx, _qx, _qy, phi| {
            out_phi_1[orig_idx as usize] = S::from_f64(phi);
        });

        for (dst, (&gxy, &kf)) in self
            .conv_buf
            .iter_mut()
            .zip(self.grid_xy_fft.iter().zip(self.kernel_buf.iter()))
        {
            *dst = gxy.scale(kf.re);
        }
        ws.fft_2d_pruned_inverse(&mut self.conv_buf, pad_nx, pad_ny, spec.nx, spec.ny)?;
        self.gather_g_dual_re_im_f64(
            &spec,
            &self.conv_buf,
            |_pos, orig_idx, qx, qy, phi_x, phi_y| {
                let idx = orig_idx as usize;
                let phi_1 = out_phi_1[idx].to_f64();
                out_force_x[idx] = S::from_f64(qx * phi_1 - phi_x);
                out_force_y[idx] = S::from_f64(qy * phi_1 - phi_y);
            },
        );

        Ok(())
    }
}
