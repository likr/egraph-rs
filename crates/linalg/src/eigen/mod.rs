//! Pure-Rust dense symmetric Jacobi eigensolver, SpMV-only block thick-restart Lanczos,
//! and preconditioned block Generalized Davidson with two-pass Modified Gram-Schmidt
//! reorthogonalization.

mod davidson;
mod davidson_config;
mod davidson_laplacian;
mod jacobi;
mod lanczos;
mod lanczos_config;
mod laplacian_eigen;
mod subspace;
mod tridiag_qr;

pub use davidson::GeneralizedDavidsonEigen;
pub use davidson_laplacian::{
    canonicalize_eigenpair_signs, smallest_sym_laplacian_eigenpairs_preconditioned,
    smallest_sym_laplacian_eigenpairs_with_ops,
};
pub use jacobi::symmetric_eigen_jacobi;
pub use lanczos_config::LanczosEigen;
pub use laplacian_eigen::{
    EigenResult, smallest_eigenpairs_from_inverse_operator, smallest_sym_laplacian_eigenpairs,
    smallest_sym_laplacian_eigenpairs_with_config,
};
pub use subspace::SubspaceEigen;
pub use tridiag_qr::symmetric_eigen_tridiagonal_qr;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_config;
#[cfg(test)]
mod tests_davidson;
#[cfg(test)]
mod tests_davidson_ops;
#[cfg(test)]
mod tests_davidson_validation;
