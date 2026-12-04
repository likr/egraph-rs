use egraph::{core as egraph_core, layout as egraph_layout, spatial as egraph_spatial};
use egraph_core::SolverStatus;
use egraph_layout::{
    BackboneLayoutMode, BarrierSymmetry, ClusterRefineMethod, CoarseDistanceBackend,
    CoarseEdgeLengthMode, ForbidVariant, GibBoxLayoutMode, GibIntraLayoutMode, GraphCneObjective,
    LinLogRepulsion, OrtmannPivotStrategy, SelLayoutBackend, SelWeightMapping, SfcCurveKind,
    SgdScheduleKind,
};
use egraph_spatial::{DensityFieldKernel, EntropyKernel};

use crate::enums::{
    PyBackboneLayoutMode, PyBarrierSymmetry, PyClusterRefineMethod, PyCoarseDistanceBackend,
    PyCoarseEdgeLengthMode, PyDensityFieldKernel, PyDtype, PyEntropyKernel, PyForbidVariant,
    PyFrBackend, PyGibBoxLayoutMode, PyGibIntraLayoutMode, PyGraphCneObjective, PyLinLogRepulsion,
    PyOrtmannPivotStrategy, PySelLayoutBackend, PySelWeightMapping, PySfcCurveKind,
    PySgdScheduleKind, PySolverStatus, PyTargetKind, PyTsNetBackend,
};
use crate::ffi_convert::ScalarDtype;

use super::sgd_core::default_inv_sq_weights;

#[test]
fn test_tsnet_and_sgd_enum_mappings_and_weights() {
    assert_eq!(PyTsNetBackend::Auto.repr_str(), "TsNetBackend.Auto");
    assert_eq!(PyTsNetBackend::Auto2d.repr_str(), "TsNetBackend.Auto2d");
    assert_eq!(PyTsNetBackend::Auto3d.repr_str(), "TsNetBackend.Auto3d");
    assert_eq!(PyTsNetBackend::Exact.repr_str(), "TsNetBackend.Exact");
    assert_eq!(
        PyTsNetBackend::BarnesHut.repr_str(),
        "TsNetBackend.BarnesHut"
    );
    assert_eq!(PyTsNetBackend::FitFft.repr_str(), "TsNetBackend.FitFft");
    assert_eq!(
        PyTsNetBackend::LinearFft.repr_str(),
        "TsNetBackend.LinearFft"
    );
    assert_eq!(
        PyEntropyKernel::InverseDistanceLinear.to_core(),
        EntropyKernel::InverseDistanceLinear
    );
    assert_eq!(
        PyEntropyKernel::InverseSquaredSoftened.to_core(),
        EntropyKernel::InverseSquaredSoftened
    );
    assert_eq!(
        PyEntropyKernel::from_core(EntropyKernel::InverseSquaredSoftened),
        PyEntropyKernel::InverseSquaredSoftened
    );
    assert_eq!(
        PyEntropyKernel::InverseDistanceLinear.repr_str(),
        "EntropyKernel.InverseDistanceLinear"
    );

    assert_eq!(
        PySgdScheduleKind::Exponential.to_core(),
        SgdScheduleKind::Exponential
    );
    assert_eq!(PySgdScheduleKind::Linear.to_core(), SgdScheduleKind::Linear);
    assert_eq!(
        PySgdScheduleKind::Quadratic.to_core(),
        SgdScheduleKind::Quadratic
    );
    assert_eq!(
        PySgdScheduleKind::Reciprocal.to_core(),
        SgdScheduleKind::Reciprocal
    );
    assert_eq!(
        PySgdScheduleKind::Constant.to_core(),
        SgdScheduleKind::Constant
    );
    assert_eq!(
        PySgdScheduleKind::Squared.to_core(),
        SgdScheduleKind::Squared
    );

    assert_eq!(PyBarrierSymmetry::SymMax.to_core(), BarrierSymmetry::SymMax);
    assert_eq!(PyBarrierSymmetry::SymAvg.to_core(), BarrierSymmetry::SymAvg);

    assert_eq!(
        PySolverStatus::from_core(SolverStatus::Initialized),
        PySolverStatus::Initialized
    );
    assert_eq!(
        PySolverStatus::from_core(SolverStatus::Running),
        PySolverStatus::Running
    );
    assert_eq!(
        PySolverStatus::from_core(SolverStatus::Converged),
        PySolverStatus::Converged
    );
    assert_eq!(
        PySolverStatus::from_core(SolverStatus::Completed),
        PySolverStatus::Completed
    );
    assert_eq!(
        PySolverStatus::from_core(SolverStatus::Failed),
        PySolverStatus::Failed
    );
    assert_eq!(
        PySolverStatus::Completed.repr_str(),
        "SolverStatus.Completed"
    );

    assert_eq!(PyDtype::Float64.to_scalar(), ScalarDtype::F64);
    assert_eq!(PyDtype::Float32.to_scalar(), ScalarDtype::F32);
    assert_eq!(PyDtype::from_scalar(ScalarDtype::F32), PyDtype::Float32);
    assert_eq!(PyTargetKind::Layout2d.repr_str(), "TargetKind.Layout2d");

    let w = default_inv_sq_weights(&[2.0, 0.0, f64::NAN]);
    assert!((w[0] - 0.25).abs() < 1e-12);
    assert_eq!(w[1], 0.0);
    assert_eq!(w[2], 0.0);
}

#[test]
fn test_coarse_backbone_and_density_field_enum_mappings() {
    assert_eq!(
        PyCoarseEdgeLengthMode::ConductanceInverse.to_core(),
        CoarseEdgeLengthMode::ConductanceInverse
    );
    assert_eq!(
        PyCoarseEdgeLengthMode::ResistanceCurvatureFlow.to_core(),
        CoarseEdgeLengthMode::ResistanceCurvatureFlow
    );

    assert_eq!(
        PyCoarseDistanceBackend::Rhgh.to_core(),
        CoarseDistanceBackend::Rhgh
    );
    assert_eq!(
        PyCoarseDistanceBackend::ChebyshevDog.to_core(),
        CoarseDistanceBackend::ChebyshevDog
    );
    assert_eq!(
        PyCoarseDistanceBackend::ShortestPath.to_core(),
        CoarseDistanceBackend::ShortestPath
    );

    assert_eq!(
        PyDensityFieldKernel::ScreenedPoisson.to_core(),
        DensityFieldKernel::ScreenedPoisson
    );
    assert_eq!(
        PyDensityFieldKernel::SingleGaussian.to_core(),
        DensityFieldKernel::SingleGaussian
    );
    assert_eq!(
        PyDensityFieldKernel::from_core(DensityFieldKernel::SingleGaussian),
        PyDensityFieldKernel::SingleGaussian
    );
}

#[test]
fn test_force_backbone_cluster_and_overlap_enum_mappings() {
    assert_eq!(
        PyLinLogRepulsion::EdgeRepulsion.to_core(),
        LinLogRepulsion::EdgeRepulsion
    );
    assert_eq!(
        PyLinLogRepulsion::NodeRepulsion.to_core(),
        LinLogRepulsion::NodeRepulsion
    );

    assert_eq!(PyFrBackend::Auto.repr_str(), "FrBackend.Auto");
    assert_eq!(PyFrBackend::Exact.repr_str(), "FrBackend.Exact");
    assert_eq!(PyFrBackend::BarnesHut.repr_str(), "FrBackend.BarnesHut");
    assert_eq!(PyFrBackend::Grid.repr_str(), "FrBackend.Grid");

    assert_eq!(
        PyBackboneLayoutMode::StressMajorization.to_core(),
        BackboneLayoutMode::StressMajorization
    );
    assert_eq!(PyBackboneLayoutMode::Sgd.to_core(), BackboneLayoutMode::Sgd);

    assert_eq!(
        PyClusterRefineMethod::Kmeans.to_core(),
        ClusterRefineMethod::Kmeans
    );
    assert_eq!(
        PyClusterRefineMethod::Hac.to_core(),
        ClusterRefineMethod::Hac
    );

    assert_eq!(
        PyGibBoxLayoutMode::SquarifiedTreemap.to_core(),
        GibBoxLayoutMode::SquarifiedTreemap
    );
    assert_eq!(
        PyGibBoxLayoutMode::ForceDirected.to_core(),
        GibBoxLayoutMode::ForceDirected
    );

    assert_eq!(PyGibIntraLayoutMode::Fr.to_core(), GibIntraLayoutMode::Fr);
    assert_eq!(
        PyGibIntraLayoutMode::SgdFull.to_core(),
        GibIntraLayoutMode::SgdFull
    );
    assert_eq!(
        PyGibIntraLayoutMode::YifanHu.to_core(),
        GibIntraLayoutMode::YifanHu
    );

    assert_eq!(PyForbidVariant::Forbid.to_core(), ForbidVariant::Forbid);
    assert_eq!(
        PyForbidVariant::ForbidPrime.to_core(),
        ForbidVariant::ForbidPrime
    );
    assert_eq!(
        PyForbidVariant::SparseForbid.to_core(),
        ForbidVariant::SparseForbid
    );
}

#[test]
fn test_baseline_and_sfc_enum_mappings() {
    assert_eq!(
        PyOrtmannPivotStrategy::KmeansSp.to_core(),
        OrtmannPivotStrategy::KMeansSp
    );
    assert_eq!(
        PyOrtmannPivotStrategy::MaxminRandomSp.to_core(),
        OrtmannPivotStrategy::MaxMinRandomSp
    );
    assert_eq!(
        PyOrtmannPivotStrategy::MaxminSp.to_core(),
        OrtmannPivotStrategy::MaxMinSp
    );

    assert_eq!(
        PyGraphCneObjective::InfoNce.to_core(),
        GraphCneObjective::InfoNce
    );
    assert_eq!(
        PyGraphCneObjective::NegTSne.to_core(),
        GraphCneObjective::NegTSne
    );

    assert_eq!(
        PySelWeightMapping::Sigmoid.to_core(),
        SelWeightMapping::Sigmoid
    );
    assert_eq!(
        PySelWeightMapping::Linear.to_core(),
        SelWeightMapping::Linear
    );
    assert_eq!(PySelWeightMapping::Tanh.to_core(), SelWeightMapping::Tanh);
    assert_eq!(
        PySelWeightMapping::CustomLogistic.to_core(),
        SelWeightMapping::CustomLogistic
    );
    assert_eq!(
        PySelWeightMapping::Binary.to_core(),
        SelWeightMapping::Binary
    );

    assert_eq!(PySelLayoutBackend::Fr.to_core(), SelLayoutBackend::Fr);
    assert_eq!(PySelLayoutBackend::TFdp.to_core(), SelLayoutBackend::TFdp);

    assert_eq!(PySfcCurveKind::Hilbert.to_core(), SfcCurveKind::Hilbert);
    assert_eq!(PySfcCurveKind::Morton.to_core(), SfcCurveKind::Morton);
}
