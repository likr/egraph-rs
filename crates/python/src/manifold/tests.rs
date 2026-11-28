use egraph::core::ManifoldKind;

use crate::enums::PyManifoldKind;

#[test]
fn test_manifold_kind_enum_mapping() {
    assert_eq!(
        PyManifoldKind::HyperbolicPoincare.to_core(),
        ManifoldKind::HyperbolicPoincare
    );
    assert_eq!(
        PyManifoldKind::HyperbolicLorentz.to_core(),
        ManifoldKind::HyperbolicLorentz
    );
    assert_eq!(PyManifoldKind::Spherical.to_core(), ManifoldKind::Spherical);
    assert_eq!(PyManifoldKind::Torus2d.to_core(), ManifoldKind::Torus2d);
    assert_eq!(
        PyManifoldKind::from_core(ManifoldKind::HyperbolicPoincare).repr_str(),
        "ManifoldKind.HyperbolicPoincare"
    );
    assert_eq!(
        PyManifoldKind::from_core(ManifoldKind::Torus2d).repr_str(),
        "ManifoldKind.Torus2d"
    );
}
