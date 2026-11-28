use egraph::clustering::LeidenObjective;

use crate::enums::PyLeidenObjective;

#[test]
fn test_leiden_objective_enum_mapping() {
    assert_eq!(
        PyLeidenObjective::Modularity.to_core(),
        LeidenObjective::Modularity
    );
    assert_eq!(PyLeidenObjective::Cpm.to_core(), LeidenObjective::Cpm);
    assert_eq!(
        PyLeidenObjective::from_core(LeidenObjective::Cpm),
        PyLeidenObjective::Cpm
    );
}
