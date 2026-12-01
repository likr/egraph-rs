//! Configuration types for `fCoSE` (Balcı & Doğrusöz, 2022).

use egraph::layout::{CompoundNodeBounds, FcoseConfig};
use pyo3::prelude::*;

use crate::enums::{PyCoseRepulsionBackend, PyFcoseQuality};
use crate::errors::core_error_to_py;
use crate::ffi_convert::{StrictF64, StrictU64, StrictUsize};

use super::compound::{f64_to_f32_checked, validate_non_negative_f64};

/// Configuration parameters for `FcoseDraftGenerator` and `FcoseSolver` (Balcı & Doğrusöz, 2022).
#[pyclass(name = "FcoseConfig", module = "egraph._core", from_py_object)]
#[derive(Clone, Debug)]
pub struct PyFcoseConfig {
    pub(crate) core: FcoseConfig<f64>,
    pub(crate) padding: f64,
    pub(crate) default_node_width: f64,
    pub(crate) default_node_height: f64,
}

impl Default for PyFcoseConfig {
    fn default() -> Self {
        Self {
            core: FcoseConfig::default(),
            padding: CompoundNodeBounds::<f64>::default_padding(),
            default_node_width: CompoundNodeBounds::<f64>::default_node_width(),
            default_node_height: CompoundNodeBounds::<f64>::default_node_height(),
        }
    }
}

impl PyFcoseConfig {
    pub(crate) fn to_core_f32(&self) -> PyResult<FcoseConfig<f32>> {
        let cfg = FcoseConfig::<f32>::from_quality(self.core.quality)
            .with_seed(self.core.seed)
            .with_max_iterations(self.core.max_iterations)
            .with_sampling_size(self.core.sampling_size)
            .with_use_spectral_init(self.core.use_spectral_init)
            .with_ideal_edge_length(f64_to_f32_checked(
                self.core.ideal_edge_length,
                "ideal_edge_length",
            )?)
            .with_nesting_factor(f64_to_f32_checked(
                self.core.nesting_factor,
                "nesting_factor",
            )?)
            .with_edge_elasticity(f64_to_f32_checked(
                self.core.edge_elasticity,
                "edge_elasticity",
            )?)
            .with_repulsion_strength(f64_to_f32_checked(
                self.core.repulsion_strength,
                "repulsion_strength",
            )?)
            .with_repulsion_range(f64_to_f32_checked(
                self.core.repulsion_range,
                "repulsion_range",
            )?)
            .with_gravity_strength(f64_to_f32_checked(
                self.core.gravity_strength,
                "gravity_strength",
            )?)
            .with_compound_gravity_strength(f64_to_f32_checked(
                self.core.compound_gravity_strength,
                "compound_gravity_strength",
            )?)
            .with_initial_temperature(f64_to_f32_checked(
                self.core.initial_temperature,
                "initial_temperature",
            )?)
            .with_phase3_temperature_factor(f64_to_f32_checked(
                self.core.phase3_temperature_factor,
                "phase3_temperature_factor",
            )?)
            .with_cooling_factor(f64_to_f32_checked(
                self.core.cooling_factor,
                "cooling_factor",
            )?)
            .with_convergence_threshold(f64_to_f32_checked(
                self.core.convergence_threshold,
                "convergence_threshold",
            )?)
            .with_max_displacement(f64_to_f32_checked(
                self.core.max_displacement,
                "max_displacement",
            )?)
            .with_repulsion_backend(self.core.repulsion_backend);
        cfg.validate().map_err(core_error_to_py)?;
        Ok(cfg)
    }
}

#[pymethods]
impl PyFcoseConfig {
    /// Construct and validate an `FcoseConfig` object.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(
        signature = (
            *,
            quality = None,
            seed = StrictU64(FcoseConfig::<f64>::default().seed),
            max_iterations = None,
            sampling_size = None,
            use_spectral_init = FcoseConfig::<f64>::default().use_spectral_init,
            ideal_edge_length = StrictF64(FcoseConfig::<f64>::default().ideal_edge_length),
            nesting_factor = StrictF64(FcoseConfig::<f64>::default().nesting_factor),
            edge_elasticity = StrictF64(FcoseConfig::<f64>::default().edge_elasticity),
            repulsion_strength = StrictF64(FcoseConfig::<f64>::default().repulsion_strength),
            repulsion_range = StrictF64(FcoseConfig::<f64>::default().repulsion_range),
            gravity_strength = StrictF64(FcoseConfig::<f64>::default().gravity_strength),
            compound_gravity_strength = StrictF64(FcoseConfig::<f64>::default().compound_gravity_strength),
            initial_temperature = StrictF64(FcoseConfig::<f64>::default().initial_temperature),
            phase3_temperature_factor = StrictF64(FcoseConfig::<f64>::default().phase3_temperature_factor),
            cooling_factor = None,
            convergence_threshold = None,
            max_displacement = StrictF64(FcoseConfig::<f64>::default().max_displacement),
            padding = StrictF64(CompoundNodeBounds::<f64>::default_padding()),
            default_node_width = StrictF64(CompoundNodeBounds::<f64>::default_node_width()),
            default_node_height = StrictF64(CompoundNodeBounds::<f64>::default_node_height()),
            repulsion_backend = None
        ),
        text_signature = "(*, quality=None, seed=42, max_iterations=None, sampling_size=None, use_spectral_init=True, ideal_edge_length=50.0, nesting_factor=10.0, edge_elasticity=100.0, repulsion_strength=4500.0, repulsion_range=350.0, gravity_strength=0.4, compound_gravity_strength=1.5, initial_temperature=100.0, phase3_temperature_factor=0.2, cooling_factor=None, convergence_threshold=None, max_displacement=100.0, padding=10.0, default_node_width=30.0, default_node_height=30.0, repulsion_backend=None)"
    )]
    fn new(
        quality: Option<PyFcoseQuality>,
        seed: StrictU64,
        max_iterations: Option<StrictUsize>,
        sampling_size: Option<StrictUsize>,
        use_spectral_init: bool,
        ideal_edge_length: StrictF64,
        nesting_factor: StrictF64,
        edge_elasticity: StrictF64,
        repulsion_strength: StrictF64,
        repulsion_range: StrictF64,
        gravity_strength: StrictF64,
        compound_gravity_strength: StrictF64,
        initial_temperature: StrictF64,
        phase3_temperature_factor: StrictF64,
        cooling_factor: Option<StrictF64>,
        convergence_threshold: Option<StrictF64>,
        max_displacement: StrictF64,
        padding: StrictF64,
        default_node_width: StrictF64,
        default_node_height: StrictF64,
        repulsion_backend: Option<PyCoseRepulsionBackend>,
    ) -> PyResult<Self> {
        let pad = validate_non_negative_f64(padding.0, "FcoseConfig::padding")?;
        let def_w =
            validate_non_negative_f64(default_node_width.0, "FcoseConfig::default_node_width")?;
        let def_h =
            validate_non_negative_f64(default_node_height.0, "FcoseConfig::default_node_height")?;
        let q = quality.unwrap_or(PyFcoseQuality::Default).to_core();
        let backend = repulsion_backend
            .unwrap_or(PyCoseRepulsionBackend::Grid)
            .to_core();
        let mut core = FcoseConfig::from_quality(q)
            .with_seed(seed.0)
            .with_use_spectral_init(use_spectral_init)
            .with_ideal_edge_length(ideal_edge_length.0)
            .with_nesting_factor(nesting_factor.0)
            .with_edge_elasticity(edge_elasticity.0)
            .with_repulsion_strength(repulsion_strength.0)
            .with_repulsion_range(repulsion_range.0)
            .with_gravity_strength(gravity_strength.0)
            .with_compound_gravity_strength(compound_gravity_strength.0)
            .with_initial_temperature(initial_temperature.0)
            .with_phase3_temperature_factor(phase3_temperature_factor.0)
            .with_max_displacement(max_displacement.0)
            .with_repulsion_backend(backend);
        if let Some(m) = max_iterations {
            core = core.with_max_iterations(m.0);
        }
        if let Some(s) = sampling_size {
            core = core.with_sampling_size(s.0);
        }
        if let Some(c) = cooling_factor {
            core = core.with_cooling_factor(c.0);
        }
        if let Some(t) = convergence_threshold {
            core = core.with_convergence_threshold(t.0);
        }
        core.validate().map_err(core_error_to_py)?;
        Ok(Self {
            core,
            padding: pad,
            default_node_width: def_w,
            default_node_height: def_h,
        })
    }

    #[getter]
    fn quality(&self) -> PyFcoseQuality {
        PyFcoseQuality::from_core(self.core.quality)
    }
    #[getter]
    fn seed(&self) -> u64 {
        self.core.seed
    }
    #[getter]
    fn max_iterations(&self) -> usize {
        self.core.max_iterations
    }
    #[getter]
    fn sampling_size(&self) -> usize {
        self.core.sampling_size
    }
    #[getter]
    fn use_spectral_init(&self) -> bool {
        self.core.use_spectral_init
    }
    #[getter]
    fn ideal_edge_length(&self) -> f64 {
        self.core.ideal_edge_length
    }
    #[getter]
    fn nesting_factor(&self) -> f64 {
        self.core.nesting_factor
    }
    #[getter]
    fn edge_elasticity(&self) -> f64 {
        self.core.edge_elasticity
    }
    #[getter]
    fn repulsion_strength(&self) -> f64 {
        self.core.repulsion_strength
    }
    #[getter]
    fn repulsion_range(&self) -> f64 {
        self.core.repulsion_range
    }
    #[getter]
    fn gravity_strength(&self) -> f64 {
        self.core.gravity_strength
    }
    #[getter]
    fn compound_gravity_strength(&self) -> f64 {
        self.core.compound_gravity_strength
    }
    #[getter]
    fn initial_temperature(&self) -> f64 {
        self.core.initial_temperature
    }
    #[getter]
    fn phase3_temperature_factor(&self) -> f64 {
        self.core.phase3_temperature_factor
    }
    #[getter]
    fn cooling_factor(&self) -> f64 {
        self.core.cooling_factor
    }
    #[getter]
    fn convergence_threshold(&self) -> f64 {
        self.core.convergence_threshold
    }
    #[getter]
    fn max_displacement(&self) -> f64 {
        self.core.max_displacement
    }
    #[getter]
    fn padding(&self) -> f64 {
        self.padding
    }
    #[getter]
    fn default_node_width(&self) -> f64 {
        self.default_node_width
    }
    #[getter]
    fn default_node_height(&self) -> f64 {
        self.default_node_height
    }
    #[getter]
    fn repulsion_backend(&self) -> PyCoseRepulsionBackend {
        PyCoseRepulsionBackend::from_core(self.core.repulsion_backend)
    }

    fn __repr__(&self) -> String {
        format!(
            "FcoseConfig(quality={}, seed={}, max_iterations={}, sampling_size={}, use_spectral_init={})",
            self.quality().repr_str(),
            self.core.seed,
            self.core.max_iterations,
            self.core.sampling_size,
            self.core.use_spectral_init
        )
    }
}
