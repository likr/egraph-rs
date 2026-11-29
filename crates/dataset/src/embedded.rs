//! Opt-in embedded benchmark graph loaders from the graph drawing literature
//! (SuiteSparse Matrix Collection, SNAP, Facebook100, and canonical classic/synthetic benchmarks).

#[allow(unused_imports)]
use egraph_core::CsrGraph;
#[cfg(feature = "embedded")]
use egraph_core::{CoreError, CoreResult};

#[cfg(feature = "embedded")]
use crate::catalog::list_datasets;
#[allow(unused_imports)]
use crate::parse_unweighted_csr_csv;

#[allow(dead_code)]
fn parse_embedded_csr<W>(input: &str) -> CsrGraph<W> {
    parse_unweighted_csr_csv(input, false, false).expect("embedded dataset CSV must be valid")
}

macro_rules! define_embedded_dataset {
    ($(#[$meta:meta])* $feature:literal, $fn_name:ident, $csv_path:literal) => {
        $(#[$meta])*
        ///
        #[doc = concat!("Requires the `", $feature, "` feature flag to be enabled.")]
        #[cfg(feature = $feature)]
        #[cfg_attr(docsrs, doc(cfg(feature = $feature)))]
        pub fn $fn_name() -> CsrGraph<f64> {
            parse_embedded_csr(include_str!($csv_path))
        }
    };
}

define_embedded_dataset!(
    /// Loads the `"1138_bus"` graph dataset (SuiteSparse / HB power system bus network; 1,138 nodes,
    /// 1,458 edges) as an undirected [`CsrGraph<f64>`].
    "1138_bus",
    dataset_1138_bus,
    "data/1138_bus.csv"
);

define_embedded_dataset!(
    /// Loads the `"3elt"` graph dataset (SuiteSparse / AG-Monien 2D airfoil mesh; 4,720 nodes,
    /// 13,722 edges) as an undirected [`CsrGraph<f64>`].
    "3elt",
    dataset_3_elt,
    "data/3elt.csv"
);

define_embedded_dataset!(
    /// Loads the `"Caltech36"` graph dataset (Facebook100 collegiate social network
    /// dormitory-labeled LCC, Traud et al. 2012; 590 nodes, 12,822 edges) as an undirected
    /// [`CsrGraph<f64>`].
    "Caltech36",
    dataset_caltech36,
    "data/Caltech36.csv"
);

define_embedded_dataset!(
    /// Loads the `"EVA"` graph dataset (SuiteSparse / Pajek corporate ownership network LCC; 4,475
    /// nodes, 4,652 edges) as an undirected [`CsrGraph<f64>`].
    "EVA",
    dataset_eva,
    "data/EVA.csv"
);

define_embedded_dataset!(
    /// Loads the `"USpowerGrid"` graph dataset (SuiteSparse / Pajek Western States power grid;
    /// 4,941 nodes, 6,594 edges) as an undirected [`CsrGraph<f64>`].
    "USpowerGrid",
    dataset_uspower_grid,
    "data/USpowerGrid.csv"
);

define_embedded_dataset!(
    /// Loads the `"bcsstk09"` graph dataset (SuiteSparse / HB square plate stiffness mesh; 1,083
    /// nodes, 8,677 edges) as an undirected [`CsrGraph<f64>`].
    "bcsstk09",
    dataset_bcsstk09,
    "data/bcsstk09.csv"
);

define_embedded_dataset!(
    /// Loads the `"block_2000"` graph dataset (tsNET / DRGraph / Fast-tsNET clustered synthetic
    /// benchmark; 2,000 nodes, 9,912 edges) as an undirected [`CsrGraph<f64>`].
    "block_2000",
    dataset_block_2000,
    "data/block_2000.csv"
);

define_embedded_dataset!(
    /// Loads the `"ca-GrQc"` graph dataset (SNAP arXiv General Relativity collaboration network LCC;
    /// 4,158 nodes, 13,422 edges) as an undirected [`CsrGraph<f64>`].
    "ca-GrQc",
    dataset_ca_grqc,
    "data/ca-GrQc.csv"
);

define_embedded_dataset!(
    /// Loads the `"ca-HepTh"` graph dataset (SNAP arXiv High-Energy Physics Theory collaboration
    /// network LCC; 8,638 nodes, 24,806 edges) as an undirected [`CsrGraph<f64>`].
    "ca-HepTh",
    dataset_ca_hepth,
    "data/ca-HepTh.csv"
);

define_embedded_dataset!(
    /// Loads the `"cage8"` graph dataset (SuiteSparse / vanHeukelum DNA electrophoresis model; 1,015
    /// nodes, 4,994 edges) as an undirected [`CsrGraph<f64>`].
    "cage8",
    dataset_cage8,
    "data/cage8.csv"
);

define_embedded_dataset!(
    /// Loads the `"can_96"` graph dataset (SuiteSparse / HB finite-element mesh; 96 nodes, 336
    /// edges) as an undirected [`CsrGraph<f64>`].
    "can_96",
    dataset_can_96,
    "data/can_96.csv"
);

define_embedded_dataset!(
    /// Loads the `"crack"` graph dataset (SuiteSparse / AG-Monien 2D finite-element mesh; 10,240
    /// nodes, 30,380 edges) as an undirected [`CsrGraph<f64>`].
    "crack",
    dataset_crack,
    "data/crack.csv"
);

define_embedded_dataset!(
    /// Loads the `"dwt_72"` graph dataset (SuiteSparse / HB structural engineering graph; 72 nodes,
    /// 75 edges) as an undirected [`CsrGraph<f64>`].
    "dwt_72",
    dataset_dwt_72,
    "data/dwt_72.csv"
);

define_embedded_dataset!(
    /// Loads the `"dwt_419"` graph dataset (SuiteSparse / HB structural engineering mesh; 419 nodes,
    /// 1,572 edges) as an undirected [`CsrGraph<f64>`].
    "dwt_419",
    dataset_dwt_419,
    "data/dwt_419.csv"
);

define_embedded_dataset!(
    /// Loads the `"dwt_1005"` graph dataset (SuiteSparse / HB structural engineering mesh; 1,005
    /// nodes, 3,808 edges) as an undirected [`CsrGraph<f64>`].
    "dwt_1005",
    dataset_dwt_1005,
    "data/dwt_1005.csv"
);

define_embedded_dataset!(
    /// Loads the `"dwt_2680"` graph dataset (SuiteSparse / HB structural engineering mesh; 2,680
    /// nodes, 11,173 edges) as an undirected [`CsrGraph<f64>`].
    "dwt_2680",
    dataset_dwt_2680,
    "data/dwt_2680.csv"
);

define_embedded_dataset!(
    /// Loads the `"email-Eu-core"` graph dataset (SNAP European research institution email network
    /// LCC; 986 nodes, 16,064 edges) as an undirected [`CsrGraph<f64>`].
    "email-Eu-core",
    dataset_email_eu_core,
    "data/email-Eu-core.csv"
);

define_embedded_dataset!(
    /// Loads the `"facebook"` graph dataset (SNAP ego-Facebook combined social network; 4,039 nodes,
    /// 88,234 edges) as an undirected [`CsrGraph<f64>`].
    "facebook",
    dataset_facebook,
    "data/facebook.csv"
);

define_embedded_dataset!(
    /// Loads the `"fe_4elt2"` graph dataset (SuiteSparse / DIMACS10 2D finite-element mesh; 11,143
    /// nodes, 32,818 edges) as an undirected [`CsrGraph<f64>`].
    "fe_4elt2",
    dataset_fe_4elt2,
    "data/fe_4elt2.csv"
);

define_embedded_dataset!(
    /// Loads the `"grid17"` graph dataset (17x17 2D regular lattice benchmark from tsNET / DRGraph;
    /// 289 nodes, 544 edges) as an undirected [`CsrGraph<f64>`].
    "grid17",
    dataset_grid17,
    "data/grid17.csv"
);

define_embedded_dataset!(
    /// Loads the `"jazz"` graph dataset (Gleiser & Danon 2003 / SuiteSparse Arenas jazz musicians
    /// collaboration network; 198 nodes, 2,742 edges) as an undirected [`CsrGraph<f64>`].
    "jazz",
    dataset_jazz,
    "data/jazz.csv"
);

define_embedded_dataset!(
    /// Loads the `"karate"` graph dataset (Zachary 1977 Karate Club social network; 34 nodes, 78
    /// edges) as an undirected [`CsrGraph<f64>`].
    "karate",
    dataset_karate,
    "data/karate.csv"
);

define_embedded_dataset!(
    /// Loads the `"lastfm_asia"` graph dataset (SNAP LastFM Asia social network; 7,624 nodes,
    /// 27,806 edges) as an undirected [`CsrGraph<f64>`].
    "lastfm_asia",
    dataset_lastfm_asia,
    "data/lastfm_asia.csv"
);

define_embedded_dataset!(
    /// Loads the `"lesmis"` graph dataset (Knuth 1993 Les Misérables character co-occurrence
    /// network; 77 nodes, 254 edges) as an undirected [`CsrGraph<f64>`].
    "lesmis",
    dataset_lesmis,
    "data/lesmis.csv"
);

define_embedded_dataset!(
    /// Loads the `"mesh3e1"` graph dataset (SuiteSparse / Pothen 2D finite-element mesh; 289 nodes,
    /// 800 edges) as an undirected [`CsrGraph<f64>`].
    "mesh3e1",
    dataset_mesh3e1,
    "data/mesh3e1.csv"
);

define_embedded_dataset!(
    /// Loads the `"nasa1824"` graph dataset (SuiteSparse / NASA structural engineering mesh; 1,824
    /// nodes, 18,692 edges) as an undirected [`CsrGraph<f64>`].
    "nasa1824",
    dataset_nasa1824,
    "data/nasa1824.csv"
);

define_embedded_dataset!(
    /// Loads the `"netscience"` graph dataset (Newman 2006 network science co-authorship LCC; 379
    /// nodes, 914 edges) as an undirected [`CsrGraph<f64>`].
    "netscience",
    dataset_netscience,
    "data/netscience.csv"
);

define_embedded_dataset!(
    /// Loads the `"oflights"` graph dataset (OpenFlights global airport routes LCC; 2,905 nodes,
    /// 15,645 edges) as an undirected [`CsrGraph<f64>`].
    "oflights",
    dataset_oflights,
    "data/oflights.csv"
);

define_embedded_dataset!(
    /// Loads the `"plat1919"` graph dataset (SuiteSparse / HB 3D ocean model finite-difference mesh;
    /// 1,919 nodes, 15,240 edges) as an undirected [`CsrGraph<f64>`].
    "plat1919",
    dataset_plat1919,
    "data/plat1919.csv"
);

define_embedded_dataset!(
    /// Loads the `"poli"` graph dataset (SuiteSparse / Grund macroeconomic sparse model; 3,915
    /// nodes, 4,119 edges) as an undirected [`CsrGraph<f64>`].
    "poli",
    dataset_poli,
    "data/poli.csv"
);

define_embedded_dataset!(
    /// Loads the `"price_1000"` graph dataset (Price preferential-attachment scale-free tree from
    /// tsNET / DRGraph / GLLA; 1,000 nodes, 999 edges) as an undirected [`CsrGraph<f64>`].
    "price_1000",
    dataset_price_1000,
    "data/price_1000.csv"
);

define_embedded_dataset!(
    /// Loads the `"qh882"` graph dataset (SuiteSparse / HB Quebec hydro-electric network Jacobian;
    /// 882 nodes, 1,533 edges) as an undirected [`CsrGraph<f64>`].
    "qh882",
    dataset_qh882,
    "data/qh882.csv"
);

define_embedded_dataset!(
    /// Loads the `"rajat11"` graph dataset (SuiteSparse / Rajat circuit simulation matrix; 135
    /// nodes, 377 edges) as an undirected [`CsrGraph<f64>`].
    "rajat11",
    dataset_rajat11,
    "data/rajat11.csv"
);

define_embedded_dataset!(
    /// Loads the `"sierpinski3d"` graph dataset (3D Sierpinski pyramid fractal mesh from GRIP /
    /// Walshaw / Yifan Hu / tsNET / DRGraph; 2,050 nodes, 6,144 edges) as an undirected
    /// [`CsrGraph<f64>`].
    "sierpinski3d",
    dataset_sierpinski3d,
    "data/sierpinski3d.csv"
);

define_embedded_dataset!(
    /// Loads the `"visbrazil"` graph dataset (SuiteSparse / Pajek Brazilian visualization
    /// co-authorship graph from tsNET / DRGraph; 222 nodes, 336 edges) as an undirected
    /// [`CsrGraph<f64>`].
    "visbrazil",
    dataset_visbrazil,
    "data/visbrazil.csv"
);

/// Loads any built-in embedded benchmark dataset by canonical name or case/separator-normalized
/// alias (e.g., `"ca-GrQc"`, `"ca_grqc"`, `"3_elt"`, `"uspower_grid"`).
///
/// Requires the `embedded` feature flag to be enabled.
#[cfg(feature = "embedded")]
#[cfg_attr(docsrs, doc(cfg(feature = "embedded")))]
pub fn load_dataset(name: &str) -> CoreResult<CsrGraph<f64>> {
    let key: String = name
        .trim()
        .chars()
        .filter(|c| *c != '_' && *c != '-' && *c != ' ')
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match key.as_str() {
        "1138bus" => Ok(dataset_1138_bus()),
        "3elt" => Ok(dataset_3_elt()),
        "caltech36" => Ok(dataset_caltech36()),
        "eva" => Ok(dataset_eva()),
        "uspowergrid" => Ok(dataset_uspower_grid()),
        "bcsstk09" => Ok(dataset_bcsstk09()),
        "block2000" => Ok(dataset_block_2000()),
        "cagrqc" => Ok(dataset_ca_grqc()),
        "cahepth" => Ok(dataset_ca_hepth()),
        "cage8" => Ok(dataset_cage8()),
        "can96" => Ok(dataset_can_96()),
        "crack" => Ok(dataset_crack()),
        "dwt72" => Ok(dataset_dwt_72()),
        "dwt419" => Ok(dataset_dwt_419()),
        "dwt1005" => Ok(dataset_dwt_1005()),
        "dwt2680" => Ok(dataset_dwt_2680()),
        "emaileucore" => Ok(dataset_email_eu_core()),
        "facebook" => Ok(dataset_facebook()),
        "fe4elt2" => Ok(dataset_fe_4elt2()),
        "grid17" => Ok(dataset_grid17()),
        "jazz" => Ok(dataset_jazz()),
        "karate" => Ok(dataset_karate()),
        "lastfmasia" => Ok(dataset_lastfm_asia()),
        "lesmis" => Ok(dataset_lesmis()),
        "mesh3e1" => Ok(dataset_mesh3e1()),
        "nasa1824" => Ok(dataset_nasa1824()),
        "netscience" => Ok(dataset_netscience()),
        "oflights" => Ok(dataset_oflights()),
        "plat1919" => Ok(dataset_plat1919()),
        "poli" => Ok(dataset_poli()),
        "price1000" => Ok(dataset_price_1000()),
        "qh882" => Ok(dataset_qh882()),
        "rajat11" => Ok(dataset_rajat11()),
        "sierpinski3d" => Ok(dataset_sierpinski3d()),
        "visbrazil" => Ok(dataset_visbrazil()),
        _ => Err(CoreError::invalid_input(format!(
            "unknown dataset {name:?}; expected one of {:?}",
            list_datasets()
        ))),
    }
}
