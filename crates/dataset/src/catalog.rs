//! Built-in dataset catalog and metadata lookup for `egraph-dataset`.

/// Static metadata describing a built-in embedded dataset.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetInfo {
    /// Canonical dataset identifier returned by [`list_datasets`].
    pub name: &'static str,
    /// Number of vertices in the dataset.
    pub num_nodes: usize,
    /// Number of undirected edges in the dataset.
    pub num_edges: usize,
    /// Source collection or benchmark origin.
    pub source: &'static str,
    /// Concise topological summary.
    pub description: &'static str,
}

const DATASET_NAMES: &[&str] = &[
    "1138_bus",
    "3elt",
    "Caltech36",
    "EVA",
    "USpowerGrid",
    "bcsstk09",
    "block_2000",
    "ca-GrQc",
    "ca-HepTh",
    "cage8",
    "can_96",
    "crack",
    "dwt_1005",
    "dwt_2680",
    "dwt_419",
    "dwt_72",
    "email-Eu-core",
    "facebook",
    "fe_4elt2",
    "grid17",
    "jazz",
    "karate",
    "lastfm_asia",
    "lesmis",
    "mesh3e1",
    "nasa1824",
    "netscience",
    "oflights",
    "plat1919",
    "poli",
    "price_1000",
    "qh882",
    "rajat11",
    "sierpinski3d",
    "visbrazil",
];

const DATASET_CATALOG: &[DatasetInfo] = &[
    DatasetInfo {
        name: "1138_bus",
        num_nodes: 1138,
        num_edges: 1458,
        source: "SuiteSparse / HB",
        description: "Power system admittance bus network",
    },
    DatasetInfo {
        name: "3elt",
        num_nodes: 4720,
        num_edges: 13722,
        source: "SuiteSparse / AG-Monien",
        description: "2D finite-element airfoil triangular mesh",
    },
    DatasetInfo {
        name: "Caltech36",
        num_nodes: 590,
        num_edges: 12822,
        source: "Facebook100 (Traud et al., 2012)",
        description: "Caltech collegiate social network (dormitory-labeled LCC)",
    },
    DatasetInfo {
        name: "EVA",
        num_nodes: 4475,
        num_edges: 4652,
        source: "SuiteSparse / Pajek",
        description: "Corporate ownership network (LCC)",
    },
    DatasetInfo {
        name: "USpowerGrid",
        num_nodes: 4941,
        num_edges: 6594,
        source: "SuiteSparse / Pajek",
        description: "Western States power grid topology",
    },
    DatasetInfo {
        name: "bcsstk09",
        num_nodes: 1083,
        num_edges: 8677,
        source: "SuiteSparse / HB",
        description: "Square plate clamped structural stiffness mesh",
    },
    DatasetInfo {
        name: "block_2000",
        num_nodes: 2000,
        num_edges: 9912,
        source: "tsNET / DRGraph",
        description: "Clustered synthetic block-structure benchmark graph",
    },
    DatasetInfo {
        name: "ca-GrQc",
        num_nodes: 4158,
        num_edges: 13422,
        source: "SNAP (Leskovec & Krevl, 2014)",
        description: "arXiv General Relativity collaboration network (LCC)",
    },
    DatasetInfo {
        name: "ca-HepTh",
        num_nodes: 8638,
        num_edges: 24806,
        source: "SNAP (Leskovec & Krevl, 2014)",
        description: "arXiv High-Energy Physics Theory collaboration network (LCC)",
    },
    DatasetInfo {
        name: "cage8",
        num_nodes: 1015,
        num_edges: 4994,
        source: "SuiteSparse / vanHeukelum",
        description: "DNA electrophoresis directed-transition graph (undirected LCC)",
    },
    DatasetInfo {
        name: "can_96",
        num_nodes: 96,
        num_edges: 336,
        source: "SuiteSparse / HB",
        description: "Small symmetric finite-element mesh",
    },
    DatasetInfo {
        name: "crack",
        num_nodes: 10240,
        num_edges: 30380,
        source: "SuiteSparse / AG-Monien",
        description: "2D finite-element dual mesh around a crack",
    },
    DatasetInfo {
        name: "dwt_1005",
        num_nodes: 1005,
        num_edges: 3808,
        source: "SuiteSparse / HB",
        description: "Structural engineering finite-element mesh",
    },
    DatasetInfo {
        name: "dwt_2680",
        num_nodes: 2680,
        num_edges: 11173,
        source: "SuiteSparse / HB",
        description: "Structural engineering finite-element mesh",
    },
    DatasetInfo {
        name: "dwt_419",
        num_nodes: 419,
        num_edges: 1572,
        source: "SuiteSparse / HB",
        description: "Structural engineering finite-element mesh",
    },
    DatasetInfo {
        name: "dwt_72",
        num_nodes: 72,
        num_edges: 75,
        source: "SuiteSparse / HB",
        description: "Small structural engineering sparse graph",
    },
    DatasetInfo {
        name: "email-Eu-core",
        num_nodes: 986,
        num_edges: 16064,
        source: "SNAP (Yin et al., 2017)",
        description: "European research institution email network (LCC)",
    },
    DatasetInfo {
        name: "facebook",
        num_nodes: 4039,
        num_edges: 88234,
        source: "SNAP (Leskovec & Krevl, 2014)",
        description: "Combined ego-Facebook social circles network",
    },
    DatasetInfo {
        name: "fe_4elt2",
        num_nodes: 11143,
        num_edges: 32818,
        source: "SuiteSparse / DIMACS10",
        description: "2D four-element finite-element airfoil mesh",
    },
    DatasetInfo {
        name: "grid17",
        num_nodes: 289,
        num_edges: 544,
        source: "tsNET / DRGraph",
        description: "Regular 17x17 2D square lattice graph",
    },
    DatasetInfo {
        name: "jazz",
        num_nodes: 198,
        num_edges: 2742,
        source: "SuiteSparse / Arenas (Gleiser & Danon, 2003)",
        description: "Jazz musicians collaboration network",
    },
    DatasetInfo {
        name: "karate",
        num_nodes: 34,
        num_edges: 78,
        source: "Zachary (1977)",
        description: "Zachary's Karate Club social network",
    },
    DatasetInfo {
        name: "lastfm_asia",
        num_nodes: 7624,
        num_edges: 27806,
        source: "SNAP (Rozemberczki & Sarkar, 2020)",
        description: "LastFM Asia user mutual-follower social network",
    },
    DatasetInfo {
        name: "lesmis",
        num_nodes: 77,
        num_edges: 254,
        source: "Knuth (1993)",
        description: "Les Miserables character co-occurrence network",
    },
    DatasetInfo {
        name: "mesh3e1",
        num_nodes: 289,
        num_edges: 800,
        source: "SuiteSparse / Pothen",
        description: "2D triangular finite-element mesh",
    },
    DatasetInfo {
        name: "nasa1824",
        num_nodes: 1824,
        num_edges: 18692,
        source: "SuiteSparse / NASA",
        description: "NASA structural engineering finite-element mesh",
    },
    DatasetInfo {
        name: "netscience",
        num_nodes: 379,
        num_edges: 914,
        source: "SuiteSparse / Newman (2006)",
        description: "Network science researcher co-authorship network (LCC)",
    },
    DatasetInfo {
        name: "oflights",
        num_nodes: 2905,
        num_edges: 15645,
        source: "OpenFlights / Fast-tsNET",
        description: "Global commercial airport route network (LCC)",
    },
    DatasetInfo {
        name: "plat1919",
        num_nodes: 1919,
        num_edges: 15240,
        source: "SuiteSparse / HB",
        description: "3D finite-difference Atlantic/Indian ocean model mesh",
    },
    DatasetInfo {
        name: "poli",
        num_nodes: 3915,
        num_edges: 4119,
        source: "SuiteSparse / Grund",
        description: "Macroeconomic sparse structural model",
    },
    DatasetInfo {
        name: "price_1000",
        num_nodes: 1000,
        num_edges: 999,
        source: "tsNET / DRGraph",
        description: "Price preferential-attachment scale-free tree",
    },
    DatasetInfo {
        name: "qh882",
        num_nodes: 882,
        num_edges: 1533,
        source: "SuiteSparse / HB",
        description: "Quebec hydro-electric network Jacobian sparsity graph",
    },
    DatasetInfo {
        name: "rajat11",
        num_nodes: 135,
        num_edges: 377,
        source: "SuiteSparse / Rajat",
        description: "Circuit simulation sparse matrix graph",
    },
    DatasetInfo {
        name: "sierpinski3d",
        num_nodes: 2050,
        num_edges: 6144,
        source: "GRIP / Walshaw / tsNET",
        description: "3D Sierpinski pyramid recursive fractal mesh",
    },
    DatasetInfo {
        name: "visbrazil",
        num_nodes: 222,
        num_edges: 336,
        source: "SuiteSparse / Pajek",
        description: "Brazilian visualization community co-authorship graph",
    },
];

/// Returns the canonical names of all built-in embedded datasets.
#[inline]
pub fn list_datasets() -> &'static [&'static str] {
    DATASET_NAMES
}

/// Returns static metadata records for all built-in embedded datasets.
#[inline]
pub fn dataset_catalog() -> &'static [DatasetInfo] {
    DATASET_CATALOG
}

/// Looks up static metadata for a built-in dataset by canonical name.
#[inline]
pub fn dataset_info(name: &str) -> Option<&'static DatasetInfo> {
    DATASET_CATALOG.iter().find(|entry| entry.name == name)
}
