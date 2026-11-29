// Unified bibliographic citations matching docs/PAPER_MAPPING.md verbatim.
// Each entry pairs one implementation with one authoritative publication.

export const CITATIONS = {
  tsnet: {
    short: "Kruiger et al. (2017)",
    full: 'Kruiger, J. F., Rauber, P. E., Martins, R. M., Kerren, A., Kobourov, S., & Telea, A. C. (2017). "Graph Layouts by t-SNE." Computer Graphics Forum, 36(3), 283–294.',
  },
  tFdp: {
    short: "Zhong et al. (2024)",
    full: 'Zhong, F., Xue, M., Zhang, J., Zhang, F., Ban, R., Deussen, O., & Wang, Y. (2024). "Force-Directed Graph Layouts Revisited: A New Force Based on the t-Distribution." IEEE Transactions on Visualization and Computer Graphics, 30(7), 3650–3663.',
  },
  ibUmap: {
    short: "Chen et al. (2026)",
    full: 'Chen, B., Xue, Y., Paetzold, P., Wang, Y., & Deussen, O. (2026). "ibUMAP: Coherent and Scalable Field Evaluation for UMAP Optimization." arXiv:2610.01445.',
  },
  gumap: {
    short: "Meidiana & Hong (2025)",
    full: 'Meidiana, A., & Hong, S.-H. (2025). "SS-GUMAP, SL-GUMAP, SSSL-GUMAP: Fast UMAP Algorithms for Large Graph Drawing." arXiv:2509.19703.',
  },
  snapTFdp: {
    short: "Chen et al. (2026)",
    full: 'Chen, X., Hou, S., Wang, Y., Xue, M., Feng, Z., Deussen, O., Huang, W., & Wang, Y. (2026). "SNAP-tFDP: Massively Scalable Graph Layouts via Sparse Negative Sampling." arXiv:2608.01907.',
  },
  forceAtlas2: {
    short: "Jacomy et al. (2014)",
    full: 'Jacomy, M., Venturini, T., Heymann, S., & Bastian, M. (2014). "ForceAtlas2, a Continuous Graph Layout Algorithm for Handy Network Visualization Designed for the Gephi Software." PLOS ONE, 9(6), e98679.',
  },
  sgdFull: {
    short: "Zheng et al. (2019)",
    full: 'Zheng, J. X., Pawar, S., & Goodman, D. F. M. (2019). "Graph Drawing by Stochastic Gradient Descent." IEEE Transactions on Visualization and Computer Graphics, 25(9), 2738–2748.',
  },
  sgdRandomPair: {
    short: "Onoue (2026)",
    full: 'Onoue, Y. (2026). "Graph Drawing Stress Model with Resistance Distances." IEEE Transactions on Visualization and Computer Graphics, 32(6), 4710–4719.',
  },
  sgdOrtmann: {
    short: "Ortmann et al. (2016)",
    full: 'Ortmann, M., Klimenta, M., & Brandes, U. (2016). "A Sparse Stress Model." Graph Drawing and Network Visualization (GD 2016), LNCS 9801, 18–32.',
  },
  sgdOmega: {
    short: "Onoue (2026)",
    full: 'Onoue, Y. (2026). "Graph Drawing Stress Model with Resistance Distances." IEEE Transactions on Visualization and Computer Graphics, 32(6), 4710–4719.',
  },
  kamadaKawai: {
    short: "Kamada & Kawai (1989)",
    full: 'Kamada, T., & Kawai, S. (1989). "An Algorithm for Drawing General Undirected Graphs." Information Processing Letters, 31(1), 7–15.',
  },
  stressMajorization: {
    short: "Gansner et al. (2005)",
    full: 'Gansner, E. R., Koren, Y., & North, S. C. (2005). "Graph Drawing by Stress Majorization." Graph Drawing (GD 2004), LNCS 3383, 239–250.',
  },
  classicalMds: {
    short: "Torgerson (1952)",
    full: 'Torgerson, W. S. (1952). "Multidimensional Scaling: I. Theory and Method." Psychometrika, 17(4), 401–419.',
  },
  pivotMds: {
    short: "Brandes & Pich (2007)",
    full: 'Brandes, U., & Pich, C. (2007). "Eigensolver Methods for Progressive Multidimensional Scaling of Large Data." Graph Drawing (GD 2006), LNCS 4372, 42–53.',
  },
  hde: {
    short: "Harel & Koren (2004)",
    full: 'Harel, D., & Koren, Y. (2004). "Graph Drawing by High-Dimensional Embedding." Journal of Graph Algorithms and Applications, 8(2), 195–214.',
  },
  rdMds: {
    short: "Onoue (2026)",
    full: 'Onoue, Y. (2026). "Graph Drawing Stress Model with Resistance Distances." IEEE Transactions on Visualization and Computer Graphics, 32(6), 4710–4719.',
  },
  korenSpectral: {
    short: "Koren (2005)",
    full: 'Koren, Y. (2005). "Drawing Graphs by Eigenvectors: Theory and Practice." Computers & Mathematics with Applications, 49(11–12), 1867–1888.',
  },
  edgeBundling: {
    short: "Holten & van Wijk (2009)",
    full: 'Holten, D., & van Wijk, J. J. (2009). "Force-Directed Edge Bundling for Graph Visualization." Computer Graphics Forum, 28(3), 983–990.',
  },
  prism: {
    short: "Gansner & Hu (2010)",
    full: 'Gansner, E. R., & Hu, Y. (2010). "Efficient, Proximity-Preserving Node Overlap Removal." Journal of Graph Algorithms and Applications, 14(1), 53–74.',
  },
  forbid: {
    short: "Giovannangeli et al. (2023)",
    full: 'Giovannangeli, L., Lalanne, F., Giot, R., & Bourqui, R. (2023). "FORBID: Fast Overlap Removal By stochastic gradIent Descent for Graph Drawing." Graph Drawing and Network Visualization (GD 2022), LNCS 13764, 152–166.',
  },
  gtree: {
    short: "Nachmanson et al. (2016)",
    full: 'Nachmanson, L., Nocaj, A., Bereg, S., Zhang, L., & Holroyd, A. (2016). "Node Overlap Removal by Growing a Tree." Graph Drawing and Network Visualization (GD 2016), LNCS 9801, 33–43.',
  },
  groupInABox: {
    short: "Rodrigues et al. (2011)",
    full: 'Rodrigues, E. M., Milić-Frayling, N., Smith, M. A., Shneiderman, B., & Hansen, D. L. (2011). "Group-in-a-Box Layout for Multi-Faceted Analysis of Communities." IEEE International Conference on Social Computing (SocialCom 2011), 354–361.',
  },
  simmelianBackbone: {
    short: "Nocaj et al. (2015)",
    full: 'Nocaj, A., Ortmann, M., & Brandes, U. (2015). "Untangling the Hairballs of Multi-Centered, Small-World Online Social Media Networks." Journal of Graph Algorithms and Applications, 19(2), 595–618.',
  },
  hyperbolicPoincare: {
    short: "Nickel & Kiela (2017)",
    full: 'Nickel, M., & Kiela, D. (2017). "Poincaré Embeddings for Learning Hierarchical Representations." Advances in Neural Information Processing Systems (NIPS 2017), 30, 6338–6347.',
  },
  sphericalS2: {
    short: "Kobourov & Wampler (2005)",
    full: 'Kobourov, S. G., & Wampler, K. (2005). "Non-Euclidean Spring Embedders." IEEE Transactions on Visualization and Computer Graphics, 11(6), 757–767.',
  },
  torus2d: {
    short: "Chen et al. (2020)",
    full: 'Chen, K.-T., Dwyer, T., Marriott, K., & Bach, B. (2020). "DoughNets: Visualising Networks Using Torus Wrapping." Proceedings of the 2020 CHI Conference on Human Factors in Computing Systems (CHI 2020), 1–11.',
  },
};
