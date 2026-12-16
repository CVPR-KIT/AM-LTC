# Attribution

- The AM-LTC implementation follows Sections 3 and 4 of *Memory-Induced Attractor Dynamics in Liquid Time-Constant Networks*. The Table 3 configuration comes from `brain_inspired_network/src/brain_models/attractor_manifold.py` (SHA-256 `d6dc50bb428ef157f2658d1416df991c4c2809d3ed828e07af5cd0bb60dc2f8a`). The shared sequence trainer and named benchmark loaders come from the project's experiment stack.
- The LTC cell is based on the upstream implementation. [Upstream LTC code](https://github.com/raminmh/liquid_time_constant_networks) · [Hasani et al., AAAI 2021](https://doi.org/10.1609/AAAI.v35i9.16936) · [Upstream Apache-2.0 text](LICENSES/Apache-2.0.txt)
- Multihead retrieval uses the separately installed [Hopfield layers](https://github.com/ml-jku/hopfield-layers) package at the experiment environment's pinned revision.
- The AM-LTC authors' repository-wide release license is pending selection.
