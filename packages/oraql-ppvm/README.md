# oraql-ppvm

Lowering of oraql NativePrograms to the PPVM Pauli-propagation simulator.

Lowers a `NativeProgram` to PPVM's generalized tableau, Stim-text and Pauli-sum backends, plus an independent density-matrix reference. Running needs [PPVM](https://github.com/QuEraComputing/ppvm), built from source (not the unrelated PyPI package `ppvm`).

Import as `oraql.backend`. Part of [oraql-stack](https://github.com/oraql-stack/oraql-stack), a layered software stack for neutral-atom quantum computers; the packages exchange only the contract documents of `oraql-contracts` and share one version. Apache-2.0.
