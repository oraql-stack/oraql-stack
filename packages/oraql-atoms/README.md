# oraql-atoms

Neutral-atom device profiles (L1) and pulse-level noise models with Pauli twirling (L2).

L1: published device profiles with units and provenance (`oraql.physical`). L2: a four-level atom Lindblad model of the native gates, twirled to Pauli and loss channels, and calibration updates (`oraql.pulse`). Produces `PhysicalParameters` and `CalibrationRecord` documents.

Import as `oraql.physical, oraql.pulse`. Part of [oraql-stack](https://github.com/oraql-stack/oraql-stack), a layered software stack for neutral-atom quantum computers; the packages exchange only the contract documents of `oraql-contracts` and share one version. Apache-2.0.
