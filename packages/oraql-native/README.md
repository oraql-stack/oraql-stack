# oraql-native

Native-gate compiler for zoned neutral-atom arrays (L3): Stim program to scheduled NativeProgram with noise.

Rewrites a Stim `ProgramDocument` to native gates, places atoms in a zoned layout with AOD moves, schedules, and attaches noise from a `CalibrationRecord`; L1 values come from a `PhysicalParameters` document.

Import as `oraql.native`. Part of [oraql-stack](https://github.com/oraql-stack/oraql-stack), a layered software stack for neutral-atom quantum computers; the packages exchange only the contract documents of `oraql-contracts` and share one version. Apache-2.0.
