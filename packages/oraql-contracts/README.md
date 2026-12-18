# oraql-contracts

JSON Schema contracts between the layers of the oraql neutral-atom stack: schemas, examples, validation.

The documents the other `oraql-*` packages exchange (`PhysicalParameters`, `CalibrationRecord`, `NativeProgram`, `LogicalLowering`, ...), as JSON Schema 2020-12 files with one example each, and `oraql.contracts.schema` to validate them.

Import as `oraql.contracts`. Part of [oraql-stack](https://github.com/oraql-stack/oraql-stack), a layered software stack for neutral-atom quantum computers; the packages exchange only the contract documents of `oraql-contracts` and share one version. Apache-2.0.
