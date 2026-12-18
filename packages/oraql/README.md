# oraql

The oraql neutral-atom stack in one install. This package has no code of its own: it installs every `oraql-*` package at the same version.

| Package | Import |
|---|---|
| `oraql-contracts` | `oraql.contracts` |
| `oraql-atoms` | `oraql.physical`, `oraql.pulse` |
| `oraql-native` | `oraql.native` |
| `oraql-qec` | `oraql.circuit`, `oraql.logical` |
| `oraql-ppvm` | `oraql.backend` |
| `oraql-lab` | `oraql.lab` |

The extras `mcp`, `pulser` and `validate` are those of `oraql-lab`, so `pip install "oraql[pulser]"` is the same as installing everything plus `oraql-lab[pulser]`. PPVM is not on PyPI under its own name (the PyPI package `ppvm` is unrelated); build it from source as described in the [PPVM notes](https://github.com/oraql-stack/oraql-stack/blob/main/docs/ppvm.md).

Part of [oraql-stack](https://github.com/oraql-stack/oraql-stack), a layered software stack for neutral-atom quantum computers. Apache-2.0.
