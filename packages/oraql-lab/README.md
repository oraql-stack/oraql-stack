# oraql-lab

Research runner for the oraql neutral-atom stack: bring your own CZ pulses and codes, sweep them with sinter, sample with PPVM.

A pulse is a Pulser sequence (JSON abstract representation), a `CZProtocol` class in your own package referenced as `"package.module:Name"`, or a built-in protocol. A code is a registered name or a `MemorySpec` factory referenced the same way. `oraql.lab.sinter_ppvm.task(...)` turns one choice into a `sinter.Task`, and `PPVMSampler` samples it with PPVM and decodes it with the code's decoder, so `sinter.collect` and `sinter plot` do the sweeping, caching and plotting.

Import as `oraql.lab`. Part of [oraql-stack](https://github.com/oraql-stack/oraql-stack); see docs/research.md there. Running needs [PPVM](https://github.com/QuEraComputing/ppvm) built from source. Apache-2.0.
