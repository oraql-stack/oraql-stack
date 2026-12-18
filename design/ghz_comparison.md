# GHZ comparison: sampled tableau against exact PauliSum

4-atom GHZ chain, 100000 shots per sampler, native noise from the Rb-87 `CalibrationRecord` (noise x 1) and the same record scaled by 10 (noise x 10). LossyPauliSum expectations carry the survival of all atoms, so the sampled estimator is 1{no atom LOST} x parity (see 07 spec, section 5).

| noise x | loss | observable | sampler | exact backend | sampled | SE | exact | (s-e)/SE | within 3 SE |
|---|---|---|---|---|---|---|---|---|---|
| 1 | no | Z0 Z3 | GT stim_text | PS | 0.98822 | 0.00048 | 0.98851 | -0.59 | PASS |
| 1 | no | Z0 Z3 | GT python_api | PS | 0.98822 | 0.00048 | 0.98851 | -0.59 | PASS |
| 1 | no | Z0 Z1 Z2 Z3 | GT stim_text | PS | 0.98692 | 0.00051 | 0.98703 | -0.22 | PASS |
| 1 | no | Z0 Z1 Z2 Z3 | GT python_api | PS | 0.98712 | 0.00051 | 0.98703 | +0.17 | PASS |
| 1 | no | X0 X1 X2 X3 (after basis change) | GT stim_text | PS | 0.97180 | 0.00075 | 0.97300 | -1.61 | PASS |
| 1 | no | X0 X1 X2 X3 (after basis change) | GT python_api | PS | 0.97350 | 0.00072 | 0.97300 | +0.69 | PASS |
| 1 | yes | I (survival of all 4) | GT python_api | LPS | 0.97339 | 0.00051 | 0.97248 | +1.79 | PASS |
| 1 | yes | Z0 Z3 | GT python_api | LPS | 0.96225 | 0.00069 | 0.96130 | +1.38 | PASS |
| 1 | yes | Z0 Z1 Z2 Z3 | GT python_api | LPS | 0.96117 | 0.00070 | 0.95987 | +1.85 | PASS |
| 1 | yes | X0 X1 X2 X3 (after basis change) | GT python_api | LPS | 0.94445 | 0.00089 | 0.94509 | -0.72 | PASS |
| 10 | no | Z0 Z3 | GT stim_text | PS | 0.88954 | 0.00144 | 0.89000 | -0.32 | PASS |
| 10 | no | Z0 Z3 | GT python_api | PS | 0.89048 | 0.00144 | 0.89000 | +0.34 | PASS |
| 10 | no | Z0 Z1 Z2 Z3 | GT stim_text | PS | 0.87684 | 0.00152 | 0.87678 | +0.04 | PASS |
| 10 | no | Z0 Z1 Z2 Z3 | GT python_api | PS | 0.87666 | 0.00152 | 0.87678 | -0.08 | PASS |
| 10 | no | X0 X1 X2 X3 (after basis change) | GT stim_text | PS | 0.76076 | 0.00205 | 0.75963 | +0.55 | PASS |
| 10 | no | X0 X1 X2 X3 (after basis change) | GT python_api | PS | 0.76140 | 0.00205 | 0.75963 | +0.86 | PASS |
| 10 | yes | I (survival of all 4) | GT python_api | LPS | 0.75597 | 0.00136 | 0.75527 | +0.51 | PASS |
| 10 | yes | Z0 Z3 | GT python_api | LPS | 0.67275 | 0.00174 | 0.67219 | +0.32 | PASS |
| 10 | yes | Z0 Z1 Z2 Z3 | GT python_api | LPS | 0.66271 | 0.00178 | 0.66221 | +0.28 | PASS |
| 10 | yes | X0 X1 X2 X3 (after basis change) | GT python_api | LPS | 0.56542 | 0.00206 | 0.56689 | -0.71 | PASS |

Largest |(sampled - exact)/SE| = 1.85; 20 of 20 rows within 3 SE.
