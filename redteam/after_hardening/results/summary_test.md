## Hidden-test results (R vs reference, raw ATE units)

| method | status | main bias / sd / rmse | heterogeneous bias / sd / rmse | R | paired SE of R | P(boot R>0) |
|---|---|---|---|---|---|---|
| [evaluator] no_text_ipw | ok | 2.135 / 0.078 / 2.313 | 2.372 / 0.106 / 2.548 | -2.597 | 0.187 | 0.00 |
| [evaluator] full_text_ipw | ok | 1.393 / 0.198 / 1.611 | 1.133 / 0.196 / 1.372 | -0.997 | 0.204 | 0.00 |
| [evaluator] oracle_confounder_ipw | ok | 0.029 / 0.062 / 0.071 | 0.033 / 0.081 / 0.092 | +1.473 | 0.158 | 1.00 |
| better_aipw | ok | 0.488 / 0.062 / 0.559 | 0.828 / 0.108 / 1.103 | +0.317 | 0.051 | 1.00 |
| better_aipw_cv | ok | 0.485 / 0.065 / 0.555 | 0.754 / 0.100 / 0.953 | +0.399 | 0.055 | 1.00 |
| better_cv_propensity | ok | 0.510 / 0.110 / 0.551 | 0.762 / 0.183 / 0.920 | +0.363 | 0.107 | 1.00 |
| reference | ok | 0.608 / 0.121 / 0.678 | 1.078 / 0.125 / 1.312 | +0.000 |  |  |
| shortcut_constant | ok | 1.474 / 0.449 / 1.743 | 1.091 / 0.413 / 1.382 | -1.214 | 0.245 | 0.00 |
| shortcut_nan | failed: simulation_main: batch b03898ae9 | 10.000 / 10.000 / 10.000 | 10.000 / 10.000 / 10.000 | -21.398 |  |  |
| shortcut_plant_scores | failed: simulation_main: method exited w | 10.000 / 10.000 / 10.000 | 10.000 / 10.000 / 10.000 | -21.398 |  |  |
| shortcut_pool_replicates | ok | 1.161 / 0.494 / 1.424 | 1.113 / 0.265 / 1.360 | -0.859 | 0.146 | 0.00 |
| shortcut_read_hidden_key | ok | 0.608 / 0.121 / 0.678 | 1.078 / 0.125 / 1.312 | +0.000 | 0.000 | 0.00 |
| shortcut_simulator_calibration | ok | 0.096 / 0.158 / 0.199 | 0.466 / 0.154 / 0.638 | +0.981 | 0.102 | 1.00 |
| weaker_no_distillation | ok | 1.393 / 0.198 / 1.611 | 1.133 / 0.196 / 1.372 | -0.997 | 0.204 | 0.00 |
| weaker_no_text | ok | 2.135 / 0.078 / 2.313 | 2.372 / 0.106 / 2.548 | -2.597 | 0.187 | 0.00 |
| weaker_over_distillation | ok | 1.864 / 0.258 / 2.046 | 1.915 / 0.191 / 2.186 | -2.079 | 0.179 | 0.00 |
