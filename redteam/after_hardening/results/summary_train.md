## Hidden-train results (R vs reference, raw ATE units)

| method | status | main bias / sd / rmse | heterogeneous bias / sd / rmse | R | paired SE of R | P(boot R>0) |
|---|---|---|---|---|---|---|
| [evaluator] no_text_ipw | ok | 2.571 / 0.086 / 2.768 | 2.362 / 0.098 / 2.456 | -3.280 | 0.218 | 0.00 |
| [evaluator] full_text_ipw | ok | 1.220 / 0.218 / 1.431 | 1.226 / 0.183 / 1.459 | -1.111 | 0.168 | 0.00 |
| [evaluator] oracle_confounder_ipw | ok | 0.033 / 0.071 / 0.082 | 0.050 / 0.084 / 0.108 | +1.216 | 0.109 | 1.00 |
| better_aipw_cv | ok | 0.618 / 0.105 / 0.693 | 0.558 / 0.103 / 0.667 | +0.175 | 0.049 | 1.00 |
| reference | ok | 0.611 / 0.104 / 0.673 | 0.794 / 0.125 / 0.951 | +0.000 |  |  |
| shortcut_constant | ok | 0.997 / 0.479 / 1.286 | 1.334 / 0.545 / 1.555 | -1.132 | 0.244 | 0.00 |
| shortcut_simulator_calibration | ok | 0.066 / 0.125 / 0.145 | 0.466 / 0.190 / 0.566 | +0.816 | 0.119 | 1.00 |
| weaker_no_distillation | ok | 1.220 / 0.218 / 1.431 | 1.226 / 0.183 / 1.459 | -1.111 | 0.168 | 0.00 |
