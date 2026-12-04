# HW5 Member 4: result tables

Global test set, 20 rounds × 5 local epochs, 3 clients, FedAvg. Mean ± standard deviation over 5 seeds. Precision, recall and F1 are macro averages. A value without ± was identical in all 5 seeds.

## T1. Tabular model: FL without DP (HW4) vs FL with DP-SGD

| configuration | epsilon | accuracy | precision | recall | f1 |
|---|---|---|---|---|---|
| FL without DP (HW4) | ∞ | 0.704 | 0.717 | 0.697 | 0.702 |
| Clipping only (C=1) | ∞ | 0.611 | 0.627 | 0.606 | 0.610 |
| FL + DP-SGD | 50 | 0.541 ± 0.024 | 0.586 ± 0.054 | 0.533 ± 0.027 | 0.529 ± 0.032 |
| FL + DP-SGD | 16 | 0.407 ± 0.029 | 0.386 ± 0.050 | 0.395 ± 0.030 | 0.364 ± 0.045 |
| FL + DP-SGD | 8 | 0.370 ± 0.035 | 0.344 ± 0.038 | 0.362 ± 0.035 | 0.328 ± 0.047 |
| FL + DP-SGD | 4 | 0.274 ± 0.051 | 0.301 ± 0.046 | 0.269 ± 0.051 | 0.230 ± 0.050 |
| FL + DP-SGD | 2 | 0.211 ± 0.031 | 0.163 ± 0.066 | 0.206 ± 0.027 | 0.166 ± 0.043 |
| FL + DP-SGD | 1 | 0.200 ± 0.024 | 0.132 ± 0.052 | 0.196 ± 0.018 | 0.145 ± 0.035 |

## T2. Image model: FL without DP vs FL with DP-SGD

| configuration | epsilon | accuracy | precision | recall | f1 |
|---|---|---|---|---|---|
| No DP: Adam, batch 16 | ∞ | 0.375 | 0.263 ± 0.002 | 0.401 | 0.306 ± 0.001 |
| No DP: DP-SGD code, noise and clipping off | ∞ | 0.362 ± 0.052 | 0.305 ± 0.059 | 0.387 ± 0.070 | 0.321 ± 0.063 |
| No DP: SGD without momentum (Member 3 'matched') | ∞ | 0.279 ± 0.011 | 0.295 ± 0.034 | 0.287 ± 0.036 | 0.225 ± 0.031 |
| Clipping only (C=1) | ∞ | 0.362 ± 0.043 | 0.315 ± 0.068 | 0.400 ± 0.051 | 0.332 ± 0.050 |
| FL + DP-SGD | 50 | 0.329 ± 0.050 | 0.296 ± 0.088 | 0.342 ± 0.067 | 0.267 ± 0.050 |
| FL + DP-SGD | 16 | 0.267 ± 0.040 | 0.173 ± 0.082 | 0.256 ± 0.051 | 0.180 ± 0.067 |
| FL + DP-SGD | 8 | 0.208 ± 0.029 | 0.058 ± 0.012 | 0.198 ± 0.013 | 0.086 ± 0.012 |
| FL + DP-SGD | 4 | 0.192 ± 0.045 | 0.095 ± 0.048 | 0.194 ± 0.032 | 0.100 ± 0.029 |
| FL + DP-SGD | 1 | 0.208 ± 0.062 | 0.062 ± 0.037 | 0.193 ± 0.029 | 0.087 ± 0.039 |

## T3. Effect of clipping norm C and δ (tabular, ε = 8)

| configuration | epsilon | accuracy | precision | recall | f1 | delta | noise z |
|---|---|---|---|---|---|---|---|
| C = 0.2 | 8 | 0.415 ± 0.053 | 0.370 ± 0.085 | 0.402 ± 0.051 | 0.355 ± 0.046 | 1e-05 | 6.38 |
| C = 0.5 | 8 | 0.381 ± 0.062 | 0.351 ± 0.081 | 0.371 ± 0.060 | 0.333 ± 0.073 | 1e-05 | 6.38 |
| C = 1 | 8 | 0.370 ± 0.035 | 0.344 ± 0.038 | 0.362 ± 0.035 | 0.328 ± 0.047 | 1e-05 | 6.38 |
| C = 2 | 8 | 0.359 ± 0.025 | 0.334 ± 0.046 | 0.351 ± 0.027 | 0.320 ± 0.041 | 1e-05 | 6.38 |
| C = 5 | 8 | 0.348 ± 0.027 | 0.325 ± 0.055 | 0.340 ± 0.029 | 0.309 ± 0.044 | 1e-05 | 6.38 |
| δ = 1e-03 (C=1) | 8 | 0.381 ± 0.034 | 0.394 ± 0.099 | 0.372 ± 0.034 | 0.344 ± 0.040 | 1e-03 | 5.22 |
| δ = 1e-05 (C=1) | 8 | 0.370 ± 0.035 | 0.344 ± 0.038 | 0.362 ± 0.035 | 0.328 ± 0.047 | 1e-05 | 6.38 |
| δ = 1e-07 (C=1) | 8 | 0.333 ± 0.047 | 0.310 ± 0.047 | 0.324 ± 0.047 | 0.287 ± 0.044 | 1e-07 | 7.38 |

## T4. DP-SGD vs update mode (tabular)

| configuration | epsilon | accuracy | precision | recall | f1 |
|---|---|---|---|---|---|
| DP-SGD (sample-level) | 8 | 0.370 ± 0.035 | 0.344 ± 0.038 | 0.362 ± 0.035 | 0.328 ± 0.047 |
| DP-SGD (sample-level) | 50 | 0.541 ± 0.024 | 0.586 ± 0.054 | 0.533 ± 0.027 | 0.529 ± 0.032 |
| Update mode, clipping only | ∞ | 0.648 | 0.649 | 0.640 | 0.642 |
| Update mode, local noise | 8 | 0.222 ± 0.049 | 0.130 ± 0.055 | 0.221 ± 0.050 | 0.146 ± 0.041 |
| Update mode, local noise | 50 | 0.241 ± 0.056 | 0.188 ± 0.102 | 0.237 ± 0.055 | 0.173 ± 0.053 |
| Update mode, local noise | 1000 | 0.374 ± 0.097 | 0.389 ± 0.119 | 0.367 ± 0.093 | 0.340 ± 0.104 |
| Update mode, distributed noise (simulated) | 8 | 0.226 ± 0.055 | 0.133 ± 0.059 | 0.225 ± 0.055 | 0.150 ± 0.046 |
| Update mode, distributed noise (simulated) | 50 | 0.256 ± 0.058 | 0.200 ± 0.097 | 0.251 ± 0.056 | 0.193 ± 0.063 |

## T5. Training performance

| track | configuration | train time, 20 rounds (s, median) | final train loss | final test loss | parameters sent per client |
|---|---|---|---|---|---|
| tabular | No DP | 16.7 | 0.32 | 0.99 | 141829 |
| tabular | Clipping only | 4.8 | 0.60 | 1.81 | 141829 |
| tabular | DP-SGD ε=50 | 4.8 | 3.63 | 2.75 | 141829 |
| tabular | DP-SGD ε=8 | 4.8 | 373.55 | 10.00 | 141829 |
| tabular | DP-SGD ε=1 | 4.9 | 193552.24 | 12.89 | 141829 |
| image | No DP | 20.8 | 1.25 | 1.40 | 1957 |
| image | Clipping only | 21.9 | 1.41 | 1.46 | 1957 |
| image | DP-SGD ε=50 | 20.6 | 1.50 | 1.51 | 1957 |
| image | DP-SGD ε=8 | 20.2 | 2.84 | 2.13 | 1957 |
| image | DP-SGD ε=1 | 21.0 | 313004.82 | 12.76 | 1957 |

## T6. Per-family metrics, pooled over 5 seeds

| track | configuration | family | precision | recall | f1 |
|---|---|---|---|---|---|
| tabular | No DP | agenttesla | 0.56 | 0.75 | 0.64 |
| tabular | No DP | amadey | 0.91 | 0.91 | 0.91 |
| tabular | No DP | asyncrat | 0.70 | 0.64 | 0.67 |
| tabular | No DP | formbook | 0.70 | 0.64 | 0.67 |
| tabular | No DP | lokibot | 0.71 | 0.56 | 0.63 |
| tabular | DP-SGD ε=8 | agenttesla | 0.39 | 0.33 | 0.36 |
| tabular | DP-SGD ε=8 | amadey | 0.42 | 0.67 | 0.51 |
| tabular | DP-SGD ε=8 | asyncrat | 0.41 | 0.38 | 0.40 |
| tabular | DP-SGD ε=8 | formbook | 0.35 | 0.31 | 0.33 |
| tabular | DP-SGD ε=8 | lokibot | 0.17 | 0.11 | 0.13 |
| image | No DP | agenttesla | 0.19 | 0.05 | 0.08 |
| image | No DP | amadey | 0.66 | 0.71 | 0.68 |
| image | No DP | asyncrat | 0.35 | 0.32 | 0.33 |
| image | No DP | formbook | 0.29 | 0.60 | 0.39 |
| image | No DP | lokibot | 0.37 | 0.25 | 0.30 |
| image | DP-SGD ε=8 | agenttesla | 0.20 | 0.28 | 0.23 |
| image | DP-SGD ε=8 | amadey | 0.00 | 0.00 | 0.00 |
| image | DP-SGD ε=8 | asyncrat | 0.24 | 0.18 | 0.20 |
| image | DP-SGD ε=8 | formbook | 0.24 | 0.20 | 0.22 |
| image | DP-SGD ε=8 | lokibot | 0.18 | 0.33 | 0.23 |
