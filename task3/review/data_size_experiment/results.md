# Data-size experiment results (pooled over all 700 test requests)

| Train size | Seed | Decoder | JSON valid | Schema compliant | Exact match | Field acc. | Interventions | Stopped by budget | Mean latency (s) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 24 | unconstrained | 100.0% | 0.0% | 0.0% | 0.0% | - | 700 | 1.519 |
| 0 | 24 | constrained | 100.0% | 100.0% | 0.4% | 26.6% | 44637 | 0 | 1.248 |
| 4 | 24 | unconstrained | 100.0% | 0.0% | 0.0% | 0.0% | - | 700 | 1.735 |
| 4 | 24 | constrained | 100.0% | 100.0% | 0.4% | 26.6% | 43418 | 0 | 1.324 |
| 8 | 24 | unconstrained | 100.0% | 0.0% | 0.0% | 0.0% | - | 700 | 1.370 |
| 8 | 24 | constrained | 100.0% | 100.0% | 0.4% | 26.6% | 43404 | 0 | 1.034 |
| 16 | 24 | unconstrained | 99.4% | 0.0% | 0.0% | 0.0% | - | 700 | 0.708 |
| 16 | 24 | constrained | 100.0% | 100.0% | 0.4% | 27.0% | 44352 | 0 | 0.550 |
| 32 | 24 | unconstrained | 100.0% | 0.0% | 0.0% | 0.0% | - | 700 | 1.146 |
| 32 | 24 | constrained | 100.0% | 100.0% | 0.6% | 27.1% | 40620 | 0 | 0.717 |
| 128 | 24 | unconstrained | 99.1% | 82.0% | 9.4% | 57.8% | - | 0 | 0.176 |
| 128 | 24 | constrained | 100.0% | 100.0% | 11.4% | 60.4% | 134 | 0 | 0.175 |
| 1760 | 24 | unconstrained | 100.0% | 100.0% | 99.9% | 100.0% | - | 0 | 0.174 |
| 1760 | 24 | constrained | 100.0% | 100.0% | 99.9% | 100.0% | 0 | 0 | 0.174 |

Per-benchmark rows are in results.csv.
