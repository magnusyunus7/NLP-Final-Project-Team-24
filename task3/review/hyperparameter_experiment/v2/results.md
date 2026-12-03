# Varied hyperparameter study: results

Exact match per benchmark (count correct / size). `All` pools all 800 requests. Schema = share of outputs that satisfy the schema. Unconstrained greedy decoding.

## All 1,760 training examples

| Setting | Best dev loss | Test /528 | Compositional /132 | Human /20 | AI challenge /20 | LLM test /100 | All exact | All schema | All field acc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (bs 4, lr 5e-5, wd 0.01, clip 1.0, constant, all layers, 3 ep, seed 24) | 1.76e-06 | 528 | 132 | 20 | 19 | 91 | 98.8% | 100.0% | 99.7% |
| lr 2e-5 | 7.04e-06 | 528 | 132 | 20 | 20 | 87 | 98.4% | 99.8% | 99.5% |
| lr 1e-4 | 2.22e-07 | 525 | 132 | 20 | 19 | 86 | 97.8% | 99.6% | 99.4% |
| 1 epoch | 7.91e-06 | 527 | 132 | 20 | 20 | 87 | 98.2% | 100.0% | 99.6% |
| batch size 1 | 2.40e-08 | 528 | 132 | 20 | 19 | 88 | 98.4% | 99.8% | 99.6% |
| batch size 16 | 1.61e-05 | 528 | 132 | 20 | 20 | 90 | 98.8% | 100.0% | 99.7% |
| weight decay 0 | 9.65e-07 | 528 | 132 | 20 | 20 | 91 | 98.9% | 100.0% | 99.7% |
| weight decay 0.1 | 1.15e-06 | 528 | 132 | 20 | 20 | 88 | 98.5% | 99.9% | 99.6% |
| linear warm-up 10% + decay | 2.39e-06 | 528 | 132 | 20 | 20 | 88 | 98.5% | 100.0% | 99.6% |
| no gradient clipping | 1.21e-05 | 528 | 132 | 20 | 20 | 87 | 98.4% | 100.0% | 99.6% |
| train last 2 of 12 blocks only | 5.13e-02 | 231 | 35 | 8 | 11 | 43 | 41.0% | 99.5% | 84.4% |
| seed 25 | 7.97e-07 | 528 | 132 | 20 | 19 | 84 | 97.9% | 99.9% | 99.4% |
| seed 26 | 4.68e-05 | 528 | 132 | 20 | 20 | 91 | 98.9% | 100.0% | 99.7% |

Seed variation (seeds 24/25/26): all-requests exact match 97.9%–98.9% (mean 98.5%); LLM test 84–91/100.

## 128 training examples (same seeded sample as the data-size study)

| Setting | Best dev loss | Test /528 | Compositional /132 | Human /20 | AI challenge /20 | LLM test /100 | All exact | All schema | All field acc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (bs 4, lr 5e-5, wd 0.01, clip 1.0, constant, all layers, 3 ep, seed 24) | 1.80e-01 | 52 | 9 | 3 | 2 | 13 | 9.9% | 82.0% | 57.8% |
| lr 2e-5 | 1.01e+00 | 0 | 0 | 0 | 0 | 0 | 0.0% | 0.0% | 0.3% |
| lr 1e-4 | 3.45e-02 | 315 | 85 | 17 | 12 | 55 | 60.5% | 97.8% | 87.7% |
| 1 epoch | 4.92e+00 | 0 | 0 | 0 | 0 | 0 | 0.0% | 0.0% | 0.0% |
| batch size 1 | 3.05e-04 | 528 | 132 | 19 | 19 | 81 | 97.4% | 99.5% | 99.2% |
| batch size 16 | 6.35e+00 | 0 | 0 | 0 | 0 | 0 | 0.0% | 0.0% | 0.0% |
| weight decay 0 | 1.80e-01 | 52 | 9 | 3 | 2 | 13 | 9.9% | 82.0% | 57.9% |
| weight decay 0.1 | 1.80e-01 | 52 | 9 | 3 | 2 | 13 | 9.9% | 82.0% | 57.8% |
| linear warm-up 10% + decay | 8.54e-01 | 0 | 0 | 0 | 0 | 0 | 0.0% | 0.0% | 0.8% |
| no gradient clipping | 2.74e-01 | 11 | 4 | 0 | 0 | 4 | 2.4% | 53.8% | 46.6% |
| train last 2 of 12 blocks only | 1.06e+01 | 0 | 0 | 0 | 0 | 0 | 0.0% | 0.0% | 0.0% |
| seed 25 | 1.58e-01 | 121 | 22 | 7 | 1 | 17 | 21.0% | 94.9% | 68.4% |
| seed 26 | 1.71e-01 | 50 | 16 | 2 | 3 | 12 | 10.4% | 96.6% | 61.7% |

Seed variation (seeds 24/25/26): all-requests exact match 9.9%–21.0% (mean 13.8%); LLM test 12–17/100.

