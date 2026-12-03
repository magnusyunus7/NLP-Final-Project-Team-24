# Hyperparameter study (completed 2 December 2026)

One setting changes at a time from the baseline (3 epochs, constant learning rate 5e-5). All other controls are fixed: 1,760 training and 528 dev examples, batch size 4, seed 24, AdamW with weight decay 0.01, gradient clipping at 1.0, FP32 and full fine-tuning from the Task 2 checkpoint. The new settings were recorded in `plan.json` before training. The 2e-5 run comes from `../learning_rate_experiment/`. Each checkpoint was selected by dev response-token loss, then evaluated with ordinary greedy decoding (no constraint, 100-token budget).

| Setting | Dev loss after epoch 1 | Best dev loss | Synthetic test exact | Compositional exact | Human exact | AI challenge exact | Schema compliance (synthetic test) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline: 3 epochs, lr 5e-5 | 7.91e-6 | 1.76e-6 | 528/528 | 132/132 | 20/20 | 19/20 | 100% |
| lr 2e-5 | 1.23e-4 | 7.04e-6 | 528/528 | 132/132 | 20/20 | 20/20 | 100% |
| **lr 1e-4** | 2.17e-4 | **2.22e-7** | 525/528 | 132/132 | 20/20 | 19/20 | **99.4%** |
| 1 epoch, lr 5e-5 | 7.91e-6 | 7.91e-6 | 527/528 | 132/132 | 20/20 | 20/20 | 100% |

All outputs in every setting are parsable JSON. The compositional and human sets are 100% for every setting.

## Observations

- **Lowest dev loss did not give the best test accuracy.** lr 1e-4 reached the lowest dev loss (2.2e-7, about 8× below the baseline) but is the only setting with schema-invalid outputs. All three come from one test template, "The measure is **net** profit; use the sum aggregation…". The model copied the word "net" into the aggregation field (`"aggregation":" net"` instead of `"sum"`). This is the only structural error produced by any fully trained model in this project. It is exactly the kind of error the schema constraint prevents, but the constraint was not run on this checkpoint, so we do not claim it would have produced `sum`.
- **One epoch is almost enough.** With the same seed, the 1-epoch run is identical to the baseline's first epoch, and its dev loss matches to every printed digit (7.9086e-6). That confirms training is deterministic. Its single test error mapped "minimum" to `sum` in `test_00c084d7b008ae8e`, a semantic error. It answered the AI-challenge item `ai_010` correctly, which the 3-epoch baseline does not.
- **Lower learning rate converged more slowly** (dev loss after epoch 1: 1.2e-4 vs 7.9e-6), as reported earlier.
- Differences are 1–3 examples out of 700, with one seed per setting. They are observations, not reliable rankings. The baseline remains the selected model, and it stays the fixed checkpoint for the decoding comparison.

## Files

- `plan.json`: settings fixed before training.
- `epochs_1/`, `lr_1e4/`: training history, run configuration, all test predictions, and audited metrics (`audit_metrics.json`). Unconstrained latency is in `metrics.json`; it was measured on the same GPU but in a different session from the baseline, so do not compare latencies across rows.
- Rescore without a model: `python task3/score_predictions.py task3/review/hyperparameter_experiment/lr_1e4 --splits test test_compositional human_test ai_challenge`.

## Varied study (v2, after the professor consult)

Plan: `plan_v2.json` (fixed before running). Results: `v2/results.md` and `v2/results.csv`; every run's history, settings and predictions are in `v2/runs/<regime>/<setting>/`. Run with `task3/run_hyperparameter_study.py`; summarise with `task3/summarize_hyperparameter_study.py`. Interpretation: `../report_draft_task3.md` §3.3 and `../CONSULT_FOLLOWUP_2026-12-03.md`.

The run used two GPU processes in parallel to save time. Per-request latencies in these evaluations are therefore not comparable with other timings and are not reported. Accuracy is unaffected.

