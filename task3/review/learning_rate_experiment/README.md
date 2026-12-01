# Learning-rate experiment (1 December 2026)

## Question and controls

Does reducing the learning rate from **5e-5 (0.00005)** to **2e-5 (0.00002)** change how the model learns and performs? Learning rate scales the optimizer's weight updates. This is a two-setting sensitivity experiment, not a large hyperparameter search.

Both runs fully fine-tune the team's GPT-2 small implementation, starting independently from the original Task 2 small-model checkpoint (`Downloads/model.pt`), rather than continuing from the JSON-trained baseline. All GPT-2 language-model parameters are updated; no transformer or embedding weights are frozen. Updates to all 196 language-model tensors were verified for the new run.

Only learning rate changes. Controls are identical: all 1,760 training examples; 528 development examples; 3 epochs; batch size 4; seed 24; custom AdamW; constant learning rate; weight decay 0.01; gradient norm clipping at 1.0; FP32 weights/training; maximum sequence length 256; the same tokenizer vocabulary and merge rules; and the same model/optimizer implementation and package versions. Each epoch has 440 optimizer steps, for 1,320 steps per run. Dataset hashes and relevant settings are checked by `summarize_learning_rate_experiment.py`.

The alternative learning rate and controls were recorded in `plan.json` before its training. Checkpoints are selected by minimum development response-token loss within each run. The development comparison was frozen in `selection_before_test.json` before evaluating the alternative on test data. Baseline test results were already known before this extension; the new setting was fixed before its own test results. No new training or tuning used the frozen test sets.

## Results

| Measure | Original: 5e-5 | Alternative: 2e-5 |
| --- | ---: | ---: |
| Best epoch by development loss | 3 | 3 |
| Development response-token loss after epoch 1 | 7.909e-6 | 1.229e-4 |
| Best development response-token loss | **1.764e-6** | 7.036e-6 |
| Synthetic wording test exact match | 528/528 (100%) | 528/528 (100%) |
| Synthetic compositional test exact match | 132/132 (100%) | 132/132 (100%) |
| Submitted human test exact match | 20/20 (100%) | 20/20 (100%) |
| AI challenge exact match | 19/20 (95%) | **20/20 (100%)** |
| AI challenge field accuracy / micro P / R / F1 | 98.75% | 100% |
| JSON validity and schema compliance, every test split | 100% | 100% |

All non-AI-challenge splits also have 100% field accuracy and micro precision/recall/F1 for both settings. The 700 alternative test predictions were audited against the unchanged requests and target labels. One generated answer differs from the original baseline; the other 699 outputs match character-for-character.

The changed example is `ai_010`: `Use a table, not a line chart, for month-by-month totals of operating cost.`

- Expected aggregation: `sum`.
- Original baseline: `maximum` (incorrect).
- 2e-5 model: `sum` (correct).
- Both models correctly predict metric `cost`, dimension `month`, and chart type `table`.

Both choices of aggregation are schema-valid, so this is a semantic difference between training runs. It is not an effect of constrained decoding. The alternative was evaluated with ordinary greedy decoding, the same `Request: ...\nJSON:` prompt format, and the same 100-token generation budget as the baseline.

## Interpretation and model choice

The smaller learning rate converged more slowly initially: its first-epoch training mean and development loss were higher. Both runs learned the controlled schema task well by epoch 3. The original 5e-5 setting has lower final development loss and remains the development-preferred setting under the criterion fixed in advance. The 2e-5 setting answers one additional AI challenge correctly. Lower teacher-forced development loss does not guarantee better answers to unfamiliar wording.

This is one run per setting with a single seed, and the challenge contains only 20 AI-written examples. The one-case difference is not evidence of a reliable general accuracy advantage. Both development losses are extremely small; their numerical difference should not be treated as a practically large improvement. Training loss is measured with dropout and averaged over an epoch, while development loss evaluates the end-of-epoch model; those values are not directly comparable.

Keep `task3/runs/baseline/best.pt` as the fixed checkpoint for the existing constrained-versus-unconstrained comparison. The new model is an independent sensitivity experiment, saved at `task3/runs/lr_2e5/best.pt`. The original checkpoint was verified unchanged. If a future decoding comparison uses the new checkpoint, both decoders must be rerun on that same checkpoint and reported separately.

The new run took 109.7 seconds including epoch validation and checkpoint saving; the older baseline took 136.4 seconds. These are separate wall-clock observations under varying machine load, not a controlled training-speed comparison. Both used the same 1,320 update steps and peaked at 2,230.6 MiB of PyTorch-allocated GPU memory. Likewise, do not infer a learning-rate speed advantage from the separate test timings.

## Artifacts and reproduction

- `learning_curves.png`: epoch-mean training loss and development loss on log scales (three measured points per run).
- `epoch_losses.csv`: exact values used in the plot.
- `comparison.json` and `test_comparison.csv`: controlled settings, development selection, and audited test scores.
- `baseline_run_config.json`, `lr_2e5_run_config.json`, and the two `*_history.json` files: archived training records without model weights.
- `baseline_test_scores.json`, `lr_2e5_test_scores.json`: archived audit metrics, available after cloning without local runtime folders.
- `changed_outputs.csv`: the single changed answer.
- `lr_2e5_predictions/`: every alternative-model test output, retained for independent rescoring.
- `verification.json`: model hashes and full-weight-update checks.

Regenerate the comparison from local runs or archived records (standard library only):

```powershell
python task3/summarize_learning_rate_experiment.py --include-test-results
```

Add `--plot` if matplotlib is available. Re-audit all saved alternative predictions without loading a model:

```powershell
python task3/score_predictions.py task3/review/learning_rate_experiment/lr_2e5_predictions --splits test test_compositional human_test ai_challenge
```

The commands below reproduce the alternative run from the original Task 2 small checkpoint. See the [retraining guide](../../README.md#retrain-from-the-task-2-small-checkpoint) for its input path. The scripts refuse to overwrite an existing nonempty run directory; use fresh paths for a new experiment.

```powershell
$env:HF_HUB_OFFLINE = "1"
python -u task3/train.py --checkpoint task3/initial-task2-small.pt --tokenizer task3/tokenizer --device auto --epochs 3 --batch-size 4 --seed 24 --lr 2e-5 --output task3/runs/lr_2e5
python task3/summarize_learning_rate_experiment.py
python -u task3/train.py --mode evaluate --checkpoint task3/runs/lr_2e5/best.pt --tokenizer task3/runs/lr_2e5/tokenizer --device auto --evaluation-files task3/data/test.jsonl task3/data/test_compositional.jsonl task3/review/human_test.jsonl task3/review/ai_challenge.jsonl --output task3/runs/lr_2e5_eval
python task3/score_predictions.py task3/runs/lr_2e5_eval --splits test test_compositional human_test ai_challenge
python task3/summarize_learning_rate_experiment.py --include-test-results
```

## Suggested report paragraph

We compared constant learning rates of 5e-5 and 2e-5 while fixing the starting English-NLI checkpoint, training data, three-epoch budget, batch size of four, optimizer, and random seed. Full GPT-2 small fine-tuning was used in both settings. Reducing the learning rate slowed early convergence and increased the best development response-token loss from 1.764e-6 to 7.036e-6. Both runs achieved 100% exact match on the synthetic wording and compositional tests and on the 20 submitted human requests. On the separate 20-example AI challenge set, exact match increased from 95% to 100%; the lower-rate model correctly interpreted a request for monthly cost totals that the baseline mapped to a maximum. All outputs in both settings were JSON-valid and schema-compliant. We retain 5e-5 as the development-selected setting for the decoding comparison and report the one-case challenge improvement as a single-seed observation, rather than a general superiority claim.
