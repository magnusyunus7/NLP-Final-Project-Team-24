# Task 3 dataset: dashboard request to JSON

> **New (3 December 2026):** weaker-model experiment, extra hyperparameter runs, dataset analysis and a full report draft. Start with [`review/WHAT_WE_DID_2026-12-03.md`](review/WHAT_WE_DID_2026-12-03.md), then [`review/CONSULT_FOLLOWUP_2026-12-03.md`](review/CONSULT_FOLLOWUP_2026-12-03.md) for the changes after the professor consult.

This is a reproducible **synthetic starter dataset**, created from explicit sentence templates and deterministic labels. It implements the team's proposed text-to-JSON direction. The schema and vocabulary are provisional assumptions for team review. These examples have not been independently human-reviewed; do not describe this as a human-curated or real-user benchmark in the report.

## What one example means

Request: `Show total revenue by region using a bar chart.`

Answer:

```json
{"metric":"revenue","dimension":"region","aggregation":"sum","chart_type":"bar"}
```

The output describes one dashboard view. It is a custom simplified specification inspired by the Tableau use case, not an official Tableau workbook/import format. No Tableau connection or actual business data is required for this language experiment.

## Field definitions

Assume an imaginary table of sales records with numeric columns and categorical/time columns. Each request explicitly specifies all four fields. No inferred defaults are needed.

| Field | Allowed values | Meaning |
| --- | --- | --- |
| metric | revenue, profit, cost, units_sold, discount_amount | Numeric column to summarize |
| dimension | region, category, month, customer_segment, sales_channel | Column used to group records |
| aggregation | sum, average, minimum, maximum | Operation applied to the metric within each group |
| chart_type | bar, line, table | Requested presentation |

`average` is the arithmetic mean over records, without weighting. `minimum` and `maximum` select the smallest/largest numeric value per group, not the group with the best result. `month` means a year-month bucket. Line charts are restricted to month; bar charts and tables support every dimension. Revenue and sales revenue are synonyms; sales channel and selling channel are synonyms. The generator records every alias in its dictionaries.

Version 1 excludes filters, date ranges, multiple metrics, sorting, multi-chart dashboards, ambiguous requests, count/distinct count, and unsupported chart types. A model trained on this dataset should not be claimed to handle those features.

The exact machine-readable contract is in `schema.json`. Key order in the stored training answers is metric, dimension, aggregation, chart_type. Evaluation must compare parsed objects rather than raw strings so whitespace and key order do not affect accuracy.

## Files and splits

Each split is supplied as JSONL for training and CSV for manual inspection. These are two representations of the same examples, not extra data.

| Split | Examples | Purpose |
| --- | ---: | --- |
| train | 1,760 | Train model weights |
| dev | 528 | Choose hyperparameters and checkpoints |
| test | 528 | Evaluate new wording for familiar output combinations |
| test_compositional | 132 | Evaluate output combinations never present in train/dev |

There are 220 valid output combinations. A seeded shuffle reserves 44 complete combinations (20%) for the compositional test; the remaining 176 appear with 10 training templates, 3 development templates, and 3 test templates. All individual field values occur in training. Template families are disjoint across train/dev/test. The compositional test uses the test templates with the held-out combinations. No exact request appears in multiple splits.

The main test deliberately shares output combinations with training; it tests paraphrase handling. The compositional test is harder and should be reported separately. Both are synthetic and share a small controlled vocabulary. They do not establish generalization to real users. Before a final report, independently review samples and add a separate human-written test set without using it for tuning. All values are not equally frequent because temporal line charts are restricted to month; exact counts are in `data/stats.json`.

## Use for training

For each JSONL record, use `request` as input and `target_json` as the answer. `target` contains the same answer as a parsed object. IDs, source, and template IDs are metadata, not model inputs.

Suggested sequence format:

```text
Request: Show total revenue by region using a bar chart.
JSON: {"metric":"revenue","dimension":"region","aggregation":"sum","chart_type":"bar"}
```

Mask the request/prefix tokens from the loss and train on all answer tokens plus an end-of-sequence token. At inference provide only the request and `JSON:` prefix. Do not provide the ground-truth answer. Keep dev and both test files out of weight training; use only dev for tuning. The same trained checkpoint and test requests must be used for constrained and unconstrained decoding.

## Evaluation contract

- JSON validity: fraction of all outputs parsed as exactly one complete JSON value. Extra commentary or unfinished JSON is a failure. Do not repair outputs before scoring.
- Schema compliance: fraction of all outputs satisfying `schema.json`. A parsable number or an object missing fields is JSON-valid but schema-invalid. Reject duplicate object keys as a schema compliance failure.
- Field accuracy: correct field values divided by four times the number of examples. Missing, wrong-type, and unparsable outputs receive zero for the affected fields. Compare to the ground-truth object.
- Object exact match: fraction with all four correct fields and no extra fields; compare parsed objects, not serialized strings.
- Micro precision/recall/F1: treat each predicted key/value pair as an item. Wrong values contribute both a false positive and a false negative; extra keys contribute false positives; missing keys contribute false negatives. Unparsable or non-object outputs predict no pairs. Report validity alongside these scores.
- Latency: time generation with the same device, batch size, prompt formatting, and output budget. Include grammar masking overhead in constrained generation. Exclude model loading; warm up first and synchronize CUDA around timings if using a GPU. Report mean/median latency and output token counts. Count incomplete outputs as failures.

Report results separately on `test` and `test_compositional`. Do not present generated labels as measured model results. Constraints may enforce structure but cannot ensure the chosen field values match the request.

## Rebuild and validate

From the repository root:

```powershell
python task3/build_dataset.py
```

Only the Python standard library is required. Seed: 24. The generator validates JSON/target consistency, allowed values, required fields, temporal line-chart restrictions, duplicate requests and IDs, template separation, and held-out combination separation before writing files. It only writes the dataset files in `task3/data/`; it does not load or modify any model checkpoint.

## Reproduce the saved baseline

Use the project files and the model and tokenizer supplied in the Task 3 reproduction ZIP. Extract the ZIP as a folder, or extract its contents into a checkout. From the root (the folder containing the notebook), confirm these paths:

- Model weights: `task3/best.pt` (500,190,026 bytes)
- Tokenizer: `task3/tokenizer/`, including `vocab.json`, `merges.txt`, `tokenizer_config.json`, and `special_tokens_map.json`
- Frozen data and saved results: `task3/data/` and `task3/review/`

The checkpoint SHA-256 is `bad1486305fecf2f4c89a2f7a677c9b179b02f19072942c1be8426af8d7be939`. On PowerShell, verify it with `Get-FileHash -Algorithm SHA256 task3/best.pt`. These commands use the supplied tokenizer and do not need to fetch it. Activate a Python environment first. For GPU evaluation, use a CUDA-enabled PyTorch installation. The commands use `--device auto`, which chooses CUDA when available and CPU otherwise.

```text
python -m pip install -r task3/requirements.txt
python task3/train.py --mode evaluate --checkpoint task3/best.pt --tokenizer task3/tokenizer --device auto --output task3/runs/baseline_eval
python task3/score_predictions.py task3/runs/baseline_eval
```

The default evaluation covers the wording and compositional tests. Use [the constrained-decoding commands](CONSTRAINED_DECODING.md#run-it) for the paired comparison on all four splits. Use `audit_metrics.json` for correctness scores and `metrics.json` for baseline latency. Generation is greedy with no output repair or KV cache. Timing includes model steps and token selection, and excludes prompt tokenization and final text decoding.

[Archived results](review/constrained_decoding_results/) and [learning-rate records](review/learning_rate_experiment/) are available for inspecting the reported scores without downloading dependencies or running inference.

## Retrain from the Task 2 small checkpoint

Retraining requires access to the original Task 2 English NLI **GPT-2 small** checkpoint. Put it at `task3/initial-task2-small.pt` or replace that argument with its location. The reproduction ZIP supplies the final Task 3 evaluation checkpoint. `train.py` extracts the team's GPT-2 classes and AdamW from the main notebook, masks the prompt from the loss, supervises the JSON response and EOS, and selects the checkpoint by minimum development response-token loss.

```text
python task3/train.py --mode check --checkpoint task3/initial-task2-small.pt --tokenizer task3/tokenizer --device auto
python task3/train.py --checkpoint task3/initial-task2-small.pt --tokenizer task3/tokenizer --device auto --limit 8 --epochs 1 --output task3/runs/smoke
python task3/train.py --checkpoint task3/initial-task2-small.pt --tokenizer task3/tokenizer --device auto --epochs 3 --batch-size 4 --seed 24 --lr 5e-5 --output task3/runs/baseline
python task3/train.py --checkpoint task3/initial-task2-small.pt --tokenizer task3/tokenizer --device auto --epochs 3 --batch-size 4 --seed 24 --lr 2e-5 --output task3/runs/lr_2e5
```

Both full runs use weight decay 0.01 and gradient clipping at norm 1. Training records include package versions, GPU name, data hashes, and split sizes. The GPT-2 language-model parameters all receive gradients. The notebook's unused pooler has no role in next-token prediction. Use an empty output folder for each run. The `--limit` example is only a smoke test.

## Completed local baseline (30 November 2026)

Full fine-tuning completed on an RTX 4060 Laptop GPU (8 GB), starting from the supplied Task 2 small-model checkpoint. All 1,760 training examples were used for all 3 epochs (1,320 optimizer steps); 528 development examples selected the best model at epoch 3. No model parameters were frozen, and an independent weight comparison confirmed updates to all 196 GPT-2 language-model weight tensors. The notebook's unused pooler is excluded from that tensor comparison.

Training including epoch validation/checkpoint saves took 136.4 seconds. Peak PyTorch-allocated GPU memory was 2,230.6 MiB. These measurements exclude environment setup and tokenizer download.

| Unconstrained greedy baseline | Wording test | Held-out combination test |
| --- | ---: | ---: |
| Examples | 528 | 132 |
| Strict JSON validity | 100% | 100% |
| Schema compliance | 100% | 100% |
| Four-field accuracy | 100% | 100% |
| Complete object exact match | 100% | 100% |
| Micro precision / recall / F1 | 100% / 100% / 100% | 100% / 100% / 100% |
| Mean generation latency | 0.364 seconds | 0.393 seconds |

These results describe one seeded run on the controlled synthetic dataset. The separate human-written and AI-written review sets are documented in [the review README](review/README.md). The paired decoder comparison and learning-rate experiment are summarized below.

The original training run saved its model in `task3/runs/baseline/`. The reproduction copy is `task3/best.pt`. The archived training config, loss history, validity and accuracy results, and weight-update evidence are in [the learning-rate experiment folder](review/learning_rate_experiment/). The [package snapshot](requirements-local-lock.txt) records the original versions.

## Completed extensions (1 December 2026)

Constrained decoding has been integrated and verified: see `CONSTRAINED_DECODING.md` for eight passing tests, checked CPU artifacts on all 700 test cases, and a paired local GPU comparison on the 40 review requests. The original baseline outputs were unchanged by the constraint because they already satisfied the schema.

A controlled learning-rate experiment also compared full fine-tuning at 2e-5 with the original 5e-5. The original has lower best development response-token loss (1.764e-6 versus 7.036e-6), while the alternative achieves 20/20 rather than 19/20 on the AI challenge. Both score 100% exact match on the other three test splits. The original remains the fixed checkpoint for the existing decoding comparison; the alternative is reported separately. Full records, limitations, the plot, and report text are in `review/learning_rate_experiment/README.md`.
