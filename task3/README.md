# Task 3 dataset: dashboard request to JSON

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

## Next step: train the baseline

`train.py` reuses the team's model classes and AdamW from the notebook without executing its experiment cells. It loads the supplied **small** Task 2 weights, trains on the JSON response plus EOS, and selects `best.pt` using development response-token loss. The initial recipe is 3 epochs, batch size 4, constant learning rate 5e-5, weight decay 0.01, and gradient clipping at norm 1. This is a starting experiment, not a tuned result. It does not implement constrained decoding yet.

Run the following from the repository root in your GPU environment. Install a CUDA-enabled PyTorch build appropriate for that environment if it is not already supplied. These requirements otherwise use the environment's installed package versions; save `python -m pip freeze` with your final experiment for reproducibility.

```powershell
python -m pip install -r task3/requirements.txt
python task3/train.py --mode check --checkpoint "C:\Users\thoai\Downloads\model.pt"
```

For Kaggle or a cluster, replace the checkpoint path with its uploaded location. The tokenizer is downloaded on first use unless `--tokenizer` points to a local GPT-2 tokenizer directory. The check command loads weights and tokenizes the data, but does not train or save outputs.

First run a small smoke test on 8 training and 8 validation examples:

```powershell
python task3/train.py --checkpoint "C:\Users\thoai\Downloads\model.pt" --device cuda --limit 8 --epochs 1 --output task3/runs/smoke
```

Then run the full baseline:

```powershell
python task3/train.py --checkpoint "C:\Users\thoai\Downloads\model.pt" --device cuda --output task3/runs/baseline
```

Evaluate the selected checkpoint separately:

```powershell
python task3/train.py --mode evaluate --checkpoint task3/runs/baseline/best.pt --tokenizer task3/runs/baseline/tokenizer --device cuda --output task3/runs/baseline_eval
```

The evaluator saves per-example generated responses and basic baseline metrics: JSON parse validity, four-field accuracy, object exact match, latency, and token counts. Run the standard-library audit below to add schema compliance and micro precision/recall/F1. The audit also rejects nonfinite constants and ambiguous duplicate keys for field/schema scoring; duplicate keys can still count as JSON-parsable. Use `audit_metrics.json` for correctness scores and `metrics.json` for latency. Generation is greedy over the full vocabulary, with no JSON repair, constraints, or KV caching. The timer includes token decoding steps on the device and token selection overhead, but excludes prompt tokenization and final text decoding. Keep this boundary identical when adding constrained decoding.

```powershell
python task3/score_predictions.py task3/runs/baseline_eval
```

### Local Windows environment

The project-local virtual environment is `venv/`; the system `python` initially had CPU-only PyTorch. Use `venv/Scripts/python.exe` to select the GPU-enabled installation. Keep the tokenizer cache local by setting these variables in the PowerShell session that launches training:

```powershell
$env:HF_HOME = Join-Path (Get-Location) "venv/huggingface"
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"
venv/Scripts/python.exe -u task3/train.py --checkpoint "C:\Users\thoai\Downloads\model.pt" --device cuda --output task3/runs/baseline
```

The script prints the total and unfrozen parameter counts and checks gradients for every GPT-2 language-model parameter after the first backward pass. The notebook also contains an unused `pooler_dense` layer; it is included in the optimizer but has no role in next-token prediction and receives no gradients. No GPT-2 transformer or embedding weights are frozen. Run settings record package versions, GPU name, data hashes, and training/validation sample counts.

All checkpoints/logs are saved under `task3/runs/`, which is ignored by git. The input checkpoint is never overwritten. Use a fresh output directory for each experiment. Training saves the best model at each epoch; optimizer-state resumption is not implemented, so interrupted runs need a fresh run directory. A run using `--limit` is only a smoke test and must not be reported as the full experiment.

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

These are actual results from one run (seed 24), on the synthetic dataset described above. They establish that the baseline pipeline learns this controlled task. They do not establish real-user performance or any benefit from constrained decoding, which has not been implemented. With baseline validity already at 100%, this benchmark alone has no room to show a validity improvement. Add an independent human-written or explicitly defined stress-test benchmark before drawing broader conclusions; keep it separate from tuning data and report it separately.

Local artifacts:

- Model: `task3/runs/baseline/best.pt`
- Training settings and versions: `task3/runs/baseline/run_config.json`
- Loss history: `task3/runs/baseline/history.json`
- Weight-update verification: `task3/runs/baseline/weight_update_check.json`
- Generated answers and latency: `task3/runs/baseline_eval/*_predictions.jsonl`
- Audited correctness scores: `task3/runs/baseline_eval/audit_metrics.json`
- Timing statistics: `task3/runs/baseline_eval/metrics.json`
- Installed package snapshot: `task3/requirements-local-lock.txt` (the CUDA torch wheel uses the official `https://download.pytorch.org/whl/cu128` index)

## Completed extensions (1 December 2026)

Constrained decoding has been integrated and verified: see `CONSTRAINED_DECODING.md` for eight passing tests, checked CPU artifacts on all 700 test cases, and a paired local GPU comparison on the 40 review requests. The original baseline outputs were unchanged by the constraint because they already satisfied the schema.

A controlled learning-rate experiment also compared full fine-tuning at 2e-5 with the original 5e-5. The original has lower best development response-token loss (1.764e-6 versus 7.036e-6), while the alternative achieves 20/20 rather than 19/20 on the AI challenge. Both score 100% exact match on the other three test splits. The original remains the fixed checkpoint for the existing decoding comparison; the alternative is reported separately. Full records, limitations, the plot, and report text are in `review/learning_rate_experiment/README.md`.
