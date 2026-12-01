# Additional evaluation and team handoff

## Human-written sheet

`human_test.csv` now contains the 20 submitted requests, with author `tdh`, and has already been converted and evaluated as described below. Keep this version frozen. For any future separately versioned human-written benchmark, write an original request in each row and fill its four correct field values. Put your name/initials in `author`; ask your groupmate to check the answer and fill `reviewer` if available. The author field records your declaration, not proof of authorship. Write the answers before looking at model predictions. Do not use these rows for training, checkpoint selection, or repeated tuning.

| Column | Allowed values |
| --- | --- |
| metric | revenue, profit, cost, units_sold, discount_amount |
| dimension | region, category, month, customer_segment, sales_channel |
| aggregation | sum, average, minimum, maximum |
| chart_type | bar, line, table |

Specify all four choices clearly in every request. Use month for line charts. Stay within the supported schema: no filters, date ranges, multiple metrics or charts, sorting, or ambiguity about the intended answer. A maximum/minimum is the largest/smallest recorded metric within each group, not the best/worst group. Mix short and long requests, field order, and wording. Write your requests independently rather than copying the existing synthetic templates or the separate AI challenge set. You only need to fill separate columns; the converter builds the JSON.

The following commands describe the initial conversion and evaluation from the repository root. They have already been run for this sheet; the scripts intentionally refuse to overwrite the existing frozen JSONL or nonempty evaluation output. For a new benchmark version, use new input/output paths.

```powershell
python task3/prepare_human_test.py
venv/Scripts/python.exe -u task3/train.py --mode evaluate --checkpoint task3/runs/baseline/best.pt --tokenizer task3/runs/baseline/tokenizer --device cuda --evaluation-files task3/review/human_test.jsonl --output task3/runs/human_eval
python task3/score_predictions.py task3/runs/human_eval --splits human_test
```

The converter refuses incomplete/invalid rows, duplicate IDs/requests, exact overlaps with existing synthetic requests, and overwriting an existing JSONL benchmark. It cannot detect semantic paraphrase overlap or judge human authorship. Do not fill blanks with model-generated text and then describe the set as human-written.

### Completed baseline on the submitted human sheet

The submitted sheet declares author `tdh`; reviewer fields are blank. All 20 rows passed schema validation and were frozen into `human_test.jsonl` before evaluating the existing baseline checkpoint. No retraining was performed. Human authorship is recorded as declared, not independently verified. The benchmark hash and scores are in `human_test_baseline_summary.json`; the per-example outputs are in `human_test_results.csv`.

The baseline achieved 20/20 complete object matches, 80/80 correct fields, 100% JSON validity, 100% schema compliance, and 100% micro precision/recall/F1. Mean generation latency was 0.398 seconds per request on the local RTX 4060 Laptop GPU. These are results on a small, supported-schema test set; they do not establish performance on unsupported requests or general Tableau workloads.

Keep the frozen requests and labels unchanged for the same-checkpoint constrained-decoding comparison. Do not train or select hyperparameters on these examples. New experiments should use dev data; any new benchmark should be versioned and reported separately. A groupmate can still review label interpretations, but document any correction transparently rather than editing tested labels silently.

## Separate AI-written challenge set

`ai_challenge.jsonl` contains 20 manually specified AI-written examples with explicit ground-truth objects. These use new sentence structures, operational definitions of aggregation, and a few explicit rejected alternatives. All stay within the existing schema. They are a supplemental synthetic test, not an independent human-written benchmark. `source` records this and `challenge_type` describes the intended variation. No model predictions were consulted while choosing these examples. Model results should be recorded separately from the original test sets.

To reproduce the baseline evaluation:

```powershell
venv/Scripts/python.exe -u task3/train.py --mode evaluate --checkpoint task3/runs/baseline/best.pt --tokenizer task3/runs/baseline/tokenizer --device cuda --evaluation-files task3/review/ai_challenge.jsonl --output task3/runs/ai_challenge_eval
python task3/score_predictions.py task3/runs/ai_challenge_eval --splits ai_challenge
```

### Baseline results on the AI challenge set

The frozen baseline checkpoint was evaluated once on all 20 examples, without retraining or changing the test requests after seeing predictions. `ai_challenge_results.csv` contains every request, expected answer, generated answer, and incorrect field. This small CSV can be shared or committed; the larger runtime artifacts remain under ignored `task3/runs/ai_challenge_eval/`.

| Metric | Result |
| --- | ---: |
| JSON validity / schema compliance | 100% / 100% |
| Complete object exact match | 95% (19/20) |
| Field accuracy | 98.75% (79/80) |
| Micro precision / recall / F1 | 98.75% / 98.75% / 98.75% |
| Mean generation latency | 0.412 seconds |

The one incorrect example (`ai_010`) requested: `Use a table, not a line chart, for month-by-month totals of operating cost.` The expected aggregation was `sum`, but the model generated `maximum`. The other three fields were correct. Both aggregations are allowed by the schema, so schema constraints alone do not rule out this particular semantic error. Do not assume constrained decoding will fix it; measure the result using the same checkpoint and requests.

These are supplemental results on 20 AI-written examples, separate from the submitted human sheet evaluated above. Keep this AI set frozen, and do not tune against it; use dev data for further experiment choices.

## Split with your groupmate

The teammate's constrained-decoding implementation has now been integrated and verified. See `../CONSTRAINED_DECODING.md` for the method, eight passing tests, supplied CPU comparisons on all 700 cases, and the local paired GPU comparison on the 40 review cases. The files under `constrained_decoding_results/` contain the received results and separately labelled local GPU results. The work split below is retained as the original handoff plan; constrained decoding and its comparison are now completed for the existing baseline.

- You: human-written sheet, label review, baseline results, and report text about the dataset/limitations.
- Groupmate: constrained generation using the existing `schema.json` and the same `baseline/best.pt` checkpoint/tokenizer.
- Together: evaluate both decoding methods on identical frozen benchmarks; compare validity, field/object accuracy, precision/recall/F1, and latency. Keep device, timing boundaries, generation budget, and prompt format the same. Report complete outputs and failure counts, rather than silently repairing invalid JSON.

The additional hyperparameter experiment is now complete: a full 3-epoch run at learning rate 2e-5 was compared with the original 5e-5 run, with all other training settings fixed. The original run had lower development loss, while the alternative answered the one previously missed AI challenge correctly. The original baseline remains the fixed model for the decoding comparison. See `learning_rate_experiment/README.md` for the controlled setup, learning curves, all test scores, and a suggested report paragraph.
