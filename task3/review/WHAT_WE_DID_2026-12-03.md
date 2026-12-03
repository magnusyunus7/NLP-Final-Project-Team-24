# Task 3 update: what was done on 2–3 December 2026 (read this first)

A plain-language summary for the team. Details and exact numbers are in the linked folders.

## Quick recap of Task 3

GPT-2 only ever guesses the next word. In Task 3 we fine-tuned our Task 2 model to answer a dashboard request with a small JSON answer:

```
Request: Show total revenue by region using a bar chart.
JSON: {"metric":"revenue","dimension":"region","aggregation":"sum","chart_type":"bar"}
```

We also built **constrained decoding** (a "spell-checker"). While the model writes, it blocks any token that would break the allowed format. There are only 220 allowed answers, and the checker keeps the output on track to become one of them.

## The problem we fixed

Our model was already perfect at the format (100% valid on every test), so the spell-checker never had anything to fix. Our "with vs without spell-checker" comparison was **100% vs 100%**, which shows nothing. That comparison is worth 3 rubric marks.

## What we did

| # | What | Why | Where the results are |
|---|---|---|---|
| W1 | Trained deliberately **weaker models** on only 0, 4, 8, 16, 32 or 128 training examples, and tested each with and without the spell-checker on all 700 test requests | To show what the spell-checker actually does when the model makes mistakes | `data_size_experiment/` |
| W2 | Two more **hyperparameter runs**: 1 epoch instead of 3, and learning rate 1e-4 | The rubric says "hyperparameter exploration"; before this we only had two learning rates | `hyperparameter_experiment/` |
| W3 | **Charts and tables of the dataset** | The rubric says "data distribution analysis" | `data_analysis/` |
| W4 | **Report text** for Task 3, with all results filled in | To make writing the final report easier | `report_draft_task3.md` |
| W5 | **Checked whether the Task 3 model forgot NLI** (tested on the Task 2 NLI test set, 5,010 examples) | Task 3 retrains our Task 2 model, so it could have lost its NLI skill. This also links Task 3 back to Task 2 | `nli_forgetting_check/` |

Each experiment's settings were written down in a `plan.json` **before** it ran, so no result was cherry-picked.

## What we found (the short version)

1. **0–32 training examples: the model is still the NLI model.** It answers every request with label digits like `2222222…`.
   - Without the spell-checker, 0% of answers are usable.
   - With it, 100% are correctly formatted, but the model gives the **same answer to almost every request**.
   - → The spell-checker **fixes the format, not the meaning.**
2. **128 examples: the spell-checker clearly helps.** 18% of answers broke the format (usually by putting the dimension, like "customer_segment", in the metric field). The spell-checker fixed all of them, changed nothing else, and added 14 fully correct answers (9.4% → 11.4%).
3. **Full model (1,760 examples): no effect.** It never had to step in. It also costs no measurable extra time.
4. **"Parses as JSON" is a misleading metric.** The weak models' digit strings count as valid JSON numbers (about 100% "valid") while being 0% usable. Schema compliance is the metric to report.
5. **Hyperparameters:**
   - Learning rate 1e-4 had the *lowest* dev loss but made the only format errors of any fully trained model: it copied "net" from "net profit" into the aggregation field.
   - 1 epoch was nearly as good as 3 (527/528 correct).
6. **No forgetting.** The Task 3 models still score about 75.6% on the Task 2 NLI test, the same as the Task 2 model (75.23%, exactly what the notebook recorded). Different prompts (`Premise: … Label:` vs `Request: … JSON:`) let the model keep both skills.
7. **Dataset:** test requests are longer than training requests (about 26 vs 20 tokens), because they use different sentence templates. So the tests also check generalisation to new phrasing.

![data size results](data_size_experiment/data_size_curves.png)

## Where the trained models are (important)

Model files are about 480 MB each, too big for GitHub, which rejects files over 100 MB. They are **not in git**. They live on Thoai's laptop in `task3/runs/` (ignored by git). To keep the work safe:

- **Everything else is in git:** every model output (predictions), every score, training histories, settings and logs. All results can be re-checked without the models: `python task3/score_predictions.py <folder> --splits ...`.
- **Every model can be rebuilt exactly.** Training is deterministic: the 1-epoch run reproduced the baseline's first epoch to every digit, and the re-tested baseline reproduced its old outputs 700/700. `model_checkpoints_manifest.json` lists each model's rebuild command and its SHA-256 fingerprint, so a rebuilt model can be checked against the original. Rebuilding takes about 1–2 minutes per model on a GPU, on the same kind of machine. A different GPU may give tiny numerical differences.
- **Recommended:** upload at least `task3/runs/baseline/best.pt` (the main Task 3 model) and the Task 2 `model.pt` to the team Google Drive.

## Compatibility with the 1 December notebook update

These runs started from the repository before the "Finalize Task 3 notebook" commit (a780d3f) and were then rebased onto it. We checked that the update does not affect the results:

- The GPT-2 and AdamW code that `train.py` loads from the notebook is identical apart from docstrings.
- The new `task3/tokenizer/` has the same vocabulary and merges as the tokenizer these runs used (`task3/runs/baseline/tokenizer`). Use either one.

## What's still open

- The professors answered on 3 Dec. What changed because of it is in [`CONSULT_FOLLOWUP_2026-12-03.md`](CONSULT_FOLLOWUP_2026-12-03.md).
- Not run yet (optional): extra random seeds for the small training sizes.
- The XNLI-1.0 data used for W5 is on Thoai's laptop in the repository root (ignored by git, as before). Re-download it from https://dl.fbaipublicfiles.com/XNLI/XNLI-1.0.zip if needed.
- Someone should review `report_draft_task3.md` before it goes into the final report.

## Files added or changed

| File | What it is |
|---|---|
| `task3/train.py` | New `--train-size N` option (train on N random examples; the dev set stays complete). Nothing else changed. |
| `task3/run_data_size_experiment.py` | Runs the whole W1 experiment; skips finished steps if restarted |
| `task3/summarize_data_size_experiment.py` | Builds the W1 table and chart |
| `task3/analyze_dataset.py` | Builds the W3 dataset charts and tables |
| `task3/nli_forgetting_check.py` | Runs the W5 NLI check (needs XNLI-1.0/ in the repository root) |
| `task3/review/run_logs_2026-12-03/` | The exact script and full log of the overnight run |
| `.gitignore` | Ignores the two reference PDFs |
