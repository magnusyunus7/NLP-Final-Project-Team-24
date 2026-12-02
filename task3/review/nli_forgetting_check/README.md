# NLI forgetting check (completed 3 December 2026)

**Question.** Task 3 retrains the Task 2 NLI model to write JSON. Does it forget how to do NLI ("catastrophic forgetting")?

**Method** (fixed in `plan.json` before running): evaluate the Task 2 model and three Task 3 models on the full XNLI English test set (5,010 examples). The notebook's own `XNLIDataset` loads the data, and the Task 2 prompt (`Premise: …\nHypothesis: …\nLabel:`) and metric (the greedy next token must equal the gold digit) are reused. No training was done. Script: `task3/nli_forgetting_check.py`.

| Model | NLI test accuracy |
|---|---:|
| Task 2 model (before any JSON training) | 75.23% |
| Task 3, 128 JSON examples | 75.77% |
| Task 3, 1 epoch on all 1,760 | 75.73% |
| Task 3 baseline, 3 epochs (our main model) | 75.61% |

**Reproduction check.** 75.23% is exactly the test accuracy recorded in the notebook for Task 2 run 1 (GPT-2 small, digits, 1 epoch). This confirms the evaluation matches Task 2 and that `model.pt` is that run.

**Findings**

- **No forgetting.** Every Task 3 model stays within ±0.6 percentage points of the Task 2 model. That difference is smaller than the sampling uncertainty of a 5,010-example test (about ±1.2 points at 95%), so we read it as "unchanged", not "improved".
- Every model still answers every NLI prompt with a label digit (100% of predictions are 0, 1 or 2). Restricting the choice to the three labels gives the same accuracy.
- **Likely reason:** the JSON task uses a different prompt (`Request: … JSON:`) and is a short fine-tune (at most 1,320 small steps). The model learned a new behaviour for the new prompt without overwriting the old one. Each prompt triggers its own skill; this check does not test both in one prompt.

**Contrast with the data-size experiment.** Before JSON training, the model answered *JSON prompts* with NLI digits (`2222…`). After training it answers JSON prompts with JSON, and NLI prompts still with the right NLI digits.

**Limitations.** One seed; English only; greedy single-token metric as in Task 2.
