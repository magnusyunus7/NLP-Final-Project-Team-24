# Task 3: changes after the professor consult (3 December 2026)

A plain-language summary for the team. Read `WHAT_WE_DID_2026-12-03.md` first if you missed the earlier work.

## The problem

At the consult we asked the professors 9 questions about Task 3. Three answers meant we had more work to do:

| # | What the professors said | Why it was a problem for us |
|---|---|---|
| Q2 | 20 hand-written test requests is too few. Aim for about 100, e.g. LLM-generated with a way to check them. | With 20 requests, one mistake moves accuracy by 5%. Our "real-sounding request" results were too noisy to trust. |
| Q7 | Look at more, and more varied, hyperparameters, not just the learning rate. | We had only tried learning rate and number of epochs. |
| Q9 | An AI disclosure statement is required in the report. | We didn't have one. |

The other answers:
- **Q1:** focus the report on what we tried and learned, not on how big the extension is.
- **Q3:** optional, so we're leaving it.
- **Q4:** our approach is fine but must be explained clearly.
- **Q5:** we may shift the rubric weights.
- **Q6:** forgetting can be measured if there's space; we already did this and found no forgetting.
- **Q8:** they may ask for the model checkpoints.

All 9 answers are in the shared plan doc.

## The goal

1. A bigger, trustworthy test set of about 100 requests that don't come from our sentence templates.
2. A hyperparameter study that varies several settings, not just the learning rate.
3. Report text that covers points 1 and 2, explains what we learned, and includes an AI disclosure statement.

## What we did

### 1. New test set: 100 LLM-written requests (`llm_test_v1/`)

- We picked 130 target answers at random but evenly spread, so every metric, chart type and so on appears about equally often.
- **AI #1** wrote one dashboard request for each answer, in 8 different styles: questions, business context ("Finance wants to know…"), terse notes ("Avg profit by region, bar."), rejected alternatives ("not a pie chart"), and so on. It never saw our training data, so it couldn't copy our templates.
- **AI #2** read each request *without seeing the intended answer* and wrote down what it thought the answer was, flagging anything unclear.
- A request was kept only if AI #2's answer matched exactly. All 130 matched and none were flagged. We kept 100, evenly balanced, and **froze** the file (fingerprint `1f08d6b6…`), so it can't be quietly changed.
- The wording is very different from our training sentences: only about 10% overlap in three-word phrases.
- ⚠️ **Teammate task:** two AIs agreeing could still be too optimistic. Please open `llm_test_v1/human_spot_check.csv` and mark yes/no on whether each of the 20 answers is right. Then the report can say a human checked it too.

### 2. Varied hyperparameter study (`hyperparameter_experiment/plan_v2.json`)

We added new options to `task3/train.py`. With the defaults, the script trains exactly as before, and the run's first step checks this. The plan was written **before** running, and changes one setting at a time:

| Setting | Tried | Baseline |
|---|---|---|
| Batch size (examples per update) | 1, 16 | 4 |
| Weight decay (keeps weights small) | 0, 0.1 | 0.01 |
| Learning-rate schedule | warm up, then slowly decrease | constant |
| Gradient clipping (caps big updates) | off | on (1.0) |
| How much of the model is trained | only the last 2 of 12 layers | all layers |
| Random seed | 25, 26 | 24 |
| Learning rate, epochs (already done before) | 2e-5, 1e-4; 1 epoch | 5e-5; 3 epochs |

Every setting is trained **twice**:
- **On all 1,760 examples.** The model is near 100% here, so differences are tiny.
- **On only 128 examples.** The model is only about 10% exact here, so differences between settings actually show up.

The two extra seeds show how much results change by pure chance, so we don't over-read small differences.

Every model is tested on all 5 test sets, including the new 100-request one. The spell-checker (constrained decoding) is also tested on the new set.

Status: **done (3 Dec).** The safety check passed: with the new options left at their defaults, the retrained model matched the original exactly.

## What we found

Full tables: `hyperparameter_experiment/v2/results.md`. Exact match over all 800 test requests:

| One change from the baseline | All 1,760 examples | Only 128 examples |
|---|---:|---:|
| Baseline | 98.8% | 9.9% |
| Other seeds (25 / 26) | 97.9% / 98.9% | 21.0% / 10.4% |
| Learning rate 2e-5 / 1e-4 | 98.4% / 97.8% | 0% / 60.5% |
| 1 epoch | 98.2% | 0% |
| Batch size 1 / 16 | 98.4% / 98.8% | **97.4%** / 0% |
| Weight decay 0 / 0.1 | 98.9% / 98.5% | 9.9% / 9.9% |
| Warm-up then decay | 98.5% | 0% |
| No gradient clipping | 98.4% | 2.4% |
| Train only the last 2 layers | **41.0%** | 0% |

In plain words:

1. **With all the data, the settings barely matter.** Every full-training setting scores 98–99%. Just changing the random seed moves results as much as changing a setting does, so none is truly better.
2. **With little data, what matters is how many updates the model gets.** 128 examples at batch size 4 is only 96 updates. Anything that makes fewer or smaller updates leaves the model still answering like the NLI model (0%). Anything that makes more or bigger updates helps a lot: **batch size 1 (384 updates) reaches 97.4% from only 128 examples**, almost as good as all the data.
3. **This corrects our earlier data-size story.** The 128-example model was weak because it got too few updates, not because 128 examples are too few. It is still a fine test case for the spell-checker, which just needs a model that makes format mistakes.
4. **Training only the last 2 layers isn't enough.** The format stays right, but only 41% of answers are fully correct.
5. **The new 100-request test set is harder.** The full model gets 91/100 (seeds: 84–91), against about 100% on our template tests. All 9 mistakes follow two patterns:
   - "column chart", a word never seen in training, gets read as a table;
   - "add up … and divide by the number of records" (an average) gets read as a sum.
   So the model leans on keywords it has seen before.
6. **Spell-checker on the new set:** the same as before. It never acts on the full model, and it fixes all 18 broken answers of the 128-example model without making them more correct.

All of this is now in `report_draft_task3.md` (§3.3, §3.4, §3.6 and §3.7).

### 3. Report draft (`report_draft_task3.md`)

- New section explaining the 100-request test set.
- **Rubric weights changed to 3 / 3 / 4**: one mark moved from fine-tuning to constrained decoding, where most of our findings are. ⚠️ Team to confirm.
- New "What we learned" section.
- **Draft AI disclosure statement.** ⚠️ Everyone: check it matches how *you* used AI (Tasks 1–2, presentation, writing), and add anything missing.
- Results tables waiting on the GPU run are marked **PENDING**.

## To-do for teammates

- [ ] Mark the 20 rows in `llm_test_v1/human_spot_check.csv`
- [ ] Check and complete the AI disclosure statement
- [ ] Confirm the 3 / 3 / 4 rubric weights
- [ ] Upload `best.pt` and `model.pt` to Drive, in case the professors ask for checkpoints (Q8)

## Files

| File | What it is |
|---|---|
| `task3/review/llm_test_v1/llm_test_v1.jsonl` | The new 100-request test set (frozen) |
| `task3/review/llm_test_v1/verification_report.jsonl` | Every candidate, AI #2's blind answer, and why it was kept |
| `task3/build_llm_test.py` | Builds and checks the test set |
| `task3/review/hyperparameter_experiment/plan_v2.json` | The study plan, written before running |
| `task3/run_hyperparameter_study.py` | Runs the whole study; skips finished steps if restarted |
| `task3/summarize_hyperparameter_study.py` | Builds the results tables; archives every run's predictions and settings in `hyperparameter_experiment/v2/runs/` |
| `task3/review/run_logs_2026-12-03/hp_study*.log` | Full logs of the GPU run (two parallel workers) |
| `task3/train.py` | New options: weight decay, clipping, schedule, warm-up, partial training |
