# Constrained decoding (Task 3 extension)

Same checkpoint (`task3/runs/baseline/best.pt`), same tokenizer, same frozen benchmarks, no retraining. One run evaluates **both** decoders in the same process, so device, warm-up, prompt format (`Request: ...\nJSON:`), budget (100 new tokens), stopping rule (EOS) and timing boundary are identical. Nothing is repaired after generation.

## Method

`schema.json` allows a finite set of answers: 5 metrics × 5 dimensions × 4 aggregations × 3 chart types, minus line charts whose dimension is not `month`, which leaves **220 objects**. The set is enumerated using `score_predictions.score_one` as the oracle, so the decoder and the audit can never disagree about what is valid. Each object is serialised exactly like the training answers (compact JSON, key order metric → dimension → aggregation → chart_type), optionally after the single leading space that follows `JSON:` in training. That gives 440 legal strings. All their prefixes are stored in a hash set.

At each greedy step:

1. If the model's argmax token keeps the text a legal prefix, it is used. The output is then **identical** to unconstrained greedy whenever the model is already producing a legal answer.
2. Otherwise, tokens are scanned in descending logit order (top-64, then a full sort if needed) and the first legal one is taken. This equals the argmax over the masked vocabulary, without building a 50,257-entry mask each step. Each rejected argmax is logged as an **intervention**.
3. EOS is legal only once a complete answer has been produced, and after that it is the only legal token.
4. **Budget-aware:** a token is also rejected if the answer could no longer be finished in the remaining steps. The fewest steps needed to finish from every prefix are precomputed with GPT-2's real tokens; any answer needs at least 22 steps against a budget of 100. So every output is complete, schema-valid JSON, even for a model that spells the answer one character at a time.

What it cannot do: if the model picks a wrong but allowed value (e.g. `maximum` instead of `sum`, as in `ai_010`), the constraint keeps that value. It enforces structure and the schema, not meaning.

Latency includes all constraint overhead. Excluded, like model loading: building the 440-string set, the prefix table and the token-text table (about 0.2–2 s, once, reported in `run_config.json`). To reduce drift bias, the two decoders alternate order on every example.

## Files

| File | Purpose |
| --- | --- |
| `constrained_decoding.py` | Decoder and evaluation CLI. Writes per-decoder predictions plus a comparison. |
| `test_constrained_decoding.py` | 8 unit tests, no checkpoint needed (mock models with the real GPT-2 tokenizer). |

Checks already done without the real checkpoint:

- **Unit tests:** all 8 pass. They show that:
  - the legal set is exactly the 220 schema objects;
  - every stored answer in `data/` and `review/` is in it and serialises identically;
  - output is token-for-token identical to greedy when the model is valid;
  - trailing text, missing fields, off-enum values, line+non-month, bad chart types and duplicate keys are all corrected;
  - random-logit models always finish valid JSON, even with the tightest budget (22 steps);
  - the choice equals the masked argmax.
- **End-to-end CLI run:** this used a randomly initialised GPT-2 built from the team's notebook classes. Unconstrained output was 0% valid (garbage until the 100-token budget ran out); constrained output was 100% JSON-valid and 100% schema-compliant. `score_predictions.py` confirms the same numbers.

## Run it

From the repository root, on the machine that has the baseline run folder:

```powershell
venv/Scripts/python.exe -m unittest task3/test_constrained_decoding.py -v
venv/Scripts/python.exe -u task3/constrained_decoding.py --checkpoint task3/runs/baseline/best.pt --tokenizer task3/runs/baseline/tokenizer --device cuda --output task3/runs/decoding_synthetic
venv/Scripts/python.exe -u task3/constrained_decoding.py --checkpoint task3/runs/baseline/best.pt --tokenizer task3/runs/baseline/tokenizer --device cuda --evaluation-files task3/review/human_test.jsonl task3/review/ai_challenge.jsonl --output task3/runs/decoding_review
```

On Colab or Kaggle (GPU runtime), upload the repo plus `best.pt` and the `tokenizer/` folder into `task3/runs/baseline/`. Then:

```python
!pip install -q "transformers>=4.40,<5" einops
%cd NLP-Final-Project-Team-24-main
!python -m unittest task3/test_constrained_decoding.py
!python -u task3/constrained_decoding.py --checkpoint task3/runs/baseline/best.pt --tokenizer task3/runs/baseline/tokenizer --device cuda --output task3/runs/decoding_synthetic
!python -u task3/constrained_decoding.py --checkpoint task3/runs/baseline/best.pt --tokenizer task3/runs/baseline/tokenizer --device cuda --evaluation-files task3/review/human_test.jsonl task3/review/ai_challenge.jsonl --output task3/runs/decoding_review
```

The first run covers the 528 + 132 synthetic tests. It runs each example twice (once per decoder), so it takes roughly twice the baseline's evaluation time. Each output folder contains:

- `comparison.md` / `comparison.json`: validity, schema compliance, exact match, field accuracy, micro P/R/F1, invalid and wrong counts, mean/median/p95 latency, output tokens, ms per decoding step, budget stops, interventions, outputs changed and latency overhead.
- `<split>_side_by_side.csv`: every request with the expected answer, both outputs, correctness and latency.
- `unconstrained/` and `constrained/`: `*_predictions.jsonl` (same format as `train.py`) plus `metrics.json`, so `python task3/score_predictions.py <dir> --splits ...` also works on each.
- `run_config.json`: checkpoint SHA-256, benchmark SHA-256s, GPU, versions and settings.

`--rescore --output <dir>` rebuilds the comparison from saved predictions without the model.

**Consistency check:** the `unconstrained` outputs should match the baseline's saved generations (e.g. `review/human_test_results.csv`, `review/ai_challenge_results.csv`), because the computation is identical. If they don't match, the checkpoint or tokenizer differs.

## Results (30 November 2026)

**Setup.**
- **Checkpoint:** `task3/runs/baseline/best.pt`, SHA-256 `bad1486305fecf2f4c89a2f7a677c9b179b02f19072942c1be8426af8d7be939`. No retraining.
- **Benchmarks:** the four frozen sets. The human-set hash `7b6eb07a…` matches `human_test_baseline_summary.json`.
- **Decoding:** greedy, budget 100 tokens, prompt `Request: …\nJSON:`.
- **Hardware:** CPU (2 vCPU, PyTorch 2.15.0, transformers 4.57.6), because no GPU was available. Both decoders ran in the same process, alternating per example.
- **Files:** everything is in `review/constrained_decoding_results/`, including per-example predictions and side-by-side CSVs.

**Reproduction check.** The unconstrained outputs are character-for-character identical to the baseline generations saved in `review/human_test_results.csv` and `review/ai_challenge_results.csv` (40/40). This confirms the same checkpoint, tokenizer and decoding as the original baseline.

| Benchmark | n | Decoder | JSON valid | Schema compliant | Exact match | Field acc. | Micro F1 | Interventions | Outputs changed | Mean / median latency (s) | Mean tokens |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Synthetic test (new wording) | 528 | unconstrained | 100% | 100% | 100% | 100% | 100% | – | – | 1.723 / 1.703 | 23.43 |
| | | constrained | 100% | 100% | 100% | 100% | 100% | 0 | 0 | 1.715 / 1.683 | 23.43 |
| Synthetic compositional | 132 | unconstrained | 100% | 100% | 100% | 100% | 100% | – | – | 1.566 / 1.510 | 23.66 |
| | | constrained | 100% | 100% | 100% | 100% | 100% | 0 | 0 | 1.566 / 1.523 | 23.66 |
| Human-written (tdh) | 20 | unconstrained | 100% | 100% | 100% (20/20) | 100% | 100% | – | – | 1.535 / 1.524 | 23.00 |
| | | constrained | 100% | 100% | 100% (20/20) | 100% | 100% | 0 | 0 | 1.464 / 1.429 | 23.00 |
| AI-written challenge | 20 | unconstrained | 100% | 100% | 95% (19/20) | 98.75% | 98.75% | – | – | 1.677 / 1.686 | 23.25 |
| | | constrained | 100% | 100% | 95% (19/20) | 98.75% | 98.75% | 0 | 0 | 1.550 / 1.509 | 23.25 |

**Constraint overhead,** measured directly with `measure_constraint_overhead.py` over the 40 review requests (965 decoding steps, CPU):
- **Per step:** 0.15 ms mean (0.14 ms median, 0.83 ms max) for the constraint check, against about 60 ms for the GPT-2 forward pass. That is **0.25% of decoding time**, or about 3.7 ms per request.
- **End to end:** the latency differences between decoders (−70, −128, −8 and +0.5 ms per request) are within CPU timing noise and have no consistent sign.
- **GPU:** the forward pass is about 17 ms per step on the baseline's RTX 4060 (0.40 s / 23 tokens), so the expected share is still about 1%. Run `python task3/measure_constraint_overhead.py --device cuda` there to confirm.

**Interpretation.**
1. **No changes on this checkpoint.** At none of the 17,117 constrained decoding steps (700 requests) was the model's argmax illegal, so constrained decoding changed no output. The fine-tuned model already produces only legal answers on these supported-schema requests, and accuracy is identical by construction.
2. **What the constraint adds is a guarantee.** Validity and schema compliance now hold by construction, at negligible cost, instead of only empirically on the sets we happened to test. That guarantee is checked in the unit tests and in the random-weight run (0% → 100% schema-valid), not by these benchmarks.
3. **It cannot fix semantic errors.** `ai_010` ("month-by-month totals of operating cost" → `maximum` instead of `sum`) is unchanged: `maximum` is a legal value, so the constraint has no reason to intervene. The remaining errors are semantic, not structural.
4. **Limitations:**
   - Latency was measured on CPU, so absolute times aren't comparable with the GPU baseline's 0.40 s. Only the within-run comparison and the per-step overhead are.
   - The constraint enumerates the 220 legal answers, which works because the schema is small and closed. Open-ended values (free-text filters, numbers) would need a grammar-based automaton instead.
   - Outputs are limited to the training serialisation (fixed key order, compact spacing).
   - With baseline validity already at 100%, these benchmarks can't show a validity benefit. Report the controlled invalid-output tests separately. Choose any additional training settings using dev data rather than selecting a deliberately worse test result to manufacture a validity gain.

## Local verification (1 December 2026)

The received implementation was imported without overwriting existing project files. All eight unit tests passed locally using the saved GPT-2 tokenizer. The supplied CPU run's checkpoint hash and all four benchmark hashes exactly match this workspace. All 700 supplied paired examples were checked for coverage, original labels, recomputed scores, and exact reproduction of the original baseline generations; both decoders match every original output.

The random-weight neural-model experiment described earlier is teammate-reported: the zip contains no corresponding saved predictions/run configuration. It was not independently reproduced here. The locally verified robustness evidence is the mock-logit unit tests with the real GPT-2 tokenizer, including invalid continuations, random logits, and tight budgets.

Both decoders were also run on the **40 review examples on the local RTX 4060 Laptop GPU**, with the same checkpoint, saved tokenizer, prompt format, 100-token budget, warm-up, and alternating decoder order. The 660 synthetic cases were audited from the supplied CPU artifacts, not rerun on the GPU.

| Local GPU review benchmark | Human requests | AI challenge |
| --- | ---: | ---: |
| Examples | 20 | 20 |
| Unconstrained / constrained exact match | 100% / 100% | 95% / 95% |
| Unconstrained / constrained field accuracy | 100% / 100% | 98.75% / 98.75% |
| JSON validity and schema compliance, both decoders | 100% | 100% |
| Unconstrained mean latency | 0.3949 s | 0.3968 s |
| Constrained mean latency | 0.3976 s | 0.4135 s |
| Observed mean latency difference | +2.6 ms | +16.7 ms |
| Interventions / changed outputs | 0 / 0 | 0 / 0 |

These are single-run timings, not evidence of a stable speedup or a precise general overhead percentage. A separate instrumented GPU diagnostic on the same 40 requests (965 steps) measured mean constraint checking of **0.161 ms per step**, **3.878 ms per request**, or **0.978%** of measured model-plus-check time. That diagnostic includes its first model call, whereas the end-to-end paired comparison warms up both decoders. The timing boundaries and methods should be named when reporting either number.

The remaining AI challenge error is still `ai_010`: `maximum` instead of the requested `sum`. Both values satisfy the schema. Structural constraints did not improve semantic accuracy on these tests and should not be claimed to have done so.

Verified local results and all side-by-side outputs are in `task3/review/constrained_decoding_results/local_gpu_review/`. Import/provenance checks are in `integration_verification.json` in the parent folder. Original teammate CPU artifacts remain in `review_sets/`, `synthetic_sets/`, and `constraint_overhead_cpu.json`.
