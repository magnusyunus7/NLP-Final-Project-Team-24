# Training-data size versus constrained decoding (completed 3 December 2026)

**Question.** Our baseline is already 100% schema-valid, so the constraint never acts on it. How much does constrained decoding change validity and accuracy when the model is weaker?

**Design** (fixed in `plan.json` before any run): fine-tune the Task 2 checkpoint on a seeded random sample of 0, 4, 8, 16, 32, 128 or all 1,760 training examples. Settings are unchanged (3 epochs, batch 4, lr 5e-5, seed 24), and the full dev set selects the checkpoint. Size 0 is the Task 2 model itself. Size 1,760 is the existing baseline checkpoint, not retrained. Every model is evaluated with both decoders on all 700 frozen test requests (528 synthetic, 132 compositional, 20 human, 20 AI challenge). This was one run on the RTX 4060 Laptop GPU, 22:30–00:54. Optional extra seeds have not been run.

**Consistency check.** The size-1,760 unconstrained outputs reproduce the original baseline generations exactly (700/700).

## Results (pooled over the 700 test requests)

![curves](data_size_curves.png)

| Training examples | Decoder | Schema compliant | Exact match | Field accuracy | Steps where the constraint acted | Hit 100-token budget |
|---:|---|---:|---:|---:|---:|---:|
| 0 | unconstrained | 0.0% | 0.0% | 0.0% | – | 700 |
| | constrained | 100% | 0.4% | 26.6% | 44,637 | 0 |
| 4 | unconstrained | 0.0% | 0.0% | 0.0% | – | 700 |
| | constrained | 100% | 0.4% | 26.6% | 43,418 | 0 |
| 8 | unconstrained | 0.0% | 0.0% | 0.0% | – | 700 |
| | constrained | 100% | 0.4% | 26.6% | 43,404 | 0 |
| 16 | unconstrained | 0.0% | 0.0% | 0.0% | – | 700 |
| | constrained | 100% | 0.4% | 27.0% | 44,352 | 0 |
| 32 | unconstrained | 0.0% | 0.0% | 0.0% | – | 700 |
| | constrained | 100% | 0.6% | 27.1% | 40,620 | 0 |
| **128** | unconstrained | **82.0%** | **9.4%** | **57.8%** | – | 0 |
| | constrained | **100%** | **11.4%** | **60.4%** | 134 | 0 |
| 1,760 | unconstrained | 100% | 99.9% | 100.0% | – | 0 |
| | constrained | 100% | 99.9% | 100.0% | 0 | 0 |

Per-benchmark rows: `results.csv`. Per-example outputs of every run: `runs/`.

## What the results show

1. **0–32 examples: the model has not left Task 2.** Unconstrained, every request gets an NLI label repeated to the budget (`2222…`, `1111…`). Note that **JSON validity is misleading here**: those digit strings parse as JSON numbers, so "JSON valid" is about 100% while schema compliance is 0%. Schema compliance is the metric that matters. With the constraint, every output is a schema-valid object, but the model ignores the request: sizes 0, 4, 8 and 32 produce one identical object for all 700 requests, and size 16 produces two. Field accuracy of about 27% is what a constant answer earns. **The constraint guarantees structure, not meaning.**
2. **128 examples: the constraint helps measurably.** The model now writes JSON, but 126 of 700 outputs (18%) break the schema. 120 have an illegal value, most often the dimension copied into the metric slot (`"metric":"customer_segment"`, 62 times). 6 cannot be parsed. The constraint makes all 700 valid and changes only those outputs. It raises exact match from 9.4% to 11.4% (+14 requests) and field accuracy from 57.8% to 60.4%. Most corrected outputs still have other wrong fields: forcing a legal value does not supply the right one.
3. **1,760 examples: no effect.** The constraint never acts (0 interventions), outputs are identical, and the single error (`ai_010`, `maximum` for `sum`) is a legal value it cannot catch.
4. **Cost.** At 1,760 and 128 examples, mean latency is the same for both decoders (0.174 s vs 0.174 s; 0.176 s vs 0.175 s). For weak models the constrained decoder is *faster*, because it ends at a complete answer instead of running to the 100-token budget. Latencies from this run are lower than earlier sessions on the same GPU (about 0.40 s), so compare decoders only within this run.

## Limitations

One seed per size. The jump between 32 and 128 examples is not resolved (no sizes in between were planned). The test sets are mostly synthetic. Results describe this schema and this model.

## Reproduce

```powershell
venv/Scripts/python.exe -u task3/run_data_size_experiment.py      # needs a GPU; skips finished steps
python task3/summarize_data_size_experiment.py --plot              # rebuilds results from task3/runs/
```
