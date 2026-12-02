# Task 3 report draft (text-to-JSON with constrained decoding)

Draft text for the final report. All planned runs are complete (3 December 2026). Every number here comes from files in `task3/review/`; check before submitting.

## 3.1 Task and rubric

We replaced the default multilingual extension with a custom extension (handout §5.2). The task maps a natural-language dashboard request to a JSON specification of one chart, for example:

```
Request: Show total revenue by region using a bar chart.
JSON: {"metric":"revenue","dimension":"region","aggregation":"sum","chart_type":"bar"}
```

The JSON has four required fields, each from a closed set: 5 metrics, 5 dimensions, 4 aggregations and 3 chart types. One rule links them: a line chart requires `dimension = month`. This leaves 220 valid answers (`task3/schema.json`). The format is our own simplified specification inspired by Tableau dashboards, not an official Tableau format.

| Component | Deliverables | Marks |
|---|---|---:|
| Dataset & task formulation | Schema; reproducible synthetic dataset with disjoint templates and a held-out-combination split; human-written and AI-written supplementary test sets; data distribution analysis | 3 |
| Fine-tuning & baseline | Full fine-tuning of our Task 2 GPT-2; one-factor hyperparameter study (learning rate 2e-5 / 5e-5 / 1e-4, epochs 1 / 3); unconstrained greedy evaluation | 4 |
| Constrained decoding & evaluation | Schema-constrained decoder; comparison with unconstrained decoding on validity, schema compliance, field accuracy, exact match, precision/recall/F1 and latency; training-data-size study; NLI forgetting check | 3 |

## 3.2 Dataset

The data is generated from sentence templates with a fixed seed (24) by `task3/build_dataset.py`. We do not present it as real user data.

- **Splits.** Of the 220 valid answers, 44 (20%) are held out completely for a *compositional* test. The remaining 176 appear with 10 training templates, 3 dev templates and 3 test templates. Template families are disjoint across splits, and no request appears in two splits.
- **Supplementary sets.** 20 requests written by a team member (declared human-written, frozen before evaluation) and 20 AI-written challenge requests with new sentence structures. Neither was used for training or tuning.

[Insert table: split design, from `review/data_analysis/summary.md`]

[Insert figure: `review/data_analysis/field_distribution.png`]

Field values are roughly balanced, except that `line` is rare (8% of training) and `month` is the most common dimension (25%). Both follow from the rule that line charts need `month`. The compositional split is skewed by which combinations were held out: it has more `sum` (36% vs 22% in training), `month` (36% vs 25%), `revenue` and `discount_amount`.

[Insert figure: `review/data_analysis/request_length_hist.png`]

Test prompts are longer than training prompts: 25.7 GPT-2 tokens on average versus 20.1, and the two ranges barely overlap. This comes from the disjoint templates, so the tests also check generalisation to longer, differently phrased requests. Answers are short and uniform (about 24 tokens including end-of-sequence).

## 3.3 Fine-tuning

We start from our Task 2 English-NLI checkpoint and fine-tune all 125M parameters with our own AdamW. Each training sequence is `Request: <request>\nJSON: <answer><EOS>`. The loss is computed only on the answer and EOS tokens; the prompt tokens are masked with -100, as for the NLI label in Task 2. Baseline settings: 3 epochs, batch size 4, constant learning rate 5e-5, weight decay 0.01, gradient clipping at norm 1.0, seed 24. The checkpoint with the lowest dev response-token loss is kept. Training takes about 2 minutes on an RTX 4060 Laptop GPU.

At inference the model receives `Request: <request>\nJSON:` and decodes greedily for at most 100 new tokens or until EOS. Outputs are never repaired before scoring.

**Metrics.** JSON validity (parses as one JSON value); schema compliance (satisfies `schema.json`, no duplicate keys); field accuracy (correct fields / 4n); object exact match; micro precision/recall/F1 over key-value pairs; generation latency (warm-up first, CUDA synchronised, model loading excluded).

[Baseline results table: from `CONSTRAINED_DECODING.md` / `review/learning_rate_experiment/test_comparison.csv`]

**Hyperparameter study.** We change one setting at a time from the baseline. All settings were fixed in advance (`review/learning_rate_experiment/plan.json`, `review/hyperparameter_experiment/plan.json`).

| Setting | Best dev loss | Synthetic test | Compositional | Human | AI challenge |
|---|---:|---:|---:|---:|---:|
| Baseline: 3 epochs, lr 5e-5 | 1.76e-6 | 528/528 | 132/132 | 20/20 | 19/20 |
| lr 2e-5 | 7.04e-6 | 528/528 | 132/132 | 20/20 | 20/20 |
| lr 1e-4 | 2.22e-7 | 525/528 | 132/132 | 20/20 | 19/20 |
| 1 epoch | 7.91e-6 | 527/528 | 132/132 | 20/20 | 20/20 |

(Exact match; all outputs in every setting are parsable JSON.)

All settings learn the task almost perfectly, so the differences are 1–3 examples out of 700 from single-seed runs. Two findings stand out. First, **the lowest dev loss did not give the best test accuracy**: lr 1e-4 has the lowest dev loss but makes the only structural errors of any fully trained model. On three test requests containing "net profit … sum aggregation", it copied "net" into the aggregation field (`"aggregation":" net"`). Second, **one epoch is almost enough**: the 1-epoch model makes a single semantic error. Because training is deterministic, its dev loss matches the baseline's first epoch exactly. Lower learning rates converge more slowly (dev loss after epoch 1: 1.2e-4 at 2e-5 vs 7.9e-6 at 5e-5). We keep the baseline as the selected model.

## 3.4 Constrained decoding

**Method.** The schema allows exactly 220 objects. We serialise each one exactly as in training (compact JSON, fixed key order), with and without the leading space that follows `JSON:`, which gives 440 legal strings. All their prefixes are stored in a hash set. Because the set of legal outputs is finite, this is a finite-state automaton over that set. It is exact for our schema and simpler than the general JSON grammar described in our proposal. It would not scale to open-ended values such as free-text filters or numbers; those would need a grammar-based automaton.

At each greedy step:

1. If the model's top token keeps the output a legal prefix, it is used. The output is then identical to unconstrained greedy decoding whenever the model is already correct.
2. Otherwise the decoder takes the highest-scoring token that keeps the output legal. This equals the argmax over a masked vocabulary, without building a 50,257-entry mask at every step. Each such step is counted as an *intervention*.
3. EOS is allowed only after a complete answer, and is then the only allowed token.
4. A token is also rejected if the answer could no longer be finished within the remaining budget. Every output is therefore complete, schema-valid JSON.

The constraint cannot make a wrong but allowed value correct; for example, it accepts `maximum` where `sum` was meant.

**Result on the baseline checkpoint.** On all 700 test requests, the model's top token was never illegal (0 interventions over 17,117 steps). Constrained decoding changed no output, so accuracy was identical. The constraint check costs about 0.16 ms per step, under 1% of decoding time on the GPU.

**Training-data-size study.** Because the baseline is already 100% valid, it cannot show what the constraint adds. We therefore trained weaker models on 0, 4, 8, 16, 32 and 128 randomly sampled examples, alongside the full 1,760, and evaluated both decoders on every model over all 700 test requests (`review/data_size_experiment/plan.json`, fixed before any run). The 1,760 model reproduced the original baseline outputs exactly (700/700).

[Insert figure: `review/data_size_experiment/data_size_curves.png`]

| Training examples | Schema compliant (unconstrained → constrained) | Exact match | Field accuracy |
|---:|---|---|---|
| 0, 4, 8, 16, 32 | 0% → 100% | 0% → 0.4–0.6% | 0% → 26.6–27.1% |
| 128 | 82.0% → 100% | 9.4% → 11.4% | 57.8% → 60.4% |
| 1,760 | 100% → 100% | 99.9% → 99.9% | 100% → 100% |

Three regimes appear:

- **Up to 32 examples, the model still behaves like the Task 2 NLI model.** It answers every request with label digits (`2222…`) until the 100-token budget. These digit strings parse as JSON numbers, so plain JSON validity is about 100% while schema compliance is 0%. JSON validity alone is therefore a misleading metric. With the constraint, every output is a valid object, but the model ignores the request and returns one fixed object for nearly all 700 requests. That earns only the roughly 27% field accuracy of a constant answer.
- **At 128 examples, the constraint helps measurably.** 18% of unconstrained outputs break the schema, mostly by copying the dimension into the metric field (for example `"metric":"customer_segment"`). The constraint repairs exactly those 126 outputs and changes no others. It adds 14 exact matches (9.4% → 11.4%), but most repaired outputs still have other wrong fields.
- **At 1,760 examples, the constraint never acts.**

The constraint costs nothing measurable here: mean latency is equal for both decoders at 128 and 1,760 examples (about 0.175 s). For weak models it is faster, because it stops at a complete answer instead of running to the budget. **Conclusion:** constrained decoding guarantees schema-valid output at negligible cost, and the guarantee matters most for under-trained models. It cannot supply meaning the model has not learned, so accuracy still depends on training.

## 3.5 Does the model forget NLI?

Task 3 retrains our Task 2 NLI model, so we checked for catastrophic forgetting. We evaluated the Task 2 model and three Task 3 models on the full XNLI English test set (5,010 examples), using Task 2's prompt and metric (`review/nli_forgetting_check/`).

| Model | NLI test accuracy |
|---|---:|
| Task 2 model (before JSON training) | 75.23% |
| Task 3, 128 JSON examples | 75.77% |
| Task 3, 1 epoch | 75.73% |
| Task 3 baseline, 3 epochs | 75.61% |

The Task 2 score reproduces the notebook's recorded test accuracy exactly (75.23%). No Task 3 model forgot NLI: all are within 0.6 points of the original, which is inside the sampling uncertainty of about ±1.2 points. Every model still answers NLI prompts with a label digit. A likely reason is that the two tasks use different prompts (`Premise: … Label:` versus `Request: … JSON:`) and the JSON fine-tune is short. The model learned a new behaviour for a new prompt without overwriting the old one.

## 3.6 Limitations

- The training data and main test sets are synthetic and share a small vocabulary. Results do not establish performance on real user requests or on requests outside the schema (filters, date ranges, several metrics).
- The human-written and AI-written sets have only 20 requests each, so a single example moves exact match by 5 percentage points.
- The data-size study used one seed per size, and no sizes between 32 and 128 were planned, so where the model switches to JSON is not resolved.
- Each setting was trained once with one seed. Small differences between settings, such as the one AI-challenge example that 2e-5 gets right and 5e-5 does not, are observations, not evidence of a reliable advantage.
- The constraint guarantees structure, not meaning, and depends on the schema being small and closed.
- The supplied CPU timings and the local GPU timings were measured on different hardware and are not directly comparable.
