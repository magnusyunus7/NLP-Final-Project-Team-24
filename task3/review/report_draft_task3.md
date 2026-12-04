# Task 3 report draft (text-to-JSON with constrained decoding)

Draft text for the final report. Every number here comes from files in `task3/review/`; check before submitting.

**Status (3 Dec, after the professor consult).** All planned runs, including the varied hyperparameter study, are complete. Only the human spot check of the LLM test set is PENDING. Following the professors' advice, the report is framed around what we tried and learned, not the size of the extension.

## 3.1 Task and rubric

We replaced the default multilingual extension with a custom extension (handout §5.2). The task maps a natural-language dashboard request to a JSON specification of one chart, for example:

```
Request: Show total revenue by region using a bar chart.
JSON: {"metric":"revenue","dimension":"region","aggregation":"sum","chart_type":"bar"}
```

The JSON has four required fields, each from a closed set: 5 metrics, 5 dimensions, 4 aggregations and 3 chart types. One rule links them: a line chart requires `dimension = month`. This leaves 220 valid answers (`task3/schema.json`). The format is our own simplified specification inspired by Tableau dashboards, not an official Tableau format.

The professors allowed us to shift the rubric weights. We moved one mark from fine-tuning to constrained decoding, because most of what we learned came from the decoding and data-size analysis (team to confirm):

| Component | Deliverables | Marks |
|---|---|---:|
| Dataset & task formulation | Schema; reproducible synthetic dataset with disjoint templates and a held-out-combination split; human-written, AI-challenge and a 100-request blind-verified LLM-written test set; data distribution analysis | 3 |
| Fine-tuning & hyperparameter study | Full fine-tuning of our Task 2 GPT-2; one-factor study of learning rate, epochs, batch size, weight decay, learning-rate schedule, gradient clipping, partial fine-tuning and seed, at full data and at 128 examples; unconstrained greedy evaluation | 3 |
| Constrained decoding & analysis | Schema-constrained decoder; comparison with unconstrained decoding on validity, schema compliance, field accuracy, exact match, precision/recall/F1 and latency; training-data-size study; NLI forgetting check | 4 |

## 3.2 Dataset

The data is generated from sentence templates with a fixed seed (24) by `task3/build_dataset.py`. We do not present it as real user data.

- **Splits.** Of the 220 valid answers, 44 (20%) are held out completely for a *compositional* test. The remaining 176 appear with 10 training templates, 3 dev templates and 3 test templates. Template families are disjoint across splits, and no request appears in two splits.
- **Supplementary sets.** 20 requests written by a team member (declared human-written, frozen before evaluation) and 20 AI-written challenge requests with new sentence structures. Neither was used for training or tuning.
- **LLM-written test set (100 requests).** The professors noted that 20 hand-written requests are too few: one example moves exact match by 5 points. We therefore built a larger non-template set (`review/llm_test_v1/`, `task3/build_llm_test.py`):
  1. We drew 130 target answers with a fixed seed, balancing every field value.
  2. An LLM wrote one request per target in one of eight styles: plain paraphrase, question, unusual field order, synonyms, business context, a rejected alternative ("not a pie chart"), an operational definition ("add up all the…") and terse notes. It had no access to our templates or data.
  3. A second, independent LLM session labelled every request *without* seeing the targets and flagged anything unclear.
  4. A request was kept only if the blind label matched its target on all four fields and it was not flagged. All 130 passed; we selected 100 with a seeded rule that keeps values balanced (each metric 20, each aggregation 25; bar 40, table 40, line 20) and froze the file (SHA-256 `1f08d6b6…`).

  The wording is far from our templates: the median trigram overlap with the closest training request is 0.10 (maximum 0.29). Because both checks were done by LLMs, agreement may be optimistic; a team member also checked a random sample of 20 (`human_spot_check.csv`, PENDING).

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

**Varied hyperparameter study.** The professors asked us to look beyond the learning rate. We fixed in advance (`review/hyperparameter_experiment/plan_v2.json`) one-factor changes to batch size (1, 16), weight decay (0, 0.1), schedule (linear warm-up for 10% of steps, then linear decay), gradient clipping (off), partial fine-tuning (only the last 2 of 12 blocks trained; embeddings frozen) and seed (25, 26). Each runs twice: on all 1,760 examples, where accuracy is near 100%, and on the same 128-example sample as the data-size study, where the baseline reaches only about 10% exact match, so differences become visible. Learning rate 2e-5 / 1e-4 and 1 epoch were also rerun at 128 examples. The two extra seeds give the run-to-run variation that other differences are judged against. A rerun with the new options at their defaults reproduced the original baseline's dev losses exactly, so the code change did not alter training.

Exact match over all 800 test requests (the five sets pooled; full tables per set in `review/hyperparameter_experiment/v2/results.md`):

| Setting (one change from baseline) | 1,760 examples | 128 examples |
|---|---:|---:|
| Baseline (batch 4, lr 5e-5, wd 0.01, clip 1.0, constant lr, all layers, 3 epochs, seed 24) | 98.8% | 9.9% |
| Seed 25 / seed 26 | 97.9% / 98.9% | 21.0% / 10.4% |
| Learning rate 2e-5 / 1e-4 | 98.4% / 97.8% | 0.0% / 60.5% |
| 1 epoch | 98.2% | 0.0% |
| Batch size 1 / 16 | 98.4% / 98.8% | **97.4%** / 0.0% |
| Weight decay 0 / 0.1 | 98.9% / 98.5% | 9.9% / 9.9% |
| Linear warm-up (10%) then decay | 98.5% | 0.0% |
| No gradient clipping | 98.4% | 2.4% |
| Train only the last 2 of 12 blocks | **41.0%** | 0.0% |

What the study shows:

- **With all the data, every full fine-tuning setting is equivalent.** The settings range from 97.8% to 98.9%, and the three seeds alone span 97.9–98.9% (84–91 of 100 on the LLM test). No setting beats the baseline by more than chance. Dev loss again failed to pick the best model: batch size 1 had by far the lowest dev loss (2.4e-8) but no better accuracy.
- **With little data, the number and size of updates decide everything.** 128 examples at batch size 4 give only 96 updates over 3 epochs. Every change that makes training take fewer or smaller steps left the model answering like the NLI model (0%): batch 16 (24 updates), 1 epoch (32), lr 2e-5, and warm-up with decay (lower average lr). Every change that makes more or larger steps helped: lr 1e-4 reached 60.5%, and batch size 1 (384 updates) reached **97.4%, almost as good as training on all 1,760 examples**. Removing gradient clipping hurt (2.4%). Weight decay made no difference at this scale.
- **This changes how to read our data-size study (§3.4).** It held the recipe fixed, so smaller training sets also meant fewer updates. Its 128-example result (about 10%) shows that 96 updates are too few, not that 128 examples are too few.
- **Partial fine-tuning is not enough for this task.** Training only the last 2 blocks, with the embeddings (and therefore the tied output layer) frozen, keeps the output format (99.5% schema-compliant) but gets only 41% of requests fully right. This suggests that mapping request words to field values needs changes in the lower layers or embeddings too; our experiment does not separate these.

## 3.4 Constrained decoding

**Method.** The schema allows exactly 220 objects. We serialise each one exactly as in training (compact JSON, fixed key order), with and without the leading space that follows `JSON:`, which gives 440 legal strings. All their prefixes are stored in a hash set. Because the set of legal outputs is finite, this is a finite-state automaton over that set. It is exact for our schema and simpler than the general JSON grammar described in our proposal. It would not scale to open-ended values such as free-text filters or numbers; those would need a grammar-based automaton.

At each greedy step:

1. If the model's top token keeps the output a legal prefix, it is used. The output is then identical to unconstrained greedy decoding whenever the model is already correct.
2. Otherwise the decoder takes the highest-scoring token that keeps the output legal. This equals the argmax over a masked vocabulary, without building a 50,257-entry mask at every step. Each such step is counted as an *intervention*.
3. EOS is allowed only after a complete answer, and is then the only allowed token.
4. A token is also rejected if the answer could no longer be finished within the remaining budget. Every output is therefore complete, schema-valid JSON.

The constraint cannot make a wrong but allowed value correct; for example, it accepts `maximum` where `sum` was meant.

**Result on the baseline checkpoint.** On the 100-request LLM test set the constraint again never acted (91/100 with both decoders). On all 700 test requests, the model's top token was never illegal (0 interventions over 17,117 steps). Constrained decoding changed no output, so accuracy was identical. The constraint check costs about 0.16 ms per step, under 1% of decoding time on the GPU.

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

The 128-example model behaves the same on the new LLM-written set: the constraint repairs all 18 invalid outputs (schema compliance 82% → 100%), but exact match stays at 13/100.

Note that this study kept the training recipe fixed, so fewer examples also meant fewer parameter updates. The hyperparameter study (§3.3) shows that the same 128 examples reach 97.4% with batch size 1, so the weak models here are weak mainly because of too few updates, not too few examples. They remain valid test cases for the decoder, which only needs models that make format errors.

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
- The human-written and AI-challenge sets have only 20 requests each, so a single example moves exact match by 5 percentage points. The 100-request LLM-written set reduces this to 1 point, but it was written and verified by LLMs, so it may be easier or more regular than real user requests.
- The data-size study used one seed per size and a fixed recipe, so example count and number of updates are confounded (see §3.3). No sizes between 32 and 128 were planned.
- **The model relies on keywords it saw in training.** The full model's 9 errors on the LLM test set fall into two patterns. Six requests say "column chart", a word never used in training, and the model answers `table`. Three describe an average as "add up … and divide by the number of records", and the model answers `sum`. Requests using unseen synonyms are a weakness that template data cannot reveal.
- Apart from the three seeds of the baseline, each setting was trained once. At full data the seed-to-seed spread (about 1 point overall, 7 points on the LLM test) is as large as any difference between settings. At 128 examples the seeds give 9.9–21.0%, so only large effects (0% vs 60–97%) can be trusted there.
- The constraint guarantees structure, not meaning, and depends on the schema being small and closed.
- The supplied CPU timings and the local GPU timings were measured on different hardware and are not directly comparable.

## 3.7 What we learned

- **A perfect score can hide whether a component works.** Our fully trained model was always valid, so constrained decoding looked useless (100% vs 100%). Only weaker models showed what it does: it fixes structure, not meaning.
- **Choose metrics carefully.** "Parses as JSON" rated digit strings from an untrained model as about 100% valid; schema compliance showed 0%.
- **Lowest dev loss is not best test accuracy.** lr 1e-4 had a very low dev loss but made format errors, and batch size 1 had the lowest dev loss of all with no better accuracy.
- **Check run-to-run variation before comparing settings.** At full data, three seeds differed as much as any two settings did.
- **In low-data fine-tuning, the number of updates matters more than the number of examples.** 128 examples went from about 10% to 97% exact match just by using batch size 1 instead of 4.
- **A model can look perfect on template tests and still rely on keywords.** It scored 100% on the synthetic tests but misread "column chart" and "add up … and divide" on the LLM-written set.
- **Prompt formats can keep tasks apart.** Fine-tuning on JSON did not make the model forget NLI.
- **Test sets need size and independent checking.** We grew the non-template test set from 20 to 100 requests, with a blind second labeller.

## AI disclosure statement (draft; the team must check it matches what each member actually did)

We used AI tools during this project, as declared below. All design decisions, experiment plans and reported results were reviewed by team members, and every number in this report can be reproduced from the scripts and saved outputs in our repository.

- **Coding and experiments.** Claude (Anthropic), via Claude Code, helped write and debug Task 3 scripts (training options, constrained decoding, experiment runners, analysis and plotting), ran experiments on a team member's GPU at the team's request, and checked reproducibility.
- **Test data.** The 20-request AI challenge set and the 100-request LLM-written test set were generated by an LLM and labelled blind by a second LLM session, as described in §3.2. They are marked as AI-generated in the data files. The 20-request human test set was written by a team member (declared human-written; author to confirm no AI help).
- **Writing.** An LLM helped draft and edit parts of this report and convert it to LaTeX. [Team: add any other uses, e.g. for Tasks 1–2 or the presentation.]

