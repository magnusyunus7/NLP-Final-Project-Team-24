# NLP Final Project – Team 24 (50.040, default project)

## Start here

- **Task 1** (GPT-2 + AdamW implementation): `default_final_project.ipynb`, Task 1 cells (with outputs).
- **Task 2** (fine-tuning): the model, data and training code are in `default_final_project.ipynb`;
  every reported run was trained with `task2_train.py`, which loads that code from the notebook.
  Commands are under "Task 2" below, and the logs and predictions are in `results/`.
- **Task 2 analysis and de-biasing** (Report Section 2.3): `hans_eval.py`, the PoE option of `task2_train.py`, and `task2_debiasing/`.
- **Task 3** (custom extension): `task3/` (see `task3/README.md`).

## Contents

| Path | What it is |
|---|---|
| `default_final_project.ipynb` | Tasks 1–2: our GPT-2 and AdamW implementations, toy pretraining, XNLI fine-tuning, Task 2 results table and analysis |
| `task2_train.py` | Task 2 training script used for the reported runs (checkpoint/resume, learning-rate schedule, label words, layer freezing, PoE debiasing) |
| `run_xl.sh` | Launcher for the GPT-2 XL runs (probes GPU memory, then trains/resumes) |
| `predict_kaggle.py` | Kaggle (Build-it-Break-it) predictions from a fine-tuned checkpoint |
| `hans_eval.py` | HANS evaluation (in-distribution vs adversarial gap) |
| `average_checkpoints.py` | Checkpoint averaging (notebook run 6; exploratory, not in the report's Table 1) |
| `task2_debiasing/` | Exploratory de-biasing variants of `task2_train.py` (not in the report) and the word-overlap statistics (Report Section 2.3) |
| `results/` | Outputs of our runs: training logs, HANS predictions, Kaggle submissions |
| `tools/` | `make_upload_bundle.py` / `unpack_bundle.py`: move model weights / data to the GPU cluster in small pieces; `merge_task2.py`: merge notebook sections |
| `utils.py`, `config.py` | Starter code (`utils.py` extended with gpt2-xl) |
| `pretrain.txt`, `optimizer_test.npy` | Task 1 data (toy pretraining corpus, AdamW reference weights) |
| `test.csv`, `sample_submission.csv` | Build-it-Break-it (Kaggle) test set and submission format |
| `task3/` | Task 3 custom extension (see below) |

Model weights, XNLI data and training checkpoints are not in this repository (too large).

### `results/`

| Path | What it is |
|---|---|
| `results/logs/` | Training logs: dev accuracy at every evaluation and the final XNLI test accuracy |
| `results/hans/` | Per-example HANS predictions (`<model>.csv.gz`) and printed summaries (`<model>_summary.txt`) |
| `results/submissions/` | Build-it-Break-it predictions in Kaggle format (`<model>.csv`) |
| `results/build_it_break_it_examples.csv` | The examples our team wrote for the Build-it-Break-it challenge |

## Kaggle submission (Build-it-Break-it): 69.7%

Model: our GPT-2 XL (1.56B), fine-tuned on English XNLI with label words and product-of-experts
debiasing; embeddings + bottom 16 of 48 layers frozen. This is our final Task 2 model
(run 10 in the notebook: dev 87.39%, XNLI English test 86.85%).

Reproduce the submission:

```bash
python predict_kaggle.py --size gpt2-xl --labels words --ckpt model.pt --out submission.csv
```

Needs in the same folder: `default_final_project.ipynb`, `config.py`, `utils.py`, the `gpt2/` tokenizer,
`test.csv` and `sample_submission.csv` from Kaggle. The checkpoint (`model.pt`) is available on request.

Trained with:

```bash
MODEL_SIZE=gpt2-xl RUN=debias LABELS=words DEBIAS=poe FREEZE_LAYERS=16 GRAD_CKPT=1 AMP_CACHE=0 \
BATCH_SIZE=16 LR=3e-5 EPOCHS=3 SCHEDULE=linear WARMUP=0.06 EVALS_PER_EPOCH=3 python task2_train.py
```

## Setup

Python 3.11 with `torch`, `transformers`, `einops`, `numpy`, `pandas`, `matplotlib`, `tqdm`.
Run everything from the repository root.

1. **XNLI** (Tasks 2–3): download and unzip next to the notebook, giving `XNLI-1.0/` and `XNLI-MT-1.0/`:
   - https://dl.fbaipublicfiles.com/XNLI/XNLI-1.0.zip
   - https://dl.fbaipublicfiles.com/XNLI/XNLI-MT-1.0.zip
2. **GPT-2** weights and tokenizer are downloaded from Hugging Face on first use
   (on an offline machine, place the `gpt2*/` folders in the repository root).
3. **HANS** (only for `hans_eval.py`):
   ```bash
   wget https://raw.githubusercontent.com/tommccoy1/hans/master/heuristics_evaluation_set.txt
   ```

## Task 1: GPT-2 and AdamW

Run the **Task 1** cells of `default_final_project.ipynb` (CPU is enough). They contain the tokenizer
example, the comparison with the Hugging Face GPT-2, the AdamW check against `optimizer_test.npy`,
and the toy pretraining run with its loss curve (Report Figure 1).

## Task 2: fine-tuning (Report Table 1)

Every run uses `task2_train.py`; only the settings change. Each run saves its best-dev checkpoint to
`best_model_<size>_<RUN>/model.pt`, prints the XNLI test accuracy at the end, and resumes automatically
if the same command is re-run. Append `> results/logs/train_log_<name>.txt 2>&1` to keep the log.

| Experiment | Log | Command |
|---|---|---|
| GPT-2 medium, label words | `train_log_medium_words.txt` | `MODEL_SIZE=gpt2-medium RUN=words LABELS=words BATCH_SIZE=16 LR=5e-5 EPOCHS=3 SCHEDULE=linear WARMUP=0.06 EVALS_PER_EPOCH=2 python task2_train.py` |
| GPT-2 large, label words | `train_log_large_words.txt` | `MODEL_SIZE=gpt2-large RUN=words LABELS=words BATCH_SIZE=16 LR=2e-5 EPOCHS=2 SCHEDULE=linear WARMUP=0.06 EVALS_PER_EPOCH=2 GRAD_CKPT=1 python task2_train.py` |
| GPT-2 XL, label words | `train_log_xl_words.txt` | `MODEL_SIZE=gpt2-xl RUN=words LABELS=words GRAD_CKPT=1 AMP_CACHE=0 BATCH_SIZE=16 FREEZE_LAYERS=16 LR=3e-5 EPOCHS=2 SCHEDULE=linear WARMUP=0.06 EVALS_PER_EPOCH=2 python task2_train.py` |
| GPT-2 XL, label words + PoE de-biasing (final model) | `train_log_xl_debias.txt` | see "Trained with" above |

The earlier digit-label runs in Table 1 also used `task2_train.py`, with the settings below (digit labels are the script's default). The two GPT-2 small runs predate the script's bf16 support, so reproduce them with `AMP=off`. GPT-2 medium with a constant learning rate was planned for 5 epochs and stopped after epoch 4, once development accuracy had peaked at epoch 2. Their logs are not included in this repository.

| Experiment | Command |
|---|---|
| GPT-2 small, 1 epoch | `EPOCHS=1 AMP=off python task2_train.py` |
| GPT-2 small, 2 epochs | `EPOCHS=2 AMP=off python task2_train.py` |
| GPT-2 medium, constant LR | `MODEL_SIZE=gpt2-medium BATCH_SIZE=16 EPOCHS=4 python task2_train.py` |
| GPT-2 medium, warm-up + linear decay | `MODEL_SIZE=gpt2-medium RUN=sched BATCH_SIZE=16 LR=5e-5 EPOCHS=3 SCHEDULE=linear WARMUP=0.06 EVALS_PER_EPOCH=2 python task2_train.py` |

XL runs fit in about 24 GB of GPU memory with these settings (embeddings + bottom 16 of 48 layers frozen,
gradient checkpointing); `bash run_xl.sh` probes the free memory and launches them.

## Task 2: de-biasing variants (exploratory, not in the report)

The product-of-experts run in the report (Section 2.3, Table 1 "XL + PoE") is the final model above, trained with `task2_train.py` (`DEBIAS=poe`). The variants below are exploratory and not part of the report. These scripts live in `task2_debiasing/` but must be run **from the repository root with `PYTHONPATH=.`**,
because they load the notebook, `config.py`, `utils.py` and `XNLI-*` from the root.

**GPT-2 XL, PoE + scope-word upweighting** → `results/logs/train_log_xl_poe_scope.txt`

```bash
MODEL_SIZE=gpt2-xl RUN=poe_scope LABELS=words DEBIAS=poe BIAS_SCALE=0.7 FREEZE_LAYERS=16 \
GRAD_CKPT=1 AMP_CACHE=0 BATCH_SIZE=16 LR=3e-5 EPOCHS=2 SCHEDULE=linear WARMUP=0.06 \
EVALS_PER_EPOCH=3 PYTHONPATH=. python task2_debiasing/task2_train_poe_scope.py
```

Scope weight 3.0, label smoothing 0.1 and the 12 bias features are the script's defaults.
Its XNLI test score (85.25%) came from a re-run that only evaluated the best checkpoint; that log was
not saved. Re-running the command resumes from the saved checkpoint and reports it.

**Exploratory, not in the report:** GPT-2 medium with the same settings as "GPT-2 medium, label words"
above (`MODEL_SIZE=gpt2-medium LABELS=words BATCH_SIZE=16 LR=5e-5 EPOCHS=3 SCHEDULE=linear WARMUP=0.06 EVALS_PER_EPOCH=2`):

| Experiment | Log | Script |
|---|---|---|
| PoE with an overlap-group bias table | `train_log_medium_poe.txt` | `RUN=poe ... PYTHONPATH=. python task2_debiasing/task2_train_poe_medium.py` |
| Example reweighting by overlap group | `train_log_medium_reweight.txt` | `RUN=reweight ... PYTHONPATH=. python task2_debiasing/task2_train_reweight.py` |

## Task 2: evaluation (Report Section 2.3)

For a trained model `NAME` (size `SIZE`, checkpoint folder `CKPT`); use `--labels digits` for the digit models:

```bash
# Build-it-Break-it (Kaggle) predictions
python predict_kaggle.py --size SIZE --labels words --ckpt CKPT/model.pt --out results/submissions/NAME.csv

# HANS
python hans_eval.py --size SIZE --labels words --ckpt CKPT/model.pt \
  --out results/hans/NAME.csv > results/hans/NAME_summary.txt
```

| `NAME` | `SIZE` | `CKPT` |
|---|---|---|
| `medium_words` | `gpt2-medium` | `best_model_medium_words` |
| `large_words` | `gpt2-large` | `best_model_large_words` |
| `xl_words` | `gpt2-xl` | `best_model_xl_words` |
| `xl_poe` (final model) | `gpt2-xl` | `best_model_xl_debias` |
| `xl_poe_scope` | `gpt2-xl` | `best_model_xl_poe_scope` |
| `medium_poe` | `gpt2-medium` | `best_model_medium_poe` |
| `medium_reweight` | `gpt2-medium` | `best_model_medium_reweight` |

Word-overlap statistics (Report Section 2.3; reads `test.csv` and the MultiNLI training file):

```bash
python task2_debiasing/overlap_stats.py
```

Not saved from our runs: the GPT-2 XL (no de-biasing) HANS and Build-it-Break-it prediction files, and
the Build-it-Break-it files of the digit-label models. The commands above regenerate them.

## Task 3 custom extension

Dashboard requests to JSON, using the team's GPT-2 small model.
See [`task3/README.md`](task3/README.md) for the reproduction commands and links to the saved results.
