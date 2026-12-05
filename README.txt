NLP Final Project - Team 24 (50.040, default project)
=====================================================

Contents
--------
- default_final_project.ipynb   Tasks 1-2: our GPT-2 and AdamW implementations, toy pretraining,
                                XNLI fine-tuning, Task 2 results table and analysis
- task2_train.py                Task 2 training script used for the reported runs (checkpoint/resume,
                                learning-rate schedule, label words, layer freezing, PoE debiasing)
- run_xl.sh                     Launcher for the GPT-2 XL runs (probes GPU memory, then trains/resumes)
- predict_kaggle.py             Kaggle (Build-it-Break-it) predictions from a fine-tuned checkpoint
- average_checkpoints.py        Checkpoint averaging (Task 2, run 6)
- hans_eval.py                  HANS evaluation (in-distribution vs adversarial gap)
- make_upload_bundle.py / unpack_bundle.py   Move model weights / data to the GPU cluster in small pieces
- utils.py, config.py           Starter code (utils.py extended with gpt2-xl)
- task3/                        Task 3 custom extension (see below)

Model weights, XNLI data and training checkpoints are not in this repository (too large).


Kaggle submission (Build-it-Break-it): 69.7%
--------------------------------------------
Model: our GPT-2 XL (1.56B), fine-tuned on English XNLI with label words and product-of-experts
debiasing; embeddings + bottom 16 of 48 layers frozen. This is our final Task 2 model
(run 10 in the notebook: dev 87.39%, XNLI English test 86.85%).

Reproduce the submission:
  python predict_kaggle.py --size gpt2-xl --labels words --ckpt model.pt --out submission.csv
Needs in the same folder: default_final_project.ipynb, config.py, utils.py, the gpt2/ tokenizer,
test.csv and sample_submission.csv from Kaggle. The checkpoint (model.pt) is available on request.

Trained with:
  MODEL_SIZE=gpt2-xl RUN=debias LABELS=words DEBIAS=poe FREEZE_LAYERS=16 GRAD_CKPT=1 AMP_CACHE=0 \
  BATCH_SIZE=16 LR=3e-5 EPOCHS=3 SCHEDULE=linear WARMUP=0.06 EVALS_PER_EPOCH=3 python task2_train.py


Task 3 custom extension
-----------------------
Dashboard requests to JSON, using the team's GPT-2 small model.
See task3/README.md for the reproduction commands and links to the saved results.
