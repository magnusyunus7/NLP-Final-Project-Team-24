Group 24 - Kaggle submission (67.0%)
Model: our GPT-2 medium (355M), fine-tuned on English XNLI with label words (Task 2, run 7 in the notebook)
Reproduce:  python predict_kaggle.py --size gpt2-medium --labels words --ckpt model.pt --out submission.csv
Needs: default_final_project.ipynb, config.py, utils.py in the same folder; test.csv + sample_submission.csv from Kaggle
Trained with: MODEL_SIZE=gpt2-medium LABELS=words BATCH_SIZE=16 LR=5e-5 EPOCHS=3 SCHEDULE=linear WARMUP=0.06 EVALS_PER_EPOCH=2 python task2_train.py

Task 3 custom extension
Dashboard requests to JSON, using the team's GPT-2 small model.
See task3/README.md for the reproduction commands and links to the saved results.
