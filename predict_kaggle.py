"""
Kaggle (Build-it-Break-it) predictions with our fine-tuned GPT-2.

Uses the team's own model code from default_final_project.ipynb and the Task 2
checkpoint (best_model/model.pt). Inference is deterministic (eval mode, no sampling),
so re-running it reproduces the same predictions, as the verification step requires.

Prompt = exactly the training/eval format of XNLIDataset:
    "Premise: {premise}\nHypothesis: {hypothesis}\nLabel:"
The model's next-token logits are compared over the three label tokens "0", "1", "2"
(0 = entailment, 1 = contradiction, 2 = neutral) and the highest one is the prediction.
This always yields a valid label, unlike free generation which could emit another token.

Usage (project folder, with test.csv from Kaggle next to this script):
    python predict_kaggle.py                      # writes submission.csv
    python predict_kaggle.py --check-xnli         # also re-scores the XNLI English test set
Options: --test test.csv --ckpt best_model/model.pt --out submission.csv --size gpt2
For gpt2-medium:  python predict_kaggle.py --size gpt2-medium --ckpt best_model_medium/model.pt
For a model trained with LABELS=words, add:  --labels words
"""
import argparse, json, os, sys

NOTEBOOK = "default_final_project.ipynb"
CELLS = [0, 6, 7, 8, 9]          # imports + model classes
LABEL_TOKENS = ["0", "1", "2"]   # same as LABEL2ID in the notebook


def load_notebook_code():
    nb = json.load(open(NOTEBOOK, encoding="utf-8"))
    g = {"__name__": "nb"}
    for i in CELLS:
        cell = nb["cells"][i]
        assert cell["cell_type"] == "code", f"cell {i} is not code: notebook layout changed?"
        exec(compile("".join(cell["source"]), f"<notebook cell {i}>", "exec"), g)
    return g


def find_col(df, *names):
    cols = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n in cols:
            return cols[n]
    sys.exit(f"Could not find a column like {names} in test.csv; columns are {list(df.columns)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="test.csv")
    ap.add_argument("--sample", default="sample_submission.csv")
    ap.add_argument("--ckpt", default="best_model/model.pt")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--check-xnli", action="store_true")
    ap.add_argument("--labels", default="digits", choices=["digits", "words"],
                    help="answer format the model was trained with (task2_train.py LABELS=...)")
    ap.add_argument("--size", default="gpt2", help="gpt2 or gpt2-medium (must match the checkpoint)")
    args = ap.parse_args()

    nb = load_notebook_code()
    torch, pd, DEVICE = nb["torch"], nb["pd"], nb["DEVICE"]
    tokenizer = nb["GPT2Tokenizer"].from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    if args.labels == "words":   # first token of " entailment" / " contradiction" / " neutral"
        label_ids = [tokenizer(w).input_ids[0] for w in [" entailment", " contradiction", " neutral"]]
    else:
        label_ids = [tokenizer.convert_tokens_to_ids(t) for t in LABEL_TOKENS]
    assert len(set(label_ids)) == 3

    sp = nb["model_size_to_params"](args.size)
    config = nb["GPT2Config"](hidden_size=sp["d"], num_hidden_layers=sp["l"],
                              num_attention_heads=sp["num_heads"], intermediate_size=4 * sp["d"])
    model = nb["GPT2Model"](config).to(DEVICE)
    model.load_state_dict(torch.load(args.ckpt, map_location=DEVICE))
    model.eval()

    @torch.no_grad()
    def predict(premise, hypo):
        text = f"Premise: {premise}\nHypothesis: {hypo}\nLabel:"
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
        ids = enc["input_ids"].to(DEVICE)
        mask = enc["attention_mask"].to(DEVICE)
        h = model(input_ids=ids, attention_mask=mask)["last_hidden_state"][:, -1, :]
        logits = model.hidden_state_to_token(h)[0]
        free = int(logits.argmax())
        label = int(torch.argmax(logits[label_ids]))
        return label, free in label_ids

    # ---- Kaggle test set ----
    df = pd.read_csv(args.test)
    id_col = find_col(df, "id")
    p_col = find_col(df, "premise", "sentence1")
    h_col = find_col(df, "hypothesis", "hypo", "sentence2")
    preds, off_label = [], 0
    for p, h in zip(df[p_col].astype(str), df[h_col].astype(str)):
        lab, ok = predict(p, h)
        preds.append(lab); off_label += (not ok)
    sub = pd.DataFrame({"id": df[id_col], "label": preds})

    # Match sample_submission's id order and row count if it is available.
    if os.path.exists(args.sample):
        sample = pd.read_csv(args.sample)
        assert set(sample["id"]) == set(sub["id"]), "ids in test.csv and sample_submission.csv differ"
        sub = sample[["id"]].merge(sub, on="id", how="left")
    assert sub["label"].isin([0, 1, 2]).all() and sub["id"].is_unique
    sub.to_csv(args.out, index=False)

    counts = sub["label"].value_counts().reindex([0, 1, 2], fill_value=0).tolist()
    print(f"Wrote {args.out}: {len(sub)} rows | entailment/contradiction/neutral = {counts}")
    print(f"Free generation would have produced a non-label token on {off_label} rows (handled).")
    if len(sub) != 298:
        print(f"WARNING: expected 298 rows, got {len(sub)}")

    # ---- Optional: re-score XNLI English test to confirm this script matches training eval ----
    if args.check_xnli:
        path = "XNLI-1.0/xnli.test.tsv"
        x = pd.read_csv(path, sep="\t", quoting=3, dtype=str)
        x = x[x["language"] == "en"].dropna(subset=["sentence1", "sentence2", "gold_label"])
        gold = x["gold_label"].map({"entailment": 0, "contradiction": 1, "neutral": 2})
        correct = sum(predict(p, h)[0] == g for p, h, g in zip(x["sentence1"], x["sentence2"], gold))
        print(f"XNLI en test accuracy with this script: {100*correct/len(x):.2f}% ({len(x)} examples)")


if __name__ == "__main__":
    main()
