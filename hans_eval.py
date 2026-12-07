"""
Evaluate a fine-tuned checkpoint (from this project) on HANS, the lexical-overlap stress test
for NLI (McCoy, Pavlick & Linzen, 2019). Diagnostic only: never train on HANS.

HANS has 2 labels: entailment / non-entailment. Our model predicts 3 labels, so
contradiction + neutral are merged into "non-entailment".

Usage (from a folder containing config.py, utils.py and a copy of the team notebook
named default_final_project.ipynb):
    wget -q https://raw.githubusercontent.com/tommccoy1/hans/master/heuristics_evaluation_set.txt
    python hans_eval.py --size gpt2-medium --labels words \
        --ckpt ~/NLP-Final-Project-Team-24/best_model_medium_words/model.pt
    python hans_eval.py --size gpt2 --labels digits --ckpt best_model/model.pt
Add --limit 3000 for a quick (stratified-enough, shuffled) subsample.
"""
import argparse, json, os, random

NOTEBOOK = "default_final_project.ipynb"
CELLS = [0, 6, 7, 8, 9]  # imports + model classes (same indices in starter and team notebooks)


def load_notebook_code(path):
    nb = json.load(open(path, encoding="utf-8"))
    g = {"__name__": "nb"}
    for i in CELLS:
        cell = nb["cells"][i]
        assert cell["cell_type"] == "code", f"cell {i} is not code: notebook layout changed?"
        exec(compile("".join(cell["source"]), f"<notebook cell {i}>", "exec"), g)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--size", default="gpt2-medium")
    ap.add_argument("--labels", default="words", choices=["digits", "words"])
    ap.add_argument("--hans", default="heuristics_evaluation_set.txt")
    ap.add_argument("--notebook", default=NOTEBOOK)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None, help="optional CSV of per-example predictions")
    args = ap.parse_args()

    nb = load_notebook_code(args.notebook)
    torch, pd, DEVICE = nb["torch"], nb["pd"], nb["DEVICE"]
    tok = nb["GPT2Tokenizer"].from_pretrained("gpt2")
    tok.pad_token = tok.eos_token

    if args.labels == "words":
        label_ids = [tok(w).input_ids[0] for w in [" entailment", " contradiction", " neutral"]]
    else:
        label_ids = [tok.convert_tokens_to_ids(t) for t in ["0", "1", "2"]]
    assert len(set(label_ids)) == 3

    sp = nb["model_size_to_params"](args.size)
    cfg = nb["GPT2Config"](hidden_size=sp["d"], num_hidden_layers=sp["l"],
                           num_attention_heads=sp["num_heads"], intermediate_size=4 * sp["d"])
    model = nb["GPT2Model"](cfg).to(DEVICE)
    model.load_state_dict(torch.load(os.path.expanduser(args.ckpt), map_location=DEVICE))
    model.eval()

    df = pd.read_csv(args.hans, sep="\t", quoting=3, dtype=str)
    df = df[["gold_label", "sentence1", "sentence2", "heuristic", "subcase"]].dropna()
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=0)
    df = df.reset_index(drop=True)

    prompts = [f"Premise: {p}\nHypothesis: {h}\nLabel:" for p, h in zip(df.sentence1, df.sentence2)]
    preds3 = []
    with torch.no_grad():
        for s in range(0, len(prompts), args.batch):
            enc = tok(prompts[s:s + args.batch], return_tensors="pt", padding=True)
            ids, mask = enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)
            h = model(input_ids=ids, attention_mask=mask)["last_token"]      # last real token per row
            logits = model.hidden_state_to_token(h)[:, label_ids]              # [B, 3]
            preds3 += logits.argmax(-1).tolist()
            print(f"\r{min(s + args.batch, len(prompts))}/{len(prompts)}", end="", flush=True)
    print()

    df["pred3"] = [["entailment", "contradiction", "neutral"][i] for i in preds3]
    df["pred"] = df["pred3"].where(df["pred3"] == "entailment", "non-entailment")
    df["correct"] = df["pred"] == df["gold_label"]

    print(f"\nHANS accuracy: {100 * df.correct.mean():.2f}%  (n={len(df)}, random = 50%)")
    print("\nAccuracy by gold label  (a shortcut-reliant model: ~100% entailment, ~0% non-entailment)")
    print((100 * df.groupby("gold_label").correct.mean()).round(1).to_string())
    print("\nAccuracy by heuristic x gold label")
    print((100 * df.pivot_table(index="heuristic", columns="gold_label", values="correct",
                                aggfunc="mean")).round(1).to_string())
    print("\nPrediction counts (3-way):")
    print(df.pred3.value_counts().to_string())
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"\nPer-example predictions written to {args.out}")


if __name__ == "__main__":
    main()
