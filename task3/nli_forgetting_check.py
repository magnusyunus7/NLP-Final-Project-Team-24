"""Check whether Task 3 JSON fine-tuning made the model forget English NLI.

Evaluates the Task 2 model and Task 3 models on the XNLI English test set with the
Task 2 prompt and metric (see review/nli_forgetting_check/plan.json). Needs XNLI-1.0/
in the repository root. Writes review/nli_forgetting_check/results.{json,md}.

    venv/Scripts/python.exe -u task3/nli_forgetting_check.py --device cuda
    venv/Scripts/python.exe -u task3/nli_forgetting_check.py --device cpu --limit 20   # quick check
"""

import argparse
import ast
import collections
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
OUT = ROOT / "review" / "nli_forgetting_check"
sys.path.insert(0, str(ROOT))
MODELS = {
    "task2": Path("C:/Users/thoai/Downloads/model.pt"),
    "task3_128_examples": ROOT / "runs" / "data_size" / "n128_s24" / "best.pt",
    "task3_1_epoch": ROOT / "runs" / "epochs_1" / "best.pt",
    "task3_baseline_3_epochs": ROOT / "runs" / "baseline" / "best.pt",
}


def load_xnli_dataset_class():
    """Execute only the notebook's XNLIDataset class (same as Task 2's data loading)."""
    import pandas as pd
    import torch
    from torch.utils.data import Dataset
    import csv
    ns = dict(pd=pd, torch=torch, Dataset=Dataset, csv=csv)
    notebook = json.loads((REPO / "default_final_project.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "XNLIDataset":
                exec(compile(ast.Module(body=[node], type_ignores=[]), "<notebook XNLIDataset>", "exec"), ns)
                return ns["XNLIDataset"]
    raise ValueError("XNLIDataset not found in the notebook")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--tokenizer", default=str(ROOT / "tokenizer"))
    p.add_argument("--limit", type=int, default=0, help="Quick check only; results are not written")
    args = p.parse_args()
    from train import load_runtime
    torch, Tokenizer, ns = load_runtime()
    tokenizer = Tokenizer.from_pretrained(args.tokenizer)
    tokenizer.pad_token = tokenizer.eos_token
    import os
    cwd = os.getcwd()
    os.chdir(REPO)  # the notebook class uses paths relative to the repository root
    try:
        data = load_xnli_dataset_class()(split="test", lang="en", tokenizer=tokenizer)
    finally:
        os.chdir(cwd)
    n = min(args.limit, len(data)) if args.limit else len(data)
    # Label tokens exactly as in Task 2 training: prefix + "0"/"1"/"2" with no space.
    probe = "Premise: a\nHypothesis: b\nLabel:"
    base = tokenizer(probe).input_ids
    label_ids = {}
    for digit in "012":
        ids = tokenizer(probe + digit).input_ids
        if ids[:len(base)] != base or len(ids) != len(base) + 1:
            raise SystemExit("Label digit does not tokenize as one token after the prompt")
        label_ids[digit] = ids[-1]
    order = list(label_ids)
    results = {}
    for name, path in MODELS.items():
        weights = torch.load(path, map_location="cpu", weights_only=True)
        config = ns["GPT2Config"](hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072)
        model = ns["GPT2Model"](config)
        model.load_state_dict(weights, strict=True)
        del weights
        model.to(args.device).eval()
        greedy_ok = restricted_ok = 0
        dist = collections.Counter()
        others = collections.Counter()
        with torch.no_grad():
            for i in range(n):
                item = data[i]
                ids = item["input_ids"].unsqueeze(0).to(args.device)
                hidden = model(ids, torch.ones_like(ids))["last_hidden_state"][:, -1, :]
                logits = model.hidden_state_to_token(hidden)[0]
                pred = tokenizer.decode([int(logits.argmax())], skip_special_tokens=True).strip()
                gold = item["label_str"]
                greedy_ok += pred.lower() == gold
                restricted = order[int(torch.stack([logits[label_ids[d]] for d in order]).argmax())]
                restricted_ok += restricted == gold
                dist[pred if pred in label_ids else "other"] += 1
                if pred not in label_ids:
                    others[pred] += 1
                if (i + 1) % 1000 == 0:
                    print(f"{name}: {i + 1}/{n}", flush=True)
        results[name] = {"checkpoint": str(path), "examples": n, "greedy_accuracy": greedy_ok / n,
                         "label_restricted_accuracy": restricted_ok / n,
                         "prediction_share": {k: v / n for k, v in sorted(dist.items())},
                         "most_common_non_label_predictions": others.most_common(5)}
        print(name, json.dumps(results[name]), flush=True)
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
    if args.limit:
        print("Quick check only (--limit); nothing written.")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    lines = ["# NLI forgetting check (XNLI English test, 5,010 examples)", "",
             "| Model | Greedy accuracy (Task 2 metric) | Accuracy restricted to labels 0/1/2 | Greedy answers that are a label |",
             "|---|---:|---:|---:|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['greedy_accuracy']:.2%} | {r['label_restricted_accuracy']:.2%} | "
                     f"{1 - r['prediction_share'].get('other', 0):.1%} |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
