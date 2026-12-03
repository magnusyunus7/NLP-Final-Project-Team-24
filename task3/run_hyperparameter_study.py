"""Run the planned varied hyperparameter study (review/hyperparameter_experiment/plan_v2.json).

Steps, each skipped when already finished (an interrupted run can simply be restarted):
  1. Regression check: retrain the baseline with default options; its dev losses must equal
     the original baseline's history exactly (train only, no evaluation).
  2. For each one-factor change, in both regimes (all 1,760 examples; the seeded 128-example
     sample), train and evaluate unconstrained greedy decoding on the five frozen benchmarks.
     The 128-example regime also reruns lr 2e-5, lr 1e-4 and 1 epoch, and evaluates its
     baseline (data-size run n128_s24) on all five benchmarks.
  3. Evaluate the existing full-data models (baseline, lr 2e-5, lr 1e-4, 1 epoch) on the new
     LLM-written test set, and run both decoders (constrained_decoding.py) on it for the
     baseline and the 128-example model.

    venv/Scripts/python.exe -u task3/run_hyperparameter_study.py --dry-run   # print commands only
    venv/Scripts/python.exe -u task3/run_hyperparameter_study.py
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
PLAN = json.loads((ROOT / "review" / "hyperparameter_experiment" / "plan_v2.json").read_text(encoding="utf-8"))
INITIAL = Path("C:/Users/thoai/Downloads/model.pt")
TOKENIZER = ROOT / "runs" / "baseline" / "tokenizer"
RUNS = ROOT / "runs"
LLM_TEST = ROOT / "review" / "llm_test_v1" / "llm_test_v1.jsonl"
BENCHMARKS = [ROOT / "data" / "test.jsonl", ROOT / "data" / "test_compositional.jsonl",
              ROOT / "review" / "human_test.jsonl", ROOT / "review" / "ai_challenge.jsonl", LLM_TEST]
FLAGS = {"batch_size": "--batch-size", "weight_decay": "--weight-decay", "schedule": "--schedule",
         "warmup_ratio": "--warmup-ratio", "clip_norm": "--clip-norm", "trainable_layers": "--trainable-layers",
         "seed": "--seed", "lr": "--lr", "epochs": "--epochs"}
LOW_DATA_EXTRA = {"lr_2e-5": {"lr": 2e-5}, "lr_1e-4": {"lr": 1e-4}, "epochs_1": {"epochs": 1}}
EXISTING_FULL = {"baseline": RUNS / "baseline" / "best.pt", "lr_2e-5": RUNS / "lr_2e5" / "best.pt",
                 "lr_1e-4": RUNS / "lr_1e4" / "best.pt", "epochs_1": RUNS / "epochs_1" / "best.pt"}
LOW_DATA_BASELINE = RUNS / "data_size" / "n128_s24" / "best.pt"


def run(cmd, dry):
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    if not dry:
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
        subprocess.run([str(c) for c in cmd], cwd=REPO, env=env, check=True)


def fresh(directory):
    if directory.exists() and any(directory.iterdir()):
        raise SystemExit(f"{directory} holds an unfinished run; delete it and restart.")


def train(out, changes, train_size, dry):
    epochs = changes.get("epochs", 3)
    history = out / "history.json"
    if history.exists() and len(json.loads(history.read_text())) == epochs:
        return
    fresh(out)
    cmd = [sys.executable, "-u", ROOT / "train.py", "--checkpoint", INITIAL, "--tokenizer", TOKENIZER,
           "--device", "cuda", "--output", out]
    if train_size:
        cmd += ["--train-size", train_size]
    for key, value in changes.items():
        if key in FLAGS:
            cmd += [FLAGS[key], value]
    run(cmd, dry)


def evaluate(checkpoint, out, files, dry):
    if (out / "metrics.json").exists():
        return
    fresh(out)
    run([sys.executable, "-u", ROOT / "train.py", "--mode", "evaluate", "--checkpoint", checkpoint,
         "--tokenizer", TOKENIZER, "--device", "cuda", "--max-new-tokens", 100,
         "--evaluation-files", *files, "--output", out], dry)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--regimes", nargs="+", choices=["full", "low128"], default=["full", "low128"],
                   help="Second parallel worker: e.g. --regimes low128 --reverse (skips the regression check)")
    p.add_argument("--reverse", action="store_true", help="Process the one-factor changes in reverse order")
    args = p.parse_args()
    if not LLM_TEST.exists():
        raise SystemExit("Build the LLM test set first (build_llm_test.py)")

    # 1. Regression check of the new training options.
    if "full" in args.regimes:
        train(RUNS / "hp_full" / "default_check", {}, 0, args.dry_run)
    if not args.dry_run and "full" in args.regimes:
        new = [e["dev_response_token_loss"] for e in json.loads((RUNS / "hp_full" / "default_check" / "history.json").read_text())]
        old = [e["dev_response_token_loss"] for e in json.loads((RUNS / "baseline" / "history.json").read_text())]
        if new != old:
            raise SystemExit(f"Regression check FAILED: default options give dev losses {new}, baseline had {old}")
        print("Regression check passed: default options reproduce the baseline exactly.", flush=True)

    # 2. One-factor changes in both regimes.
    variants = PLAN["one_factor_changes"]
    for regime, size, extra in (("full", 0, {}), ("low128", 128, LOW_DATA_EXTRA)):
        if regime not in args.regimes:
            continue
        items = list({**variants, **extra}.items())
        for name, changes in (items[::-1] if args.reverse else items):
            out = RUNS / f"hp_{regime}" / name
            train(out, changes, size, args.dry_run)
            evaluate(out / "best.pt", RUNS / f"hp_{regime}_eval" / name, BENCHMARKS, args.dry_run)
    evaluate(LOW_DATA_BASELINE, RUNS / "hp_low128_eval" / "baseline", BENCHMARKS, args.dry_run)

    # 3. Existing full-data models on the new test set, and both decoders on it.
    for name, checkpoint in EXISTING_FULL.items():
        evaluate(checkpoint, RUNS / "hp_full_eval" / f"{name}_llm_test", [LLM_TEST], args.dry_run)
    for name, checkpoint in (("baseline", EXISTING_FULL["baseline"]), ("n128_s24", LOW_DATA_BASELINE)):
        out = RUNS / "llm_test_constrained" / name
        if (out / "comparison.json").exists():
            continue
        fresh(out)
        run([sys.executable, "-u", ROOT / "constrained_decoding.py", "--checkpoint", checkpoint,
             "--tokenizer", TOKENIZER, "--device", "cuda", "--max-new-tokens", 100,
             "--evaluation-files", LLM_TEST, "--output", out], args.dry_run)
    print("All planned steps finished." if not args.dry_run else "Dry run only.")


if __name__ == "__main__":
    main()
