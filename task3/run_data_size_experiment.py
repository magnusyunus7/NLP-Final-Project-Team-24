"""Run the planned data-size experiment (review/data_size_experiment/plan.json).

For each planned (size, seed): train with ``train.py --train-size`` (size 0 uses the
Task 2 checkpoint as-is; size 1760 reuses the existing baseline checkpoint), then
evaluate both decoders with ``constrained_decoding.py`` on the four frozen test sets.
Finished steps are skipped, so an interrupted run can simply be restarted.

    venv/Scripts/python.exe -u task3/run_data_size_experiment.py            # primary seed
    venv/Scripts/python.exe -u task3/run_data_size_experiment.py --extra-seeds
    venv/Scripts/python.exe -u task3/run_data_size_experiment.py --dry-run  # print commands only
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
PLAN = json.loads((ROOT / "review" / "data_size_experiment" / "plan.json").read_text(encoding="utf-8"))
TOKENIZER = ROOT / "runs" / "baseline" / "tokenizer"
BASELINE = ROOT / "runs" / "baseline" / "best.pt"


def jobs(extra):
    runs = [(n, PLAN["primary_seed"]) for n in PLAN["training_sizes"]]
    if extra:
        runs += [(n, s) for s in PLAN["optional_extra_seeds"]["seeds"]
                 for n in PLAN["optional_extra_seeds"]["sizes"]]
    return runs


def done(directory, marker):
    return (directory / marker).exists()


def run(cmd, dry):
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    if not dry:
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
        subprocess.run([str(c) for c in cmd], cwd=REPO, env=env, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--extra-seeds", action="store_true", help="Also run the optional extra seeds")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--only-train", action="store_true", help="Train every model, skip evaluation")
    args = p.parse_args()
    py = sys.executable
    initial = Path(PLAN["initial_checkpoint"])
    s = PLAN["training_settings"]
    for size, seed in jobs(args.extra_seeds):
        name = f"n{size}_s{seed}"
        train_dir = ROOT / "runs" / "data_size" / name
        eval_dir = ROOT / "runs" / "data_size_eval" / name
        if size == 0:
            checkpoint = initial
        elif size == 1760:
            checkpoint = BASELINE
        else:
            checkpoint = train_dir / "best.pt"
            if not done(train_dir, "history.json") or len(json.loads((train_dir / "history.json").read_text())) < s["epochs"]:
                if train_dir.exists() and any(train_dir.iterdir()):
                    raise SystemExit(f"{train_dir} holds an unfinished run; delete it and restart.")
                run([py, "-u", ROOT / "train.py", "--checkpoint", initial, "--tokenizer", TOKENIZER,
                     "--device", "cuda", "--train-size", size, "--seed", seed, "--epochs", s["epochs"],
                     "--batch-size", s["batch_size"], "--lr", s["learning_rate"], "--output", train_dir], args.dry_run)
        if args.only_train or done(eval_dir, "comparison.json"):
            continue
        if eval_dir.exists() and any(eval_dir.iterdir()):
            raise SystemExit(f"{eval_dir} holds an unfinished evaluation; delete it and restart.")
        run([py, "-u", ROOT / "constrained_decoding.py", "--checkpoint", checkpoint, "--tokenizer", TOKENIZER,
             "--device", "cuda", "--max-new-tokens", PLAN["evaluation"]["max_new_tokens"],
             "--evaluation-files", *[REPO / f for f in PLAN["evaluation"]["benchmarks"]],
             "--output", eval_dir], args.dry_run)
    print("All planned steps finished." if not args.dry_run else "Dry run only.")


if __name__ == "__main__":
    main()
