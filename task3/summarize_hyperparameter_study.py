"""Summarise the varied hyperparameter study (review/hyperparameter_experiment/plan_v2.json).

Rescores every saved prediction file with score_predictions.score_one, writes
review/hyperparameter_experiment/v2/results.{csv,md}, and archives each new run's history,
run config and predictions under review/hyperparameter_experiment/v2/runs/<regime>/<name>/.

    python task3/summarize_hyperparameter_study.py
"""

import csv
import json
from pathlib import Path
import shutil
import statistics
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from score_predictions import FIELDS, score_one  # noqa: E402

RUNS = ROOT / "runs"
OUT = ROOT / "review" / "hyperparameter_experiment" / "v2"
PLAN = json.loads((ROOT / "review" / "hyperparameter_experiment" / "plan_v2.json").read_text(encoding="utf-8"))
BENCH = ["test", "test_compositional", "human_test", "ai_challenge", "llm_test_v1"]
LABEL = {"baseline": "Baseline (bs 4, lr 5e-5, wd 0.01, clip 1.0, constant, all layers, 3 ep, seed 24)",
         "lr_2e-5": "lr 2e-5", "lr_1e-4": "lr 1e-4", "epochs_1": "1 epoch", "batch_1": "batch size 1",
         "batch_16": "batch size 16", "wd_0": "weight decay 0", "wd_0.1": "weight decay 0.1",
         "linear_warmup": "linear warm-up 10% + decay", "no_clip": "no gradient clipping",
         "last_2_blocks": "train last 2 of 12 blocks only", "seed_25": "seed 25", "seed_26": "seed 26"}


def sources(regime, name):
    """(history.json, run_config.json or None, [prediction directories]) for one model."""
    if regime == "full":
        old = {"baseline": ("baseline", ["baseline_eval", "human_eval", "ai_challenge_eval"]),
               "lr_2e-5": ("lr_2e5", ["lr_2e5_eval"]), "lr_1e-4": ("lr_1e4", ["lr_1e4_eval"]),
               "epochs_1": ("epochs_1", ["epochs_1_eval"])}
        if name in old:
            train_dir, evals = old[name]
            return (RUNS / train_dir / "history.json", RUNS / train_dir / "run_config.json",
                    [RUNS / e for e in evals] + [RUNS / "hp_full_eval" / f"{name}_llm_test"], False)
        return RUNS / "hp_full" / name / "history.json", RUNS / "hp_full" / name / "run_config.json", [RUNS / "hp_full_eval" / name], True
    if name == "baseline":
        d = RUNS / "data_size" / "n128_s24"
        return d / "history.json", d / "run_config.json", [RUNS / "hp_low128_eval" / "baseline"], True
    return RUNS / "hp_low128" / name / "history.json", RUNS / "hp_low128" / name / "run_config.json", [RUNS / "hp_low128_eval" / name], True


def score_file(path):
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    s = [score_one(r["generated"], r["target"]) for r in rows]
    return {"n": len(rows), "exact": sum(x["exact_match"] for x in s),
            "schema": sum(x["schema_compliant"] for x in s), "valid": sum(x["json_valid"] for x in s),
            "fields": sum(x["correct_fields"] for x in s)}


def main():
    names = ["baseline", "lr_2e-5", "lr_1e-4", "epochs_1", *PLAN["one_factor_changes"]]
    rows = []
    for regime in ("full", "low128"):
        for name in names:
            hist, cfg, dirs, archive = sources(regime, name)
            history = json.loads(hist.read_text())
            row = {"regime": regime, "setting": name, "label": LABEL[name],
                   "best_dev_loss": min(e["dev_response_token_loss"] for e in history),
                   "train_seconds": history[-1]["elapsed_seconds"]}
            total = {"n": 0, "exact": 0, "schema": 0, "valid": 0, "fields": 0}
            for b in BENCH:
                path = next(d / f"{b}_predictions.jsonl" for d in dirs if (d / f"{b}_predictions.jsonl").exists())
                sc = score_file(path)
                row[f"{b}_exact"] = sc["exact"]
                row[f"{b}_n"] = sc["n"]
                for k in total:
                    total[k] += sc[k]
            row.update(all_n=total["n"], all_exact=total["exact"] / total["n"], all_schema=total["schema"] / total["n"],
                       all_json_valid=total["valid"] / total["n"], all_field_acc=total["fields"] / (len(FIELDS) * total["n"]))
            rows.append(row)
            if archive:
                dest = OUT / "runs" / regime / name
                dest.mkdir(parents=True, exist_ok=True)
                for f in (hist, cfg):
                    shutil.copy(f, dest / f.name)
                for d in dirs:
                    for f in d.glob("*_predictions.jsonl"):
                        shutil.copy(f, dest / f.name)
                    if (d / "metrics.json").exists():
                        shutil.copy(d / "metrics.json", dest / "eval_metrics.json")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["# Varied hyperparameter study: results", "",
             "Exact match per benchmark (count correct / size). `All` pools all 800 requests. "
             "Schema = share of outputs that satisfy the schema. Unconstrained greedy decoding.", ""]
    for regime, title in (("full", "All 1,760 training examples"), ("low128", "128 training examples (same seeded sample as the data-size study)")):
        lines += [f"## {title}", "",
                  "| Setting | Best dev loss | Test /528 | Compositional /132 | Human /20 | AI challenge /20 | LLM test /100 | All exact | All schema | All field acc. |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in (r for r in rows if r["regime"] == regime):
            lines.append(f"| {r['label']} | {r['best_dev_loss']:.2e} | {r['test_exact']} | {r['test_compositional_exact']} | "
                         f"{r['human_test_exact']} | {r['ai_challenge_exact']} | {r['llm_test_v1_exact']} | "
                         f"{r['all_exact']:.1%} | {r['all_schema']:.1%} | {r['all_field_acc']:.1%} |")
        seeds = [r["all_exact"] for r in rows if r["regime"] == regime and r["setting"] in ("baseline", "seed_25", "seed_26")]
        llm = [r["llm_test_v1_exact"] for r in rows if r["regime"] == regime and r["setting"] in ("baseline", "seed_25", "seed_26")]
        lines += ["", f"Seed variation (seeds 24/25/26): all-requests exact match {min(seeds):.1%}–{max(seeds):.1%} "
                      f"(mean {statistics.mean(seeds):.1%}); LLM test {min(llm)}–{max(llm)}/100.", ""]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
