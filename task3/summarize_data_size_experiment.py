"""Summarise the data-size experiment from task3/runs/data_size_eval/.

Writes results.csv, results.md, archived per-run comparisons/predictions and (with
--plot, needs matplotlib) data_size_curves.png into review/data_size_experiment/.
Only planned runs are read; a planned run that is missing is listed, never hidden.
"""

import argparse
import csv
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "review" / "data_size_experiment"
PLAN = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
DECODERS = ("unconstrained", "constrained")
POOLED = ("json_validity", "schema_compliance", "object_exact_match", "field_accuracy", "micro_f1")


def planned():
    runs = [(n, PLAN["primary_seed"]) for n in PLAN["training_sizes"]]
    runs += [(n, s) for s in PLAN["optional_extra_seeds"]["seeds"] for n in PLAN["optional_extra_seeds"]["sizes"]]
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    rows, missing = [], []
    for size, seed in planned():
        name = f"n{size}_s{seed}"
        path = ROOT / "runs" / "data_size_eval" / name / "comparison.json"
        if not path.exists():
            if seed == PLAN["primary_seed"]:
                missing.append(name)
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        archive = OUT / "runs" / name
        archive.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, archive / "comparison.json")
        shutil.copy(path.parent / "run_config.json", archive / "eval_run_config.json")
        for d in DECODERS:
            (archive / d).mkdir(exist_ok=True)
            for f in (path.parent / d).glob("*_predictions.jsonl"):
                shutil.copy(f, archive / d / f.name)
        history = ROOT / "runs" / "data_size" / name / "history.json"
        if history.exists():
            shutil.copy(history, archive / "history.json")
            shutil.copy(history.parent / "run_config.json", archive / "train_run_config.json")
        splits = {k: v for k, v in report.items() if isinstance(v, dict) and "constrained" in v}
        for split, r in list(splits.items()) + [("all_700", None)]:
            for d in DECODERS:
                if r is None:  # pooled over benchmarks, weighted by examples
                    n = sum(v[d]["examples"] for v in splits.values())
                    m = {k: sum(v[d][k] * v[d]["examples"] for v in splits.values()) / n for k in POOLED}
                    m.update(examples=n,
                             changed=sum(v["outputs_changed_by_constraint"] for v in splits.values()),
                             interventions=sum(v[d]["total_interventions"] for v in splits.values()),
                             budget=sum(v[d]["stopped_by_budget"] for v in splits.values()),
                             mean_seconds=sum(v[d]["mean_seconds"] * v[d]["examples"] for v in splits.values()) / n)
                else:
                    m = {k: r[d][k] for k in POOLED}
                    m.update(examples=r[d]["examples"], changed=r["outputs_changed_by_constraint"],
                             interventions=r[d]["total_interventions"], budget=r[d]["stopped_by_budget"],
                             mean_seconds=r[d]["mean_seconds"])
                rows.append({"train_size": size, "seed": seed, "benchmark": split, "decoder": d, **m})
    if not rows:
        raise SystemExit("No finished runs yet.")
    fields = list(rows[0])
    with (OUT / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    pooled = [r for r in rows if r["benchmark"] == "all_700"]
    lines = ["# Data-size experiment results (pooled over all 700 test requests)", "",
             "| Train size | Seed | Decoder | JSON valid | Schema compliant | Exact match | Field acc. | Interventions | Stopped by budget | Mean latency (s) |",
             "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in pooled:
        lines.append(f"| {r['train_size']} | {r['seed']} | {r['decoder']} | {r['json_validity']:.1%} | "
                     f"{r['schema_compliance']:.1%} | {r['object_exact_match']:.1%} | {r['field_accuracy']:.1%} | "
                     f"{r['interventions'] if r['decoder'] == 'constrained' else '-'} | {r['budget']} | {r['mean_seconds']:.3f} |")
    if missing:
        lines += ["", "Planned primary runs not finished yet: " + ", ".join(missing)]
    lines += ["", "Per-benchmark rows are in results.csv."]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sizes = PLAN["training_sizes"]
        primary = [r for r in pooled if r["seed"] == PLAN["primary_seed"]]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        for ax, key, title in zip(axes, ("schema_compliance", "object_exact_match"),
                                  ("Schema-compliant JSON", "Exact match (all 4 fields correct)")):
            for d, style in zip(DECODERS, ("o--", "s-")):
                pts = sorted((sizes.index(r["train_size"]), 100 * r[key]) for r in primary if r["decoder"] == d)
                ax.plot([x for x, _ in pts], [y for _, y in pts], style, label=d)
            ax.set_xticks(range(len(sizes)), [str(s) for s in sizes])
            ax.set_xlabel("Training examples (seed %d; axis not to scale)" % PLAN["primary_seed"])
            ax.set_title(title)
            ax.set_ylim(-3, 103)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("% of 700 test requests")
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(OUT / "data_size_curves.png", dpi=150)
        print(f"Saved {OUT / 'data_size_curves.png'}")


if __name__ == "__main__":
    main()
