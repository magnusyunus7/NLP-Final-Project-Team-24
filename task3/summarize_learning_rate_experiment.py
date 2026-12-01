"""Compare controlled learning-rate runs; optionally include their held-out scores."""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    path.write_bytes((json.dumps(obj, indent=2) + "\n").encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-test-results", action="store_true")
    parser.add_argument("--plot", action="store_true", help="Requires matplotlib; model dependencies are not needed")
    args = parser.parse_args()
    output = ROOT / "review" / "learning_rate_experiment"
    output.mkdir(parents=True, exist_ok=True)
    runs = {name: ROOT / "runs" / name for name in ("baseline", "lr_2e5")}

    def run_artifact(name, filename):
        path = runs[name] / filename
        return read(path if path.exists() else output / f"{name}_{filename}")

    configs = {name: run_artifact(name, "run_config.json") for name in runs}
    histories = {name: run_artifact(name, "history.json") for name in runs}
    controls = ("checkpoint", "epochs", "batch_size", "seed", "max_length", "limit", "device",
                "train_examples", "dev_examples", "trainable_parameters", "frozen_parameters",
                "dataset_sha256", "packages")
    for key in controls:
        if configs["baseline"][key] != configs["lr_2e5"][key]:
            raise ValueError(f"Uncontrolled difference in {key}")
    if configs["baseline"]["lr"] != 5e-5 or configs["lr_2e5"]["lr"] != 2e-5:
        raise ValueError("Expected the planned learning rates 5e-5 and 2e-5")
    for name in runs:
        expected = list(range(1, configs[name]["epochs"] + 1))
        if [row["epoch"] for row in histories[name]] != expected:
            raise ValueError(f"Run is incomplete: {name}")
    best = {name: min(history, key=lambda row: row["dev_response_token_loss"])
            for name, history in histories.items()}
    preferred = min(runs, key=lambda name: best[name]["dev_response_token_loss"])
    selection = {"criterion": "minimum development response-token loss; tie favors original baseline",
                 "preferred_run_on_dev_loss": preferred,
                 "preferred_learning_rate": configs[preferred]["lr"],
                 "best_epochs": {name: row["epoch"] for name, row in best.items()},
                 "best_dev_losses": {name: row["dev_response_token_loss"] for name, row in best.items()},
                 "test_metrics_used_for_selection": False,
                 "existing_decoding_comparison_checkpoint": "task3/runs/baseline/best.pt"}
    frozen = output / "selection_before_test.json"
    if frozen.exists():
        if read(frozen) != selection:
            raise ValueError("Dev selection changed after it was frozen; preserve/version the earlier experiment")
    elif args.include_test_results:
        raise ValueError("First run without --include-test-results to freeze development selection")
    else:
        write(frozen, selection)
    report = {"selection": selection, "controlled_settings": {key: configs["baseline"][key] for key in controls},
              "single_seed_limitation": "One run per learning rate, seed 24. No statistical superiority claim.",
              "runs": {}}
    curves = []
    for name, history in histories.items():
        report["runs"][name] = {"learning_rate": configs[name]["lr"], "best_epoch": best[name]["epoch"],
                               "best_dev_response_token_loss": best[name]["dev_response_token_loss"],
                               "training_seconds_including_validation": history[-1]["elapsed_seconds"],
                               "checkpoint": f"task3/runs/{name}/best.pt"}
        for row in history:
            curves.append({"run": name, "learning_rate": configs[name]["lr"], "epoch": row["epoch"],
                           "train_response_token_loss": row["train_response_token_loss"],
                           "dev_response_token_loss": row["dev_response_token_loss"]})
    if args.include_test_results:
        baseline = {}
        for directory in ("baseline_eval", "human_eval", "ai_challenge_eval"):
            path = ROOT / "runs" / directory / "audit_metrics.json"
            if path.exists():
                baseline.update(read(path))
        if len(baseline) != 4:
            baseline = read(output / "baseline_test_scores.json")
        path = ROOT / "runs" / "lr_2e5_eval" / "audit_metrics.json"
        alternative = read(path if path.exists() else output / "lr_2e5_test_scores.json")
        if set(baseline) != set(alternative):
            raise ValueError("Runs were not evaluated on the same benchmark splits")
        report["runs"]["baseline"]["test_scores"] = baseline
        report["runs"]["lr_2e5"]["test_scores"] = alternative
        table = []
        for name, scores in (("baseline", baseline), ("lr_2e5", alternative)):
            for split, metrics in scores.items():
                table.append({"run": name, "learning_rate": configs[name]["lr"], "split": split, **metrics})
        with (output / "test_comparison.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    write(output / "comparison.json", report)
    with (output / "epoch_losses.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        for ax, column, title in zip(axes, ("train_response_token_loss", "dev_response_token_loss"),
                                    ("Training loss (epoch mean)", "Development loss")):
            for name, history in histories.items():
                ax.plot([r["epoch"] for r in history], [max(r[column], 1e-12) for r in history],
                        marker="o", label=f"LR = {configs[name]['lr']:.0e}")
            ax.set(title=title, xlabel="Epoch", ylabel="Response-token cross-entropy (log scale)")
            ax.set_yscale("log")
            ax.set_xticks([1, 2, 3])
            ax.grid(alpha=0.25)
            ax.legend()
        fig.suptitle("GPT-2 small: learning-rate experiment (one run each, seed 24)")
        fig.savefig(output / "learning_curves.png", dpi=180)
        plt.close(fig)
    print(json.dumps(selection, indent=2))
    print(f"Saved comparison to {output}")


if __name__ == "__main__":
    main()
