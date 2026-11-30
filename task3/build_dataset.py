"""Build a reproducible synthetic request-to-JSON dataset. Standard library only."""

import csv
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SEED = 24
FIELDS = ("metric", "dimension", "aggregation", "chart_type")
METRICS = {
    "revenue": ["revenue", "sales revenue"],
    "profit": ["profit", "net profit"],
    "cost": ["cost", "operating cost"],
    "units_sold": ["units sold", "quantity sold"],
    "discount_amount": ["discount amount", "discount value"],
}
DIMENSIONS = {
    "region": ["region", "geographic region"],
    "category": ["product category", "category"],
    "month": ["month", "calendar month"],
    "customer_segment": ["customer segment", "customer group"],
    "sales_channel": ["sales channel", "selling channel"],
}
AGGREGATIONS = {
    "sum": ["total", "sum of"],
    "average": ["average", "mean"],
    "minimum": ["minimum", "lowest"],
    "maximum": ["maximum", "highest"],
}
CHARTS = {"bar": ["bar chart", "bar graph"], "line": ["line chart", "line graph"], "table": ["table", "tabular view"]}

# Entire sentence templates, rather than randomly shuffled rows, are split.
TEMPLATES = {
    "train": [
        "Show {a} {m} by {d} using a {c}.",
        "Create a {c} displaying {a} {m} for each {d}.",
        "Plot {a} {m}, grouped by {d}, as a {c}.",
        "I need a {c} of {a} {m} broken down by {d}.",
        "Use a {c} to compare {a} {m} across {d}.",
        "Build a view with {d} as the grouping, {a} {m} as the measure, and a {c} as the display.",
        "For every {d}, calculate {a} {m} and present the results in a {c}.",
        "Please visualize {a} {m} by {d}; choose a {c}.",
        "My dashboard needs {a} {m} grouped by {d} in a {c}.",
        "Make a {c}: group records by {d} and compute {a} {m}.",
    ],
    "dev": [
        "Could you prepare a {c} where each {d} has its {a} {m}?",
        "Break the records into groups by {d}, find {a} {m}, and use a {c} for the output.",
        "The requested display is a {c} showing {a} {m} separately for each {d}.",
    ],
    "test": [
        "For my next report, summarize {m} by {d} using the {op} operation, and render a {c}.",
        "The measure is {m}; use the {op} aggregation and group by {d}. Present a {c}.",
        "I'd like the breakdown by {d} in a {c}, with {a} {m} as the value.",
    ],
}


def canonical(target):
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"))


def valid_combinations():
    for values in itertools.product(METRICS, DIMENSIONS, AGGREGATIONS, CHARTS):
        target = dict(zip(FIELDS, values))
        # Keep line charts temporal; the other chart types support all groupings.
        if target["chart_type"] != "line" or target["dimension"] == "month":
            yield target


def make_row(target, split, template_index, template):
    key = f"{SEED}|{split}|{template_index}|{canonical(target)}"
    digest = hashlib.sha256(key.encode()).hexdigest()
    rng = random.Random(int(digest, 16))
    request = template.format(
        m=rng.choice(METRICS[target["metric"]]),
        d=rng.choice(DIMENSIONS[target["dimension"]]),
        a=rng.choice(AGGREGATIONS[target["aggregation"]]),
        c=rng.choice(CHARTS[target["chart_type"]]),
        op=target["aggregation"],
    )
    family = "test" if split == "test_compositional" else split
    return {"id": f"{split}_{digest[:16]}", "request": request,
            "target": target.copy(), "target_json": canonical(target),
            "template_id": f"{family}_{template_index:02d}",
            "source": "synthetic_template_v1"}


def validate(splits):
    seen_requests, seen_ids = set(), set()
    allowed = dict(zip(FIELDS, (METRICS, DIMENSIONS, AGGREGATIONS, CHARTS)))
    for rows in splits.values():
        for row in rows:
            assert row["request"] not in seen_requests, "Duplicate request"
            assert row["id"] not in seen_ids, "Duplicate id"
            seen_requests.add(row["request"])
            seen_ids.add(row["id"])
            target = row["target"]
            assert tuple(target) == FIELDS
            assert json.loads(row["target_json"]) == target
            assert all(target[k] in allowed[k] for k in FIELDS)
            assert target["chart_type"] != "line" or target["dimension"] == "month"
    targets = {split: {r["target_json"] for r in rows} for split, rows in splits.items()}
    assert targets["train"] == targets["dev"] == targets["test"]
    assert not targets["train"] & targets["test_compositional"]
    families = {split: {r["template_id"] for r in rows} for split, rows in splits.items()}
    assert not families["train"] & (families["dev"] | families["test"])
    assert not families["dev"] & families["test"]
    # Every individual value must have appeared during training.
    for field in FIELDS:
        assert {r["target"][field] for r in splits["train"]} == set(allowed[field])


def main():
    targets = list(valid_combinations())
    random.Random(SEED).shuffle(targets)
    n_holdout = len(targets) // 5
    heldout, familiar = targets[:n_holdout], targets[n_holdout:]
    splits = {}
    for split, templates in TEMPLATES.items():
        splits[split] = [make_row(t, split, i, template) for t in familiar
                         for i, template in enumerate(templates)]
    splits["test_compositional"] = [make_row(t, "test_compositional", i, template)
                                     for t in heldout
                                     for i, template in enumerate(TEMPLATES["test"])]
    validate(splits)
    output = ROOT / "data"
    output.mkdir(parents=True, exist_ok=True)
    stats = {"seed": SEED, "source": "synthetic_template_v1",
             "total_valid_target_combinations": len(targets),
             "training_target_combinations": len(familiar),
             "heldout_target_combinations": len(heldout), "splits": {}}
    for split, rows in splits.items():
        random.Random(f"{SEED}:{split}").shuffle(rows)
        with (output / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        with (output / f"{split}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "request", *FIELDS, "target_json", "template_id", "source"])
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row[k] for k in ("id", "request", "target_json", "template_id", "source")} | row["target"])
        stats["splits"][split] = {
            "examples": len(rows),
            "unique_targets": len({r["target_json"] for r in rows}),
            "field_counts": {field: dict(sorted(Counter(r["target"][field] for r in rows).items())) for field in FIELDS},
        }
    (output / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("Validated all examples: valid targets, unique requests/ids, disjoint template families, held-out combinations.")
    for split, rows in splits.items():
        print(f"{split}: {len(rows)} examples")


if __name__ == "__main__":
    main()
