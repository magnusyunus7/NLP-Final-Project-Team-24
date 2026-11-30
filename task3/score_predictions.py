"""Audit saved generations without loading the model or repairing its output."""

import argparse
import json
from pathlib import Path

SCHEMA = json.loads((Path(__file__).resolve().parent / "schema.json").read_text(encoding="utf-8"))
FIELDS = tuple(SCHEMA["required"])


def score_one(text, target):
    duplicates = []

    def pairs_hook(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                duplicates.append(key)
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"Non-JSON constant: {value}")

    try:
        parsed = json.loads(text, object_pairs_hook=pairs_hook, parse_constant=invalid_constant)
        valid = True
    except (ValueError, TypeError):
        parsed, valid = None, False
    # Duplicate keys are syntactically parsable, but are rejected as ambiguous objects.
    obj = parsed if isinstance(parsed, dict) and not duplicates else {}
    compliant = valid and isinstance(parsed, dict) and not duplicates and set(obj) == set(FIELDS)
    compliant = compliant and all(isinstance(obj[k], str) and obj[k] in SCHEMA["properties"][k]["enum"] for k in FIELDS)
    compliant = compliant and (obj["chart_type"] != "line" or obj["dimension"] == "month")
    correct = sum(obj.get(k) == v for k, v in target.items())
    # Serializing values allows nested/wrong-type values to count as false positives.
    predicted = {(k, json.dumps(v, sort_keys=True)) for k, v in obj.items()}
    expected = {(k, json.dumps(v, sort_keys=True)) for k, v in target.items()}
    return {"json_valid": int(valid), "schema_compliant": int(compliant),
            "exact_match": int(compliant and obj == target), "correct_fields": correct,
            "tp": len(predicted & expected), "fp": len(predicted - expected),
            "fn": len(expected - predicted), "duplicate_keys": int(bool(duplicates))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="Directory containing saved *_predictions.jsonl files")
    p.add_argument("--splits", nargs="+", default=["test", "test_compositional"], help="Prediction file stems, without _predictions.jsonl")
    args = p.parse_args()
    report = {}
    for split in args.splits:
        rows = [json.loads(line) for line in (args.directory / f"{split}_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        scores = [score_one(row["generated"], row["target"]) for row in rows]
        totals = {k: sum(row[k] for row in scores) for k in scores[0]}
        tp, fp, fn = (totals[k] for k in ("tp", "fp", "fn"))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        report[split] = {"examples": len(rows), "json_validity": totals["json_valid"]/len(rows),
                         "schema_compliance": totals["schema_compliant"]/len(rows),
                         "object_exact_match": totals["exact_match"]/len(rows),
                         "field_accuracy": totals["correct_fields"]/(4*len(rows)),
                         "micro_precision": precision, "micro_recall": recall,
                         "micro_f1": 2*precision*recall/(precision+recall) if precision+recall else 0.0,
                         "outputs_with_duplicate_keys": totals["duplicate_keys"]}
    (args.directory / "audit_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
