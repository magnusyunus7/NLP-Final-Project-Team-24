"""Validate a manually filled CSV and convert it to evaluation JSONL."""

import argparse
import csv
import json
from pathlib import Path

from score_predictions import FIELDS, score_one

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "review" / "human_test.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "review" / "human_test.jsonl")
    parser.add_argument("--expected-rows", type=int, default=20)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Output exists: {args.output}. Choose a new --output to preserve the previous benchmark.")
    with args.input.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    errors, records, seen = [], [], set()
    if len(rows) != args.expected_rows:
        errors.append(f"Expected {args.expected_rows} rows; found {len(rows)}")
    for index, row in enumerate(rows, 2):
        row = {k: (v or "").strip() for k, v in row.items() if k is not None}
        missing = [key for key in ("id", "request", *FIELDS, "author") if not row.get(key)]
        if missing:
            errors.append(f"CSV row {index}: fill {', '.join(missing)}")
            continue
        if row["id"] in seen:
            errors.append(f"CSV row {index}: duplicate id {row['id']}")
        seen.add(row["id"])
        target = {key: row[key] for key in FIELDS}
        if not score_one(json.dumps(target), target)["schema_compliant"]:
            errors.append(f"CSV row {index}: invalid field value or line chart without month grouping")
        records.append({"id": row["id"], "request": row["request"], "target": target,
                        "target_json": json.dumps(target, separators=(",", ":")),
                        "source": "human_authored_declared", "author": row["author"],
                        "reviewer": row.get("reviewer", ""), "notes": row.get("notes", "")})
    if len({r["request"].casefold() for r in records}) != len(records):
        errors.append("Duplicate requests (ignoring capitalization)")
    original = {json.loads(line)["request"].casefold()
                for path in (ROOT / "data").glob("*.jsonl")
                for line in path.read_text(encoding="utf-8").splitlines()}
    if any(record["request"].casefold() in original for record in records):
        errors.append("A request exactly matches the existing synthetic dataset; write an independent request")
    if errors:
        raise SystemExit("Not ready; no evaluation file written.\n" + "\n".join(errors))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8", newline="\n")
    print(f"Validated {len(records)} examples: {args.output}")
    print("Human authorship is self-declared, not automatically verified. Reviewer names may be added before conversion.")


if __name__ == "__main__":
    main()
