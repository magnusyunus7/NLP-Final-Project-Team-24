"""Build the frozen LLM-written test set (review/llm_test_v1/) from verified candidates.

Pipeline (professor feedback, 3 Dec: grow the non-template test set to about 100):
  1. 130 balanced target objects were drawn with a fixed seed (targets_for_generation.jsonl).
  2. One LLM agent wrote one request per target in an assigned style (candidates.jsonl),
     without reading any project data.
  3. A second, independent LLM agent labelled every request blind (it never saw the targets)
     and flagged unclear requests (blind_labels.jsonl).
  4. This script keeps a candidate only if the blind label equals the intended target on all
     four fields, the labeller did not flag it, the target is schema-valid, and the request is
     not a duplicate or an exact copy of any existing project request. It then picks 100 with
     a seeded field-balancing rule and writes llm_test_v1.jsonl, a verification report, and a
     20-row sheet for a human spot check.

Refuses to overwrite an existing llm_test_v1.jsonl, so the set stays frozen once built.
    python task3/build_llm_test.py --labels <blind labels.jsonl>
"""

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "review" / "llm_test_v1"
sys.path.insert(0, str(ROOT))
from score_predictions import FIELDS, score_one  # noqa: E402

SIZE = 100


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def trigrams(text):
    w = words(text)
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", type=Path, required=True, help="Blind labels from the independent annotator")
    args = p.parse_args()
    final = OUT / "llm_test_v1.jsonl"
    if final.exists():
        raise SystemExit(f"{final} already exists; the benchmark is frozen.")
    cands = [json.loads(l) for l in (OUT / "candidates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    labels = {r["cid"]: r for r in map(json.loads, args.labels.read_text(encoding="utf-8").splitlines()) if r}
    if set(labels) != {c["cid"] for c in cands}:
        raise SystemExit("Blind labels do not cover exactly the candidate ids")
    shutil.copy(args.labels, OUT / "blind_labels.jsonl")

    existing = []
    for path in list((ROOT / "data").glob("*.jsonl")) + [ROOT / "review" / "human_test.jsonl", ROOT / "review" / "ai_challenge.jsonl"]:
        existing += [json.loads(l)["request"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    existing_norm = {" ".join(words(r)) for r in existing}
    train_tri = [trigrams(json.loads(l)["request"]) for l in (ROOT / "data" / "train.jsonl").read_text(encoding="utf-8").splitlines()]

    report, kept = [], []
    seen = set()
    for c in cands:
        lab = labels[c["cid"]]
        blind = {f: lab.get(f) for f in FIELDS}
        disagree = [f for f in FIELDS if blind[f] != c["target"][f]]
        norm = " ".join(words(c["request"]))
        tri = trigrams(c["request"])
        overlap = max((len(tri & t) / len(tri | t) for t in train_tri if tri | t), default=0.0)
        reasons = []
        if not score_one(json.dumps(c["target"]), c["target"])["schema_compliant"]:
            reasons.append("target not schema-valid")
        if disagree:
            reasons.append("blind label disagrees on " + ", ".join(disagree))
        if lab.get("ambiguous"):
            reasons.append("flagged ambiguous: " + str(lab.get("note", "")))
        if norm in existing_norm:
            reasons.append("exact copy of an existing project request")
        if norm in seen:
            reasons.append("duplicate request")
        seen.add(norm)
        report.append({"cid": c["cid"], "style": c["style"], "request": c["request"], "target": c["target"],
                       "blind_label": blind, "kept": not reasons, "reasons": reasons,
                       "max_trigram_jaccard_vs_train": round(overlap, 3)})
        if not reasons:
            kept.append(c)
    if len(kept) < SIZE:
        raise SystemExit(f"Only {len(kept)} candidates passed verification; need {SIZE}.")

    # Seeded selection that keeps field values as even as possible.
    rng = random.Random(20261203)
    pool = kept[:]
    rng.shuffle(pool)
    counts = {f: collections.Counter() for f in FIELDS}
    chosen = []
    for _ in range(SIZE):
        best = min(pool, key=lambda c: sum(counts[f][c["target"][f]] for f in FIELDS))
        pool.remove(best)
        chosen.append(best)
        for f in FIELDS:
            counts[f][best["target"][f]] += 1
    chosen.sort(key=lambda c: c["cid"])
    with final.open("w", encoding="utf-8", newline="\n") as fh:
        for i, c in enumerate(chosen, 1):
            fh.write(json.dumps({"id": f"llm_{i:03d}", "request": c["request"], "target": c["target"],
                                 "target_json": json.dumps({f: c["target"][f] for f in FIELDS}, separators=(",", ":")),
                                 "style": c["style"], "candidate_id": c["cid"],
                                 "source": "llm_generated_blind_verified_v1"}) + "\n")
    digest = hashlib.sha256(final.read_bytes()).hexdigest()
    chosen_ids = {c["cid"] for c in chosen}
    for r in report:
        r["selected"] = r["cid"] in chosen_ids
    (OUT / "verification_report.jsonl").write_text("".join(json.dumps(r) + "\n" for r in report), encoding="utf-8")
    sample = random.Random(99).sample(chosen, 20)
    with (OUT / "human_spot_check.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["candidate_id", "request", *FIELDS, "reviewer_agrees (yes/no)", "reviewer_note", "reviewer"])
        for c in sample:
            w.writerow([c["cid"], c["request"], *[c["target"][f] for f in FIELDS], "", "", ""])
    rejected = [r for r in report if not r["kept"]]
    jacc = sorted(r["max_trigram_jaccard_vs_train"] for r in report if r["selected"])
    summary = {"candidates": len(cands), "passed_verification": len(kept), "rejected": len(rejected),
               "selected": SIZE, "sha256": digest,
               "agreement_all_four_fields": sum(not any("disagrees" in x for x in r["reasons"]) for r in report) / len(report),
               "flagged_ambiguous": sum(any("ambiguous" in x for x in r["reasons"]) for r in report),
               "field_counts": {f: dict(counts[f]) for f in FIELDS},
               "style_counts": dict(collections.Counter(c["style"] for c in chosen)),
               "max_trigram_jaccard_vs_train_selected": {"median": jacc[len(jacc) // 2], "max": jacc[-1]}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    for r in rejected:
        print("REJECTED", r["cid"], "|", r["request"], "|", "; ".join(r["reasons"]))


if __name__ == "__main__":
    main()
