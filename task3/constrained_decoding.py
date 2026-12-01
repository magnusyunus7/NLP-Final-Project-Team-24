"""Schema-constrained greedy decoding for the Task 3 request -> JSON model.

Evaluates one fine-tuned checkpoint with ordinary (unconstrained) greedy decoding
and with schema-constrained greedy decoding on the same frozen benchmarks, using
the prompt format, generation budget, stopping rule and timing boundary of
``train.py --mode evaluate``. No retraining, no output repair.

How the constraint works
------------------------
``schema.json`` allows a finite set of objects (5 metrics x 5 dimensions x 4
aggregations x 3 chart types, minus non-month line charts = 220). Each object is
serialised exactly like the training answers (compact JSON, key order metric,
dimension, aggregation, chart_type), optionally preceded by the single space that
follows ``JSON:`` in the training sequences. A generated prefix is legal iff it is
a prefix of one of these strings; EOS is legal only once a full string is done.

At every step the decoder keeps the model's argmax token if it is legal (so the
output is identical to unconstrained greedy whenever the model is already
correct); otherwise it scans tokens in descending logit order and takes the first
legal one. That is exactly the argmax over the masked vocabulary, without building
a 50,257-entry mask. Each rejected argmax is counted as an "intervention".

The constraint guarantees schema-valid, complete JSON (given enough generation
budget, which the decoder also enforces); it cannot make a wrong-but-allowed value correct (e.g. "maximum" where
"sum" was meant).
"""

import argparse
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from score_predictions import FIELDS, SCHEMA, score_one  # noqa: E402

DECODERS = ("unconstrained", "constrained")


# ---------------------------------------------------------------- constraint --

def canonical(obj):
    """Serialise an answer exactly like the training targets."""
    return json.dumps({k: obj[k] for k in FIELDS}, separators=(",", ":"))


def valid_objects(schema=SCHEMA):
    """Every object the audit accepts as schema-compliant (the scorer is the oracle)."""
    enums = [schema["properties"][field]["enum"] for field in FIELDS]
    objects = []
    for values in itertools.product(*enums):
        obj = dict(zip(FIELDS, values))
        if score_one(json.dumps(obj), obj)["schema_compliant"]:
            objects.append(obj)
    return objects


class SchemaConstraint:
    """Prefix automaton over the finite set of legal output strings."""

    def __init__(self, objects=None, leading=("", " ")):
        objects = valid_objects() if objects is None else objects
        self.complete = frozenset(lead + canonical(o) for o in objects for lead in leading)
        self.prefixes = frozenset(s[:i] for s in self.complete for i in range(len(s) + 1))
        self.num_objects = len(objects)

        self.steps_to_finish = None

    def allows(self, text):
        return text in self.prefixes

    def is_complete(self, text):
        return text in self.complete

    def fit_budget(self, texts):
        """Precompute the fewest decoding steps (tokens + EOS) needed to finish each prefix.

        Lets the decoder refuse tokens after which the JSON could no longer be closed
        within the remaining generation budget (e.g. a model spelling character by character).
        """
        by_text = {}
        for token, t in enumerate(texts):
            if t:
                by_text.setdefault(t, token)
        longest = max(len(t) for t in by_text)
        best = {}
        for s in self.complete:
            need = [0] * (len(s) + 1)  # need[i]: fewest tokens to spell s[i:]
            for i in range(len(s) - 1, -1, -1):
                need[i] = min(1 + need[i + n] for n in range(1, min(longest, len(s) - i) + 1)
                              if s[i:i + n] in by_text)
            for i in range(len(s) + 1):
                p = s[:i]
                best[p] = min(best.get(p, 10**9), need[i] + 1)  # +1 for EOS
        self.steps_to_finish = best
        return self

    def feasible(self, text, steps_left):
        return self.steps_to_finish is None or self.steps_to_finish[text] <= steps_left


def token_strings(tokenizer):
    """Text of every token on its own (byte-level BPE, no clean-up)."""
    tokens = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    return [tokenizer.convert_tokens_to_string([t]) for t in tokens]


def choose_token(logits, text, constraint, texts, eos_id, top_k=64, steps_left=None):
    """Return (token, intervened): the highest-logit token that keeps ``text`` legal.

    ``steps_left`` counts decoding steps remaining after this one; when given (and the
    constraint was fitted with ``fit_budget``), tokens that would make it impossible to
    finish the JSON before the budget runs out are also rejected.
    """

    def legal(token, budget=True):
        if token == eos_id:
            return constraint.is_complete(text)
        nxt = text + texts[token]
        return constraint.allows(nxt) and (not budget or steps_left is None or constraint.feasible(nxt, steps_left))

    for budget in (True, False):  # second pass only if the budget is already unreachable
        greedy = int(logits.argmax())
        if legal(greedy, budget):
            return greedy, False
        for token in logits.topk(min(top_k, logits.numel())).indices.tolist():
            if legal(token, budget):
                return token, True
        for token in logits.argsort(descending=True).tolist():  # rare full fallback
            if legal(token, budget):
                return token, True
    raise RuntimeError(f"No legal continuation for prefix {text!r}")


def decode(next_logits, ids, *, eos_id, max_new_tokens, constraint=None, texts=None,
           top_k=64, sync=lambda: None, extend=None):
    """Greedy decoding loop shared by both decoders.

    ``next_logits(ids)`` returns 1-D vocabulary logits for the last position;
    ``extend(ids, token)`` appends a token. Timing covers the loop only, like
    ``train.py`` (prompt tokenisation and final text decoding are excluded); for the
    constrained decoder it includes all masking/search overhead.
    """
    output, text, interventions, stopped = [], "", 0, "budget"
    sync()
    start = time.perf_counter()
    for step in range(max_new_tokens):
        logits = next_logits(ids)
        if constraint is None:
            token = int(logits.argmax(-1).item())
        else:
            token, intervened = choose_token(logits, text, constraint, texts, eos_id, top_k,
                                             steps_left=max_new_tokens - step - 1)
            interventions += intervened
        if token == eos_id:
            stopped = "eos"
            break
        output.append(token)
        if constraint is not None:
            text += texts[token]
        ids = extend(ids, token)
    sync()
    return {"tokens": output, "seconds": time.perf_counter() - start,
            "interventions": interventions, "stopped": stopped}


# ------------------------------------------------------------------- scoring --

def summarise(rows):
    """Audit metrics (same definitions as score_predictions.py) plus timing."""
    scores = [score_one(r["generated"], r["target"]) for r in rows]
    n = len(rows)
    tot = {k: sum(s[k] for s in scores) for k in scores[0]}
    p = tot["tp"] / (tot["tp"] + tot["fp"]) if tot["tp"] + tot["fp"] else 0.0
    r = tot["tp"] / (tot["tp"] + tot["fn"]) if tot["tp"] + tot["fn"] else 0.0
    secs = sorted(x["seconds"] for x in rows)
    return {"examples": n,
            "json_validity": tot["json_valid"] / n,
            "schema_compliance": tot["schema_compliant"] / n,
            "object_exact_match": tot["exact_match"] / n,
            "field_accuracy": tot["correct_fields"] / (4 * n),
            "micro_precision": p, "micro_recall": r,
            "micro_f1": 2 * p * r / (p + r) if p + r else 0.0,
            "outputs_with_duplicate_keys": tot["duplicate_keys"],
            "invalid_outputs": n - tot["schema_compliant"],
            "wrong_objects": n - tot["exact_match"],
            "mean_seconds": sum(secs) / n,
            "median_seconds": statistics.median(secs),
            "p95_seconds": secs[min(n - 1, round(0.95 * (n - 1)))],
            "mean_output_tokens": sum(x["output_tokens"] for x in rows) / n,
            "ms_per_decoding_step": 1000 * sum(secs) / sum(x["output_tokens"] + (x["stopped"] == "eos") for x in rows),
            "stopped_by_budget": sum(x["stopped"] == "budget" for x in rows),
            "examples_with_interventions": sum(x["interventions"] > 0 for x in rows),
            "total_interventions": sum(x["interventions"] for x in rows)}


def compare(directory, splits):
    """Write comparison.json / comparison.md / per-example CSVs from saved predictions."""
    import csv
    report, lines = {}, []
    for split in splits:
        runs = {d: [json.loads(line) for line in
                    (directory / d / f"{split}_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
                for d in DECODERS if (directory / d / f"{split}_predictions.jsonl").exists()}
        if len(runs) == 2:
            a, b = runs["unconstrained"], runs["constrained"]
            if [(x["id"], x["request"], x["target"]) for x in a] != [(x["id"], x["request"], x["target"]) for x in b]:
                raise ValueError(f"{split}: decoders were not run on identical examples")
        report[split] = {d: summarise(rows) for d, rows in runs.items()}
        if len(runs) == 2:
            changed = [(x, y) for x, y in zip(a, b) if x["generated"] != y["generated"]]
            report[split]["outputs_changed_by_constraint"] = len(changed)
            report[split]["mean_latency_overhead_seconds"] = (
                report[split]["constrained"]["mean_seconds"] - report[split]["unconstrained"]["mean_seconds"])
            with (directory / f"{split}_side_by_side.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["id", "request", "expected_json", "unconstrained_json", "constrained_json",
                            "unconstrained_exact", "constrained_exact", "constrained_interventions",
                            "unconstrained_seconds", "constrained_seconds"])
                for x, y in zip(a, b):
                    w.writerow([x["id"], x["request"], canonical(x["target"]), x["generated"], y["generated"],
                                score_one(x["generated"], x["target"])["exact_match"],
                                score_one(y["generated"], y["target"])["exact_match"],
                                y["interventions"], f"{x['seconds']:.4f}", f"{y['seconds']:.4f}"])
        lines.append(f"### {split}\n")
        lines.append("| Metric | " + " | ".join(runs) + " |")
        lines.append("|---|" + "---:|" * len(runs))
        rows = [("Examples", "examples", "{:d}"), ("JSON validity", "json_validity", "{:.2%}"),
                ("Schema compliance", "schema_compliance", "{:.2%}"),
                ("Object exact match", "object_exact_match", "{:.2%}"),
                ("Field accuracy", "field_accuracy", "{:.2%}"),
                ("Micro precision", "micro_precision", "{:.2%}"), ("Micro recall", "micro_recall", "{:.2%}"),
                ("Micro F1", "micro_f1", "{:.2%}"), ("Invalid outputs", "invalid_outputs", "{:d}"),
                ("Wrong objects", "wrong_objects", "{:d}"),
                ("Mean latency (s)", "mean_seconds", "{:.4f}"), ("Median latency (s)", "median_seconds", "{:.4f}"),
                ("p95 latency (s)", "p95_seconds", "{:.4f}"), ("Mean output tokens", "mean_output_tokens", "{:.2f}"),
                ("ms per decoding step", "ms_per_decoding_step", "{:.2f}"),
                ("Stopped by budget", "stopped_by_budget", "{:d}"),
                ("Examples with interventions", "examples_with_interventions", "{:d}")]
        for label, key, fmt in rows:
            lines.append(f"| {label} | " + " | ".join(fmt.format(report[split][d][key]) for d in runs) + " |")
        if len(runs) == 2:
            lines.append(f"\nOutputs changed by the constraint: {report[split]['outputs_changed_by_constraint']}"
                         f"; mean latency overhead: {report[split]['mean_latency_overhead_seconds']*1000:+.1f} ms.\n")
    (directory / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (directory / "comparison.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return report


# ----------------------------------------------------------------------- CLI --

def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, help="Fine-tuned Task 3 best.pt (same one as the baseline)")
    p.add_argument("--tokenizer", default="gpt2", help="Saved tokenizer directory, e.g. task3/runs/baseline/tokenizer")
    p.add_argument("--output", type=Path, required=True, help="New, empty output directory")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--decoders", nargs="+", choices=DECODERS, default=list(DECODERS))
    p.add_argument("--max-new-tokens", type=int, default=100, help="Keep equal to the baseline (100)")
    p.add_argument("--top-k", type=int, default=64, help="Candidates scanned before a full sort (speed only)")
    p.add_argument("--limit", type=int, default=0, help="Smoke test only")
    p.add_argument("--evaluation-files", type=Path, nargs="+",
                   help="Frozen JSONL benchmarks; default: data/test.jsonl and data/test_compositional.jsonl")
    p.add_argument("--rescore", action="store_true", help="Only rebuild comparison files in --output")
    return p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_benchmarks(args):
    from train import read_rows
    if not args.evaluation_files:
        files = [ROOT / "data" / "test.jsonl", ROOT / "data" / "test_compositional.jsonl"]
        rows = {"test": read_rows("test", args.limit),
                "test_compositional": read_rows("test_compositional", args.limit)}
        return rows, files
    benchmarks = {}
    for path in args.evaluation_files:
        if path.stem in benchmarks:
            raise ValueError("Evaluation filenames must have distinct stems")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Empty benchmark or duplicate IDs: {path}")
        for r in rows:
            if not isinstance(r["request"], str) or not r["request"].strip():
                raise ValueError(f"Missing request in {path}")
            if not score_one(json.dumps(r["target"]), r["target"])["schema_compliant"]:
                raise ValueError(f"Invalid target in {path}: {r['id']}")
        benchmarks[path.stem] = rows[:args.limit] if args.limit else rows
    return benchmarks, list(args.evaluation_files)


def main():
    args = parser().parse_args()
    if args.rescore:
        splits = sorted({p.name[:-len("_predictions.jsonl")] for d in DECODERS
                         for p in (args.output / d).glob("*_predictions.jsonl")})
        print(json.dumps(compare(args.output, splits), indent=2))
        return
    if args.checkpoint is None or not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    if args.max_new_tokens < 1 or args.top_k < 1 or args.limit < 0:
        raise SystemExit("max-new-tokens/top-k must be positive and limit nonnegative")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Output directory is nonempty: {args.output}. Choose a new --output.")

    from train import load_runtime, prompt
    torch, Tokenizer, ns = load_runtime()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable.")
    random.seed(24)
    torch.manual_seed(24)
    benchmarks, files = load_benchmarks(args)

    tokenizer = Tokenizer.from_pretrained(args.tokenizer)
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if tuple(weights["word_embedding.weight"].shape) != (50257, 768):
        raise SystemExit("Expected the GPT-2 small Task 3 checkpoint.")
    config = ns["GPT2Config"](hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072)
    model = ns["GPT2Model"](config)
    model.load_state_dict(weights, strict=True)
    del weights
    model.to(device).eval()

    setup_start = time.perf_counter()
    texts = token_strings(tokenizer)
    constraint = SchemaConstraint().fit_budget(texts)
    if constraint.steps_to_finish[""] > args.max_new_tokens:
        raise SystemExit(f"--max-new-tokens must be at least {constraint.steps_to_finish['']} to fit any legal answer")
    setup_seconds = time.perf_counter() - setup_start
    eos = tokenizer.eos_token_id
    print(f"Device: {device}; legal objects: {constraint.num_objects}; "
          f"legal strings: {len(constraint.complete)}; constraint setup {setup_seconds:.2f}s (excluded from latency)",
          flush=True)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def next_logits(ids):  # identical computation to train.py's evaluator
        hidden = model(ids, torch.ones_like(ids))["last_hidden_state"][:, -1, :]
        return model.hidden_state_to_token(hidden)[0]

    def extend(ids, token):
        return torch.cat([ids, torch.tensor([[token]], device=device)], dim=1)

    @torch.no_grad()
    def generate(request, decoder):
        ids = torch.tensor([tokenizer.encode(prompt(request), add_special_tokens=False)], device=device)
        if ids.shape[1] + args.max_new_tokens > 1024:
            raise ValueError("Prompt plus generation budget exceeds GPT-2's context window")
        result = decode(next_logits, ids, eos_id=eos, max_new_tokens=args.max_new_tokens,
                        constraint=constraint if decoder == "constrained" else None,
                        texts=texts, top_k=args.top_k, sync=sync, extend=extend)
        result["generated"] = tokenizer.decode(result["tokens"])
        return result

    for decoder in args.decoders:  # warm-up, as in train.py
        generate("Show total revenue by region using a bar chart.", decoder)

    args.output.mkdir(parents=True, exist_ok=True)
    for decoder in args.decoders:
        (args.output / decoder).mkdir(exist_ok=True)
    (args.output / "run_config.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
        "tokenizer": str(args.tokenizer), "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "decoders": args.decoders, "max_new_tokens": args.max_new_tokens, "top_k": args.top_k,
        "limit": args.limit, "prompt_format": prompt("<request>"),
        "constraint": {"legal_objects": constraint.num_objects, "legal_strings": len(constraint.complete),
                       "serialisation": "compact JSON, key order " + ", ".join(FIELDS) + ", optional leading space",
                       "setup_seconds_excluded": setup_seconds},
        "benchmarks": {str(f): sha256(f) for f in files},
        "order": "decoders alternate per example (even index: listed order; odd index: reversed)",
        "packages": {n: importlib.metadata.version(n) for n in ("torch", "transformers")},
    }, indent=2) + "\n", encoding="utf-8")

    for split, rows in benchmarks.items():
        predictions = {d: [] for d in args.decoders}
        for i, row in enumerate(rows):
            order = args.decoders if i % 2 == 0 else list(reversed(args.decoders))
            for decoder in order:
                r = generate(row["request"], decoder)
                predictions[decoder].append({"id": row["id"], "request": row["request"], "target": row["target"],
                                             "generated": r["generated"], "seconds": r["seconds"],
                                             "output_tokens": len(r["tokens"]), "interventions": r["interventions"],
                                             "stopped": r["stopped"]})
            if (i + 1) % 25 == 0:
                print(f"{split}: {i + 1}/{len(rows)}", flush=True)
        for decoder, preds in predictions.items():
            (args.output / decoder / f"{split}_predictions.jsonl").write_text(
                "".join(json.dumps(p) + "\n" for p in preds), encoding="utf-8")
    report = compare(args.output, list(benchmarks))
    for decoder in args.decoders:
        (args.output / decoder / "metrics.json").write_text(json.dumps(
            {"mode": f"{decoder}_greedy", "checkpoint": str(args.checkpoint), "device": device,
             "max_new_tokens": args.max_new_tokens, "splits": {s: report[s][decoder] for s in report}},
            indent=2) + "\n", encoding="utf-8")
    print((args.output / "comparison.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
