"""Fine-tune the team's GPT-2 small checkpoint on dashboard JSON responses."""

import argparse
import ast
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Callable, Iterable, Tuple

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["check", "train", "evaluate"], default="train")
    p.add_argument("--checkpoint", type=Path, required=True, help="Task 2 weights for training; Task 3 best.pt for evaluation")
    p.add_argument("--output", type=Path, default=ROOT / "runs" / "baseline")
    p.add_argument("--tokenizer", default="gpt2", help="Hugging Face name or saved tokenizer directory")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=24)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--max-new-tokens", type=int, default=100)
    p.add_argument("--limit", type=int, default=0, help="Smoke test only: limit rows per split; 0 uses all rows")
    p.add_argument("--train-size", type=int, default=0,
                   help="Data-size experiment: train on a seeded random sample of N training rows "
                        "(dev stays complete); 0 uses all rows")
    # Hyperparameter-study options. Defaults reproduce the original baseline recipe exactly.
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip-norm", type=float, default=1.0, help="Gradient-norm clipping; 0 disables it")
    p.add_argument("--schedule", choices=["constant", "linear"], default="constant",
                   help="constant learning rate, or linear warm-up then linear decay to 0")
    p.add_argument("--warmup-ratio", type=float, default=0.0, help="Share of all steps used for warm-up (linear schedule)")
    p.add_argument("--trainable-layers", type=int, default=0,
                   help="0 = full fine-tuning; K>0 freezes the embeddings (and so the tied output layer) "
                        "and all but the last K transformer blocks")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--evaluation-files", type=Path, nargs="+", help="Evaluate separate JSONL benchmarks instead of the two default test splits")
    return p


def load_runtime():
    import torch
    import torch.nn.functional as F
    from einops import rearrange
    from transformers import GPT2Tokenizer
    from config import GPT2Config, PretrainedConfig
    from utils import get_extended_attention_mask, get_parameter_dtype
    namespace = dict(torch=torch, nn=torch.nn, F=F, dtype=torch.dtype,
                     rearrange=rearrange, GPT2Config=GPT2Config,
                     PretrainedConfig=PretrainedConfig,
                     get_extended_attention_mask=get_extended_attention_mask,
                     get_parameter_dtype=get_parameter_dtype,
                     Optimizer=torch.optim.Optimizer, Callable=Callable,
                     Iterable=Iterable, Tuple=Tuple)
    wanted = {"CausalSelfAttention", "GPT2Layer", "GPTPreTrainedModel", "GPT2Model", "AdamW"}
    notebook = json.loads((REPO / "default_final_project.ipynb").read_text(encoding="utf-8"))
    found = set()
    # Execute only named class definitions, never notebook training or download cells.
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue  # Other cells may contain notebook magics.
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name in wanted:
                exec(compile(ast.Module(body=[node], type_ignores=[]), "<notebook classes>", "exec"), namespace)
                found.add(node.name)
    if found != wanted:
        raise ValueError(f"Missing notebook classes: {wanted - found}")
    return torch, GPT2Tokenizer, namespace


def read_rows(split, limit=0):
    rows = [json.loads(line) for line in (ROOT / "data" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
    return rows[:limit] if limit else rows


def prompt(request):
    return f"Request: {request}\nJSON:"


def encode_rows(rows, tokenizer, max_length):
    encoded = []
    for row in rows:
        prefix = tokenizer.encode(prompt(row["request"]), add_special_tokens=False)
        # Tokenize the full string so the training boundary matches generation.
        full = tokenizer.encode(prompt(row["request"]) + " " + row["target_json"], add_special_tokens=False)
        if full[:len(prefix)] != prefix:
            raise ValueError("Tokenizer merges across the prompt boundary; adjust formatting.")
        full += [tokenizer.eos_token_id]
        if len(full) > max_length:
            raise ValueError(f"Example {row['id']} exceeds max-length; increase it instead of truncating the answer.")
        encoded.append((full, [-100] * len(prefix) + full[len(prefix):]))
    return encoded


def main():
    args = parser().parse_args()
    if args.evaluation_files and args.mode != "evaluate":
        raise SystemExit("--evaluation-files requires --mode evaluate; external tests must not enter training.")
    if args.epochs < 1 or args.batch_size < 1 or args.limit < 0 or args.lr <= 0:
        raise SystemExit("epochs/batch-size/lr must be positive and limit must be nonnegative")
    if args.train_size < 0 or (args.train_size and args.limit):
        raise SystemExit("--train-size must be nonnegative and cannot be combined with --limit")
    if args.weight_decay < 0 or args.clip_norm < 0 or not 0 <= args.warmup_ratio < 1 or not 0 <= args.trainable_layers <= 12:
        raise SystemExit("weight-decay/clip-norm must be >= 0, warmup-ratio in [0, 1), trainable-layers in 0..12")
    if args.warmup_ratio and args.schedule != "linear":
        raise SystemExit("--warmup-ratio needs --schedule linear")
    if args.train_size and args.mode == "evaluate":
        raise SystemExit("--train-size applies to training only")
    if not 1 < args.max_length <= 1024 or args.max_new_tokens < 1:
        raise SystemExit("max-length must be 2..1024 and max-new-tokens must be positive")
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    try:
        torch, Tokenizer, ns = load_runtime()
    except ImportError as error:
        raise SystemExit(f"Missing dependency: {error}. Install task3/requirements.txt in your training environment.") from error
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable. Choose a GPU runtime, or --device cpu for a smoke test.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"Device: {device}", flush=True)
    tokenizer = Tokenizer.from_pretrained(args.tokenizer)
    tokenizer.pad_token = tokenizer.eos_token
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if tuple(weights["word_embedding.weight"].shape) != (50257, 768):
        raise SystemExit("This script expects the supplied GPT-2 small checkpoint, not medium/large.")
    config = ns["GPT2Config"](hidden_size=768, num_hidden_layers=12,
                              num_attention_heads=12, intermediate_size=3072)
    model = ns["GPT2Model"](config)
    model.load_state_dict(weights, strict=True)
    del weights
    model.to(device)
    if args.trainable_layers and args.mode != "evaluate":
        frozen = ["word_embedding.", "pos_embedding."] + [f"gpt_layers.{i}." for i in range(12 - args.trainable_layers)]
        for name, param in model.named_parameters():
            if name.startswith(tuple(frozen)):
                param.requires_grad_(False)
    parameter_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameter_count != trainable_count and not args.trainable_layers:
        raise RuntimeError("Full fine-tuning requires every parameter to be unfrozen.")
    kind = "Full fine-tuning" if not args.trainable_layers else f"Partial fine-tuning (last {args.trainable_layers} blocks)"
    print(f"{kind}: {trainable_count:,}/{parameter_count:,} parameters unfrozen.", flush=True)
    rows = {split: read_rows(split, args.limit) for split in ("train", "dev")}
    train_ids = None
    if args.train_size:
        if args.train_size > len(rows["train"]):
            raise SystemExit(f"--train-size exceeds the {len(rows['train'])} training rows")
        # Separate RNG so the sample depends only on the seed, not on other random calls.
        rows["train"] = random.Random(f"train-size-{args.seed}").sample(rows["train"], args.train_size)
        train_ids = [row["id"] for row in rows["train"]]
    data = {split: encode_rows(rows[split], tokenizer, args.max_length) for split in ("train", "dev")}
    print(f"Checkpoint loaded; encoded train={len(data['train'])}, dev={len(data['dev'])} examples.", flush=True)
    if args.mode == "check":
        print("Setup check passed. No training or output files written.")
        return

    def collate(items):
        size = max(len(x[0]) for x in items)
        ids = torch.full((len(items), size), tokenizer.pad_token_id, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        mask = torch.zeros_like(ids)
        for i, (tokens, targets) in enumerate(items):
            ids[i, :len(tokens)] = torch.tensor(tokens)
            labels[i, :len(tokens)] = torch.tensor(targets)
            mask[i, :len(tokens)] = 1
        return ids.to(device), mask.to(device), labels.to(device)

    criterion = torch.nn.CrossEntropyLoss(reduction="sum")

    def batch_loss(items):
        ids, mask, labels = collate(items)
        hidden = model(ids, mask)["last_hidden_state"][:, :-1, :]
        targets = labels[:, 1:]
        keep = targets != -100
        logits = model.hidden_state_to_token(hidden[keep])
        return criterion(logits, targets[keep]), int(keep.sum())

    if args.mode == "train":
        if args.output.exists() and any(args.output.iterdir()):
            raise SystemExit(f"Output directory is nonempty: {args.output}. Pick a new --output for each run.")
        args.output.mkdir(parents=True, exist_ok=True)
        run_config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        run_config.update(total_parameters=parameter_count, trainable_parameters=trainable_count,
                          frozen_parameters=parameter_count-trainable_count,
                          checkpoint_selection="minimum_dev_response_token_loss",
                          torch_version=torch.__version__, cuda_version=torch.version.cuda,
                          gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                          train_examples=len(data["train"]), dev_examples=len(data["dev"]),
                          sampled_train_ids=train_ids,
                          packages={name: importlib.metadata.version(name) for name in
                                    ("torch", "transformers", "einops")},
                          dataset_sha256={name: hashlib.sha256((ROOT / "data" / f"{name}.jsonl").read_bytes()).hexdigest()
                                          for name in ("train", "dev")})
        (args.output / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
        tokenizer.save_pretrained(args.output / "tokenizer")
        optimizer = ns["AdamW"]([p for p in model.parameters() if p.requires_grad],
                                lr=args.lr, weight_decay=args.weight_decay)
        total_steps = args.epochs * math.ceil(len(data["train"]) / args.batch_size)
        warmup_steps = int(args.warmup_ratio * total_steps)
        global_step = 0

        def scheduled_lr(step):  # step counts from 1
            if args.schedule == "constant":
                return args.lr
            if step <= warmup_steps:
                return args.lr * step / warmup_steps
            return args.lr * max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
        best, history = float("inf"), []
        training_start = time.perf_counter()
        for epoch in range(args.epochs):
            model.train()
            order = list(range(len(data["train"])))
            random.Random(args.seed + epoch).shuffle(order)
            total_loss, total_tokens = 0.0, 0
            steps = math.ceil(len(order) / args.batch_size)
            for step, start in enumerate(range(0, len(order), args.batch_size), 1):
                optimizer.zero_grad()
                loss, count = batch_loss([data["train"][i] for i in order[start:start + args.batch_size]])
                (loss / count).backward()
                if epoch == 0 and step == 1:
                    missing = [name for name, p in model.named_parameters()
                               if p.requires_grad and p.grad is None and not name.startswith("pooler_dense.")]
                    if missing:
                        raise RuntimeError(f"GPT-2 parameters missing gradients: {missing}")
                    # The notebook's unused pooler is not part of next-token prediction.
                    print("Gradient check passed for all trainable GPT-2 language-model parameters.", flush=True)
                if args.clip_norm:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm, error_if_nonfinite=True)
                global_step += 1
                for group in optimizer.param_groups:
                    group["lr"] = scheduled_lr(global_step)
                optimizer.step()
                total_loss += loss.item()
                total_tokens += count
                if step % 25 == 0 or step == steps:
                    elapsed = time.perf_counter() - training_start
                    print(f"Epoch {epoch+1}/{args.epochs} step {step}/{steps} response-token loss={total_loss/total_tokens:.4f} elapsed={elapsed:.0f}s", flush=True)
            model.eval()
            dev_loss, dev_tokens = 0.0, 0
            with torch.no_grad():
                for start in range(0, len(data["dev"]), args.batch_size):
                    loss, count = batch_loss(data["dev"][start:start + args.batch_size])
                    dev_loss += loss.item()
                    dev_tokens += count
            score = dev_loss / dev_tokens
            if score < best:
                best = score
                torch.save(model.state_dict(), args.output / "best.pt")
            history.append({"epoch": epoch + 1, "train_response_token_loss": total_loss / total_tokens,
                            "dev_response_token_loss": score, "best_dev_loss": best,
                            "elapsed_seconds": time.perf_counter() - training_start,
                            "peak_gpu_memory_mib": torch.cuda.max_memory_allocated()/1024**2 if device == "cuda" else None})
            (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
            print(f"Dev response-token loss={score:.4f}; best checkpoint: {args.output / 'best.pt'}", flush=True)
        print("Training finished. Evaluate best.pt in a separate evaluation output directory.")
        return

    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Evaluation output directory is nonempty. Choose a new --output.")
    args.output.mkdir(parents=True, exist_ok=True)
    model.eval()

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def generate(request):
        ids = torch.tensor([tokenizer.encode(prompt(request), add_special_tokens=False)], device=device)
        if ids.shape[1] + args.max_new_tokens > 1024:
            raise ValueError("Prompt plus generation budget exceeds GPT-2's context window")
        output = []
        sync()
        start = time.perf_counter()
        for _ in range(args.max_new_tokens):
            hidden = model(ids, torch.ones_like(ids))["last_hidden_state"][:, -1, :]
            token = model.hidden_state_to_token(hidden).argmax(-1).item()
            if token == tokenizer.eos_token_id:
                break
            output.append(token)
            ids = torch.cat([ids, torch.tensor([[token]], device=device)], dim=1)
        sync()
        elapsed = time.perf_counter() - start
        return tokenizer.decode(output), elapsed, len(output)

    # Warm-up before recording latency.
    generate("Show total revenue by region using a bar chart.")
    summary = {"mode": "unconstrained_greedy", "checkpoint": str(args.checkpoint),
               "device": device, "max_new_tokens": args.max_new_tokens,
               "limit": args.limit, "splits": {}}
    if args.evaluation_files:
        from score_predictions import score_one
        benchmarks = {}
        for path in args.evaluation_files:
            if path.stem in benchmarks:
                raise ValueError("Evaluation filenames must have distinct stems")
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not rows or len({row["id"] for row in rows}) != len(rows):
                raise ValueError(f"Empty benchmark or duplicate IDs: {path}")
            for row in rows:
                if not isinstance(row["request"], str) or not row["request"].strip():
                    raise ValueError(f"Missing request in {path}")
                if not score_one(json.dumps(row["target"]), row["target"])["schema_compliant"]:
                    raise ValueError(f"Invalid target in {path}: {row['id']}")
            benchmarks[path.stem] = rows[:args.limit] if args.limit else rows
        summary["evaluation_files"] = [str(p) for p in args.evaluation_files]
    else:
        benchmarks = {split: read_rows(split, args.limit) for split in ("test", "test_compositional")}
    for split, rows in benchmarks.items():
        predictions = []
        valid = exact = correct_fields = 0
        for i, row in enumerate(rows, 1):
            text, seconds, tokens = generate(row["request"])
            try:
                parsed = json.loads(text)
                valid += 1
            except (ValueError, TypeError):
                parsed = None
            exact += isinstance(parsed, dict) and parsed == row["target"]
            correct_fields += sum(isinstance(parsed, dict) and parsed.get(k) == v for k, v in row["target"].items())
            predictions.append({"id": row["id"], "request": row["request"], "target": row["target"],
                                "generated": text, "seconds": seconds, "output_tokens": tokens})
            if i % 25 == 0:
                print(f"Evaluating {split}: {i}/{len(rows)}", flush=True)
        timings = sorted(p["seconds"] for p in predictions)
        n = len(rows)
        summary["splits"][split] = {"examples": n, "json_validity": valid/n,
            "object_exact_match": exact/n, "field_accuracy": correct_fields/(4*n),
            "mean_seconds": sum(timings)/n, "median_seconds": (timings[(n-1)//2] + timings[n//2])/2,
            "mean_output_tokens": sum(p["output_tokens"] for p in predictions)/n}
        (args.output / f"{split}_predictions.jsonl").write_text(
            "".join(json.dumps(p) + "\n" for p in predictions), encoding="utf-8")
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
