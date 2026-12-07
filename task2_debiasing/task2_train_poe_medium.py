"""
Task 2: fine-tune GPT-2 on English XNLI, safe for the SUTD GPU cluster.

Why a script instead of the notebook:
  - the cluster stops idle sessions after ~2h, so this saves a checkpoint every
    SAVE_EVERY steps and resumes from it automatically if it's re-run;
  - run it with nohup so it keeps going even if the browser tab closes.

The model, AdamW, generate_gpt2 and XNLIDataset code is loaded straight from
default_final_project.ipynb, so the script always uses the team's notebook code.

Usage (from the project folder, which must contain XNLI-1.0/ and XNLI-MT-1.0/):
    nohup python task2_train.py > train_log.txt 2>&1 &
    MODEL_SIZE=gpt2-medium nohup python task2_train.py > train_log_medium.txt 2>&1 &
    tail -f train_log.txt          # watch progress (Ctrl+C only stops tail)
Re-run the same command to resume after an interruption.
"""
import json, os, sys, time, random, re, math

NOTEBOOK = "default_final_project.ipynb"
# Code cells from the notebook to load: imports, model classes, AdamW,
# generate_gpt2, XNLIDataset + evaluation helpers.
CELLS = [0, 6, 7, 8, 9, 12, 21, 26]

# --- Hyperparameters (same as the notebook's Task 2 cell) ---
EPOCHS = int(os.environ.get("EPOCHS", 2))   # 2 epochs gave our best gpt2 result
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 4))
LR = float(os.environ.get("LR", 5e-5))
# Speed settings. AMP=bf16 runs the forward/backward in bfloat16 on the GPU's tensor cores
# (weights and optimizer stay fp32). WORKERS prepares batches in background processes.
AMP = os.environ.get("AMP", "bf16")            # "bf16" or "off"
WORKERS = int(os.environ.get("WORKERS", 0 if os.name == "nt" else 4))
# GRAD_CKPT=1: recompute each transformer layer's activations in the backward pass instead of
# storing them (gradient checkpointing). Much less GPU memory, ~25-35% slower. Same maths.
GRAD_CKPT = os.environ.get("GRAD_CKPT", "0") == "1"
# Learning-rate schedule. "constant" = previous behaviour. "linear" = warm up from 0 to LR over the
# first WARMUP fraction of all training steps, then decay linearly to 0 at the end of the last epoch.
SCHEDULE = os.environ.get("SCHEDULE", "constant")
WARMUP = float(os.environ.get("WARMUP", 0.06))
# How many times per epoch to score the dev set (and keep the best model). 1 = end of epoch only.
EVALS_PER_EPOCH = int(os.environ.get("EVALS_PER_EPOCH", 1))
# Answer format the model is trained to produce after "Label:". "digits" = the notebook's 0/1/2.
# "words" = " entailment" / " contradiction" / " neutral" (meaningful words GPT-2 already knows).
LABELS = os.environ.get("LABELS", "digits")
LABEL_WORDS = {"entailment": " entailment", "contradictory": " contradiction", "neutral": " neutral"}
# Optional run name, so a new run of the same size gets its own folders, e.g. RUN=sched.
RUN = os.environ.get("RUN", "")
WEIGHT_DECAY = 0.01
CORRECT_BIAS = True
TRAIN_SUBSET = float(os.environ.get("TRAIN_SUBSET", 1))  # e.g. TRAIN_SUBSET=0.001 for a quick test
EVAL_SUBSET = float(os.environ.get("EVAL_SUBSET", 1))
SAVE_EVERY = 2000          # steps between checkpoints
SEED = 11
# Which GPT-2 to fine-tune: "gpt2" (124M) or "gpt2-medium" (355M). Override with MODEL_SIZE=...
MODEL_SIZE = os.environ.get("MODEL_SIZE", "gpt2")
SUFFIX = "" if MODEL_SIZE == "gpt2" else "_" + MODEL_SIZE.split("-")[-1]   # gpt2-medium -> _medium
SUFFIX += f"_{RUN}" if RUN else ""                                        # RUN=sched -> _medium_sched
CKPT = f"checkpoint{SUFFIX}/last.pt"     # separate folders, so runs never overwrite each other
SAVE_DIR = f"best_model{SUFFIX}"


# ADDITION: label smoothing
LABEL_SMOOTH = float(os.environ.get("LABEL_SMOOTH", 0.1))

## ADDITION: Detokenizing (to fix format of training data)

DETOK_RULES = [
    (re.compile(r" n't\b"), "n't"),                  # "do n't"  → "don't"
    (re.compile(r" '(s|re|ve|ll|d|m)\b"), r"'\1"),    # "it 's"   → "it's"
    (re.compile(r" ([.,!?;:%])"), r"\1"),            # "work ."  → "work."
    (re.compile(r"\( "), "("),                       # "( a"     → "(a"
    (re.compile(r" \)"), ")"),                       # "a )"     → "a)"
]

def detokenize(text):
    for pattern, replacement in DETOK_RULES:
        text = pattern.sub(replacement, text)
    return text

#####################################

## ADDITION: De-biasing weights

NEGATION = re.compile(r"\b(not|no|never|nobody|nothing|none|neither|nor|cannot)\b|n't")

def overlap_bin(premise, hypo):
    p_words = set(re.findall(r"\w+", premise.lower()))
    h_words = re.findall(r"\w+", hypo.lower())
    frac = sum(w in p_words for w in h_words) / max(1, len(h_words))
    if frac >= 0.8:
        return "high"
    if frac >= 0.5:
        return "mid"
    return "low"

def debias_weights(df, cap=5.0):
    groups = [overlap_bin(p, h) + ("+neg" if NEGATION.search(h.lower()) else "")
              for p, h in zip(df["premise"], df["hypo"])]
    df = df.assign(group=groups)
    p_label = df.groupby("group")["label"].value_counts(normalize=True)
    w = [min((1/3) / p_label[(g, l)], cap) for g, l in zip(df["group"], df["label"])]
    mean = sum(w) / len(w)
    w = [x / mean for x in w]
    return w, df.assign(weight=w)

###################################

## ADDITION: PoE bias table (same buckets, but keep all 3 label probabilities)

def poe_log_bias(df):
    groups = [overlap_bin(p, h) + ("+neg" if NEGATION.search(h.lower()) else "")
              for p, h in zip(df["premise"], df["hypo"])]
    table = df.assign(group=groups).groupby("group")["label"].value_counts(normalize=True).unstack(fill_value=0)
    table = table[["entailment", "contradictory", "neutral"]]      # same order as label_ids
    print(table.round(2).to_string(), flush=True)
    return [[math.log(max(table.loc[g, l], 1e-6)) for l in table.columns] for g in groups]

###################################

def load_notebook_code():
    nb = json.load(open(NOTEBOOK, encoding="utf-8"))
    g = {"__name__": "nb"}
    for i in CELLS:
        cell = nb["cells"][i]
        src = "".join(cell["source"])
        assert cell["cell_type"] == "code", f"cell {i} is not code: notebook layout changed?"
        exec(compile(src, f"<notebook cell {i}>", "exec"), g)
    for name in ["GPT2Model", "AdamW", "generate_gpt2", "XNLIDataset", "evaluate_gpt2_xnli"]:
        assert name in g, f"{name} not found in notebook cells {CELLS}: notebook layout changed?"
    return g


def main():
    nb = load_notebook_code()
    torch, nn, DataLoader = nb["torch"], nb["nn"], nb["DataLoader"]
    DEVICE = nb["DEVICE"]
    GPT2Model, AdamW, XNLIDataset = nb["GPT2Model"], nb["AdamW"], nb["XNLIDataset"]
    tokenizer = nb["GPT2Tokenizer"].from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    random.seed(SEED); torch.manual_seed(SEED)

    if LABELS == "words":
        class WordLabelXNLI(XNLIDataset):
            """Same as the notebook's XNLIDataset, but the training target is the label word."""
            def __getitem__(self, idx):
                if self.split != "train":
                    return super().__getitem__(idx)
                row = self.data.iloc[idx]
                prefix = f"Premise: {row['premise']}\nHypothesis: {row['hypo']}\nLabel:"
                word = LABEL_WORDS[row["label"]]
                tok = self.tokenizer(prefix + word, truncation=True, max_length=self.max_length,
                                     padding=False, return_tensors="pt")
                tok = {k: v.squeeze(0) for k, v in tok.items()}
                labels_ids = tok["input_ids"].clone()
                labels_ids[:len(self.tokenizer(prefix).input_ids)] = -100   # loss only on the label word
                tok["labels"] = labels_ids
                tok["label_str"] = word
                tok["log_bias"] = row["log_bias"]        # ADDITION: bucket's log-probs for the 3 labels
                return tok
        XNLIDataset = WordLabelXNLI
    train_ds = XNLIDataset(split="train", lang="en", tokenizer=tokenizer, subset=TRAIN_SUBSET)
    dev_ds = XNLIDataset(split="dev", lang="en", tokenizer=tokenizer, subset=EVAL_SUBSET)
    test_ds = XNLIDataset(split="test", lang="en", tokenizer=tokenizer, subset=EVAL_SUBSET)

    # ADDITION: detokenize the train_ds data so it gets rid of spaces and stuff
    train_ds.data["premise"] = train_ds.data["premise"].map(detokenize)
    train_ds.data["hypo"] = train_ds.data["hypo"].map(detokenize)

    # ADDITION: PoE log-bias, one per training example
    train_ds.data["log_bias"] = poe_log_bias(train_ds.data)

    # ADDITION: batch the log-bias too (the notebook's collate_fn drops unknown keys)
    def collate_with_weights(batch):
        out = XNLIDataset.collate_fn(batch)
        out["log_bias"] = torch.tensor([b["log_bias"] for b in batch])   # [B, 3]
        return out

    size_params = nb["model_size_to_params"](MODEL_SIZE)   # d / l / num_heads, from utils.py
    print(f"Model: {MODEL_SIZE} {size_params} | checkpoints: {CKPT} | best model: {SAVE_DIR}/", flush=True)
    model = GPT2Model.from_pretrained(MODEL_SIZE, **size_params).to(DEVICE)

    # ADDITION: removes parameters like the small 1D vectors (primarily biases and layernorm gamma and beta) from weight decay
    decay    = [p for p in model.parameters() if p.ndim >= 2]   # matrices
    no_decay = [p for p in model.parameters() if p.ndim < 2]    # biases + LayerNorm γ, β
    groups = [{"params": decay,    "weight_decay": WEIGHT_DECAY},
              {"params": no_decay, "weight_decay": 0.0}]
    optimizer = AdamW(groups, lr=LR, weight_decay=WEIGHT_DECAY, correct_bias=CORRECT_BIAS)

    
    if GRAD_CKPT:
        from torch.utils.checkpoint import checkpoint
        for layer in model.gpt_layers:
            def ckpt_forward(hidden_states, attention_mask, _f=layer.forward):
                if torch.is_grad_enabled():
                    return checkpoint(_f, hidden_states, attention_mask, use_reentrant=False)
                return _f(hidden_states, attention_mask)
            layer.forward = ckpt_forward

    # Fixed shuffle order per epoch, so a resumed run continues exactly where it stopped.
    def epoch_order(epoch):
        gen = torch.Generator().manual_seed(SEED + epoch)
        return torch.randperm(len(train_ds), generator=gen).tolist()

    start_epoch, start_step, total_loss, total_steps, best_dev = 0, 0, 0.0, 0, 0.0
    if os.path.exists(CKPT):
        # Load on CPU first: loading straight to the GPU briefly holds a second full copy
        # of the model + optimizer state there, which can run the GPU out of memory.
        ck = torch.load(CKPT, map_location="cpu")
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        start_epoch, start_step = ck["epoch"], ck["step"]
        total_loss, total_steps, best_dev = ck["total_loss"], ck["total_steps"], ck["best_dev"]
        ck_bs = ck.get("batch_size", 4)
        if ck_bs != BATCH_SIZE:
            sys.exit(f"Checkpoint {CKPT} was made with BATCH_SIZE={ck_bs}, but this run uses "
                     f"BATCH_SIZE={BATCH_SIZE}. Resume with BATCH_SIZE={ck_bs}, or move {os.path.dirname(CKPT)}/ "
                     f"away to start fresh.")
        del ck
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Resumed from {CKPT}: epoch {start_epoch+1}, step {start_step}", flush=True)

    def save_ckpt(epoch, step):
        os.makedirs(os.path.dirname(CKPT), exist_ok=True)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "step": step, "total_loss": total_loss,
                    "total_steps": total_steps, "best_dev": best_dev,
                    "batch_size": BATCH_SIZE}, CKPT + ".tmp")
        os.replace(CKPT + ".tmp", CKPT)   # atomic: never leaves a half-written checkpoint

    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    os.makedirs(SAVE_DIR, exist_ok=True)
    use_amp = AMP == "bf16" and DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Batch size {BATCH_SIZE} | lr {LR} | epochs {EPOCHS} | bf16 {'on' if use_amp else 'off'} "
          f"| data workers {WORKERS} | grad checkpointing {'on' if GRAD_CKPT else 'off'}", flush=True)
    print(f"Label format: {LABELS} | PoE on | label smoothing {LABEL_SMOOTH}", flush=True)
    print(f"LR schedule {SCHEDULE}" + (f" (warmup {WARMUP:.0%}, linear decay to 0)" if SCHEDULE == "linear" else "")
          + f" | dev evals per epoch {EVALS_PER_EPOCH}", flush=True)

    steps_per_epoch = (len(train_ds) + BATCH_SIZE - 1) // BATCH_SIZE
    total_train_steps = steps_per_epoch * EPOCHS
    warmup_steps = max(1, int(WARMUP * total_train_steps))

    def lr_at(global_step):
        """Learning rate for a given optimizer step (stateless, so resuming needs no extra state)."""
        if SCHEDULE != "linear":
            return LR
        if global_step < warmup_steps:
            return LR * (global_step + 1) / warmup_steps
        return LR * max(0.0, (total_train_steps - global_step) / max(1, total_train_steps - warmup_steps))

    eval_points = sorted({round(steps_per_epoch * k / EVALS_PER_EPOCH) for k in range(1, EVALS_PER_EPOCH + 1)})

    word_first_ids = [tokenizer(LABEL_WORDS[k]).input_ids[0] for k in ["entailment", "contradictory", "neutral"]]
    assert len(set(word_first_ids)) == 3, "label words must start with different tokens"

    label_ids = torch.tensor(word_first_ids, device=DEVICE)   # ADDITION: [entailment, contradiction, neutral]

    @torch.no_grad()
    def evaluate_words(ds):
        """Accuracy when the answer is a label word: compare the three words' first-token scores."""
        model.eval()
        gold_ids = {"entailment": 0, "contradictory": 1, "neutral": 2}
        preds, golds = [], []
        for i in range(len(ds)):
            row = ds.data.iloc[i]
            enc = tokenizer(f"Premise: {row['premise']}\nHypothesis: {row['hypo']}\nLabel:", return_tensors="pt")
            h = model(input_ids=enc["input_ids"].to(DEVICE),
                      attention_mask=enc["attention_mask"].to(DEVICE))["last_hidden_state"][:, -1, :]
            logits = model.hidden_state_to_token(h)[0]
            preds.append(int(torch.argmax(logits[word_first_ids]))); golds.append(gold_ids[row["label"]])
        acc = sum(p == g for p, g in zip(preds, golds)) / len(golds)
        print(f"Evaluation accuracy: {acc*100:.2f}%", flush=True)
        return acc, [str(p) for p in preds], [str(g) for g in golds]

    def evaluate(ds):
        if LABELS == "words":
            return evaluate_words(ds)
        loader = DataLoader(ds, shuffle=False, collate_fn=XNLIDataset.collate_fn)
        return nb["evaluate_gpt2_xnli"](model, tokenizer, loader, max_gen_length=1, device=DEVICE)

    def evaluate_dev(epoch, done):
        """Score dev; if it is the best so far, save it as the best model. Returns the accuracy."""
        nonlocal best_dev
        acc, _, _ = evaluate(dev_ds)
        where = "end of epoch" if done == steps_per_epoch else f"step {done}/{steps_per_epoch}"
        print(f"[dev] epoch {epoch+1} {where}: {acc*100:.2f}% (best so far {max(best_dev, acc)*100:.2f}%)", flush=True)
        if acc > best_dev:
            best_dev = acc
            torch.save(model.state_dict(), f"{SAVE_DIR}/model.pt")
            print(f"New best model saved to {SAVE_DIR}/model.pt (dev acc {acc*100:.2f}%)", flush=True)
        model.train()
        return acc

    for epoch in range(start_epoch, EPOCHS):
        order = epoch_order(epoch)
        n_steps = (len(order) + BATCH_SIZE - 1) // BATCH_SIZE
        first = start_step if epoch == start_epoch else 0
        model.train()
        t0 = time.time()
        # Same fixed order as before; the loader just tokenizes upcoming batches in parallel.
        remaining = nb["torch"].utils.data.Subset(train_ds, order[first * BATCH_SIZE:])
        loader = DataLoader(remaining, batch_size=BATCH_SIZE, shuffle=False, num_workers=WORKERS,
                            collate_fn=collate_with_weights, pin_memory=DEVICE.type == "cuda")
        for step, batch in enumerate(loader, start=first):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            for group in optimizer.param_groups:
                group["lr"] = lr_at(epoch * steps_per_epoch + step)
            optimizer.zero_grad()
            shift_labels = labels[:, 1:]
            keep = shift_labels != -100          # only the label-token positions count in the loss

            # ADDITION
            log_bias = batch["log_bias"].to(DEVICE)                                # [B, 3]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                hidden = model(input_ids=input_ids, attention_mask=attention_mask)["last_hidden_state"]
                # ADDITION: 3-way loss, scored only at the position that predicts the label word
                rows = torch.arange(keep.size(0), device=DEVICE)                  # 0, 1, ..., B-1
                label_pos = keep.float().argmax(dim=1)                            # where each example's answer starts
                h = hidden[:, :-1, :][rows, label_pos]                            # [B, d]
                logits = h @ model.word_embedding.weight[label_ids].t()           # [B, 3]
            target = (shift_labels[rows, label_pos].unsqueeze(1) == label_ids.unsqueeze(0)).float().argmax(dim=1)
            
            loss = torch.nn.functional.cross_entropy(logits.float() + log_bias, target, label_smoothing=LABEL_SMOOTH)  # ADDITION: PoE + smoothing
            
            loss.backward()
            optimizer.step()

            total_loss += loss.item(); total_steps += 1
            done = step + 1
            if done % 100 == 0 or done == n_steps:
                rate = (done - first) / (time.time() - t0)
                eta_h = (n_steps - done) / max(rate, 1e-9) / 3600
                print(f"epoch {epoch+1}/{EPOCHS} step {done}/{n_steps} | avg loss {total_loss/total_steps:.4f}"
                      f" | lr {optimizer.param_groups[0]['lr']:.2e} | {rate:.2f} it/s | ETA {eta_h:.2f} h", flush=True)
            if done in eval_points and done != n_steps:      # mid-epoch dev check
                evaluate_dev(epoch, done)
                save_ckpt(epoch, done)
            elif done % SAVE_EVERY == 0:
                save_ckpt(epoch, done)

        save_ckpt(epoch + 1, 0)
        print(f"Epoch {epoch+1} finished | avg loss {total_loss/total_steps:.4f}", flush=True)
        print(f"Evaluation on dev after epoch {epoch+1}:", flush=True)
        evaluate_dev(epoch, n_steps)
        save_ckpt(epoch + 1, 0)

    # Final test evaluation with the best model (same as the notebook's sanity-check cell).
    model.load_state_dict(torch.load(f"{SAVE_DIR}/model.pt", map_location=DEVICE))
    acc, preds, labels = evaluate(test_ds)
    nb["pd"].DataFrame({"pred": preds, "label": labels}).to_csv(f"test_predictions_en{SUFFIX}.csv", index=False)
    print(f"TEST accuracy (en): {acc*100:.2f}%  -> predictions in test_predictions_en{SUFFIX}.csv", flush=True)


if __name__ == "__main__":
    main()