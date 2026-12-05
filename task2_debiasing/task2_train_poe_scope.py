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
import json, os, sys, time, random, re

NOTEBOOK = "default_final_project.ipynb"
# Code cells from the notebook to load: imports, model classes, AdamW,
# generate_gpt2, XNLIDataset + evaluation helpers.
CELLS = [0, 5, 6, 7, 8, 11, 20, 25]

# --- Hyperparameters (same as the notebook's Task 2 cell) ---
EPOCHS = int(os.environ.get("EPOCHS", 2))   # 2 epochs gave our best gpt2 result
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 4))
LR = float(os.environ.get("LR", 5e-5))
# Speed settings. AMP=bf16 runs the forward/backward in bfloat16 on the GPU's tensor cores
# (weights and optimizer stay fp32). WORKERS prepares batches in background processes.
AMP = os.environ.get("AMP", "bf16")            # "bf16" or "off"
# AMP_CACHE=0: don't keep a bf16 copy of every weight during the forward pass (saves ~2 bytes per
# parameter of GPU memory, e.g. ~3 GB for gpt2-xl, at a small speed cost).
AMP_CACHE = os.environ.get("AMP_CACHE", "1") == "1"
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
# Partial fine-tuning (needed for gpt2-xl, whose full fine-tune does not fit in 24 GB):
# FREEZE_LAYERS=N keeps the token/position embeddings and the bottom N transformer layers fixed,
# and only trains the layers above them (plus the final LayerNorm).
FREEZE_LAYERS = int(os.environ.get("FREEZE_LAYERS", 0))
# DEBIAS=poe: product-of-experts debiasing (Clark et al. 2019; He et al. 2019). A tiny "bias model"
# (logistic regression on shallow word-overlap / negation / length features) is fitted on the training
# set; during training the main model's 3-way label scores are combined with the bias model's log-probs,
# so examples the shortcut already gets right teach the main model little. Prediction uses the main
# model only. Requires LABELS=words. BIAS_SCALE scales the bias log-probs (1.0 = standard PoE).
DEBIAS = os.environ.get("DEBIAS", "none")
BIAS_SCALE = float(os.environ.get("BIAS_SCALE", 1.0))
# SCOPE_WEIGHT: training examples where the premise and hypothesis differ in a scope word get this much
# extra weight in the loss (weights are rescaled to mean 1). Scope words = verbs that do NOT commit
# (believes, hopes), verbs that DO commit (knows, discovered), conditionals/modals (if, might), quantifiers
# (every, some, none) and negation. Seeing both kinds more often should teach the model to tell them apart.
# 1.0 = off. Only used with DEBIAS=poe.
SCOPE_WEIGHT = float(os.environ.get("SCOPE_WEIGHT", 3.0))
# Training fixes from our medium runs (1 = on):
# DETOK: MultiNLI training text is pre-split ("do n't", "work ."); dev/test/Kaggle text is not. Re-join it.
# NO_DECAY: no weight decay on 1-D parameters (biases, LayerNorm gamma/beta).
# LABEL_SMOOTH: train toward ~93% confidence on the gold label instead of 100% (only with DEBIAS=poe).
DETOK = os.environ.get("DETOK", "1") == "1"
NO_DECAY = os.environ.get("NO_DECAY", "1") == "1"
LABEL_SMOOTH = float(os.environ.get("LABEL_SMOOTH", 0.1))
# PROBE=1: run ONE training step on the longest training examples (worst case for memory), print
# the peak GPU memory, and exit without saving anything. Used by run_xl.sh to pick safe settings.
PROBE = os.environ.get("PROBE", "0") == "1"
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


NEGATIONS = {"not", "no", "never", "nobody", "nothing", "none", "nowhere", "neither", "nor", "cannot"}
# Words that limit what the premise commits to: belief/saying verbs, conditionals, modals, quantifiers.
SCOPE_WORDS = {
    "believe", "believes", "believed", "think", "thinks", "thought", "say", "says", "said",
    "claim", "claims", "claimed", "hope", "hopes", "hoped", "doubt", "doubts", "doubted",
    "suspect", "suspects", "suspected", "assume", "assumes", "assumed", "suppose", "supposed",
    "expect", "expects", "expected", "wish", "wishes", "wished", "want", "wants", "wanted",
    "plan", "plans", "planned", "if", "unless", "whether", "might",
    "possibly", "probably", "perhaps", "maybe", "likely",
    # verbs that DO commit to the clause (factives): "X knows that P" -> P is true
    "know", "knows", "knew", "realize", "realizes", "realized", "realise", "realises", "realised",
    "discover", "discovers", "discovered", "notice", "notices", "noticed", "remember", "remembers",
    "remembered", "regret", "regrets", "regretted", "prove", "proves", "proved", "learned", "learnt",
    # quantifiers and strong negation (very common words like "not", "no", "any", "would" are left out,
    # otherwise most pairs get flagged and the emphasis disappears)
    "every", "all", "some", "only", "most", "few", "none", "nobody", "nothing", "never", "neither", "nor",
}


def shallow_features(premise, hypo):
    """Features a word-overlap shortcut would use. No meaning, just surface clues."""
    import re, math
    P = re.findall(r"[a-z0-9']+", premise.lower()); H = re.findall(r"[a-z0-9']+", hypo.lower())
    sp, sh = set(P), set(H)
    neg = lambda ws: any(w in NEGATIONS or w.endswith("n't") for w in ws)
    hp, nh, npre = len(H), neg(H), neg(P)
    sub = 1.0 if hp and any(P[i:i + hp] == H for i in range(len(P) - hp + 1)) else 0.0
    return [
        len(sh & sp) / max(1, len(sh)),          # share of hypothesis words found in premise
        1.0 if sh and sh <= sp else 0.0,         # all hypothesis words in premise
        sub,                                     # hypothesis is a contiguous chunk of the premise
        1.0 if nh else 0.0, 1.0 if npre else 0.0, 1.0 if nh and not npre else 0.0,
        math.log1p(len(H)), math.log1p(len(P)), len(H) / max(1, len(P)),
        len(sh & sp) / max(1, len(sp)),          # share of premise words found in hypothesis
        math.log1p(len(sh - sp)),                # NEW: how many hypothesis words are not in the premise
        1.0 if len(sh - sp) == 1 else 0.0,       # NEW: exactly one new word ("red dress" -> "red skirt")
    ]


DETOK_RULES = [
    (re.compile(r" n't\b"), "n't"),                  # "do n't"  -> "don't"
    (re.compile(r" '(s|re|ve|ll|d|m)\b"), r"'\1"),    # "it 's"   -> "it's"
    (re.compile(r" ([.,!?;:%])"), r"\1"),            # "work ."  -> "work."
    (re.compile(r"\( "), "("),                       # "( a"     -> "(a"
    (re.compile(r" \)"), ")"),                       # "a )"     -> "a)"
]


def detokenize(text):
    for pattern, replacement in DETOK_RULES:
        text = pattern.sub(replacement, text)
    return text


def scope_weights(df, w_scope):
    """Weight > 1 for pairs whose premise has a scope word that the hypothesis drops; mean rescaled to 1."""
    import re
    flags = []
    for p, h in zip(df["premise"], df["hypo"]):
        P = set(re.findall(r"[a-z0-9']+", p.lower())); H = set(re.findall(r"[a-z0-9']+", h.lower()))
        flags.append((P & SCOPE_WORDS) != (H & SCOPE_WORDS))   # a scope word in one sentence but not the other
    w = [w_scope if f else 1.0 for f in flags]
    mean = sum(w) / len(w)
    w = [x / mean for x in w]
    flagged = df.assign(flag=flags)[flags]
    print(f"Scope weighting: {len(flagged)} of {len(df)} examples flagged ({len(flagged)/len(df)*100:.1f}%), "
          f"weight {w_scope} before rescaling | flagged labels: "
          f"{flagged['label'].value_counts().to_dict()}", flush=True)
    return w


def fit_bias_model(df, torch):
    """Fit a multinomial logistic regression on shallow features; return its log-probs per example."""
    import time
    t0 = time.time()
    X = torch.tensor([shallow_features(p, h) for p, h in zip(df["premise"], df["hypo"])], dtype=torch.float32)
    y = torch.tensor(df["label"].map({"entailment": 0, "contradictory": 1, "neutral": 2}).values)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    W = torch.zeros(X.shape[1], 3, requires_grad=True); b = torch.zeros(3, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=200, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = torch.nn.functional.cross_entropy(X @ W + b, y) + 1e-4 * (W ** 2).sum(); l.backward(); return l
    opt.step(closure)
    with torch.no_grad():
        logp = torch.log_softmax(X @ W + b, dim=-1)
    acc = (logp.argmax(1) == y).float().mean().item()
    print(f"Bias model (12 shallow features): train accuracy {acc*100:.1f}% "
          f"(chance 33%) | fitted on {len(y)} examples in {time.time()-t0:.0f}s", flush=True)
    return logp, y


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
                return tok
        XNLIDataset = WordLabelXNLI
    train_ds = XNLIDataset(split="train", lang="en", tokenizer=tokenizer, subset=TRAIN_SUBSET)
    if DETOK:   # before the bias model, so its features see the same text the model trains on
        train_ds.data["premise"] = train_ds.data["premise"].map(detokenize)
        train_ds.data["hypo"] = train_ds.data["hypo"].map(detokenize)
    if DEBIAS == "poe":
        assert LABELS == "words", "DEBIAS=poe needs LABELS=words"
        bias_logp, gold = fit_bias_model(train_ds.data, torch)
        weights = torch.tensor(scope_weights(train_ds.data, SCOPE_WEIGHT), dtype=torch.float32)
        class WithBias(type(train_ds)):
            """Training set only: each item also carries the bias log-probs, gold class and scope weight."""
            def __getitem__(self, idx):
                item = super().__getitem__(idx)
                item["bias_logp"] = self.bias_logp[idx]
                item["gold"] = int(self.gold[idx])
                item["weight"] = self.weights[idx]
                return item
        train_ds.__class__ = WithBias          # dev/test keep the plain class
        train_ds.bias_logp, train_ds.gold, train_ds.weights = bias_logp, gold, weights
    elif DEBIAS != "none":
        sys.exit(f"Unknown DEBIAS={DEBIAS} (use none or poe)")
    dev_ds = XNLIDataset(split="dev", lang="en", tokenizer=tokenizer, subset=EVAL_SUBSET)
    test_ds = XNLIDataset(split="test", lang="en", tokenizer=tokenizer, subset=EVAL_SUBSET)

    size_params = nb["model_size_to_params"](MODEL_SIZE)   # d / l / num_heads, from utils.py
    print(f"Model: {MODEL_SIZE} {size_params} | checkpoints: {CKPT} | best model: {SAVE_DIR}/", flush=True)
    model = GPT2Model.from_pretrained(MODEL_SIZE, **size_params).to(DEVICE)
    if FREEZE_LAYERS > 0:
        model.word_embedding.weight.requires_grad_(False)     # also the (tied) output projection
        model.pos_embedding.weight.requires_grad_(False)
        for layer in model.gpt_layers[:FREEZE_LAYERS]:
            for p in layer.parameters():
                p.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_all = sum(p.numel() for p in model.parameters()); n_tr = sum(p.numel() for p in trainable)
    print(f"Trainable parameters: {n_tr/1e6:.0f}M of {n_all/1e6:.0f}M"
          + (f" (embeddings + bottom {FREEZE_LAYERS} layers frozen)" if FREEZE_LAYERS else ""), flush=True)
    if NO_DECAY:
        groups = [{"params": [p for p in trainable if p.ndim >= 2], "weight_decay": WEIGHT_DECAY},
                  {"params": [p for p in trainable if p.ndim < 2], "weight_decay": 0.0}]
        optimizer = AdamW(groups, lr=LR, weight_decay=WEIGHT_DECAY, correct_bias=CORRECT_BIAS)
    else:
        optimizer = AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY, correct_bias=CORRECT_BIAS)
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
        if ck.get("freeze_layers", 0) != FREEZE_LAYERS:
            sys.exit(f"Checkpoint {CKPT} was made with FREEZE_LAYERS={ck.get('freeze_layers', 0)}, "
                     f"but this run uses FREEZE_LAYERS={FREEZE_LAYERS}. Use the same setting to resume.")
        ck_bs = ck.get("batch_size", 4)
        if ck_bs != BATCH_SIZE:
            sys.exit(f"Checkpoint {CKPT} was made with BATCH_SIZE={ck_bs}, but this run uses "
                     f"BATCH_SIZE={BATCH_SIZE}. Resume with BATCH_SIZE={ck_bs}, or move {os.path.dirname(CKPT)}/ "
                     f"away to start fresh.")
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        start_epoch, start_step = ck["epoch"], ck["step"]
        total_loss, total_steps, best_dev = ck["total_loss"], ck["total_steps"], ck["best_dev"]
        del ck
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Resumed from {CKPT}: epoch {start_epoch+1}, step {start_step}", flush=True)

    def save_ckpt(epoch, step):
        os.makedirs(os.path.dirname(CKPT), exist_ok=True)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "step": step, "total_loss": total_loss,
                    "total_steps": total_steps, "best_dev": best_dev,
                    "batch_size": BATCH_SIZE, "freeze_layers": FREEZE_LAYERS}, CKPT + ".tmp")
        os.replace(CKPT + ".tmp", CKPT)   # atomic: never leaves a half-written checkpoint

    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    os.makedirs(SAVE_DIR, exist_ok=True)
    use_amp = AMP == "bf16" and DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()

    if PROBE:
        # Pick the BATCH_SIZE longest training examples (by characters, then by tokens).
        lens = (train_ds.data["premise"].str.len() + train_ds.data["hypo"].str.len()).values
        cand = sorted(range(len(lens)), key=lambda i: -lens[i])[:max(64, 4 * BATCH_SIZE)]
        items = sorted((train_ds[i] for i in cand), key=lambda x: -len(x["input_ids"]))[:BATCH_SIZE]
        batch = XNLIDataset.collate_fn(items)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        model.train()
        ids, am, lab = (batch[k].to(DEVICE) for k in ("input_ids", "attention_mask", "labels"))
        sl = lab[:, 1:]; keep = sl != -100
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp, cache_enabled=AMP_CACHE):
            h = model(input_ids=ids, attention_mask=am)["last_hidden_state"]
            logits = model.hidden_state_to_token(h[:, :-1, :][keep])
        loss = criterion(logits.float(), sl[keep]); loss.backward(); optimizer.step(); optimizer.zero_grad()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_reserved() / 1e9
            free, total = torch.cuda.mem_get_info()
            print(f"PROBE_RESULT peak_gb={peak:.2f} total_gb={total/1e9:.2f} "
                  f"longest_seq={ids.shape[1]} batch={BATCH_SIZE} freeze={FREEZE_LAYERS} loss={loss.item():.3f}", flush=True)
        else:
            print(f"PROBE_RESULT peak_gb=0 total_gb=0 longest_seq={ids.shape[1]} batch={BATCH_SIZE} "
                  f"freeze={FREEZE_LAYERS} loss={loss.item():.3f}", flush=True)
        return
    print(f"Batch size {BATCH_SIZE} | lr {LR} | epochs {EPOCHS} | bf16 {'on' if use_amp else 'off'} "
          f"| data workers {WORKERS} | grad checkpointing {'on' if GRAD_CKPT else 'off'}"
          f" | bf16 weight cache {'on' if AMP_CACHE else 'off'}", flush=True)
    print(f"Label format: {LABELS} | debiasing: {DEBIAS}"
          + (f" (bias scale {BIAS_SCALE}, scope weight {SCOPE_WEIGHT}, label smoothing {LABEL_SMOOTH})"
             if DEBIAS == "poe" else "")
          + f" | detok {'on' if DETOK else 'off'} | no decay on norms/biases {'on' if NO_DECAY else 'off'}", flush=True)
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

    def collate_with_bias(batch):
        out = XNLIDataset.collate_fn(batch)
        if "bias_logp" in batch[0]:
            out["bias_logp"] = torch.stack([b["bias_logp"] for b in batch])
            out["gold"] = torch.tensor([b["gold"] for b in batch])
            out["weight"] = torch.stack([b["weight"] for b in batch])
        return out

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
                            collate_fn=collate_with_bias, pin_memory=DEVICE.type == "cuda")
        for step, batch in enumerate(loader, start=first):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            for group in optimizer.param_groups:
                group["lr"] = lr_at(epoch * steps_per_epoch + step)
            optimizer.zero_grad()
            shift_labels = labels[:, 1:]
            keep = shift_labels != -100          # only the label-token positions count in the loss
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp,
                                cache_enabled=AMP_CACHE):
                hidden = model(input_ids=input_ids, attention_mask=attention_mask)["last_hidden_state"]
                # Same loss as TODO-9 in the notebook (shift by one, ignore label=-100), but the
                # vocabulary projection is applied only at the kept positions instead of every
                # position: identical loss value, a fraction of the GPU memory.
                if DEBIAS == "poe":
                    # 3-way scores at the position that predicts the FIRST token of the label word
                    first_pos = keep.float().argmax(dim=1)                             # [B]
                    h_first = hidden[:, :-1, :][torch.arange(hidden.shape[0], device=DEVICE), first_pos]
                    logits = model.hidden_state_to_token(h_first)[:, word_first_ids]   # [B, 3]
                else:
                    logits = model.hidden_state_to_token(hidden[:, :-1, :][keep])   # [n_kept, vocab]
            if DEBIAS == "poe":
                main_logp = torch.log_softmax(logits.float(), dim=-1)
                combined = main_logp + BIAS_SCALE * batch["bias_logp"].to(DEVICE)
                per_example = nn.functional.cross_entropy(combined, batch["gold"].to(DEVICE),
                                                          reduction="none",             # renormalises
                                                          label_smoothing=LABEL_SMOOTH)
                loss = (per_example * batch["weight"].to(DEVICE)).mean()            # NEW: scope weighting
            else:
                loss = criterion(logits.float(), shift_labels[keep])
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