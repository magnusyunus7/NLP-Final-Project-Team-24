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
    tail -f train_log.txt          # watch progress (Ctrl+C only stops tail)
Re-run the same command to resume after an interruption.
"""
import json, os, sys, time, random

NOTEBOOK = "default_final_project.ipynb"
# Code cells from the notebook to load: imports, model classes, AdamW,
# generate_gpt2, XNLIDataset + evaluation helpers.
CELLS = [0, 5, 6, 7, 8, 11, 20, 25]

# --- Hyperparameters (same as the notebook's Task 2 cell) ---
EPOCHS = 1
BATCH_SIZE = 4
LR = 5e-5
WEIGHT_DECAY = 0.01
CORRECT_BIAS = True
TRAIN_SUBSET = float(os.environ.get("TRAIN_SUBSET", 1))  # e.g. TRAIN_SUBSET=0.001 for a quick test
EVAL_SUBSET = float(os.environ.get("EVAL_SUBSET", 1))
SAVE_EVERY = 2000          # steps between checkpoints
SEED = 11
CKPT = "checkpoint/last.pt"
SAVE_DIR = "best_model"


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

    train_ds = XNLIDataset(split="train", lang="en", tokenizer=tokenizer, subset=TRAIN_SUBSET)
    dev_ds = XNLIDataset(split="dev", lang="en", tokenizer=tokenizer, subset=EVAL_SUBSET)
    test_ds = XNLIDataset(split="test", lang="en", tokenizer=tokenizer, subset=EVAL_SUBSET)

    model = GPT2Model.from_pretrained("gpt2").to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, correct_bias=CORRECT_BIAS)

    # Fixed shuffle order per epoch, so a resumed run continues exactly where it stopped.
    def epoch_order(epoch):
        gen = torch.Generator().manual_seed(SEED + epoch)
        return torch.randperm(len(train_ds), generator=gen).tolist()

    start_epoch, start_step, total_loss, total_steps, best_dev = 0, 0, 0.0, 0, 0.0
    if os.path.exists(CKPT):
        ck = torch.load(CKPT, map_location=DEVICE)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        start_epoch, start_step = ck["epoch"], ck["step"]
        total_loss, total_steps, best_dev = ck["total_loss"], ck["total_steps"], ck["best_dev"]
        print(f"Resumed from {CKPT}: epoch {start_epoch+1}, step {start_step}", flush=True)

    def save_ckpt(epoch, step):
        os.makedirs(os.path.dirname(CKPT), exist_ok=True)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "step": step, "total_loss": total_loss,
                    "total_steps": total_steps, "best_dev": best_dev}, CKPT + ".tmp")
        os.replace(CKPT + ".tmp", CKPT)   # atomic: never leaves a half-written checkpoint

    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    os.makedirs(SAVE_DIR, exist_ok=True)

    for epoch in range(start_epoch, EPOCHS):
        order = epoch_order(epoch)
        n_steps = (len(order) + BATCH_SIZE - 1) // BATCH_SIZE
        first = start_step if epoch == start_epoch else 0
        model.train()
        t0 = time.time()
        for step in range(first, n_steps):
            idx = order[step * BATCH_SIZE:(step + 1) * BATCH_SIZE]
            batch = XNLIDataset.collate_fn([train_ds[i] for i in idx])
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            optimizer.zero_grad()
            hidden = model(input_ids=input_ids, attention_mask=attention_mask)["last_hidden_state"]
            logits = model.hidden_state_to_token(hidden)
            # Same loss as TODO-9 in the notebook.
            loss = criterion(logits[:, :-1, :].transpose(1, 2), labels[:, 1:])
            loss.backward()
            optimizer.step()

            total_loss += loss.item(); total_steps += 1
            done = step + 1
            if done % 100 == 0 or done == n_steps:
                rate = (done - first) / (time.time() - t0)
                eta_h = (n_steps - done) / max(rate, 1e-9) / 3600
                print(f"epoch {epoch+1}/{EPOCHS} step {done}/{n_steps} | avg loss {total_loss/total_steps:.4f}"
                      f" | {rate:.2f} it/s | ETA {eta_h:.2f} h", flush=True)
            if done % SAVE_EVERY == 0:
                save_ckpt(epoch, done)

        save_ckpt(epoch + 1, 0)
        print(f"Epoch {epoch+1} finished | avg loss {total_loss/total_steps:.4f}", flush=True)

        dev_loader = DataLoader(dev_ds, shuffle=False, collate_fn=XNLIDataset.collate_fn)
        acc, _, _ = nb["evaluate_gpt2_xnli"](model, tokenizer, dev_loader, max_gen_length=1, device=DEVICE)
        if acc > best_dev:
            best_dev = acc
            torch.save(model.state_dict(), f"{SAVE_DIR}/model.pt")
            save_ckpt(epoch + 1, 0)
            print(f"New best model saved to {SAVE_DIR}/model.pt (dev acc {acc*100:.2f}%)", flush=True)

    # Final test evaluation with the best model (same as the notebook's sanity-check cell).
    model.load_state_dict(torch.load(f"{SAVE_DIR}/model.pt", map_location=DEVICE))
    test_loader = DataLoader(test_ds, shuffle=False, collate_fn=XNLIDataset.collate_fn)
    acc, preds, labels = nb["evaluate_gpt2_xnli"](model, tokenizer, test_loader, max_gen_length=1, device=DEVICE)
    nb["pd"].DataFrame({"pred": preds, "label": labels}).to_csv("test_predictions_en.csv", index=False)
    print(f"TEST accuracy (en): {acc*100:.2f}%  -> predictions in test_predictions_en.csv", flush=True)


if __name__ == "__main__":
    main()
