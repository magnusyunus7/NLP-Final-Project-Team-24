"""
Average the weights of several checkpoints of the SAME run into one model, then score it on
the XNLI dev set (and optionally test) with the same evaluation as task2_train.py.

The result is still a single GPT-2 model (one set of weights), just smoothed between nearby
points of training. Keep it only if its dev accuracy beats the best single checkpoint.

Usage (project folder on the cluster):
    python average_checkpoints.py --size gpt2-medium \
        --inputs best_model_medium_sched/model.pt checkpoint_medium_sched/last.pt \
        --out best_model_medium_avg/model.pt
    # then, only if dev improved:
    python average_checkpoints.py --size gpt2-medium --eval-only --test --inputs best_model_medium_avg/model.pt

Inputs can be best-model files (plain weights) or training checkpoints (last.pt); only the
model weights are used from either.
"""
import argparse, json, os

NOTEBOOK = "default_final_project.ipynb"
CELLS = [0, 5, 6, 7, 8, 20, 25]   # imports, model, generate_gpt2, XNLIDataset + evaluation


def load_notebook_code():
    nb = json.load(open(NOTEBOOK, encoding="utf-8"))
    g = {"__name__": "nb"}
    for i in CELLS:
        cell = nb["cells"][i]
        assert cell["cell_type"] == "code", f"cell {i} is not code: notebook layout changed?"
        exec(compile("".join(cell["source"]), f"<notebook cell {i}>", "exec"), g)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="gpt2-medium")
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", default=None, help="where to save the averaged weights")
    ap.add_argument("--eval-only", action="store_true", help="just score the (single) input")
    ap.add_argument("--test", action="store_true", help="also score the XNLI English test set")
    args = ap.parse_args()

    nb = load_notebook_code()
    torch, DEVICE = nb["torch"], nb["DEVICE"]

    def weights_of(path):
        sd = torch.load(path, map_location="cpu")
        return sd["model"] if isinstance(sd, dict) and "model" in sd and "optimizer" in sd else sd

    if args.eval_only:
        assert len(args.inputs) == 1, "--eval-only takes exactly one input"
        avg = weights_of(args.inputs[0])
    else:
        assert len(args.inputs) >= 2 and args.out, "give at least two --inputs and an --out path"
        sds = [weights_of(p) for p in args.inputs]
        keys = sds[0].keys()
        for p, sd in zip(args.inputs, sds):
            assert sd.keys() == keys, f"{p} has different parameters: not the same model size?"
        avg = {}
        for k in keys:
            t = sds[0][k]
            avg[k] = (sum(sd[k].float() for sd in sds) / len(sds)).to(t.dtype) if t.is_floating_point() else t
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        torch.save(avg, args.out)
        print(f"Averaged {len(sds)} checkpoints -> {args.out}", flush=True)
        del sds

    sp = nb["model_size_to_params"](args.size)
    config = nb["GPT2Config"](hidden_size=sp["d"], num_hidden_layers=sp["l"],
                              num_attention_heads=sp["num_heads"], intermediate_size=4 * sp["d"])
    model = nb["GPT2Model"](config)
    model.load_state_dict(avg)
    model = model.to(DEVICE).eval()
    del avg

    tokenizer = nb["GPT2Tokenizer"].from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    XNLIDataset, DataLoader = nb["XNLIDataset"], nb["DataLoader"]
    splits = ["dev"] + (["test"] if args.test else [])
    for split in splits:
        ds = XNLIDataset(split=split, lang="en", tokenizer=tokenizer)
        loader = DataLoader(ds, shuffle=False, collate_fn=XNLIDataset.collate_fn)
        acc, _, _ = nb["evaluate_gpt2_xnli"](model, tokenizer, loader, max_gen_length=1, device=DEVICE)
        print(f"{split.upper()} accuracy: {acc*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
