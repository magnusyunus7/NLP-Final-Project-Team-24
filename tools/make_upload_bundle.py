"""
Run on your LAPTOP (in the project venv). Builds an `upload_bundle/` folder of small
pieces (<= 25 MB each) that upload to the cluster without disconnecting.

    python make_upload_bundle.py "C:\\path\\to\\folder\\containing\\XNLI-1.0 and XNLI-MT-1.0"
    python make_upload_bundle.py --model gpt2-medium          # weights only, no XNLI

It packs:
  - the 3 XNLI files Task 2 needs (gzip-compressed)
  - GPT-2 small weights + tokenizer (downloaded from HuggingFace on your laptop)
Then upload EVERYTHING inside upload_bundle/ to the project folder on the cluster
and run unpack_bundle.py there.
"""
import gzip, hashlib, json, os, shutil, sys

CHUNK = 25 * 1024 * 1024
OUT = "upload_bundle"
XNLI_FILES = [
    "XNLI-1.0/xnli.dev.tsv",
    "XNLI-1.0/xnli.test.tsv",
    "XNLI-MT-1.0/multinli/multinli.train.en.tsv",
]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def add(src, dest_rel, manifest, compress):
    """Copy src into the bundle as dest_rel (optionally gzipped), split into chunks."""
    tmp = os.path.join(OUT, "_tmp")
    if compress:
        with open(src, "rb") as fi, gzip.open(tmp, "wb", compresslevel=6) as fo:
            shutil.copyfileobj(fi, fo)
    else:
        shutil.copyfile(src, tmp)
    parts, i = [], 0
    base = dest_rel.replace("/", "__")
    with open(tmp, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            name = f"{base}.part{i:03d}"
            with open(os.path.join(OUT, name), "wb") as p:
                p.write(b)
            parts.append(name); i += 1
    os.remove(tmp)
    manifest.append({"dest": dest_rel, "parts": parts, "gzip": compress, "md5": md5(src)})
    print(f"  {dest_rel}: {os.path.getsize(src)/1e6:.1f} MB -> {len(parts)} piece(s)")


def main():
    import argparse
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("xnli_root", nargs="?", help="folder containing XNLI-1.0 and XNLI-MT-1.0 (omit to skip XNLI)")
    ap.add_argument("--model", default="gpt2", help="gpt2 or gpt2-medium")
    args = ap.parse_args()
    xnli_root, model_name = args.xnli_root, args.model
    shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
    manifest = []

    print("Packing XNLI files..." if xnli_root else "Skipping XNLI (no folder given).")
    for rel in (XNLI_FILES if xnli_root else []):
        src = os.path.join(xnli_root, *rel.split("/"))
        if not os.path.exists(src):
            sys.exit(f"Missing {src}. Point the script at the folder that contains XNLI-1.0 and XNLI-MT-1.0.")
        add(src, rel, manifest, compress=True)

    print(f"Saving {model_name} from HuggingFace (needs internet on this laptop)...")
    from transformers import GPT2Model, GPT2Tokenizer
    os.makedirs("_gpt2_tmp", exist_ok=True)
    GPT2Model.from_pretrained(model_name).save_pretrained("_gpt2_tmp")
    GPT2Tokenizer.from_pretrained(model_name).save_pretrained("_gpt2_tmp")
    for name in sorted(os.listdir("_gpt2_tmp")):
        add(os.path.join("_gpt2_tmp", name), f"{model_name}/{name}", manifest, compress=False)
    shutil.rmtree("_gpt2_tmp")

    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    n = len(os.listdir(OUT))
    total = sum(os.path.getsize(os.path.join(OUT, x)) for x in os.listdir(OUT)) / 1e6
    print(f"\nDone: {n} files, {total:.0f} MB total in {OUT}/")
    print("Upload ALL of them (plus unpack_bundle.py) into the project folder on the cluster,")
    print("then run:  python unpack_bundle.py")


if __name__ == "__main__":
    main()
