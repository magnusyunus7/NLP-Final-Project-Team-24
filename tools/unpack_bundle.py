"""
Run on the CLUSTER, in the project folder, after uploading the pieces from
upload_bundle/ (manifest.json + all *.partNNN files) next to this script.

    python unpack_bundle.py

Reassembles XNLI-1.0/, XNLI-MT-1.0/multinli/ and gpt2/, checks every file's
checksum, and tells you exactly which pieces are missing if an upload failed.
Safe to re-run after uploading missing pieces.
"""
import gzip, hashlib, io, json, os, sys


def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


def main():
    if not os.path.exists("manifest.json"):
        sys.exit("manifest.json not found here: upload it from upload_bundle/ first.")
    manifest = json.load(open("manifest.json"))

    missing = [p for e in manifest for p in e["parts"] if not os.path.exists(p)]
    if missing:
        print("These pieces are missing (upload them, then run this again):")
        for p in missing:
            print("  ", p)
        sys.exit(1)

    ok = True
    for e in manifest:
        data = b"".join(open(p, "rb").read() for p in e["parts"])
        if e["gzip"]:
            try:
                data = gzip.decompress(data)
            except (OSError, EOFError):
                print(f"FAILED  {e['dest']}: a piece is corrupted, re-upload {e['parts']}")
                ok = False; continue
        if md5_bytes(data) != e["md5"]:
            print(f"FAILED  {e['dest']}: checksum mismatch, re-upload {e['parts']}")
            ok = False; continue
        os.makedirs(os.path.dirname(e["dest"]) or ".", exist_ok=True)
        with open(e["dest"], "wb") as f:
            f.write(data)
        print(f"OK      {e['dest']} ({len(data)/1e6:.1f} MB)")

    if not ok:
        sys.exit(1)
    for e in manifest:
        for p in e["parts"]:
            os.remove(p)
    os.remove("manifest.json")
    print("\nAll files restored and verified; pieces cleaned up. Ready to train.")


if __name__ == "__main__":
    main()
