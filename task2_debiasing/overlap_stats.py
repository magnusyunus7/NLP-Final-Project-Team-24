"""Word-overlap statistics for Report Section 2.3. Run from the repository root:
    python task2_debiasing/overlap_stats.py
A pair has high overlap if at least 80% of its hypothesis words also appear in the premise
and the hypothesis contains no negation word (the "high" group in task2_train_reweight.py)."""
import re
import pandas as pd

NEGATION = re.compile(r"\b(not|no|never|nobody|nothing|none|neither|nor|cannot)\b|n't")

def high_overlap(premise, hypo):
    p_words = set(re.findall(r"\w+", premise.lower()))
    h_words = re.findall(r"\w+", hypo.lower())
    share = sum(w in p_words for w in h_words) / max(1, len(h_words))
    return share >= 0.8 and not NEGATION.search(hypo.lower())

bibi = pd.read_csv("test.csv")
n = sum(high_overlap(p, h) for p, h in zip(bibi["premise"], bibi["hypothesis"]))
print(f"Build-it-Break-it: {100 * n / len(bibi):.1f}% of {len(bibi)} pairs have high overlap")

with open("XNLI-MT-1.0/multinli/multinli.train.en.tsv", encoding="utf-8") as f:
    lines = f.read().splitlines()
header = lines[0].split("\t")
mnli = pd.DataFrame([l.split("\t") for l in lines[1:] if len(l.split("\t")) == len(header)], columns=header)
high = mnli[[high_overlap(p, h) for p, h in zip(mnli["premise"], mnli["hypo"])]]
print(f"MultiNLI train: {100 * len(high) / len(mnli):.1f}% of {len(mnli)} pairs have high overlap")
print("Labels of the high-overlap MultiNLI pairs (%):")
print((high["label"].value_counts(normalize=True) * 100).round(1).to_string())