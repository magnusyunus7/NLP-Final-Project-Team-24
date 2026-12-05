"""
Replace the Task 2 section of a notebook with the final Task 2 section from another notebook,
keeping every other cell (Task 1, Task 3, outputs) exactly as it is in the target.

    python merge_task2.py task2_final.ipynb default_final_project.ipynb default_final_project_merged.ipynb

Task 2 section = from the markdown cell starting "# Task 2" up to (not including) the cell starting "# Task 3".
"""
import json, sys

src_path, target_path, out_path = sys.argv[1:4]
src, tgt = json.load(open(src_path, encoding="utf-8")), json.load(open(target_path, encoding="utf-8"))


def bounds(cells, name):
    text = ["".join(c["source"]) for c in cells]
    starts = [i for i, t in enumerate(text) if cells[i]["cell_type"] == "markdown" and t.startswith("# Task 2")]
    ends = [i for i, t in enumerate(text) if cells[i]["cell_type"] == "markdown" and t.startswith("# Task 3")]
    if len(starts) != 1:
        sys.exit(f"{name}: expected exactly one '# Task 2' heading, found {len(starts)}")
    end = next((e for e in ends if e > starts[0]), len(cells))
    return starts[0], end


s0, s1 = bounds(src["cells"], src_path)
t0, t1 = bounds(tgt["cells"], target_path)
tgt["cells"] = tgt["cells"][:t0] + src["cells"][s0:s1] + tgt["cells"][t1:]
json.dump(tgt, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"Task 2 section: {t1 - t0} cells in {target_path} replaced by {s1 - s0} cells from {src_path}")
print(f"Wrote {out_path} ({len(tgt['cells'])} cells). Everything outside Task 2 is unchanged.")
