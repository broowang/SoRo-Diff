import csv
from pathlib import Path

import numpy as np

root = Path("../TorchfeaResults/AI_Bend_T20260418_121703/log")
out = Path("experiments/results")
out.mkdir(exist_ok=True)
a = np.load("data/controls_and_conditions.npz")
ref = {
    int(r["iteration"]): r for r in csv.DictReader((root / "history_record.csv").open())
}
rows = []
for k, r in ref.items():
    ids = np.ones(112, bool)
    for j, w in enumerate(["outer", "inner"]):
        p = np.load(root / f"geometry/Surface-{j}_iter-{k}.npz")["control_points"]
        ids &= (a[w].reshape(112, -1, 3) == p).all((1, 2))
    for i in np.flatnonzero(ids):
        u = np.array([float(r["U0-" + str(l)]) for l in range(3)])
        v = a["d_FE"][i]
        rows.append(
            [k, a["sample_ids"][i], *u, *v, np.linalg.norm(v - u) / np.linalg.norm(u)]
        )
with open(out / "pairs.csv", "w", newline="") as f:
    c = csv.writer(f)
    c.writerow("iteration id rx ry rz hx hy hz relative".split())
    c.writerows(rows)
print(len(rows), rows[0], rows[-1], np.percentile([r[-1] for r in rows], [0, 50, 100]))
