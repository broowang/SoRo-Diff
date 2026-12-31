import csv
import json
import sys
from pathlib import Path

import numpy as np

from .baseline import OUT, solve

root = Path("../TorchfeaResults/AI_Bend_T20260418_121703/log")


def read(k):
    path = root / "inp&data" / f"bend_{k}.inp"
    groups = {}
    for line in path.read_text().splitlines():
        if line.startswith("*"):
            section = line.upper().strip()
            groups[section] = []
        elif line.strip():
            groups[section].append(line)

    def values(prefix):
        lines = next(v for key, v in groups.items() if key.startswith(prefix))
        return np.fromstring(",".join(s.rstrip(", ") for s in lines), sep=",")

    X = values("*NODE").reshape(-1, 4)
    T = values("*ELEMENT,").reshape(-1, 5).astype(int)
    assert np.all(X[:, 0] == np.arange(1, len(X) + 1)) and np.all(
        T[:, 0] == np.arange(1, len(T) + 1)
    )
    T = T[:, 1:] - 1
    tri = []
    for i, face in enumerate([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], 1):
        e = values("*ELSET, ELSET=_SURFACE_1_ALL_S" + str(i)).astype(int) - 1
        tri.append(T[e][:, face])
    ref = np.load(path.with_suffix(".npz"))["GC"].flatten()[-6:]
    r = list(csv.DictReader((root / "history_record.csv").open()))[k - 1]
    print(k, len(X), len(T), ref, r["num_nodes"], r["num_elements"], flush=True)
    assert (len(X), len(T)) == (int(r["num_nodes"]), int(r["num_elements"]))
    np.testing.assert_allclose(ref, [float(r[f"U0-{j}"]) for j in range(6)], rtol=6e-5)
    return dict(X=X[:, 1:].copy(), tet=T, pressure=np.vstack(tri)), ref


if __name__ == "__main__":
    k = int(sys.argv[1])
    d, r = read(k)
    for mat in ["NeoHookean", "NeoHookeanLnJ"]:
        info, _, _ = solve(d, r[:3], order=1, material=mat)
        info.update(material=mat, iteration=k, reference=r.tolist())
        (OUT / f"replay{k}_{mat}.json").write_text(json.dumps(info, indent=2))
        print(info, flush=True)
