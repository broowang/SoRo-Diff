"""Independent full-pressure equilibrium using the released lab017 Abaqus mesh."""

import hashlib
import json
import sys

import numpy as np

from diffusion_core.physics.paths import LAB as root

from .ce import OUT, run, sample

m = root / "M/M"
j = root / "lab017/lab017"


def read():
    cp, target = sample()
    for i, w in enumerate(["outer", "inner"]):
        a = np.load(root / f"geometry/geometry/Surface-{i}_iter-18.npz")
        print(w, np.max(abs(cp[w].reshape(-1, 3) - a["control_points"])))
    sha = "9e36b18e5845b504546ce3366bd8f6c85fcb94409e8d4ab9dbb7a330157ae443"
    for folder in (m, j):
        data = (folder / "complete_job.inp").read_bytes()
        assert hashlib.sha256(data).hexdigest() == sha
    lines = data.decode().splitlines()

    def section(prefix):
        i = next(i for i, l in enumerate(lines) if l.startswith(prefix))
        return lines[
            i + 1 : next(
                k for k in range(i + 1, len(lines)) if lines[k].startswith("*")
            )
        ]

    a = dict(np.load(m / "mesh_arrays.npz"))
    X = a["points"]
    t = a["tet"]
    pts = np.loadtxt(section("*Node"), delimiter=",")
    elem = np.loadtxt(section("*Element,"), delimiter=",", dtype=int)
    assert np.array_equal(pts[:, 0], np.arange(1, len(X) + 1)) and np.array_equal(
        pts[:, 1:], X
    )
    assert np.array_equal(elem[:, 0], np.arange(1, len(t) + 1)) and np.array_equal(
        elem[:, 1:] - 1, t
    )
    for z, key in [(0, "BOTTOM"), (80, "HEAD")]:
        ids = (
            np.fromstring(
                ",".join(section("*Nset, nset=" + key)).replace(",", " "),
                sep=" ",
                dtype=int,
            )
            - 1
        )
        assert np.array_equal(np.sort(ids), np.flatnonzero(abs(X[:, 2] - z) < 1e-6))
    s = (
        np.loadtxt(
            [
                v.replace("S", "")
                for v in section("*Surface, type=ELEMENT, name=surface_1_All")
            ],
            delimiter=",",
            dtype=int,
        )
        - 1
    )
    tri = t[
        s[:, 0, None], np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])[s[:, 1]]
    ]
    cavity = np.vstack(
        [a[k][:, :3] for k in ["inner_wall", "inner_top_cap", "inner_bottom_cap"]]
    )
    assert set(map(tuple, np.sort(tri))) == set(map(tuple, np.sort(cavity)))
    edges = t[:, [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]]]
    mid = np.zeros_like(X)
    mid[t[:, 4:]] = X[edges].mean(2)
    ids = np.unique(t[:, 4:])
    diff = np.linalg.norm(X[ids] - mid[ids], axis=1)
    print("edge offsets", len(ids), sum(diff > 1e-7), diff.max())
    return dict(X=X, tet=t, pressure=tri), target, ids, mid


if __name__ == "__main__":
    d, target, ids, mid = read()
    mode = sys.argv[1]
    if mode == "straight":
        d["X"][ids] = mid[ids]
    else:
        assert mode == "original"
    path = OUT / f"lab017_{mode}"
    d["save_u"] = path.with_suffix(".npy")
    info = run(d)
    ref = json.loads((j / "response.json").read_text())
    np.testing.assert_array_equal(ref["U_mm"], target)
    info.update(
        mode=mode,
        target=target.tolist(),
        error=(info["U"] - target).tolist(),
        norm=np.linalg.norm(info["U"] - target),
        relative=np.linalg.norm(info["U"] - target) / np.linalg.norm(target),
    )
    if mode == "original":
        u = np.load(j / "nodal_U.npz")
        assert np.array_equal(np.sort(u["labels"]), np.arange(1, len(d["X"]) + 1))
        delta = np.load(d["save_u"]) - u["U_mm"][u["labels"].argsort()]
        err = np.linalg.norm(delta, axis=1)
        info.update(
            nodal_rms=np.sqrt(np.mean(err**2)),
            nodal_max=err.max(),
            nodal_p95=np.percentile(err, 95),
        )
    print(info)
    path.with_suffix(".json").write_text(json.dumps(info, indent=2))
