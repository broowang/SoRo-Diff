import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments.baseline import OUT
from experiments.high_order import Map, quality
from experiments.lab017 import read

from .paths import PHYSICS as R
from .paths import SAMPLE_ID
from .solver import run
from .sparse import Phases


def main():
    data, target, _, _ = read()
    M = Map()
    ph = Phases()
    cache = {}
    stats = np.load("data/normalizer_and_masks.npz")
    for key in sys.argv[1:]:
        start = time.time()
        file = R / (key + ".npz")
        a = np.load(file)
        if "sid" in a and str(a["sid"]) != SAMPLE_ID:
            raise ValueError("This mesh is restricted to lab017")
        cp = {w: torch.tensor(a[w], requires_grad=True) for w in M.ref}
        x = M(cp)
        X = x.detach().numpy()
        jac = quality(X, data["tet"])
        print(key, jac, flush=True)
        if jac <= 0 or not np.isfinite(jac):
            (R / (key + ".fail")).write_text(str(jac))
            continue
        if key.startswith("scan"):
            continue
        np.save(R / (key + "_X.npy"), X)
        prev = str(a["warm"]) if "warm" in a else ""
        d = dict(data, X=X, tol=1e-8, save_u=R / (key + ".npy"), deadline=start + 900)
        if prev or key == "check":
            path = R / prev if prev else OUT / "lab017_original"
            d["warm"] = (
                np.load(str(path) + ".npy"),
                json.loads(Path(str(path) + ".json").read_text()),
            )
        if bool(a["adj"]):
            d["objective"] = target
        pre = time.time() - start
        info = run(d, cache, ph)
        diff = info["U"] - target
        info.update(
            norm=float(np.linalg.norm(diff)),
            loss=float(diff @ diff / 100),
            minJ=jac,
            pre=pre,
            warm=prev,
        )
        if "objective" in d:
            grad, err, sec = d["sensitivity"]
            x.backward(torch.tensor(grad))
            g = {w: cp[w].grad.numpy() * stats[w + "_mask"] for w in cp}
            np.savez(R / (key + "_g.npz"), **g)
            info.update(adj_residual=err, adj_seconds=sec)
        info.update(total=time.time() - start)
        (R / (key + ".json")).write_text(json.dumps(info, indent=2))
        print(info, flush=True)
        gc.collect()
    ph.close()


if __name__ == "__main__":
    main()
