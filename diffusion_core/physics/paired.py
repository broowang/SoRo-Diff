import json
import sys
import traceback

import numpy as np
import torch

from experiments.baseline import mesh, sample
from experiments.gradient import Mapping

from .paths import PHYSICS as P
from .solver import run
from .sparse import Phases


def main():
    h = float(sys.argv[1])
    for seed in sys.argv[2:]:
        prev = None
        for b in [""] if seed == "cal" else "ABC":
            k = seed + b
            name = "pair" + str(h) + "_" + k
            ph = Phases()
            try:
                a = np.load(P / (k + ".npz"))
                target = sample(str(a["sid"]))[1]
                if b in ("A", ""):
                    d = mesh(a, h)
                    M = Mapping(d, {w: a[w] for w in ["inner", "outer"]})
                X = M({w: torch.tensor(a[w]) for w in M.cp}).numpy()
                t = X[d["tet"]]
                assert np.linalg.det(t[:, 1:] - t[:, :1]).min() > 0
                info = dict(d, X=X, save_u=P / (name + ".npy"))
                if prev:
                    info["warm"] = prev
                r = run(info, {}, ph)
                if b == "A":
                    prev = np.load(info["save_u"]), r
                r.update(
                    target=target.tolist(), norm=float(np.linalg.norm(r["U"] - target))
                )
                print(name, r["norm"], flush=True)
                (P / (name + ".json")).write_text(json.dumps(r, indent=2))
                np.savez(P / (name + ".npz"), **dict(a))
            except Exception:
                traceback.print_exc()
                (P / (name + ".fail")).write_text(traceback.format_exc())
            finally:
                ph.close()


if __name__ == "__main__":
    main()
