import json
import sys

import numpy as np
import torch

from .baseline import OUT, bsplines, reference, sample, solve


def project(d, cp, nodes, conn):
    edges = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])
    pairs = np.zeros((len(nodes), 2), int)
    pairs[conn[:, 4:]] = np.sort(conn[:, edges], axis=2)
    for w in cp:
        uv = np.full((len(nodes), 2), np.nan)
        uv[d[w]] = d[w + "_uv"]
        ids = np.unique(d[w])
        tri = d["boundary"]
        tri = tri[np.isin(tri, ids).all(1)]
        tri = tri[np.ptp(d["X"][tri, 2], axis=1) > 1e-7]
        keys = np.unique(
            np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
            @ [len(nodes), 1]
        )
        mid = np.flatnonzero(np.isin(pairs @ [len(nodes), 1], keys))
        assert len(mid) == len(keys)
        a, b = uv[pairs[mid]].transpose(1, 0, 2)
        u = (a[:, 0] + b[:, 0]) / 2
        v = (a[:, 1] + ((b[:, 1] - a[:, 1] + 0.5) % 1 - 0.5) / 2) % 1
        A, B = bsplines(w, u.clip(0, 1), v)
        nodes[mid] = torch.tensor(
            np.einsum("ni,nj,ijc->nc", A, B, cp[w], optimize=True)
        )


if __name__ == "__main__":
    for h in map(float, sys.argv[1:]):
        d, target = reference(h)
        info, _, _ = solve(d, target, curved=sample()[0])
        info.update(h=h, curved=True)
        print(info, flush=True)
        (OUT / f"curve_{h}.json").write_text(json.dumps(info, indent=2))
