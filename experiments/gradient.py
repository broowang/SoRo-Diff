"""Fixed topology, harmonic extension, adjoint and re-solve checks."""

import json
import sys

import numpy as np
import torch
from scipy.sparse import coo_matrix, csgraph
from scipy.sparse.linalg import splu

from .baseline import OUT, WALLS, bsplines, reference, sample, solve


class Harmonic(torch.autograd.Function):
    @staticmethod
    def forward(ctx, delta, lu, rhs):
        ctx.lu, ctx.rhs = lu, rhs
        return torch.from_numpy(lu.solve(rhs @ delta.detach().numpy()))

    @staticmethod
    def backward(ctx, g):
        return (
            torch.from_numpy(ctx.rhs.T @ ctx.lu.solve(g.numpy(), trans="T")),
            None,
            None,
        )


class Mapping:
    def __init__(self, d, cp):
        self.X = torch.tensor(d["X"])
        self.cp = {w: torch.tensor(cp[w]) for w in WALLS}
        self.side = {}
        known = []
        for w in WALLS:
            ids, i = np.unique(d[w], return_index=True)
            u, v = d[w + "_uv"][i].T
            a, b = bsplines(w, u.clip(0, 1), v % 1)
            self.side[w] = ids, torch.tensor(a), torch.tensor(b)
            known.extend(ids)
        self.steps = []

        def extend(cells, free):
            if not len(free):
                return
            i, j = np.triu_indices(cells.shape[1], 1)
            edges = np.unique(
                np.sort(cells[:, np.stack([i, j], 1)].reshape(-1, 2)), axis=0
            )
            graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(self.X),) * 2)
            L = csgraph.laplacian(graph + graph.T).tocsr()[free]
            self.steps.append(
                (free, splu(L[:, free].tocsc()), -L[:, known].tocsr(), np.array(known))
            )
            known.extend(free)

        for z in (0, 3, 77, 80):
            cap = d[f"cap{z}"]
            tri = d["boundary"]
            extend(tri[np.isin(tri, cap).all(1)], np.setdiff1d(cap, known))
        assert set(known) == set(d["boundary"].flatten())
        extend(d["tet"], np.setdiff1d(np.arange(len(self.X)), known))

    def __call__(self, cp):
        delta = torch.zeros_like(self.X)
        for w, (ids, a, b) in self.side.items():
            delta[ids] = torch.einsum("ni,nj,ijc->nc", a, b, cp[w] - self.cp[w])
        for free, lu, rhs, known in self.steps:
            delta[free] = Harmonic.apply(delta[known], lu, rhs)
        return self.X + delta


def check(h):
    d, target = reference(h)
    cp, _ = sample()
    mapping = Mapping(d, cp)
    stats = np.load("data/normalizer_and_masks.npz")
    p = {w: t.clone().requires_grad_() for w, t in mapping.cp.items()}
    x = mapping(p)
    warm = torch.from_numpy(np.load(OUT / f"gc_{h}_2.npy"))
    base, gc, g = solve(d, target, x=x, warm=warm, adjoint=True)
    assert base["converged"]
    x.backward(g)
    grad = {w: p[w].grad * torch.tensor(stats[w + "_mask"]) for w in WALLS}
    report = dict(
        base=base, checks=[], extension_sizes=[len(s[0]) for s in mapping.steps]
    )

    def run(q):
        info, _, _ = solve(d, target, x=mapping(q), warm=gc.clone())
        assert info["converged"] and info["residual"] < 1e-6
        return info

    eps = 1e-3
    for w, t in grad.items():
        i, j, k = np.indices(t.shape)
        for region, mask in [
            ("middle", (abs(i - len(t) // 2) < 6) & (j > 3) & (j < t.shape[1] - 3)),
            ("end", (i == 0) | (i == len(t) - 1)),
            ("seam", (j == 0) & (i > 4) & (i < len(t) - 5)),
        ]:
            idx = np.unravel_index(np.argmax(abs(t.numpy()) * mask), t.shape)
            adj = float(t[idx])
            losses = []
            for sign in [1, -1]:
                q = {key: value.clone() for key, value in mapping.cp.items()}
                q[w][idx] += sign * eps
                losses.append(run(q)["loss"])
            fd = (losses[0] - losses[1]) / (2 * eps)
            rel = abs(fd - adj) / max(abs(fd), abs(adj), 1e-12)
            row = dict(
                wall=w,
                region=region,
                index=list(map(int, idx)),
                adj=adj,
                fd=fd,
                relative=rel,
                passed=bool(rel < 0.02 or abs(fd - adj) < 1e-7),
            )
            print(row, flush=True)
            report["checks"].append(row)
    scale = 0.01 / max(float(t.abs().max()) for t in grad.values())
    q = {w: mapping.cp[w] - scale * grad[w] for w in WALLS}
    report["after"] = run(q)
    report["max_component_step_mm"] = 0.01
    report["passed"] = all(r["passed"] for r in report["checks"]) and bool(
        report["after"]["loss"] < base["loss"]
    )
    np.savez(OUT / f"updated_{h}.npz", **{w: q[w].numpy() for w in WALLS})
    (OUT / f"gradient_{h}.json").write_text(json.dumps(report, indent=2))
    print(report["passed"], base["norm"], report["after"]["norm"])


if __name__ == "__main__":
    check(float(sys.argv[1]))
