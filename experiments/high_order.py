"""Local differentiable control-net updates about lab017, CPU float64."""

import numpy as np
import torch
from scipy.interpolate import BSpline
from scipy.sparse import coo_matrix, csgraph
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .baseline import sample, spec
from .gradient import Harmonic
from .lab017 import m


def weights(w, P, X):
    n, k = P.shape[:2]
    B = BSpline(spec(w)["knots_0"], np.eye(n), 3)
    C = BSpline(spec(w)["knots_1"], np.eye(k)[np.arange(k + 3) % k], 3)
    us = np.linspace(0, 1, n * 2)
    vs = np.arange(2 * k) / (2 * k)
    grid = np.einsum("ai,bj,ijc->abc", B(us), C(vs), P, optimize=True)
    i, j = np.unravel_index(cKDTree(grid.reshape(-1, 3)).query(X)[1], grid.shape[:2])
    u, v = us[i], vs[j]

    def basis(u, v):
        I = np.clip(np.searchsorted(B.t, u, side="right") - 4, 0, n - 4)[
            :, None
        ] + np.arange(4)
        J = ((v * k).astype(int)[:, None] + np.arange(4)) % k
        a = np.arange(len(u))[:, None]
        return I, J, B(u)[a, I], C(v)[a, J], B(u, 1)[a, I], C(v, 1)[a, J]

    for it in range(10):
        I, J, b, c, db, dc = basis(u, v)
        pt = P[I[:, :, None], J[:, None, :]]

        def ev(x, y):
            return np.einsum("ni,nj,nijc->nc", x, y, pt)

        r = ev(b, c) - X
        A = np.stack([ev(db, c), ev(b, dc)], 2)
        At = A.transpose(0, 2, 1)
        step = np.linalg.solve(At @ A, At @ r[:, :, None])[:, :, 0]
        u = np.clip(u - step[:, 0], 0, 1)
        v = (v - step[:, 1]) % 1
    I, J, b, c, _, _ = basis(u, v)
    idx = (I[:, :, None] * k + J[:, None, :]).reshape(-1, 16)
    W = (b[:, :, None] * c[:, None, :]).reshape(-1, 16)
    error = np.linalg.norm((P.reshape(-1, 3)[idx] * W[:, :, None]).sum(1) - X, axis=1)
    print(w, len(X), np.percentile(error, [50, 99, 100]), flush=True)
    return torch.tensor(idx), torch.tensor(W[:, :, None]), float(error.max())


class Map:
    def __init__(self):
        a = dict(np.load(m / "mesh_arrays.npz"))
        self.x = torch.tensor(a["points"])
        self.ref = {w: torch.tensor(p) for w, p in sample()[0].items()}
        self.wall = {}
        self.stats = {}
        corners = np.unique(a["tet"][:, :4])
        known = []
        boundary = []
        for w, P in self.ref.items():
            ids = np.unique(a[w + "_wall"])
            I, W, e = weights(w, P.numpy(), a["points"][ids])
            self.stats[w] = dict(count=len(ids), max_mm=e)
            self.wall[w] = (ids, I, W)
            known.extend(np.intersect1d(corners, ids))
            boundary.extend(ids)
        self.ext = []

        def extend(t):
            i, j = np.triu_indices(t.shape[1], 1)
            ij = np.unique(np.sort(t[:, np.stack([i, j], 1)].reshape(-1, 2)), axis=0)
            G = coo_matrix((np.ones(len(ij)), ij.T), shape=(len(self.x),) * 2)
            free = np.setdiff1d(t, known)
            L = csgraph.laplacian(G + G.T).tocsr()[free]
            self.ext.append(
                (free, np.array(known), splu(L[:, free].tocsc()), -L[:, known].tocsr())
            )
            known.extend(free)

        for name in ("bottom", "top", "inner_bottom_cap", "inner_top_cap"):
            extend(a[name][:, :3])
        extend(a["tet"][:, :4])
        t = a["tet"]
        edge = np.zeros((len(self.x), 2), int)
        edge[t[:, 4:]] = np.sort(
            t[:, [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]]], axis=2
        )
        self.mid = np.setdiff1d(t[:, 4:], boundary)
        self.edge = edge[self.mid]
        assert len(set(known) | set(boundary) | set(self.mid)) == len(self.x)
        self.stats["corner_extension"] = [len(e[0]) for e in self.ext]
        self.stats["mid_extension"] = len(self.mid)

    def __call__(self, cp):
        delta = torch.zeros_like(self.x)
        for w, (ids, I, W) in self.wall.items():
            delta[ids] = ((cp[w] - self.ref[w]).reshape(-1, 3)[I] * W).sum(1)
        for free, known, lu, rhs in self.ext:
            delta[free] = Harmonic.apply(delta[known], lu, rhs)
        delta[self.mid] = delta[self.edge].mean(1)
        return self.x + delta


def quality(x, t):
    # 35 degree-four lattice samples including vertices and 4 integration points.
    from itertools import product

    L = np.array([l for l in product(range(5), repeat=4) if sum(l) == 4]) / 4
    L = np.vstack((L, np.eye(4) / np.sqrt(5) + (1 - 1 / np.sqrt(5)) / 4))
    dl = np.vstack([-np.ones(3), np.eye(3)])
    z = x[t].transpose(0, 2, 1)
    val = np.inf
    for l in L:
        D = [(4 * l[i] - 1) * dl[i] for i in range(4)]
        D.extend(
            4 * (l[i] * dl[j] + l[j] * dl[i])
            for i, j in [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
        )
        val = min(val, np.linalg.det(z @ D).min())
    return float(val)


if __name__ == "__main__":
    a = Map()
    p = {w: x.clone().requires_grad_() for w, x in a.ref.items()}
    x = a(p)
    torch.testing.assert_close(x, a.x, rtol=0, atol=0)
    x.sum().backward()
    print(a.stats, quality(x.detach().numpy(), np.load(m / "mesh_arrays.npz")["tet"]))
