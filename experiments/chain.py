"""Run from root with python -B -m experiments.chain."""

import json

import numpy as np
import torch

from diffusion_core.bspline import Representation

from .baseline import OUT
from .ce import run
from .high_order import Map, quality
from .lab017 import read


def verify():
    data, target, _, _ = read()
    M = Map()
    assert max(M.stats[w]["max_mm"] for w in M.ref) < 1e-6
    ref = json.loads((OUT / "lab017_original.json").read_text())
    warm = (np.load(OUT / "lab017_original.npy"), ref)
    stats = dict(np.load("data/normalizer_and_masks.npz"))
    masks = {w: torch.tensor(stats[w + "_mask"]) for w in M.ref}
    rep = Representation(stats)
    decoder = rep.torch_decoder(
        np.array([0.0, 1.0]), np.array([0.0, 0.5]), dtype=torch.float64
    )
    report = {"map": M.stats, "runs": {}, "checks": [], "target": target.tolist()}

    def save():
        (OUT / "chain.json").write_text(json.dumps(report, indent=2))

    def trial(name, P, warm, adj=False):
        x = M(P)
        X = x.detach().numpy()
        jac = quality(X, data["tet"])
        print(name, "minJ", jac, flush=True)
        assert jac > 0
        d = dict(data, X=X, warm=warm, tol=1e-8, save_u=OUT / f"chain_{name}.npy")
        if adj:
            d["objective"] = target
        info = run(d)
        diff = info["U"] - target
        info.update(
            norm=float(np.linalg.norm(diff)),
            loss=float(diff @ diff / 100),
            minJ=jac,
            max_motion=float(abs(X - data["X"]).max()),
        )
        if adj:
            grad, err, sec = d["sensitivity"]
            x.backward(torch.tensor(grad))
            info.update(adj_residual=err, adj_seconds=sec)
        report["runs"][name] = info
        save()
        print(name, info, flush=True)
        return info

    p = {w: t.clone() for w, t in M.ref.items()}
    # Smooth lateral shift of cavity, vanishing on the cap rims.
    p["inner"][:, :, 0] += (
        0.015 * torch.sin(torch.linspace(0, np.pi, len(p["inner"])))[:, None] ** 2
    )
    z = {
        w: torch.tensor(a, requires_grad=True)
        for w, a in rep.encode({w: v.numpy() for w, v in p.items()}).items()
    }
    q = decoder(z, controls=True)
    for w in q:
        torch.testing.assert_close(q[w], p[w], atol=1e-10, rtol=0)
        q[w].retain_grad()
    base = trial("base", q, warm, True)
    g = {w: q[w].grad * masks[w] for w in q}
    for w in q:
        torch.testing.assert_close(
            z[w].grad, (g[w] * torch.tensor(stats[w + "_scale"])).movedim(-1, 0)
        )
    np.savez(
        OUT / "chain_grads.npz",
        **{w: g[w].numpy() for w in g},
        **{w + "_z": z[w].grad.numpy() for w in g},
        **{w + "_cp": p[w].numpy() for w in p},
    )
    warm = (np.load(OUT / "chain_base.npy"), base)
    for w, t in g.items():
        i, j, k = np.indices(t.shape)
        for region, mask in [
            ("mid", (abs(i - len(t) // 2) < 6) & (j > 3) & (j < t.shape[1] - 3)),
            ("end", (i == 0) | (i == len(t) - 1)),
            ("seam", (j == 0) & (i > 4) & (i < len(t) - 5)),
        ]:
            idx = np.unravel_index(np.argmax(abs(t.numpy()) * mask), t.shape)
            adj = float(t[idx])
            eps = 0.0005
            L = []
            for sign in (1, -1):
                v = {key: val.clone() for key, val in p.items()}
                v[w][idx] += sign * eps
                L.append(trial(w + region + str(sign), v, warm)["loss"])
            fd = (L[0] - L[1]) / (2 * eps)
            rel = abs(fd - adj) / max(abs(fd), abs(adj), 1e-12)
            row = dict(
                wall=w,
                region=region,
                index=list(map(int, idx)),
                adj=adj,
                fd=fd,
                rel=rel,
                passed=bool(rel < 0.02 and fd * adj > 0),
            )
            print(row, flush=True)
            report["checks"].append(row)
            save()
    step = min(
        0.002 / max(float(t.abs().max()) for t in g.values()),
        base["loss"] / sum(float((t * t).sum()) for t in g.values()),
    )
    updated = {w: p[w] - step * g[w] for w in p}
    report["max_step"] = max(float(abs(updated[w] - p[w]).max()) for w in p)
    after = trial("after", updated, warm)
    report["passed"] = (
        all(r["passed"] for r in report["checks"]) and after["loss"] < base["loss"]
    )
    np.savez(OUT / "chain_after_cp.npz", **{w: v.numpy() for w, v in updated.items()})
    save()
    print("passed", report["passed"])


if __name__ == "__main__":
    verify()
