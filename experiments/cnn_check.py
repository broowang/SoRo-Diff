"""Local CNN parameter check at the exact FE evaluation point, no training checkpoint."""

import json

import numpy as np
import torch

from diffusion_core.bspline import Representation
from diffusion_core.model import Denoiser, schedule

from .ce import OUT, run
from .high_order import Map, quality
from .lab017 import read


def check():
    report = json.loads((OUT / "chain.json").read_text())
    assert report["passed"]
    base = report["runs"]["base"]
    g = dict(np.load(OUT / "chain_grads.npz"))
    stats = dict(np.load("data/normalizer_and_masks.npz"))
    d, target, _, _ = read()
    M = Map()
    P = {w: g[w + "_cp"] for w in M.ref}
    rep = Representation(stats, {w: p[None] for w, p in P.items()})
    dec = rep.torch_decoder(
        np.array([0.0, 1.0]), np.array([0.0, 0.5]), dtype=torch.float64
    )
    z = {w: torch.tensor(x) for w, x in rep.encode(P).items()}
    data = rep.network_arrays()
    streams = {
        w: {k: torch.tensor(s[k]) for k in ["features", "mask"]} | {"periodic": True}
        for w, s in data.items()
    }
    torch.manual_seed(1729)
    torch.set_default_dtype(torch.float32)
    net = Denoiser(streams)
    # Nonzero output weights enable testing all FiLM layers in the first step.
    torch.nn.init.normal_(net.out[-1].weight, std=0.01)
    t = torch.tensor([10])
    a, b = schedule("cpu")
    xt = {
        w: (a[t] * v.float() + b[t] * torch.randn_like(v.float()))[None]
        * streams[w]["mask"]
        for w, v in z.items()
    }
    cond = torch.tensor(
        (target - stats["d_mean"]) / stats["d_scale"], dtype=torch.float32
    )[None]
    with torch.no_grad():
        anchor = net(xt, t, cond)

    def forward():
        pred = net(xt, t, cond)
        return dec(
            {w: v + (pred[w] - anchor[w])[0].double() for w, v in z.items()},
            controls=True,
        )

    cp = forward()
    for w in cp:
        torch.testing.assert_close(cp[w], torch.tensor(P[w]), atol=1e-10, rtol=0)
    torch.autograd.backward(tuple(cp.values()), tuple(torch.tensor(g[w]) for w in cp))
    norms = {
        k: float(v.grad.norm()) for k, v in net.named_parameters() if v.grad is not None
    }
    assert all(np.isfinite(list(norms.values()))) and norms["blocks.0.film.weight"] > 0
    step = 0.35 * base["loss"] / sum(v * v for v in norms.values())
    init = {k: v.detach().clone() for k, v in net.named_parameters()}
    with torch.no_grad():
        for i in range(16):
            for k, v in net.named_parameters():
                v.copy_(init[k] - step * v.grad)
            after = forward()
            move = max(float(abs(after[w] - cp[w]).max()) for w in cp)
            if move < 0.002:
                break
            step *= 0.5
        assert 0 < move < 0.002
    torch.set_default_dtype(torch.float64)
    x = M(after).numpy()
    jac = quality(x, d["tet"])
    assert jac > 0
    d.update(
        X=x,
        warm=(np.load(OUT / "chain_base.npy"), base),
        tol=1e-8,
        save_u=OUT / "cnn_after.npy",
    )
    info = run(d)
    err = float(np.linalg.norm(info["U"] - target))
    info.update(
        before=base["norm"],
        after=err,
        loss=err**2 / 100,
        step=step,
        max_move=move,
        minJ=jac,
        grad_norms=norms,
        passed=err < base["norm"],
        local_anchor=True,
        t=10,
        seed=1729,
    )
    (OUT / "cnn_check.json").write_text(json.dumps(info, indent=2))
    print(info["passed"], info["before"], info["after"], move)


if __name__ == "__main__":
    check()
