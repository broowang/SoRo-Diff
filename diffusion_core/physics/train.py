"""Deterministic checkpoint replay across isolated CUDA and CPU processes."""

import json

import numpy as np
import torch

from diffusion_core import runtime as rt

from .paths import BASE as base
from .paths import PHYSICS as P
from .paths import RUN as R
from .paths import SAMPLE_ID

rt.configure("data", R / "baseline")
from diffusion_core.geometry_loss import terms
from diffusion_core.model import Denoiser, sample
from diffusion_core.training import Adapter, setup

W = ("inner", "outer")


class Response(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inner, outer, key):
        saved = np.load(P / (key + ".npz"))
        grad = np.load(P / (key + "_g.npz"))
        tensors = []
        for w, x in zip(W, (inner, outer)):
            if not np.array_equal(saved[w], x.detach().cpu().numpy()):
                raise ValueError("Stale FE input: " + key)
            tensors.append(torch.tensor(grad[w], device=x.device, dtype=x.dtype))
        ctx.save_for_backward(*tensors)
        return inner.new_tensor(json.loads((P / (key + ".json")).read_text())["loss"])

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        return a * g, b * g, None


class Trial:
    def __init__(self, ck):
        setup()
        self.config = rt.read(R / "baseline/config.json")
        self.d = d = Adapter()
        self.i = d.ids.index(SAMPLE_ID)
        assert self.i in d.train
        self.m = Denoiser(d.streams).cuda()
        self.decode = d.rep.torch_decoder(
            np.array([0.0, 1.0]), np.array([0.0, 0.5]), "cuda", torch.float64
        )
        self.load(ck)

    def load(self, ck):
        self.state = torch.load(ck, weights_only=False, map_location="cpu")
        self.m.load_state_dict(self.state["model"])

    def forward(self, t, seed, beta=1.0, i=None):
        d = self.d
        if i is None:
            i = self.i
        ids = torch.tensor([i], device="cuda")
        if t < 0:
            pred, _ = sample(self.m, d.streams, d.condition[ids], seed)
            p = s = torch.tensor(0.0)
        else:
            n = d.noise(1, torch.Generator(device="cuda").manual_seed(seed))
            pred, p, s = d.forward_terms(
                self.m, ids, torch.tensor([t], device="cuda"), n
            )
        cp = self.decode({w: v.double() for w, v in pred.items()}, controls=True)
        c = {}
        for w in W:
            ref = torch.tensor(d.raw[w][i], device="cuda", dtype=torch.float64)
            c[w] = cp[w][0] if beta == 1 else ref + beta * (cp[w][0] - ref)
        return c, p, s, pred

    @torch.no_grad()
    def export(self, key, t, seed, beta=1.0, adj=False, warm="", i=None):
        c, p, s, _ = self.forward(t, seed, beta, i)
        idx = self.i if i is None else i
        np.savez(
            P / (key + ".npz"),
            **{w: x.cpu().numpy() for w, x in c.items()},
            t=t,
            seed=seed,
            beta=beta,
            adj=adj,
            warm=warm,
            param=float(p),
            surface=float(s),
            sid=self.d.ids[idx],
        )

    def step(self, key, out, physical, lr, ratio):
        config = self.config
        a = np.load(P / (key + ".npz"))
        c, p, s, pred = self.forward(int(a["t"]), int(a["seed"]), float(a["beta"]))
        d = self.d
        points = {w: v[0] for w, v in d.geo_decoder(pred).items()}
        geo = terms(
            points,
            {w: d.geo_truth[w][self.i] for w in W},
            config["t_min_mm"],
            np.random.default_rng(30604),
        )
        orig = (
            p
            + 0.1 * s
            + 0.1 * geo["wall"]
            + config["loss_weights"]["geom"] * geo["geom"]
        )
        params = list(self.m.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0001)
        if "fine" in self.state:
            opt.load_state_dict(self.state["fine"])
        info = dict(
            key=key,
            out=out,
            lr=lr,
            orig=float(orig.detach()),
            param=float(p.detach()),
            surface=float(s.detach()),
            physical=physical,
        )
        self.m.zero_grad(set_to_none=True)
        loss = orig
        if physical:
            fe = Response.apply(c["inner"], c["outer"], key)

            def flat(y):
                return torch.cat(
                    [
                        z.flatten()
                        for z in torch.autograd.grad(y, params, retain_graph=True)
                    ]
                )

            go, gf = flat(orig), flat(fe)
            assert gf.norm() > 0
            weight = float(ratio * go.norm() / gf.norm())
            loss = orig + weight * fe
            info.update(
                fe=float(fe.detach()),
                weight=weight,
                go=float(go.norm()),
                gf=float(gf.norm()),
                cos=float(torch.cosine_similarity(go, gf, 0)),
            )
        loss.backward()
        info["norm"] = float(
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        )
        before = torch.nn.utils.parameters_to_vector(params).detach()
        opt.step()
        info["change"] = float(
            (torch.nn.utils.parameters_to_vector(params).detach() - before).norm()
        )
        assert info["change"] > 0
        torch.save(
            dict(model=self.m.state_dict(), fine=opt.state_dict(), info=info),
            P / (out + ".pt"),
        )
        (P / (out + "_update.json")).write_text(json.dumps(info, indent=2))
        print(info, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", help="init, scan or a positive update number")
    action = parser.parse_args().action
    if action not in ("init", "scan") and not (action.isdecimal() and int(action) > 0):
        parser.error("Expected init, scan or a positive update number")
    P.mkdir(parents=True, exist_ok=True)
    T = Trial(base)
    if action == "init":
        if any(P.glob("A.*")):
            raise FileExistsError("Use a new SORO_RUN for a fresh experiment")
        T.export("A", 10, 323, adj=True)
    elif action == "scan":
        for t in (0, 5, 10, 20, 50, 100, -1):
            for seed in (306, 307, 308):
                T.export(f"scan{t}_{seed}", t, seed)
        for j, i in enumerate(T.d.train[:5]):
            T.export(f"multi{j}", 5, 306, i=i)
    else:
        j = int(action)
        for b in ("C", "B"):
            prev = b + str(j - 1) if j > 1 else "A"
            T.load(P / (prev + ".pt") if j > 1 else base)
            key = b + str(j)
            T.step(prev, key, b == "C", 1e-6, 0.1)
            T.export(key, 10, 323, 1.0, b == "C", prev)
