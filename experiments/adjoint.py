"""Adjoint for the symmetric tangent in ce.run. Loss = ||U-d||²/100."""

import numpy as np
import torch
from pypardiso import PyPardisoSolver


def pullback(A, blocks, p, pressure, u, rot, tr, free, head, target):
    rhs = np.zeros(A.shape[0])
    rhs[-6:-3] = -2 * (tr - target) / 100
    solver = PyPardisoSolver(mtype=-2)
    lam = solver.solve(A, rhs)
    solver.free_memory(everything=True)
    err = np.max(abs(A @ lam + A.T @ lam - A.diagonal() * lam - rhs))
    assert err < 1e-8
    X = p.nodes.detach().clone().requires_grad_()
    p.nodes = X
    Q = torch.tensor(rot.T.copy())
    arm = (X[head] - torch.tensor([0.0, 0.0, 80.0])) @ Q
    U = torch.tensor(u)
    U[head] = arm - X[head] + torch.tensor([0.0, 0.0, 80.0]) + torch.tensor(tr)
    V = torch.zeros_like(U)
    V[free] = torch.tensor(lam[:-6].reshape(-1, 3))
    V[head] = torch.tensor(lam[-6:-3]) + torch.linalg.cross(
        torch.tensor(lam[-3:]).expand_as(arm), arm
    )
    for el, c, _ in blocks:
        el._pre_load_gaussian(X)
        force = el._get_EpdUe_EpdUe2(U, if_onlyforce=True)
        (force.permute(2, 0, 1) * V[c]).sum().backward(retain_graph=True)
        for name in (
            "shape_function_d1_gaussian",
            "shape_function_d2_gaussian",
            "_dNW",
            "_dNdNW",
            "gaussian_weight",
        ):
            setattr(el, name, None)
    fi, fv = pressure.get_stiffness([U], if_onlyforce=True)
    (-(fv * V.flatten()[fi]).sum()).backward()
    assert torch.isfinite(X.grad).all()
    return X.grad.detach().numpy(), float(err)
