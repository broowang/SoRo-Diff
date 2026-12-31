"""CPU, blocked TorchFEA element assembly. Run python -m experiments.ce test|C|E."""

import json
import sys
import time

import numpy as np
import psutil
import scipy.sparse as sp
import torch
import torchfea as f
from pypardiso import PyPardisoSolver
from scipy.spatial.transform import Rotation

from .baseline import OUT, mesh, sample, solve
from .quality import min_det_f
from .replay import read, root

torch.set_num_threads(4)
torch.set_default_dtype(torch.float64)
sid = "orig_4eccebc8940d527f0067"


def prepare(d):
    X = torch.tensor(d["X"])
    t = d["tet"]
    p = f.Part(X)
    kind = "C3D10" if t.shape[1] == 10 else "C3D4"
    p.add_element(
        f.elements.initialize_element(
            element_type=kind,
            elems_index=torch.arange(len(t)),
            elems=torch.tensor(t).long(),
            part=p,
        ),
        name=kind,
    )
    faces = set(map(tuple, np.sort(d["pressure"], axis=1)))
    items = []
    for i, side in enumerate([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]):
        ids = np.flatnonzero([tuple(s) in faces for s in np.sort(t[:, side], axis=1)])
        if len(ids):
            items.append((ids, i))
    assert sum(len(ids) for ids, i in items) == len(faces) > 0
    p.add_surface_set("cavity", items)
    if kind == "C3D4":
        p.convert_linear_to_quadratic_elements(["C3D4"], ["C3D10"])
    el = p.elems["C3D10"]
    el.set_materials(f.materials.NeoHookean(mu=0.482, kappa=4.8))
    # Skip global COO allocation on this local element only.
    el.initialize = lambda nodes: None
    a = f.Assembly()
    a.add_part(p, name="body")
    a.add_instance(f.Instance("body"), name="body")
    pressure = f.loads.Pressure("body", "cavity", 0.06)
    a.add_load(pressure, name="pressure")
    a.initialize()
    return p, pressure


def run(d):
    start = time.perf_counter()
    p, pressure = prepare(d)
    nodes = p.nodes.numpy()
    conn = p.elems["C3D10"]._elems.numpy().astype(np.int32)
    n = len(nodes)
    print("nodes, elements", n, len(conn), flush=True)
    head = np.flatnonzero(abs(nodes[:, 2] - 80) < 1e-6)
    base = np.flatnonzero(abs(nodes[:, 2]) < 1e-6)
    free = np.setdiff1d(np.arange(n), np.r_[head, base])
    pos = nodes[head] - [0, 0, 80]

    def dofs(i):
        return (3 * i[:, None] + np.arange(3)).ravel()

    fd, hd = dofs(free), dofs(head)
    # Shared block sparsity pattern for all Newton steps.
    graph = sp.csr_matrix(
        (np.ones(conn.size, np.float64), conn.ravel(), np.arange(0, conn.size + 1, 10)),
        shape=(len(conn), n),
    )
    pattern = (graph.T @ graph).tocsr()
    pattern.sort_indices()
    keys = pattern.indices + np.repeat(
        np.arange(n, dtype=np.int64) * n, np.diff(pattern.indptr)
    )
    blocks = []
    for lo in range(0, len(conn), 2048):
        c = conn[lo : lo + 2048]
        el = f.elements.initialize_element(
            element_type="C3D10",
            elems_index=torch.arange(len(c)),
            elems=torch.tensor(c).long(),
            part=p,
        )
        el.set_materials(f.materials.NeoHookean(mu=0.482, kappa=4.8))
        el._pre_load_gaussian(p.nodes)
        assert el.gaussian_weight.min() > 0
        el.shape_function_d2_gaussian = None
        el._dNdNW = None
        index = np.searchsorted(
            keys, c[:, :, None].astype(np.int64) * n + c[:, None, :]
        ).astype(np.int32)
        blocks.append((el, c, index))
    del keys
    u = np.zeros_like(nodes)
    rot = np.eye(3)
    tr = np.zeros(3)
    if "warm" in d:
        u0, state = d["warm"]
        u[free] = u0[free]
        tr = np.array(state["U"])
        rot = Rotation.from_rotvec(state["UR"]).as_matrix()
        u[head] = pos @ rot.T - pos + tr

    def energy(v):
        z = torch.from_numpy(v)
        return float(
            sum(el.potential_Energy(z) for el, c, index in blocks)
            - pressure.get_potential_energy([z])
        )

    def step():
        z = torch.from_numpy(u)
        force = np.zeros_like(u)
        B = np.zeros((pattern.nnz, 3, 3))
        for el, c, index in blocks:
            r, k = el._get_EpdUe_EpdUe2(z)
            np.add.at(force, c, r.numpy().transpose(2, 0, 1))
            np.add.at(B, index, k.numpy().transpose(4, 0, 2, 1, 3))
        fi, fv, ki, kv = pressure.get_stiffness([z])
        np.add.at(force.ravel(), fi.numpy(), -fv.numpy())
        ii, jj = ki.numpy()
        rows, cols = np.divmod(ii, 3)
        rows2, cols2 = np.divmod(jj, 3)
        # Pressure entries are all within the element connectivity.
        codes = pattern.indices + np.repeat(
            np.arange(n, dtype=np.int64) * n, np.diff(pattern.indptr)
        )
        ij = np.searchsorted(codes, rows * n + rows2)
        assert np.all(codes[ij] == rows * n + rows2)
        np.add.at(B, (ij, cols, cols2), -kv.numpy())
        del codes, ii, jj, ki, kv
        K = sp.bsr_matrix(
            (B, pattern.indices, pattern.indptr), shape=(3 * n, 3 * n)
        ).tocsr()
        del B
        y = pos @ rot.T
        J = np.concatenate(
            [
                np.tile(np.eye(3), (len(y), 1, 1)),
                np.cross(np.eye(3)[None, :, :], y[:, None, :]).transpose(0, 2, 1),
            ],
            axis=2,
        ).reshape(-1, 6)
        fh = force[head]
        R = np.r_[force[free].ravel(), J.T @ fh.ravel()]
        H = J.T @ (K[hd][:, hd] @ J)
        L = fh.T @ y
        H[3:, 3:] += (L + L.T) * 0.5 - np.eye(3) * np.trace(L)
        coupling = K[hd][:, fd].T @ sp.csr_matrix(J)
        A = K[fd][:, fd]
        del K
        A = sp.bmat([[A, coupling], [coupling.T, sp.csr_matrix(H)]], format="csr")
        A = sp.triu(A, format="csr")
        A.sort_indices()
        return R, A

    for it in range(40):
        R, A = step()
        res = float(abs(R).max())
        print(
            it,
            round(time.perf_counter() - start, 2),
            res,
            tr,
            psutil.Process().memory_info().peak_wset,
            flush=True,
        )
        if res < d.get("tol", 1e-7):
            break
        solver = PyPardisoSolver(mtype=-2)
        dx = solver.solve(A, -R)
        solver.free_memory(everything=True)
        lin = np.max(abs(A @ dx + A.T @ dx - A.diagonal() * dx + R))
        print("linear residual", lin, flush=True)
        assert lin < 1e-6
        del solver
        A = None
        e = energy(u)
        for scale in 0.5 ** np.arange(16):
            v = u.copy()
            v[free] += scale * dx[:-6].reshape(-1, 3)
            t = tr + scale * dx[-6:-3]
            Q = Rotation.from_rotvec(scale * dx[-3:]).as_matrix() @ rot
            v[head] = pos @ Q.T - pos + t
            if energy(v) <= e + 1e-4 * scale * (R @ dx) + 1e-10:
                break
        else:
            raise RuntimeError("line search")
        tr, rot, u = t, Q, v
    else:
        raise RuntimeError("iteration limit")
    if "objective" in d:
        from .adjoint import pullback

        begin = time.perf_counter()
        g, err = pullback(
            A, blocks, p, pressure, u, rot, tr, free, head, d["objective"]
        )
        d["sensitivity"] = (g, err, time.perf_counter() - begin)
    if "save_u" in d:
        np.save(d["save_u"], u)
    det = min_det_f(nodes, u, conn)
    assert det > 0
    return dict(
        U=tr.tolist(),
        UR=Rotation.from_matrix(rot).as_rotvec().tolist(),
        nodes=n,
        elements=len(conn),
        min_detF=det,
        residual=res,
        iterations=it,
        seconds=time.perf_counter() - start,
        peak_bytes=psutil.Process().memory_info().peak_wset,
        pressure_faces=len(d["pressure"]),
        bottom=float(abs(u[base]).max()),
        head=float(abs(u[head] - (pos @ rot.T - pos + tr)).max()),
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    cp, target = sample(sid)
    d, ref = read(10)
    for j, w in enumerate(["outer", "inner"]):
        assert np.array_equal(
            cp[w].reshape(-1, 3),
            np.load(root / f"geometry/Surface-{j}_iter-10.npz")["control_points"],
        )
    if mode == "test":
        d = mesh(cp, 4.0)
    elif mode == "E":
        d = mesh(cp, 1.0)
        np.savez(OUT / "bend10_E_mesh.npz", **d)
    else:
        assert mode == "C"
    info = run(d)
    if mode == "test":
        original = solve(d, target, material="NeoHookean")[0]
        for k in ["U", "UR"]:
            np.testing.assert_allclose(info[k], original[k], rtol=1e-6, atol=1e-7)
        info["crosscheck"] = original
    info.update(
        sample=sid,
        mode=mode,
        material="NeoHookean",
        ref=ref.tolist(),
        target=target.tolist(),
        label_difference=np.linalg.norm(info["U"] - target) / np.linalg.norm(target),
    )
    print(info)
    (OUT / f"bend10_{mode}.json").write_text(json.dumps(info, indent=2))
