"""Run from repository root with python -m experiments.baseline 4 1."""

import json
import sys
import time
from pathlib import Path

import gmsh
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from diffusion_core.bspline import bsplines, spec

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
ID = "orig_8886bde7874cceae09aa"
WALLS = ("outer", "inner")


def sample(sid=ID):
    with np.load("data/controls_and_conditions.npz") as data:
        (i,) = np.flatnonzero(data["sample_ids"] == sid)
        return {w: data[w][i] for w in WALLS}, data["d_FE"][i].astype(float)


def solid(cp, wall):
    # MorphOpt periodic extension, using the native normalized knot domain.
    occ = gmsh.model.occ
    n = cp.shape[1]
    poles = np.array([[occ.addPoint(*x) for x in row] for row in cp])
    tags = np.c_[poles, poles[:, :3]].ravel()
    v, mv = np.unique(spec(wall)["knots_1"], return_counts=True)
    u, mu = np.unique(spec(wall)["knots_0"], return_counts=True)
    raw = occ.addBSplineSurface(tags, n + 3, -1, 3, 3, [], v, u, mv, mu)
    corners = [occ.addPoint(x, y, 0) for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]]
    loop = occ.addCurveLoop([occ.addLine(corners[i - 1], corners[i]) for i in range(4)])
    side = occ.addTrimmedSurface(raw, [loop], wire3D=False)
    occ.synchronize()
    faces = [side]
    for _, e in gmsh.model.getBoundary([(2, side)], oriented=False):
        box = occ.getBoundingBox(1, e)
        if box[5] - box[2] < 1e-3:
            faces.append(occ.addPlaneSurface([occ.addWire([e])]))
    assert len(faces) == 3, faces
    return (3, occ.addVolume([occ.addSurfaceLoop(faces, sewing=True)]))


def mesh(cp, h):
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("body")
        model = gmsh.model
        occ = model.occ
        outer, inner = [solid(cp[w], w) for w in WALLS]
        volumes, _ = occ.cut([outer], [inner])
        assert len(volumes) == 1
        occ.synchronize()
        model.setVisibility(model.getEntities(), 0)
        model.setVisibility(volumes, 1, recursive=True)
        for key, value in dict(MeshOnlyVisible=1, MeshSizeMin=h, MeshSizeMax=h).items():
            gmsh.option.setNumber("Mesh." + key, value)
        m = model.mesh
        m.generate(3)
        tags, flat = m.getElementsByType(4, volumes[0][1])
        ids, tet = np.unique(flat, return_inverse=True)
        tet = tet.reshape(-1, 4)
        nt, xyz, _ = m.getNodes()
        order = nt.argsort()
        X = xyz.reshape(-1, 3)[order[np.searchsorted(nt[order], ids)]]
        out = dict(X=X, tet=tet)
        for _, f in model.getBoundary(volumes, oriented=False):
            nodes, _, uv = m.getNodes(2, f, True, True)
            idx = np.searchsorted(ids, nodes)
            assert np.array_equal(ids[idx], nodes)
            z = X[idx, 2]
            if np.ptp(z) < 1e-4:
                out["cap" + str(round(z.mean()))] = idx
            else:
                w = "outer" if z.min() < 1 else "inner"
                out[w] = idx
                out[w + "_uv"] = uv.reshape(-1, 2)[:, ::-1].copy()
        cavity = np.unique(np.r_[out["inner"], out["cap3"], out["cap77"]])
        tri = np.concatenate(
            [
                m.getElementsByType(2, f)[1].reshape(-1, 3)
                for _, f in model.getBoundary(volumes, oriented=False)
            ]
        )
        tri = np.searchsorted(ids, tri)
        out["pressure"] = tri[np.isin(tri, cavity).all(1)]
        out["boundary"] = tri
        print("mesh", X.shape, tet.shape, out["pressure"].shape)
        for w in WALLS:
            u, v = out[w + "_uv"].T
            a, b = bsplines(w, np.clip(u, 0, 1), v % 1)
            err = np.einsum("ni,nj,ijc->nc", a, b, cp[w], optimize=True) - X[out[w]]
            print(w, "uv error", abs(err).max())
            assert abs(err).max() < 1e-3
        return out
    finally:
        gmsh.finalize()


def reference(h):
    cp, target = sample()
    path = OUT / f"mesh_{h}.npz"
    if not path.exists():
        np.savez(path, **mesh(cp, h))
    return dict(np.load(path)), target


def solve(
    d,
    target,
    order=2,
    x=None,
    warm=None,
    adjoint=False,
    material="NeoHookeanLnJ",
    curved=None,
):
    import torchfea as f

    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    X = torch.as_tensor(d["X"]) if x is None else x
    tet = d["tet"]
    V = X.detach().numpy()[tet]
    det = np.linalg.det(V[:, 1:] - V[:, :1])
    edges = V[:, [0, 0, 0, 1, 1, 2]] - V[:, [1, 2, 3, 2, 3, 3]]
    quality = 12 * (abs(det) / 2) ** (2 / 3) / (edges**2).sum((1, 2))
    if not (det.min() > 0 and quality.min() > 0.02):
        raise ValueError(("bad mesh", det.min(), quality.min()))
    part = f.Part(X.detach())
    el = f.elements.initialize_element(
        element_type="C3D4",
        elems_index=torch.arange(len(tet)),
        elems=torch.tensor(tet, dtype=torch.long),
        part=part,
    )
    part.add_element(el, name="C3D4")
    faces = set(map(tuple, np.sort(d["pressure"], axis=1)))
    items = []
    for i, side in enumerate([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]):
        idx = np.flatnonzero([tuple(t) in faces for t in np.sort(tet[:, side], axis=1)])
        if len(idx):
            items.append((idx, i))
    assert sum(len(i) for i, _ in items) == len(faces) > 0
    part.add_surface_set("surface_1_All", items)
    if order == 2:
        part.convert_linear_to_quadratic_elements(["C3D4"], ["C3D10"])
        el = part.elems["C3D10"]
    if curved is not None:
        assert order == 2 and not adjoint
        from .curved import project

        project(d, curved, part.nodes, el._elems.numpy())
    el.set_materials(getattr(f.materials, material)(mu=0.482, kappa=4.8))
    el.density = torch.tensor([1.08e-9])
    nodes = part.nodes.numpy()
    for name, z in [("base", 0), ("head", 80)]:
        part.add_node_set(name, np.flatnonzero(abs(nodes[:, 2] - z) < 1e-6))
    fe = f.FEAController()
    a = fe.assembly = f.Assembly()
    a.add_part(part, name="body")
    a.add_instance(f.Instance("body"), name="body")
    a.add_reference_point(f.ReferencePoint([0.0, 0.0, 80.0]), name="RP_head")
    a.add_constraint(f.constraints.Couple("body", "head", "RP_head"))
    a.add_boundary(f.boundarys.Boundary_Condition("body", "base"))
    a.add_load(f.loads.Pressure("body", "surface_1_All", 0.06), name="pressure")
    fe.solver = f.solver.StaticImplicitSolver(maximum_iteration=100, tol_error=1e-8)
    start = time.perf_counter()
    r = fe.solve(GC0=warm)
    elapsed = time.perf_counter() - start
    gc = r.GC.detach().clone()
    u, rot = gc[-6:-3].numpy(), gc[-3:].numpy()
    disp = a.refine_RGC(a._GC2RGC(gc))[0].detach().numpy()
    head = part.set_nodes["head"]
    pos = nodes[head] - [0, 0, 80]
    rigid = Rotation.from_rotvec(rot).apply(pos) - pos + u
    err = u - target
    info = dict(
        order=order,
        nodes=len(nodes),
        elements=len(tet),
        pressure_faces=len(faces),
        min_det=det.min(),
        min_quality=quality.min(),
        seconds=elapsed,
        converged=bool(r.converged),
        iterations=int(fe.solver._iter_now),
        residual=float(a.assemble_force(GC=gc).abs().max()),
        U=u.tolist(),
        UR=rot.tolist(),
        error=err.tolist(),
        norm=np.linalg.norm(err),
        relative=np.linalg.norm(err) / np.linalg.norm(target),
        loss=err @ err / 100,
        base_max=abs(disp[part.set_nodes["base"]]).max(),
        head_max=abs(disp[head] - rigid).max(),
    )
    from .quality import min_det_f

    info["min_detF"] = min_det_f(nodes, disp, el._elems.numpy())
    if not info["min_detF"] > 0:
        raise ValueError("inverted loaded element")
    grad = None
    if adjoint and r.converged:
        start = time.perf_counter()

        def apply(assembly, design):
            assembly.get_part("body").nodes = design

        def objective(result, assembly):
            return (result.GC[-6:-3] - torch.as_tensor(target)).square().sum() / 100

        grad = fe.solver.get_sensitivity(r, part.nodes, apply, objective)
        info["adjoint_s"] = time.perf_counter() - start
        if order == 2:
            conn = el._elems
            ij = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])
            mid = torch.empty((len(nodes) - len(X), 2), dtype=torch.long)
            mid[conn[:, 4:] - len(X)] = conn[:, ij].sort(-1).values
            torch.testing.assert_close(
                X.detach()[mid].mean(1), torch.tensor(nodes[len(X) :])
            )
            grad = grad[: len(X)].index_add(
                0, mid.flatten(), grad[len(X) :].repeat_interleave(2, 0) / 2
            )
    return info, gc, grad


if __name__ == "__main__":
    h, order = float(sys.argv[1]), int(sys.argv[2])
    d, target = reference(h)
    info, gc, _ = solve(d, target, order)
    info.update(h=h, sample=ID, target=target.tolist())
    print(json.dumps(info))
    (OUT / f"base_{h}_{order}.json").write_text(json.dumps(info, indent=2))
    np.save(OUT / f"gc_{h}_{order}.npy", gc.numpy())
