import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from diffusion_core.physics.paths import LAB as lab
from diffusion_core.physics.paths import RUN as R

P = R / "physics"
F = R / "figures"
D = R / "report"
E = Path("experiments/results")
for folder in (F, D):
    folder.mkdir(parents=True, exist_ok=True)


def read(k):
    return json.loads((P / (k + ".json")).read_text())


def table(name, rows):
    with open(D / (name + ".csv"), "w", encoding="utf-8-sig", newline="") as f:
        c = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row))
            or ["case", "reason"],
        )
        c.writeheader()
        c.writerows(rows)


plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "font.size": 15,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#A0B1BE",
        "text.color": "#172D45",
        "axes.labelcolor": "#172D45",
        "axes.unicode_minus": False,
        "svg.fonttype": "path",
    }
)
navy = "#28476A"
teal = "#007F78"
orange = "#CA582A"


def plot():
    f, a = plt.subplots(figsize=(8, 4.8))
    a.grid(axis="y", color="#DFE6EF")
    a.set_axisbelow(True)
    return a


def save(n):
    plt.tight_layout()
    for ext in ["png", "svg"]:
        plt.savefig(F / (n + "." + ext), dpi=240)
    plt.close()


a = plot()
for b, c, l in [("B", orange, "普通微调"), ("C", teal, "物理微调")]:
    a.plot(
        [read(k)["norm"] for k in ["A"] + [b + str(i) for i in range(1, 6)]],
        "o-",
        color=c,
        label=l,
        lw=3,
    )
a.set(xlabel="AdamW 更新步数", ylabel="末端三维误差（mm）")
a.legend(frameon=False)
save("05_steps")
a = plot()
v = [read(k)["norm"] for k in ["A", "B5", "C5"]]
a.barh(["基线", "普通微调", "物理微调"], v, color=[navy, orange, teal], height=0.55)
for i, x in enumerate(v):
    a.text(x + 0.01, i, f"{x:.5f}", va="center")
a.set(xlim=(0, 1.04), xlabel="末端三维误差（mm）")
a.invert_yaxis()
save("06_groups")
a = plot()
loss = [
    json.loads(l)["total"]
    for l in (R / "baseline/training/updates.jsonl").read_text().splitlines()
][:10000]
a.plot(
    np.arange(100, 10001, 100),
    np.mean(np.reshape(loss, (-1, 100)), 1),
    color=navy,
    lw=2.5,
)
a.set(xlabel="GPU 基线训练步数", ylabel="总损失（每 100 步均值）", yscale="log")
save("04_train")
a = plot()
g = json.loads((E / "chain.json").read_text())["checks"]
a.barh(
    ["内壁中部", "内壁端部", "内壁接缝", "外壁中部", "外壁端部", "外壁接缝"],
    [z["rel"] for z in g],
    color=[teal] * 3 + [navy] * 3,
)
a.set(xlabel="伴随梯度与中心差分的相对误差", xscale="log", xlim=(1e-12, 1e-6))
save("03_grad")
a = plot()
v = read("A")["timing"]
kk = ["numeric", "reduction", "scatter", "element", "backsolve", "symbolic"]
a.barh(
    ["数值分解", "约束消元与组装", "刚度累加", "单元计算", "回代", "符号分析"],
    [v[x] for x in kk],
    color=[teal] + [navy] * 5,
)
a.invert_yaxis()
a.set_xlabel("基线冷启动与伴随求解的主要阶段耗时（秒）")
save("08_time")
a = plot()
a.axis("off")
for i, (l, r) in enumerate(
    [
        ("GPU  正向", "条件和加噪控制点 → CNN → 控制点（mm）"),
        ("CPU  正向", "B 样条 → 高阶网格 → 末端位移"),
        ("CPU  反向", "响应损失 → 伴随方程 → 控制点梯度"),
        ("GPU  反向", "逐值核对控制点 → 合并梯度 → AdamW"),
    ]
):
    a.text(0.02, 0.88 - 0.235 * i, l, color=teal, weight="bold")
    a.text(0.27, 0.88 - 0.235 * i, r)
save("01_flow")

m = np.load(lab / "M/M/mesh_arrays.npz")
u = np.load(lab / "lab017/lab017/nodal_U.npz")
ids = np.unique(m["outer_wall"])
for key, pairs in [
    (
        "02_field",
        [
            ("Abaqus", m["points"], u["U_mm"][u["labels"].argsort()]),
            ("TorchFEA", m["points"], np.load(E / "lab017_original.npy")),
        ],
    ),
    (
        "07_shape",
        [
            (title, np.load(P / (k + "_X.npy")), np.load(P / (k + ".npy")))
            for title, k in [("基线", "A"), ("物理微调后", "C5")]
        ],
    ),
]:
    fig, ax = plt.subplots(1, 2, figsize=(7, 5.6), sharey=True)
    for a, (title, x, y) in zip(ax, pairs):
        q = (x + y)[ids]
        ix = np.argsort(q[:, 1])
        im = a.scatter(
            q[ix, 0],
            q[ix, 2],
            s=3,
            c=np.linalg.norm(y[ids][ix], axis=1),
            cmap="viridis",
            vmin=0,
            vmax=20,
            rasterized=True,
        )
        a.set(title=title, xlabel="X (mm)", aspect="equal", xlim=(-13, 32))
    ax[0].set_ylabel("Z (mm)")
    fig.colorbar(im, ax=ax, label="位移模长（mm）", shrink=0.8)
    for ext in ["png", "svg"]:
        fig.savefig(F / (key + "." + ext), dpi=240, bbox_inches="tight")
    plt.close()
rows = []
perf = []
for file in sorted(P.glob("*.json")):
    k = file.stem
    d = read(k)
    if "U" not in d:
        continue
    perf.append(
        dict(
            case=k,
            **{
                j: d.get(j)
                for j in [
                    "seconds",
                    "total",
                    "adj_seconds",
                    "adj_residual",
                    "peak_bytes",
                    "iterations",
                    "nodes",
                    "elements",
                    "min_detF",
                    "minJ",
                    "residual",
                ]
            },
            **d["timing"],
        )
    )
    if "norm" not in d:
        continue
    a = np.load(P / (k + ".npz"))
    target = d.get(
        "target", json.loads((E / "lab017_original.json").read_text())["target"]
    )
    rows.append(
        dict(
            case=k,
            mm=d["norm"],
            **dict(zip("XYZ", d["U"])),
            **dict(zip(["dx", "dy", "dz"], np.subtract(d["U"], target))),
            **{
                j: a[j].item()
                for j in ["sid", "seed", "t", "beta", "param", "surface"]
                if j in a
            },
        )
    )
table("fe_performance", perf)
table("key_results", rows)
table(
    "training_comparison",
    [
        r
        for r in rows
        if r["case"] in ["A", "B5", "C5"] or r["case"].startswith(("v", "d", "pair"))
    ],
)
table("updates", [read(p.stem) for p in sorted(P.glob("*_update.json"))])
table(
    "failure_cases",
    [dict(case=p.stem, reason=p.read_text()[-200:]) for p in P.glob("*.fail")],
)


a = plot()
for i, b in enumerate("ABC"):
    a.bar(
        np.arange(3) + (i - 1) * 0.25,
        [read("pair1.5_d" + str(j) + b)["norm"] for j in [306, 307, 308]],
        width=0.25,
        color=[navy, orange, teal][i],
        label=["基线", "普通微调", "物理微调"][i],
    )
a.set_xticks(range(3), ["306", "307", "308"])
a.set(xlabel="DDIM50 初始噪声种子", ylabel="末端三维误差（mm）", ylim=(0, 6.6))
a.legend(frameon=False, ncol=3, fontsize=12)
save("09_ddim")
