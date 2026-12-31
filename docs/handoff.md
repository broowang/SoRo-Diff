# SoRo-Diff 交接指南

## 按任务领取文件

从仓库根目录执行命令。数据和模型按组内约定单独传递。只加载可信来源的 PyTorch 检查点。

| 任务 | 外部文件和目录 |
|---|---|
| 生成 | 匹配的模型权重和 data/normalizer_and_masks.npz |
| 基线训练 | 下列七个文件和固定监控噪声 |
| lab017 微调 | 基线数据、基线输出中的 config.json 和 training/checkpoint_010000.pt、下列 lab017 文件 |
| 历史对照 | 另需 lab017/lab017/response.json 和 nodal_U.npz |
| 旧版 bend10 实验 | 同级 TorchfeaResults/AI_Bend_T20260418_121703/log，仅用于历史对照 |

~~~text
data/
  controls_and_conditions.npz
  normalizer_and_masks.npz
  source_references.json
  split.json
  surface_supervision.npz
  train100_manifest.json
  val12_manifest.json
../lab017data/
  M/M/complete_job.inp
  M/M/mesh_arrays.npz
  lab017/lab017/complete_job.inp
  geometry/geometry/Surface-0_iter-18.npz
  geometry/geometry/Surface-1_iter-18.npz
~~~

控制点与位移按 sample_id 配对。冻结统计量、掩膜、样本顺序和划分应来自同一版本。检查工具只检查文件存在、非空和 JSON 语法。训练程序另行验证数据绑定、配置和监控噪声，旧断点包含原机器绝对路径与源码哈希。跨机器交接优先传递可推理的权重，勿直接改写绑定文件。若需精确续训，请保留原始工作目录和版本。

## 可微有限元实验

当前路径针对 orig_8886bde7874cceae09aa。固定拓扑由 lab017 提供，不能替换成另一结构的控制点直接运行。CPU 和 GPU 分时执行，控制点和伴随梯度通过文件交换。代码按 Windows 测试，需保留 Python 断言。

1. 先完成 README 中的基线训练，或取得包含原始 model 键的第 10000 步检查点和匹配配置。放入下方运行目录的 baseline 子目录。仅含 ema 的权重不能作为训练起点。
2. 在独立 Python 3.12 CPU 环境安装兼容的 CPU PyTorch、组内 TorchFEA 1.1.2 和 requirements-fe.txt。需要可用的 MKL/PARDISO，私有接口依赖 pypardiso 0.4.7。GPU 环境按 README 配置并安装 SciPy。按实际位置设置两个解释器。
3. 在根目录使用 PowerShell。以下路径对应两个本地虚拟环境。

~~~powershell
$env:SORO_GPU = (Resolve-Path .venv-gpu/Scripts/python.exe).Path
$env:SORO_CPU = (Resolve-Path .venv-fe/Scripts/python.exe).Path
$env:SORO_RUN = 'runs/lab017'
$env:SORO_LAB = '../lab017data'
& $env:SORO_CPU -m pip install -r requirements-fe.txt
& $env:SORO_CPU -c "import torchfea, gmsh, pypardiso"
& $env:SORO_GPU -c "import torch, scipy; assert torch.cuda.is_available()"
python scripts/check_inputs.py physics
python -m diffusion_core.physics.launch init
python -m diffusion_core.physics.launch train --first 1 --last 5
python -m diffusion_core.physics.launch evaluate
~~~

init 用 t=10、种子 323 导出 A 并冷启动求解。train 计算 B 普通组与 C 物理组，使用相同初始权重和噪声，每步均重新求解。可先运行到 --last 1，再以 --first 2 --last 5 接续。评估固定读取 B5、C5。默认运行目录为 runs/fe_6h，建议每次明确指定新目录。若中途失败，先归档失败步骤的所有文件，再从上一个两组均完整的步骤接续。原始底层模块和历史脚本可能覆盖同名结果，优先使用 launch。

| physics/ 文件 | 用途 |
|---|---|
| A.npz、B5.npz、C5.npz | 物理控制点和预测条件 |
| 同名 .json、.npy、*_X.npy | 位移、收敛与计时记录、节点位移场和参考坐标 |
| *_g.npz、*_update.json | 控制点梯度与优化日志 |
| B5.pt、C5.pt | 使用 generate.py --weights model 推理 |
| v326*、v331* | 同目标的新噪声复测 |
| d306* 至 d308*、pair1.5_* | 完整 DDIM50 的独立与共用拓扑评估 |
| *.fail | 网格或求解失败。评估会保留失败并继续，请单独统计 |

## 已有证据和限制

lab017 使用 NeoHookean，μ 为 0.482 MPa，κ 为 4.8 MPa。底面固定 XYZ，顶部刚性耦合，内腔单步 0.06 MPa。目标取全局参考点三维平移，单位 mm。物理损失为位移误差平方和除以 100 mm²，梯度权重按原始梯度范数的 10% 调整。

历史五步结果中 A、B、C 的误差分别为 0.84321、0.84311、0.83274 mm。噪声经过网格筛选，结果只覆盖一个目标。DDIM50 对重划网格敏感，真实几何在两档粗网格下均有校准失败，跨目标效果待验证。

[初期研究](../experiments/REPORT.md)、[材料与网格对照](../experiments/LAB017_CE.md)、[梯度验证](../experiments/CHAIN_REPORT.md) 按研究阶段阅读。早期材料和训练计划以当时实验为准。experiments/meeting.py 依赖完整历史结果、原始位移场及训练日志，仅用于复绘历史图表。

独立的 diffusion_ema20000/mesh 包有 7 个 Python 文件与其配置记录的 SHA-256 不匹配。该包及附带权重保留在本地，未纳入版本控制。请向提供方取得匹配版本后再验证。当前 lab017 固定拓扑工作流不依赖该包。
