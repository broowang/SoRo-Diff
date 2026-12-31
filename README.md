# SoRo-Diff

给定软体执行器顶部参考点的三维目标位移（mm），通过条件扩散模型和 DDIM50 生成未充气结构的内、外壁 B 样条控制点。可选的 lab017 实验使用 TorchFEA 的实际响应梯度微调网络。

[数据与有限元交接](docs/handoff.md) · [模型原理与损失](docs/model.md) · [协作规范](CONTRIBUTING.md)

## 先验证环境

在仓库根目录执行。推荐 Python 3.11。只有基线训练和物理微调需要 Windows 与 CUDA，CPU 可运行核心测试和生成。请先按设备安装兼容的 PyTorch，再安装核心依赖。

~~~powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
~~~

核心测试无需私有数据。Git 仓库不包含原始样本、模型权重和实验输出。按[文件清单](docs/handoff.md)单独领取相应输入。

## 用已有权重生成

将 EMA 权重放到 checkpoints/selected_EMA.pt，将匹配的冻结统计量放到 data/。每次指定新的输出目录。

~~~powershell
python scripts/check_inputs.py generate --checkpoint checkpoints/selected_EMA.pt
python generate.py --device cpu --checkpoint checkpoints/selected_EMA.pt --normalizer data/normalizer_and_masks.npz --target 17.727169 -0.868031 0.019744 --seed 306 --output runs/example
~~~

物理微调的 B5.pt 或 C5.pt 使用 --weights model。默认使用 ema。输出 controls.npz 中的 outer_control_points 和 inner_control_points 分别为 80×48×3 和 74×24×3，单位 mm。raw_generation.npz 保存初始噪声和标准化输出，generation.json 记录参数。生成后需要另行验证实际响应。

## 从头训练基线

准备 data/ 下七个文件，激活 Windows CUDA 环境。固定监控噪声只需生成一次，恢复训练时复用同一文件。

~~~powershell
$env:SORO_RUN = 'runs/lab017'
python scripts/monitor_noise.py runs/lab017/config/monitor_noise.npz
python scripts/check_inputs.py train
python train.py --data data --monitor-noise runs/lab017/config/monitor_noise.npz --output runs/lab017/baseline
~~~

默认配置为 configs/train100.json，共 30000 步。baseline/training/ 下的 last.pt 用于续训，selected_EMA.pt 用于生成，checkpoint_010000.pt 是物理微调起点。暂停时创建 baseline/STOP_REQUESTED，恢复前移除该标记并重复训练命令。

## 代码导航

| 路径 | 用途 |
|---|---|
| train.py 和 generate.py | 基线训练和单目标生成 |
| diffusion_core/ | 数据适配、控制点解码、去噪网络、几何损失与训练 |
| diffusion_core/physics/ | 可选的 CPU 求解、伴随梯度、GPU 更新及配对评估 |
| experiments/ | 网格映射、历史算例复现、差分校验与绘图 |
| scripts/ 和 tests/ | 外部输入检查、监控噪声生成与核心测试 |

继续物理训练请按[交接指南](docs/handoff.md)依次运行 init、train、evaluate。当前高阶映射只验证了 lab017，完整生成的网格精度和跨目标收益仍待验证。
