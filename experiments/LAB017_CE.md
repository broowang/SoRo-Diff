# lab017 跨求解器验证和 bend10 对照

## lab017（orig_8886bde7874cceae09aa）

数据来源为仓库同级 lab017data 的 M/M、lab017/lab017、geometry/geometry。两份 complete_job.inp 的 SHA-256 与训练清单一致。第 18 轮内外壁控制点逐分量匹配。Abaqus 的 C10=0.241 MPa、D1=0.416666666667 MPa⁻¹ 对应 NeoHookean 的 μ=0.482 MPa、κ=4.8 MPa。内腔 6282 个受压面，包括两端盖。底面固定平移，顶面与 (0,0,80) mm 刚性耦合。Abaqus 大变形静力步 24 个增量至 0.06 MPa。本机由零位移直接求满载平衡，使用 TorchFEA 单元、材料、随动压力和自编分块组装与稀疏牛顿求解。对照基于合作者导出的 response.json 和 nodal_U.npz，未在本机调用 Abaqus。

|工况|全局 U (mm)|与 Abaqus 的三维差 (mm)|相对差|用时 (s)|
|---|---|---:|---:|---:|
|Abaqus 历史值|17.727169, -0.868031, 0.019744|0|0|—|
|原 C3D10 网格|17.727193, -0.868033, 0.019743|0.00002414|0.000136%|616|
|保留角节点和连接，全部边中点改为算术中点|16.950559, -0.834225, 0.115193|0.78318|4.413%|569|

原网格共 69628 单元，111106 节点。按节点编号逐个比较三维位移差的模，RMS 0.00001195 mm，95 分位 0.00002370 mm，最大 0.00006223 mm。95108 个边中点有 26507 个偏离直边中点超过 1e-7 mm。位置调整包含曲面投影及局部质量修复。两组对照只能量化所有中点调整的合计影响。

## bend10（orig_4eccebc8940d527f0067）

所有相对差均以各自训练标签的三维向量模为分母。采用相同的 NeoHookean 和 0.06 MPa。

|方案|单元数|U (mm)|与训练标签相对差|用时 (s)|
|---|---:|---|---:|---:|
|训练标签|—|27.047607, -0.459714, -3.255859|0|—|
|TorchfeaResults 原 C3D4|61345|12.414752, -0.174825, 0.306700|约 55.3%|—|
|C 原网格升阶直边 C3D10|61345|19.883060, -0.316267, -0.977921|27.60%|493|
|E 原始控制点重建 1 mm 直边 C3D10|61270|25.787300, -0.448553, -2.793165|4.93%|739|

C 和 E 受压面积分别为 2525.83 和 2660.27 mm²，腔体体积为 4391.18 和 4473.93 mm³。二者几何离散和网格拓扑不同，无法单独归因于面积。E 只测一档，未证明网格收敛。lab017 的对照不能代替 bend10 的原始 Abaqus 网格验证。保留历史标签，优先验证曲边 C3D10 的可微几何更新和梯度。

## 本机复现

在 SoRo-Diff 根目录运行。结果见 experiments/results 下的 bend10_C、bend10_E、lab017_original、lab017_straight 四份 JSON。运行命令会重新计算并更新同名结果。

~~~powershell
$p = 'python'  # Activate the CPU environment first
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OMP_NUM_THREADS = '4'
& $p -B -m experiments.ce test
& $p -B -m experiments.ce C
& $p -B -m experiments.ce E
& $p -B -m experiments.lab017 original
& $p -B -m experiments.lab017 straight
~~~
