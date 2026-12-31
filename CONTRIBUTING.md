# 协作约定

从更新后的 main 新建各自的功能分支。一次 PR 集中处理一个问题，请另一位同学检查改动、测试和实验结论。

~~~bash
git switch main
git pull --ff-only
git switch -c feature/physics-validation
python -m unittest discover -s tests -v
git status --short
~~~

按文件暂存，提交前查看 git diff --cached --stat 和 git diff --cached --check。权重、原始数据、求解输出和个人环境留在本地。避免强制添加被忽略的实验文件。已有目录下的训练恢复绑定源码和绝对路径，修改前保留对应版本。

PR 中写明修改目标、复现命令和通过的检查。涉及算法时记录数据版本、模型步数、权重类型、训练与评估种子。涉及有限元时另写材料、压力、网格、坐标系、收敛率及失败样本。区分低噪声重建、自由生成和跨目标测试。

默认测试只依赖核心环境。需要协作者提供的文件见 [交接指南](docs/handoff.md)。
