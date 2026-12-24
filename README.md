# Python 仓库缺陷定位 Agent

基于 Qwen3-1.7B 的缺陷定位 Agent 根据故障报告检索 Python 仓库，输出需要修改的文件路径、类名和函数名。每个任务最多允许 6 次只读查询。训练采用强化学习，奖励由提交位置与实际改动位置的匹配程度决定。

在 SWE-smith 的 100 个验证任务上，标准 GSPO 在第 3,000 步取得最高平均奖励 1.3720，文件、模块和函数 F1 分别为 65.80%、49.93% 和 21.47%。GSPO（仅中心化）的最高平均奖励为 1.3458，出现在第 4,000 步，每题平均查询 2.32 次，比标准 GSPO 少 0.14 次。

## 验证结果

五组实验各训练 4,340 步，使用同一批来自 59 个仓库的验证题。训练集包含这些仓库的其他缺陷。每次评测对每题做一次贪心解码。

训练期间每 100 步评测一次，最后在第 4,340 步补测。每组从 44 次训练后评测中选出**平均奖励最高的一次**，同一行所有指标取自同一步。选步和评分使用同一验证集。

<!-- localization-scores -->
| 算法 | 步数 | 平均奖励 | 文件 F1 | 模块 F1 | 函数 F1 | 三级全对 | 提交率 | 平均查询次数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 训练前 | 0 | 0.5307 | 27.57% | 18.00% | 7.50% | 5 题 | 43% | 5.20 |
| 标准 GSPO | 3,000 | 1.3720 | 65.80% | 49.93% | 21.47% | 17 题 | 94% | 2.46 |
| GSPO（仅中心化） | 4,000 | 1.3458 | 65.50% | 48.70% | 20.38% | 15 题 | 94% | 2.32 |
| GRPO | 3,300 | 1.3003 | 64.97% | 47.10% | 17.97% | 12 题 | 96% | 3.27 |
| DAPO | 3,900 | 1.2843 | 65.90% | 46.23% | 16.30% | 12 题 | 95% | 3.02 |
| NGRPO | 4,100 | 1.0355 | 55.43% | 38.10% | 10.02% | 5 题 | 79% | 4.04 |
<!-- /localization-scores -->

两组 GSPO 在 90 道题上得分相同。标准 GSPO 在 6 道题上得分更高，GSPO（仅中心化）在 4 道题上得分更高。标准 GSPO 完全找对文件集合的 58 道题中，55 道有函数标注，其中 31 道未命中任何目标函数。

[最佳评测明细](results/best_validation.csv) · [各步平均奖励](results/comparison.md) · [逐题得分](results/task_scores.csv.gz) · [奖励分解](results/algorithm_comparison_best.png)

## 训练环境

训练集包含 [SWE-smith](https://huggingface.co/datasets/OpenHands/SWE-smith-py-code-search) 的 34,713 个任务。[工作区管理器](src/repository_workspace.py)在独立目录中应用缺陷补丁，生成各任务对应的仓库版本。补丁和标注保留在环境端，模型只接收故障描述及工具返回的内容。

[交互环境](src/agent_loop.py)提供目录浏览、文本搜索、符号查询、函数读取和按行读取五种操作。重复查询占用次数。`submit` 不占查询次数，提交成功后任务结束。

[奖励函数](src/environment.py)分别计算文件、模块和函数三个集合的 F1，三项之和为轨迹奖励，范围为 0 到 3。类方法的模块按所属类匹配，顶层函数按函数本身匹配。没有有效提交的轨迹得 0 分。

## 强化学习实验

训练使用 veRL FSDP2 更新 LoRA 参数，vLLM 生成多轮工具调用轨迹。每批 8 个任务，每个任务采样 8 条轨迹。五组实验共用同一套模型、工具和奖励函数。

| 方法 | 策略更新 |
|---|---|
| GRPO | 以同一任务的平均奖励为基线，逐 token 裁剪新旧策略的概率比。 |
| DAPO | 放宽裁剪上界，过滤组内奖励完全相同的任务并补充采样。 |
| 标准 GSPO | 以同题奖励的均值和标准差计算标准化优势，按整条轨迹裁剪概率比。 |
| GSPO（仅中心化） | 用每条轨迹的奖励减去同题平均奖励，直接将差值作为优势。 |
| [NGRPO](docs/ngrpo.md) | 计算组内均值和标准差时加入一个满分虚拟样本，参数更新只使用真实轨迹。 |

两组 GSPO 都用模型生成的各 token 概率比的几何平均值计算序列级概率比，裁剪区间为 `[0.9997, 1.0004]`。工具返回的源码仅作为上下文。两组的区别在于计算优势时是否除以同题奖励的标准差。[算法参数](docs/algorithm_comparison.md)

![五组算法的验证奖励曲线](results/reward_curves.png)

[训练前后对比](results/localization_before_after.png) · [检索与提交记录](results/cases.json)

## 单卡训练与检索开销

训练样本的初始提示词长度中位数为 1,206 个 token，最长为 13,321 个。工具返回的源码会进一步增加序列长度。[显存管理模块](src/memory_optimization.py)仅在序列超过 7,168 个 token 时，将前 21 层的部分中间张量暂存到 CPU。

源码检索按文件内容缓存 Python 语法树解析结果。用 GSPO（仅中心化）的[最后 500 条验证轨迹](docs/memory_optimization.md)回放工具调用时，将缓存容量从 256 条增至 2,048 条，解析次数从 10,590 次降至 9,758 次，工具返回内容和奖励保持一致。

## 运行

训练环境为 Linux、Python 3.10 和 CUDA，系统依赖包括 CUDA Toolkit、C++ 编译器、Git 和 ripgrep。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e '.[test]'
python -m pip install --no-build-isolation -r requirements-flash.txt
python -m pytest

python scripts/download_model.py
python scripts/download_tasks.py
python scripts/prepare_repositories.py --workers 4
python scripts/prepare_prompts.py
bash scripts/run_training.sh --algorithm gspo
```

[训练脚本](scripts/run_training.sh)每次运行一种算法。`--algorithm` 支持 `grpo`、`dapo`、`gspo_standard`、`gspo` 和 `ngrpo`。`gspo_standard` 对应标准 GSPO，`gspo` 对应 GSPO（仅中心化）。默认输出目录为 `runs/algorithm_comparison/<算法名>/`，可通过 `LOCALIZATION_RUN_DIR` 指定。重复运行从最近的完整断点恢复。

[任务划分](configs/task_split.json)固定了训练和验证样本的顺序。[仓库准备脚本](scripts/prepare_repositories.py)下载源码并校验缺陷补丁。多数仓库取默认分支，后续提交可能影响补丁的适用性。

<details>
<summary>案例回放、结果汇总与权重目录</summary>

已有案例和逐仓库统计仅依赖 Python 标准库。

```bash
python3 scripts/show_case.py a7edce830df85e2e
python3 scripts/show_case.py 10dbc91a38ca3714
python3 scripts/evaluate_by_repository.py --algorithm gspo_standard
```

```bash
# 根据已有指标绘图
python scripts/generate_report.py --plots-only

# 汇总本地训练记录
python scripts/summarize_validation.py
python scripts/generate_report.py
python scripts/export_task_scores.py
```

后两条命令读取五组验证记录并更新 `results/`。按仓库统计使用所选算法的第 0 步及最佳评测步。三个案例展示 GSPO（仅中心化）在第 0 步和第 4,000 步的检索过程。

[models/adapters/](models/adapters/) 按算法名存放 LoRA 配置。配套权重包保存的是各组第 4,340 步的参数。上表中的最佳步数只保留了评测记录。

</details>

[任务数据许可](third_party/task_data/LICENSE.md) · [Qwen3-1.7B 许可](models/Qwen3-1.7B/LICENSE)
