# muti-chase-legacy

> 多智能体追逃（pursuit / escape）研究代码的 **前三代归档**，整理为可复现的 GitHub 仓库形式。

本仓库包含 `code`、`code2`、`code3` 三代**核心可复现框架**，以及三代累计的 **184 份实验结果**。
保留的核心脚本按字节原样保留（仅移除 `__pycache__`），因此其内部的兄弟目录路径约定依然成立；
14 个诊断性 / 过时脚本已移除，详见「已移除的代码」一节。

---

## 这是什么

一个 MuJoCo 多智能体追逃任务：红色追捕者群（3 个）围捕一名蓝色逃跑者，
用 MAPPO（基于 Stable-Baselines3 PPO）训练。仓库按代际记录了这条研究线索：

| 代 | 目录 | 角色 | 环境 | 入口 |
| --- | --- | --- | --- | --- |
| v1 | `code/` | 训练**追捕者** | stage-35 课程 `MultiChaseMasterEnv` | `train.py` `test_matchup.py` `escape_policies.py` `test_train_rules.py` `test_aligned_env.py` |
| v2 | `code2/` | 训练**逃跑者** | `EscapeMasterEnv` + `EscapeCurriculum`，读取 `code/model` 的追捕者 | `train.py` `test_train_rules.py` |
| v3 | `code3/` | **64-ray LiDAR** 观测版，逃跑者与追捕者对齐训练 | `train.py` `pursuit_train.py` `transfer_checkpoint.py` | `transfer_checkpoint.py` `test_matchup.py` `test_lidar_env.py` `escape_policies.py` |

代际关系与依赖图见 [`docs/lineage.md`](docs/lineage.md)。

## 快速开始

```powershell
git clone <this-repo> muti-chase-legacy
cd muti-chase-legacy

# 需要 Python 3.9：NumPy 兼容层是 cp39 版本
conda create -n chase python=3.9 -y
conda activate chase
pip install -r requirements.txt

.\setup_env.ps1                     # 构建 NumPy 1.26 兼容层
python scripts\verify_env.py        # 环境自检
.\scripts\run_tests.ps1            # 跑三代契约测试（秒级）
```

完整复现流程见 [`docs/reproduction.md`](docs/reproduction.md)。

## 验证状态

本仓库在 Windows / Python 3.9.13 上实测通过：

| 检查项 | 结果 |
| --- | --- |
| `scripts/verify_env.py` | **PASS** — 0 failure / 0 warning |
| 全仓库 `compileall` 字节编译 | **PASS** — 60 个源文件全部通过 |
| `code2/test_train_rules.py` | **PASS** — 49 tests |
| `code3/test_lidar_env.py` | **PASS** — 5 tests |
| `code/test_train_rules.py` | **FAIL** — 17 tests，14 errors + 3 failures |
| `code/test_aligned_env.py` | **FAIL** — 4 tests，4 errors（引用了归档 `train.py` 中不存在的 `AlignedEscapePursuitVecEnv`） |
| `scripts/index_results.py` | **PASS** — 索引 184 份结果 |
| 端到端复现（全新 clone → 训练 → 评测 → 索引） | **PASS** — 见下 |
| 归档权重加载（112 个 NumPy 2.x `.pkl`） | **PASS** — 兼容别名已接入启动器 |

**端到端复现已实测通过**：对一份全新的 `git clone`，依次执行 `setup_env.ps1` →
`verify_env.py` → `run_tests.ps1` → 真实训练（code2 训出 `escape_repro_smoke_last.zip`）
→ v2→v3 LiDAR 权重迁移（`target_obs_dim=152`）→ 两代评测（各产出 JSON/CSV/PNG）→
重建索引（185 行 = 184 条归档结果 + 1 条新结果，归档行逐条未变）。
完整命令与实测耗时见 [`docs/reproduction.md`](docs/reproduction.md) 第 9 节。

v1 两个套件的失败是**归档本身既有的问题**：`code/test_train_rules.py` 与
`code/test_aligned_env.py` 都是对着比归档版 `code/train.py` 更新的代码写的——前者断言的
`blue_hit_reward_multiplier`、`BLUE_DAMAGE_PER_HIT`、`CLOSE_CONTACT_BLUE_HP`、
`surround_open_reward`、`set_vec_env_curriculum` 等符号，后者引用的
`AlignedEscapePursuitVecEnv` 类，在归档的 `code/train.py` 中都不存在。
在原始源码树里运行会得到**完全相同**的失败清单，因此这是归档的属性，而非本次整理引入的。
保留的代码逐字节未改；v2 / v3 是仍带绿色测试套件的两代。

## 已移除的代码

为让仓库只保留「核心可复现框架」，下列 **14 个脚本（共 5000 行）**已移除：

| 文件 | 行数 | 移除原因 |
| --- | ---: | --- |
| `code/diagnose_stage35.py` | 199 | 诊断脚本 |
| `code/record_v25_vs_fixed.py` | 243 | 一次性录制/对比脚本 |
| `code/test.py` | 417 | 旧的 viewer 交互式试玩脚本，已被 `test_matchup.py` 取代 |
| `code/train1.py` | 772 | 被 `code/train.py` 取代的早期训练脚本 |
| `code/train2.py` | 979 | 被 `code/train.py` 取代的早期训练脚本 |
| `code2/diagnose_escape_actions.py` | 247 | 诊断脚本 |
| `code2/diagnose_matchup.py` | 296 | 诊断脚本 |
| `code2/diagnose_open_direction.py` | 163 | 诊断脚本 |
| `code2/eval_teacher.py` | 159 | 教师策略评测脚本（教师实现本身在 `code2/train.py` 内） |
| `code2/evaluate_teacher.py` | 140 | 同上 |
| `code2/merge_matchup_results.py` | 370 | 结果合并后处理工具，不在流水线中 |
| `code2/test.py` | 206 | 旧的 viewer 交互式试玩脚本 |
| `code2/visualize.py` | 492 | 交互式可视化脚本 |
| `code3/diagnose_escape.py` | 317 | 诊断脚本 |

移除前已确认：

* **上游 `code4` 不依赖其中任何一个**（`code4` 只引用 `code/model`、`code2/train.py`、
  `code3/train.py`、`code3/model`、`code/test_matchup.py`——全部保留）；
* 被删文件在仓库内**零引用**（`train1`/`train2`/`visualize`/`merge_matchup_results` 无任何调用点）；
* 流水线 `scripts/reproduce_pipeline.ps1` 用到的脚本**全部保留**。

两点需要留意：

* **18 份归档结果失去了生成脚本**，但结果本身作为证据保留：`code/graph/**/matchup_stage35.json`
  （3 份，原由 `code/test.py` / `diagnose_stage35.py` 产出）、`code2/graph/*/teacher_eval.json`
  （5 份，原由 `evaluate_teacher.py` / `eval_teacher.py` 产出）、`code3/graph/*/diagnose_*.json`
  （10 份，原由 `code3/diagnose_escape.py` 产出）。它们无法再被重新生成。
* **`code3/experiment_snapshots/` 完整保留**：这 7 个快照目录带 `SOURCE_SHA256.json` /
  `MODEL_SHA256.json` 校验清单，清单按哈希引用其中的文件，删除其中任何一份都会让校验失效。

## 目录结构

```
muti-chase-legacy/
├── README.md                 本文件
├── LICENSE                   MIT
├── requirements.txt          固定版本依赖
├── setup_env.ps1             构建 NumPy 1.26 兼容层
├── run.ps1                   统一运行入口（注入 PYTHONPATH / 线程设置 / MuJoCo 先导入）
├── docs/
│   ├── lineage.md            三代血缘与路径约定
│   └── reproduction.md       逐步复现指南
├── scripts/
│   ├── _run.py               MuJoCo 优先导入 + NumPy 2.x pickle 兼容的脚本启动器
│   ├── numpy_pickle_compat.py NumPy 2.x 序列化权重在 1.26 下的别名桥接
│   ├── check_overlay.py      NumPy 兼容层探针
│   ├── verify_env.py         环境与路径契约自检
│   ├── index_results.py      扫描 graph/ 生成结果索引
│   ├── run_tests.ps1         三代单元测试入口
│   └── reproduce_pipeline.ps1 端到端复现流水线（默认 dry-run）
├── results/
│   ├── index.csv             184 条实验结果的结构化索引
│   └── index.md              同上的人类可读版本
├── code/                     v1（逐字节原样保留）
├── code2/                    v2（逐字节原样保留）
└── code3/                    v3（逐字节原样保留）
```

每个代目录内部结构一致：`*.py` 为源码，`model/` 为检查点（`.zip` 策略 + `.pkl` 归一化统计），
`graph/` 为该代的实验结果（JSON / CSV / PNG / LOG）。

## 环境要点

原始环境是 conda 的 `DQNFlappyBird`（Python 3.9.13）。有四个**必须保留**的环境细节：

1. **Python 3.9**。NumPy 兼容层是 `cp39` 构建，Python 3.10+ 无法导入。
2. **NumPy 1.26 覆盖层**。基础环境装的是 NumPy 2.x，其二进制布局与同环境下的
   TensorFlow 冲突。原项目因此用 `PYTHONPATH` 把 NumPy **1.26.4** 覆盖到基础环境之上。
   `setup_env.ps1` 会重建这一层，`run.ps1` 负责在每次运行时注入。
3. **MuJoCo 必须在 PyTorch 之前导入**。反过来会让 MuJoCo 的 DLL 初始化失败
   （`OSError: [WinError 1114]`）。多数归档脚本本来就先导入 `mujoco`，
   但 `code/test_train_rules.py` 不是——它先导入了 `stable_baselines3`（进而导入 torch）。
   `run.ps1` 统一通过 `scripts/_run.py` 启动，先导入 `mujoco` 再执行目标脚本。
4. **归档权重有 112/150 份是 NumPy 2.x 序列化的**。NumPy 2 把内部核心包从
   `numpy.core` 改名成 `numpy._core`，这些 `.pkl` 在 1.26 下会直接报
   `ModuleNotFoundError: No module named 'numpy._core.numeric'`。
   `scripts/numpy_pickle_compat.py` 做了别名桥接，`scripts/_run.py` 在执行前自动安装，
   因此**归档权重可以直接评测**，不必重新训练。

## 复现流程

```powershell
.\scripts\reproduce_pipeline.ps1              # 先看计划
.\scripts\reproduce_pipeline.ps1 -Execute     # 再真跑
```

流水线顺序固定（后一阶段依赖前一阶段的产物）：

| 阶段 | 目录 | 命令 | 产物 |
| --- | --- | --- | --- |
| 1 | `code` | `python train.py` | `code/model` 追捕者检查点 |
| 2 | `code2` | `python train.py` | `code2/model` 逃跑者检查点 |
| 3 | `code3` | `python transfer_checkpoint.py` | 把 code2 检查点搬到 64-ray LiDAR 观测布局 |
| 4 | `code3` | `python train.py` | `code3/model` LiDAR 逃跑者 |
| 5 | `code3` | `python pursuit_train.py` | `code3/model` LiDAR 追捕者 |
| 6 | 三代 | `python test_matchup.py` | `<代>/graph/` 下的对局结果 |
| 7 | 根 | `python scripts\index_results.py` | `results/index.csv` `results/index.md` |

固定设置：单线程 BLAS（`run.ps1` 已设）、`NUM_SIMS=8`、评测种子基址 `26210`。

## 实验结果

`scripts/index_results.py` 扫描三代的 `graph/` 目录，把 JSON / CSV / PNG 结果
整理成一张可检索的表（`results/index.csv`，共 184 条 JSON 结果）：

| 代 | 结果文件 | 实验组 | 累计回合 | `escaper_win_rate` 均值 |
| --- | ---: | ---: | ---: | ---: |
| `code` | 91 | 54 | 3443 | 0.2385 |
| `code2` | 47 | 31 | 1995 | 0.4046 |
| `code3` | 46 | 40 | 676 | 0.1366 |

> 最后一列是各结果文件 `escaper_win_rate` 字段的简单均值，混合了不同对局配置
> （逃跑者 vs 规则追捕者、追捕者 vs 固定逃跑者等），仅供快速横向参考；
> 逐条明细请看 `results/index.md`。

`code3/experiment_snapshots/` 另存了若干实验时刻的源码快照及其 SHA-256 清单
（`SOURCE_SHA256.json` / `MODEL_SHA256.json`），可用于核对某次实验究竟用的哪份代码与权重。

## 模型权重为什么不进 git

三个 `model/` 目录合计约 **444 MB**（157 个 `.zip` + 150 个 `.pkl`），属于可再生的派生产物：

* 它们**留在工作副本里**，克隆后可直接评测；
* 但**不纳入 git 追踪**，仓库因此保持在 ~15 MB，适合直接推送到 GitHub；
* 全新克隆需要按上面的流水线重跑阶段 1–5 重新生成。

如需直接评测而不重训，从本地备份恢复三个 `model/` 目录即可，
`scripts/verify_env.py` 会校验路径契约是否完好。

## 与上游 `code4` 的关系

`code4` 是本工作的后继版本，位于上级工程目录，并通过同样的 `PROJECT_DIR` 约定依赖这三代：

| `code4` 文件 | 依赖 |
| --- | --- |
| `code4/train.py` | `code/model`（追捕者检查点） |
| `code4/test_matchup.py` | `code3/train.py`、`code3/model` |
| `code4/transfer_checkpoint.py` | `code2/train.py`（默认 `--source-train`） |
| `code4/compare_code2_paired.py` | `code/test_matchup.py` |

**正因为如此，这里做的是"复制"而不是"移动"。** 上级目录中的 `code`、`code2`、`code3`
保持原样未动，`code4` 及其依赖链完全不受影响；本仓库则是一份自洽、逐字节一致的归档。
本仓库内的 `code`/`code2`/`code3` 目录名与层级也必须保持不变，否则这些脚本会找不到彼此。

## 已知限制

* 训练结果受 GPU 与线程调度影响，即使固定种子也无法保证跨机器逐位一致；
  仓库中的结果文件是基准参照。
* `code/train.py` 没有命令行参数，训练预算等常量写死在源码里（`TOTAL_TIMESTEPS = 1e12`，
  实际靠人工停止），改配置需要直接改源码。
* v1 的 `test_train_rules.py` 与 `test_aligned_env.py` 都与归档的 `code/train.py` 不同步，
  套件无法全绿（见"验证状态"）。
* 诊断性 / 过时脚本已从三代目录中移除，但它们产出的 18 份归档结果作为证据保留，
  已无法重新生成（见"已移除的代码"）。
* 部分源码与日志为 UTF-8 中文，用 GBK 工具读取会显示乱码（文件本身没有损坏）。
* `code2` 与 `code3` 的训练脚本都硬编码读取 `../code/model`，克隆后若单独缺这一层会直接报错。

## License

[MIT](LICENSE)

---

## English summary

`muti-chase-legacy` is a reproducible GitHub-style archive of the **first three
generations** of a multi-agent pursuit/escape research codebase (MuJoCo + MAPPO).
It contains:

* `code/` (v1) - trains the **pursuer** (stage-35 curriculum),
* `code2/` (v2) - trains the **escaper** against the pursuer from `code/model`,
* `code3/` (v3) - 64-ray **lidar** observation layout, with a checkpoint
  transfer step and an aligned lidar pursuer,
* `results/` - an auto-generated index over **184** experiment result files,
* `docs/`, `scripts/`, `setup_env.ps1`, `run.ps1` - the reproduction harness.

The three generation folders keep only the core pipeline scripts, and those are
preserved **byte-for-byte** because the scripts resolve each other through
`PROJECT_DIR`; renaming or re-nesting them breaks the pursuer-checkpoint
lookups. 14 diagnostic / superseded scripts (5000 lines) were removed; the
upstream `code4` does not depend on any of them.

Three environment details are load-bearing and are handled by the harness:

1. **Python 3.9** - the NumPy compatibility overlay is a `cp39` build.
2. **A NumPy 1.26.4 overlay** on `PYTHONPATH` - the base environment ships
   NumPy 2.x, which clashes with its TensorFlow stack. Note that 112 of the
   150 archived checkpoints were pickled under NumPy 2.x and need the
   compatibility alias of point 4.
3. **MuJoCo must be imported before PyTorch** - the opposite order makes the
   MuJoCo DLL fail to initialise on Windows (WinError 1114). `run.ps1`
   launches every script through `scripts/_run.py` to enforce this.

Verified on Windows / Python 3.9.13: `verify_env.py` passes, all retained
sources byte-compile, `code2` (49 tests) and `code3` (5 tests) suites are
green. Both v1 suites fail, identically to the original archive, because they
were written against a newer `train.py` than the one archived.

The end-to-end reproduction was exercised against a **fresh clone**: setup ->
env check -> unit tests -> real training run -> v2-to-v3 lidar checkpoint
transfer -> evaluation of both generations -> index rebuild (185 rows = the 184
archived results plus the newly produced one, archived rows unchanged).
See section 9 of [`docs/reproduction.md`](docs/reproduction.md) for the exact
commands and the measured wall-clock times.

Model checkpoints (~444 MB) are intentionally **not** tracked by git - they are
regenerated by the training stages - while all result artifacts are tracked.

The original folders were **copied, not moved**, so that `code4` in the parent
project (which loads `code/model`, `code3/train.py`, `code2/train.py` and
`code/test_matchup.py`) keeps working untouched.

See [`docs/lineage.md`](docs/lineage.md) and [`docs/reproduction.md`](docs/reproduction.md).
