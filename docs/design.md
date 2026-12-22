# 设计细节手册

> 本文是 [`README.md`](../README.md) 的展开版：README 讲**结论与叙事**，本文讲**机制与常数**。
> 全部数值都来自归档源码，标注了文件与行号，便于核对。

---

## 1 · 观测布局详解

### 1.1 v1 追捕者 · 95 维（`code/train.py`）

```python
# code/train.py:29-40
MAX_OBSTACLES = 12
NUM_AGENTS = 3
LIDAR_RAYS = 16
LOCAL_DIM = 3 + 3 + 3 + 2 + LIDAR_RAYS + 6 + 2
GLOBAL_DIM = (NUM_AGENTS * 6) + 6 + (MAX_OBSTACLES * 3)
TOTAL_OBS_DIM = LOCAL_DIM + GLOBAL_DIM      # 95
```

组装方式见 `code/train.py:331` 的 `_get_obs()`：

```python
red_s   = [concat(xpos[rid], cvel[rid][:3]) for rid in self.red_ids]   # 3 x 6 = 18
blue_s  = concat(xpos[blue_id], cvel[blue_id][:3])                     # 6
obs_s   = concat([xpos[bid] for bid in self.obs_ids])                  # 12 x 3 = 36
global_state = concat(red_s + [blue_s] + [obs_s])                      # 60
```

| 段 | 维数 | 内容 | 归一化 |
| --- | ---: | --- | --- |
| 局部 | 3 | 蓝球相对位置 | `/10` |
| 局部 | 3 | 蓝球相对速度 | `/5` |
| 局部 | 3 | 自身线速度 | 原始 |
| 局部 | 2 | 蓝球距离、回合进度 | `/10`、`step/MAX_STEPS` |
| 局部 | 16 | LiDAR | 原始 |
| 局部 | 6 | 2 名队友相对位置（阵亡记为 `(0,0,-5)`） | `/10` |
| 局部 | 2 | 朝向 sin/cos | 单位化 |
| 全局 | 18 | 3 个红球 pos+vel | 原始 |
| **全局** | **6** | **蓝球 pos+vel** | 原始 |
| 全局 | 36 | 12 个障碍 pos | 原始 |

**问题所在**：全局段里那 6 维把蓝球的世界坐标直接交给了追捕者，
于是「搜索」在观测层面不存在，追捕者退化为纯追击控制问题。

### 1.2 v2 逃逸者 · 104 维（`code2/train.py`）

```python
# code2/train.py:153-168
LIDAR_RAYS = 16
BLUE_LOCAL_DIM  = 3 + 3*NUM_AGENTS + 3*NUM_AGENTS + NUM_AGENTS + NUM_AGENTS + LIDAR_RAYS + 1 + 4 + 2   # 50
BLUE_GLOBAL_DIM = NUM_AGENTS * 6 + MAX_OBSTACLES * 3                                                # 54
BLUE_TOTAL_OBS_DIM = BLUE_LOCAL_DIM + BLUE_GLOBAL_DIM                                                # 104
RED_LOCAL_DIM  = 3 + 3 + 3 + 2 + LIDAR_RAYS + 6 + 2     # 35
RED_GLOBAL_DIM = NUM_AGENTS * 6 + 6 + MAX_OBSTACLES * 3  # 60
RED_TOTAL_OBS_DIM = RED_LOCAL_DIM + RED_GLOBAL_DIM     # 95
```

v2 的追捕者观测**与 v1 完全相同**（仍是全局 95 维）。变化的是训练对象：
这一代开始训**逃逸者**，而逃逸者被放进了一个能看到全局状态的观测里。
这符合任务设定——逃逸者掌握全局信息是合理的，**不合理的是追捕者也掌握**。

v2 还新增了 `BLUE_HP_INDEX`（HP 槽位）与边界距离段（4 维）。

### 1.3 v3 逃逸者 · 152 维（`code3/train.py`）

```python
# code3/train.py:153-165
LIDAR_RAYS = 64
BLUE_LOCAL_DIM  = 3 + 3*NUM_AGENTS + 3*NUM_AGENTS + NUM_AGENTS + NUM_AGENTS + LIDAR_RAYS + 1 + 4 + 2   # 98
BLUE_GLOBAL_DIM = NUM_AGENTS * 6 + MAX_OBSTACLES * 3                                                # 54
BLUE_TOTAL_OBS_DIM = BLUE_LOCAL_DIM + BLUE_GLOBAL_DIM                                                # 152
```

相对 v2，逃逸者观测只增加了**雷达射线数**（16 → 64，+48 维），其余不变。
逃逸者仍然掌握全局状态（54 维全局段），这是设计使然。

### 1.4 v3 追捕者 · 85 维（`code3/pursuit_train.py`）

```python
# code3/pursuit_train.py:52-67
LIDAR_RAYS = 64
BLUE_TRACK_MEMORY_STEPS = 100
LOCAL_DIM = (
    3
    + 3 * (NUM_AGENTS - 1)      # 6   队友相对位置
    + 2                          # 朝向 sin/cos
    + 1                          # 时间进度
    + LIDAR_RAYS                 # 64  雷达
    + 1                          # 蓝球可见标志
    + 3                          # 记忆相对位置
    + 3                          # 记忆相对速度
    + 1                          # 记忆距离
    + 1                          # 记忆年龄
)
GLOBAL_DIM = 0
TOTAL_OBS_DIM = LOCAL_DIM        # 85
```

索引定义在 `code3/train.py:170-179`：

```python
RED_LIDAR_START      = 3 + 3 * (NUM_AGENTS - 1) + 2 + 1
RED_LIDAR_END        = RED_LIDAR_START + LIDAR_RAYS
RED_BLUE_VISIBLE_INDEX = RED_LIDAR_END
RED_BLUE_REL_START  = RED_BLUE_VISIBLE_INDEX + 1
RED_BLUE_REL_END    = RED_BLUE_REL_START + 3
RED_BLUE_VEL_START  = RED_BLUE_REL_END
RED_BLUE_VEL_END    = RED_BLUE_VEL_START + 3
RED_BLUE_DIST_INDEX = RED_BLUE_VEL_END
RED_MEMORY_AGE_INDEX = RED_BLUE_DIST_INDEX + 1
RED_TOTAL_OBS_DIM   = RED_MEMORY_AGE_INDEX + 1
```

**记忆机制**：

| 量 | 含义 |
| --- | --- |
| 可见标志 | 本步 LiDAR 是否命中蓝球 |
| 记忆相对位置 / 速度 / 距离 | 最近一次可见时蓝球相对本体的位姿 |
| 记忆年龄 | 距最近一次可见过去了多少步 |
| `BLUE_TRACK_MEMORY_STEPS` | 记忆有效期 100 步，超时判定目标丢失 |

首次发现时位置会被广播给队友（三红球共享），之后失去视线则靠上述记忆继续跟踪。
设计意图写在 `code3/train.py:151` 的注释里：

```python
# A 64-ray sensor is dense enough that a visible blue sphere can actually be
# detected without handing the pursuer its global position.
```

**契约由测试钉死**（`code3/test_lidar_env.py:62-63`）：

```python
self.assertEqual(train.RED_TOTAL_OBS_DIM, 85)
self.assertFalse(hasattr(train, "RED_GLOBAL_DIM"))
```

### 1.5 射线数为什么从 16 变成 64

| | v1 / v2 | v3 |
| --- | ---: | ---: |
| 射线数 | 16 | **64** |
| 角分辨率 | 22.5° | 5.6° |
| 最远射程 | `LIDAR_MAX_RANGE = 10.0` | 10.0 |

16 条射线在 3 米外的横向分辨率约 1.2 m，与球体直径（`AGENT_RADIUS = 0.35`）同量级，
无法稳定判定「视锥内是否有蓝色球体」。64 条射线把这一判定变成可靠操作，
**这才让「不提供全局坐标」成为一个可行的选项**——观测维度的这次扩张，
不是单纯的加维度，而是**为信息结构降级做的必要铺垫**。

---

## 2 · 对手池：确定性配额循环

### 2.1 算法（`code2/train.py:68`）

```python
class StratifiedPolicySampler:
    """Thread-safe quota scheduler for pursuer-policy mixtures."""

    def __init__(self, modes, probabilities, cycle_steps, seed=0):
        self.modes = tuple(modes)
        probs = np.asarray(probabilities, dtype=np.float64)
        if len(self.modes) != len(probs):
            raise ValueError("Policy modes and probabilities must align")
        if cycle_steps <= 0:
            raise ValueError("cycle_steps must be positive")
        if np.any(probs < 0.0) or probs.sum() <= 0.0:
            raise ValueError("Policy probabilities must be non-negative")

        probs = probs / probs.sum()
        raw = probs * cycle_steps
        quotas = np.floor(raw).astype(np.int64)
        remainder = cycle_steps - int(quotas.sum())
        if remainder > 0:
            order = np.argsort(-(raw - quotas), kind="stable")
            quotas[order[:remainder]] += 1

        events = []
        for idx, quota in enumerate(quotas):
            for slot in range(int(quota)):
                position = (slot + 0.5) / max(1, int(quota))
                events.append((position, idx))
        events.sort(key=lambda item: (item[0], item[1]))
        self.cycle = tuple(self.modes[idx] for _, idx in events)

        self._rng = np.random.default_rng(seed)
        self._cursor = int(self._rng.integers(0, len(self.cycle)))
        self._lock = threading.Lock()
        self.counts = {mode: 0 for mode in self.modes}

    def next(self):
        with self._lock:
            mode = self.cycle[self._cursor]
            self._cursor = (self._cursor + 1) % len(self.cycle)
            self.counts[mode] += 1
            return mode
```

三步：

1. **最大余数法**：`floor` 取整后把余数按小数部分从大到小补给前 `remainder` 个模式，
   保证每个模式的配额之和恰好等于 `cycle_steps`。
2. **均匀插值**：模式 `idx` 的第 `slot` 个名额被放在周期位置 `(slot + 0.5) / quota`，
   于是同类对手在整个周期里**均匀铺开**而不是挤在一段。
3. **排序成环**：按位置排序得到一个确定的 `cycle` 序列，游标从随机起点开始推进。

### 2.2 为什么不是每回合随机抽样

随机抽样在长训练里会有两个问题：

* 某类对手可能在连续几万步里一次都没被采到，**它的梯度信号缺失**，
  策略在该类对手上悄悄退化；
* 复现训练时，对手暴露比例不可控，两次运行的差异无法归因。

配额循环把「暴露比例」变成一个**精确的、可审计的常量**，
同时保留了起点随机性。`USE_STRATIFIED_POLICIES = True` 是默认开关。

### 2.3 三代的对手池配置

| 训练目标 | 常量组 | 学习型 | 规则 | 固定 | 随机 |
| --- | --- | ---: | ---: | ---: | ---: |
| v2 训蓝 | `code2/train.py:53-56` | MAPPO 0.30 | 0.15 | 0.55 | 0.0 |
| v3 训蓝 | `code3/train.py:51-54` | MAPPO 0.00 | 0.45 | 0.55 | 0.0 |
| v3 训红 | `code3/pursuit_train.py:87-89` | 逃逸 MAPPO 0.00 | 0.45 | 0.55 | — |

v3 两侧的**学习型对手概率都被置 0**：追捕者改用 LiDAR 非全局观测单独训练，
逃逸者无法在训练中直接喂到同一个追捕者；追捕者则靠课程里的 `escape_probability`
（stage 21→35 从 0.00 递增到 0.50）逐步引入学习型逃逸者。

---

## 3 · 场景模式与回合采样

```python
# code2/train.py:988
SCENARIO_MODES = ("mixed", "normal", "pressure", "post_hit", "corner")
```

### 3.1 采样概率（`code2/train.py`）

| 常量 | 值 | 含义 |
| --- | ---: | --- |
| `PRESSURE_TRAIN_PROB` | 0.55 | 高压开局占比 |
| `POST_HIT_TRAIN_PROB` | 0.20 | 首击后恢复场景占比 |
| `CORNER_TRAIN_PROB` | 0.20 | 墙角场景占比 |

`mixed` 模式下按上表分配场景；`normal` 之外的具体场景都要求 `num_reds >= 3`
（红球数不足时退化到常规开局）。

### 3.2 各场景的构造

| 场景 | 构造函数 | 做法 |
| --- | --- | --- |
| 常规 | `_sample_uniform_red_starts` | 均匀采样起点，保证与蓝球距离 > `MIN_START_DISTANCE` |
| 高压 | `_reset_pressure_scenario` | 红球压近；结束无敌步在 `(12, 28)` 区间随机 |
| 首击后 | `_reset_post_hit_scenario` | 起始 HP = `BLUE_MAX_HP - 2 * BLUE_DAMAGE_PER_HIT`；无敌步在 `(1, BLUE_INVULN_STEPS+1)` |
| 墙角 | `_reset_corner_scenario` | 把逃逸者逼向墙角，限制可用逃逸方向 |

### 3.3 首击后场景的额外采样（`code3/train.py`）

```python
POST_HIT_TRAIN_STEP_RANGE = (150, 451)
POST_HIT_TRAIN_RING = (0.82, 1.15, 1.55)
POST_HIT_TRAIN_ANGLE_JITTER = 12.0
POST_HIT_TRAIN_OBS_REDUCTION = 3
POST_HIT_TRAIN_RING_PROFILES = (...)
POST_HIT_TRAIN_PROFILE_PROBS = (0.35, 0.35, 0.30)
```

即：**回合步数**（150–450）、**红球环半径档位**、**环上角度抖动**、**障碍数削减**、
**三档场景 profile 的混合概率**。这让「首击后恢复」这个最难泛化的阶段获得足够密度的训练信号。

---

## 4 · 两套课程

### 4.1 逃逸课程 `EscapeCurriculum`（`code2/train.py` / `code3/train.py`）

配置元组含义：`(蓝速比, 红球数, 观测缩减 α, 障碍数, 晋级阈值)`。

| stage | 蓝速比 | 红球数 | α | 障碍数 | 晋级阈值 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.50 | 1 | 1.00 | 4 | 0.90 |
| 2 | 1.30 | 2 | 1.00 | 5 | 0.85 |
| 3 | 1.30 | 3 | 0.90 | 5 | 0.80 |
| 3.5 | 1.22 | 3 | 0.85 | 5 | 0.77 |
| 3.75 | 1.18 | 3 | 0.82 | 5 | 0.76 |
| 4 | 1.15 | 3 | 0.80 | 5 | 0.74 |
| 4.5 | 1.08 | 3 | 0.65 | 5 | 0.72 |
| 4.75 | 1.04 | 3 | 0.58 | 5 | 0.71 |
| 4.9 | 1.10 | 3 | 0.56 | 5 | 0.705 |
| 5 | 1.10 | 3 | 0.55 | 5 | 0.70 |
| 5.25 | 1.10 | 3 | 0.50 | 6 | 0.67 |
| 5.5 | 1.10 | 3 | 0.45 | 6 | 0.64 |
| 5.75 | 1.10 | 3 | 0.38 | 7 | 0.62 |
| 6 | 1.10 | 3 | 0.30 | 7 | 0.60 |
| 7 | 1.10 | 3 | 0.10 | 7 | 0.55 |
| 8 | 1.00 | 3 | 0.00 | 8 | 0.50 |
| 9 | 1.00 | 3 | 0.00 | 8 | 0.50 |

另有 `get_blocked_reward_enabled()`：stage ≥ 3 才启用受阻奖励。

**课程形状**：前期靠速度优势（1.50×）和少红球（1 个）建立基本逃逸能力，
再逐段削掉速度优势、加红球、减观测、加障碍，
最后在 stage 8–9 落到**与追捕者同速、3 红球、无观测削减、8 障碍**的终局配置。

### 4.2 追捕课程 `CurriculumManager`（`code3/pursuit_train.py:514`）

配置元组含义：`(蓝球移动, 障碍数, 初始间距, 捕获半径, 蓝速比, 逃逸概率)`。

| stage | 蓝球移动 | 障碍数 | 初始间距 (m) | 捕获半径 (m) | 蓝速比 | 逃逸对手概率 |
| ---: | :-: | ---: | ---: | ---: | ---: | ---: |
| 21 | True | 3 | 5.5 | 1.55 | 0.45 | 0.00 |
| 22 | True | 4 | 5.2 | 1.50 | 0.50 | 0.00 |
| 23 | True | 4 | 5.0 | 1.48 | 0.55 | 0.00 |
| 24 | True | 5 | 4.8 | 1.45 | 0.60 | 0.00 |
| 25 | True | 5 | 4.6 | 1.42 | 0.65 | 0.00 |
| 26 | True | 6 | 4.5 | 1.38 | 0.70 | 0.00 |
| 27 | True | 6 | 4.4 | 1.35 | 0.75 | 0.15 |
| 28 | True | 7 | 4.2 | 1.32 | 0.80 | 0.20 |
| 29 | True | 7 | 4.1 | 1.28 | 0.85 | 0.25 |
| 30 | True | 8 | 4.0 | 1.25 | 0.88 | 0.30 |
| 31 | True | 8 | 3.9 | 1.22 | 0.90 | 0.35 |
| 32 | True | 8 | 3.8 | 1.20 | 0.92 | 0.40 |
| 33 | True | 8 | 3.7 | 1.17 | 0.94 | 0.45 |
| 34 | True | 8 | 3.6 | 1.14 | 0.97 | 0.50 |
| 35 | True | 8 | 3.5 | 1.10 | 1.00 | 0.50 |

**课程形状**：追捕侧从「远距离、小捕获半径、慢蓝球、纯手工对手」起步，
一路收紧到「近距离、小捕获半径、同速蓝球、50% 学习型逃逸者」。
`escape_probability` 在 stage 27 才开始从 0 抬起来，是**追捕者第一次面对会躲的对手**。

### 4.3 逃逸课程晋级判据

```python
TARGET_CONSECUTIVE_EVALS = 3

# 源码注释：晋级判定使用 non_corner_sr（避免墙角场景污染）
judge_sr = rule_non_corner if isfinite(rule_non_corner) else (rule_sr if isfinite(rule_sr) else non_corner_sr)
mappo_ok = (not isfinite(mappo_sr)) or (mappo_sr >= 0.40)

if judge_sr >= threshold and mappo_ok:
    self.consecutive_success += 1
    if self.consecutive_success >= TARGET_CONSECUTIVE_EVALS:
        # 保存 stage best checkpoint
```

即：**连续 3 次**评估达标（判据用剔除墙角后的胜率）才晋级到下一阶段。
墙角落败是合法的（策略可能确实解不开墙角），但不能拿它当晋级依据。

---

## 5 · 奖励清单

以下按源码里的奖励函数组织，括号内是 `code3/train.py` 的行号。

### 5.1 通用项

| 项 | 常量 | 值 | 语义 |
| --- | --- | ---: | --- |
| 逃逸距离 | `BLUE_ESCAPE_COEF` | 0.20 | 与最近红球距离 |
| 横向绕行 | `BLUE_LATERAL_COEF` | 0.12 | 垂直于最近红球连线的速度分量（`blue_lateral_speed`） |
| 安全平衡 | `BLUE_SAFETY_BALANCE_COEF` | 0.08 | 安全与收益的折中 |
| 开阔占比 | `BLUE_OPEN_FRACTION_COEF` | 0.15 | 可用开阔方向占比 |
| 被围惩罚 | `BLUE_ENCIRCLE_PENALTY` / `BLUE_ENCIRCLE_THRESHOLD` | 0.80 / 0.30 | 围堵程度超过阈值时的惩罚 |
| 受阻惩罚 | `BLUE_BLOCKED_COEF` / `BLUE_BLOCKED_EVENT_BONUS` | 0.08 / 0.15 | 被逼入死角 |
| 受阻紧急缩放 | `BLUE_BLOCKED_EMERGENCY_SCALE` | 1.5 | 极端受阻时惩罚放大 |
| 碰撞 / 停滞 | `BLUE_COLLISION_PENALTY` / `BLUE_STALL_PENALTY` | 2.00 / 0.30 | |
| 存活 / 被捕 | `BLUE_SURVIVAL_BONUS` / `BLUE_CAPTURE_PENALTY` | 200 / 200 | 终局 |
| 生存基线 | `BLUE_SURVIVAL_BASE` / `BLUE_SURVIVAL_SLOPE` | 0.10 / 0.40 | 随时间递增的生存势 |

### 5.2 恢复阶段（`code3/train.py:287-400`）

`blue_post_hit_evasion_reward(min_dist, invuln_counter, radial_escape_delta)`：

```python
separation_ratio = (min_dist - SEPARATION_TARGET_DIST) / (POST_HIT_EVASION_RADIUS - SEPARATION_TARGET_DIST)
separation_reward = POST_HIT_EVASION_COEF * clip(separation_ratio, 0, 1)
radial_reward    = POST_HIT_RADIAL_COEF * clip(radial_escape_delta / (BLUE_SPEED_LIMIT*DT), -1, 1)
contact_penalty  = POST_HIT_CONTACT_PENALTY if min_dist <= POST_HIT_CONTACT_RADIUS else 0
return separation_reward + radial_reward - contact_penalty
```

常量：`SEPARATION_TARGET_DIST = 0.80`、`POST_HIT_EVASION_RADIUS = 1.45`、
`POST_HIT_CONTACT_RADIUS = 0.82`、`POST_HIT_CONTACT_PENALTY = 0.30`、
`POST_HIT_EVASION_COEF = 0.60`、`POST_HIT_RADIAL_COEF = 0.25`。
只在 `invuln_counter > 0`（即刚被命中后的无敌窗口）生效。

`blue_post_hit_cooldown_bonus(min_dist)`：无敌结束时若已拉开距离则给奖励，
区间 `POST_HIT_COOLDOWN_PARTIAL_DIST = 0.85` → `POST_HIT_COOLDOWN_SAFE_DIST = 1.45`，
满额 `POST_HIT_COOLDOWN_BONUS = 20`。

`blue_contact_margin_reward(min_dist)`——**故意做成单边奖励**，源码注释解释了原因：

```python
"""Reward staying outside the pursuer contact envelope.

This is deliberately one-sided. A negative per-step penalty near a
pursuer can make an early capture cheaper than surviving and accumulating
that penalty for hundreds of steps.
"""
```

这是一个很典型的**奖励整形陷阱**：若靠近追捕者每步都罚分，
「早被抓住一次」反而比「硬撑几百步」便宜。改成单边后，靠近不再有负收益，
只有拉开距离才给正奖励。区间 `BLUE_CONTACT_MARGIN_START = 1.15` → `BLUE_CONTACT_MARGIN_TARGET = 1.70`，
系数 `BLUE_CONTACT_MARGIN_COEF = 0.10`。

`blue_near_miss_bonus(previous_min_dist, min_dist, contact_occurred)`：
上一帧距离 < `BLUE_NEAR_MISS_EXIT_DIST = 1.35`、本帧 ≥ 1.35 且**没有发生接触**时，
给 `BLUE_NEAR_MISS_BONUS = 2`——奖励「干净地脱离接触包络」而不是「擦到又被弹开」。

`blue_post_hit_evasion_reward` 之外还有 `POST_HIT_NEAREST_RADIAL_COEF = 0.35`
（针对最近的那一个红球单独计径向）与 `POST_HIT_WALL_PENALTY_SCALE = 0.35`
（贴墙惩罚缩放）。

### 5.3 可选奖励项（默认关闭，CLI 可开）

| 项 | 常量 | 扫描射线 |
| --- | --- | ---: |
| 开阔方向 | `BLUE_OPEN_DIRECTION_WEIGHT` / `_PENALTY_WEIGHT` / `_PROGRESS_WEIGHT` | `BLUE_OPEN_DIRECTION_SCAN_RAYS = 32` |
| 中心奖励 | `BLUE_CENTER_REWARD_WEIGHT`（半径 3.0） | — |
| 垂直脱困 | `BLUE_VERTICAL_EVASION_WEIGHT`（激活距离 2.20） | — |
| 垂直安全脱困 | `BLUE_VERTICAL_SAFE_EVASION_WEIGHT`（压力阈值 0.30） | — |
| 边界惩罚 | `BLUE_VERTICAL_BOUNDARY_PENALTY_WEIGHT`（危险距离 0.85） | — |
| 紧急突围 | `BLUE_EMERGENCY_BREAKOUT_WEIGHT`（激活距离 1.25） | — |

全部默认 0.0，通过 `--blue-open-direction-weight`、`--blue-breakout-weight` 等参数打开。
把它们做成开关而不是删掉，是为了保留「该不该加开阔方向奖励」这个实验空间。

---

## 6 · 安全投影

```python
# code/train.py:75-77 / code2/train.py:174-176 / code3/train.py
SAFETY_WARN_CLEARANCE = 1.00
SAFETY_CONTACT_CLEARANCE = 0.05     # code/train.py 里是 0.12
SAFETY_INFLUENCE_RANGE = 0.30       # code/train.py 里是 0.4
```

速度指令写入 MuJoCo 之前会过 `_project_velocity_against_surfaces`：

* 对**墙 / 天花板 / 地板 / 障碍 / 队友**分别求最小间距（`clearance`）与法线；
* `clearance <= SAFETY_CONTACT_CLEARANCE` → 视为接触，强力回退；
* `clearance <= SAFETY_INFLUENCE_RANGE` → 按间距比例施加影响力；
* `clearance > SAFETY_WARN_CLEARANCE` → 不干预。

队友表面按 `dist - 2 * AGENT_RADIUS` 计算，即两个球心距减去两个半径。

---

## 7 · DAgger 教师蒸馏

逃逸侧除了 PPO，还有一条**规则教师 → 学生**的行为克隆通道（`--teacher-bc`）。

| 常量 | v2 / v3 逃逸 | v3 追捕 |
| --- | ---: | ---: |
| `TEACHER_BC_ENABLED` | True | True |
| `TEACHER_BC_EPOCHS` | 4 | **8** |
| `TEACHER_BC_BATCH_SIZE` | 512 | 1 024 |
| `TEACHER_BC_LR` | 1.0e-4 | — |
| `TEACHER_BC_WEIGHT` | 1.0 | — |
| `TEACHER_BC_INTERVAL_UPDATES` | 4 | — |
| `TEACHER_BC_MIN_SAMPLES` | 2 048 | — |
| `TEACHER_BC_BUFFER_MAX_SAMPLES` | 65 536 | — |

测试里还钉了一条不变量（`code2/test_train_rules.py:1014-1015`）：

```python
self.assertGreater(train.TEACHER_PRETRAIN_LR, train.TEACHER_BC_LR)
self.assertLessEqual(train.TEACHER_BC_INTERVAL_UPDATES, 8)
```

即：教师**预训练**的学习率必须高于蒸馏阶段的学习率（蒸馏是拟合，不应再做大步更新），
且蒸馏间隔不能太密（否则学生过拟合教师、失去探索）。

教师策略实现就在 `train.py` 内，因此**手工基线既是评测对照组，也是可蒸馏的教师**——
同一套规则逻辑复用两处，避免了「评测基线」和「训练教师」两套代码漂移。

---

## 8 · 评价门控

```python
# code2/train.py:1080, 1103-1113
CHECKPOINT_MIN_OVERALL_RATE = 0.45
CHECKPOINT_POLICY_MIN_RATES = {"mappo": 0.35, "rule": 0.50, "fixed": 0.65}

# code3/pursuit_train.py:254
CHECKPOINT_MIN_OVERALL_RATE = 0.65
```

判定逻辑（`code2/train.py:4865-4885`）：

```python
min_rate_failures = [f"{mode}={rate*100:.1f}%<{min_rate*100:.0f}%"
                      for mode, min_rate in CHECKPOINT_POLICY_MIN_RATES.items()
                      if count > 0 and isfinite(rate) and rate < min_rate]

checkpoint_eligible = (robust_sr >= CHECKPOINT_MIN_OVERALL_RATE
                        and not min_rate_failures)
```

`robust_sr` 是各对手组胜率的**最小值**（最差组）。三层含义：

1. **不只看平均**——平均分高但某一类对手上崩掉的策略不予保留；
2. **分对手设下限**——`mappo` 0.35 / `rule` 0.50 / `fixed` 0.65；
   `fixed` 下限最高，因为固定追捕者最好抓，在它面前掉分就是真退化；
3. **阶段门控**——逃逸课程用 `non_corner_sr` 晋级，追捕课程用 `TARGET_CONSECUTIVE_EVALS = 1`。

---

## 9 · 常量速查

| 组 | 关键常量 |
| --- | --- |
| 环境 | `NUM_AGENTS = 3`、`MAX_OBSTACLES = 12`、`NUM_SIMS = 8`、`AGENT_RADIUS = 0.35`、`LIDAR_MAX_RANGE = 10.0`、`DT = 0.02` |
| 速度 | `RED_SPEED_LIMIT = 2.0`、`BLUE_SPEED_LIMIT = RED_SPEED_LIMIT`（v1 为 0.7×） |
| 基线速度比 | `FIXED_PURSUER_SPEED_RATIO = 0.92`、`RULE_PURSUER_SPEED_RATIO = 0.72` |
| 时长 | `MAX_STEPS = 800`（v1/v2）、`1200`（v3） |
| 生命 | `BLUE_MAX_HP = 100`、`BLUE_DAMAGE_PER_HIT = 34`、`BLUE_INVULN_STEPS = 30`、`AGENT_MAX_HP = 100` |
| 记忆 | `BLUE_TRACK_MEMORY_STEPS = 100` |
| 安全 | `SAFETY_WARN_CLEARANCE = 1.00`、`SAFETY_CONTACT_CLEARANCE = 0.05`、`SAFETY_INFLUENCE_RANGE = 0.30` |
| 场景概率 | `PRESSURE_TRAIN_PROB = 0.55`、`POST_HIT_TRAIN_PROB = 0.20`、`CORNER_TRAIN_PROB = 0.20` |
| 奖励 | 见第 5 节 |
| 训练 | `LEARNING_RATE = 1.5e-4`、`ENTROPY_COEF_INIT = 0.04`、`ENTROPY_COEF_MIN = 0.015` |
| 预算 | `TOTAL_TIMESTEPS`：v1 `1e12`（靠人工停止）、v2 `500_000`、v3 追捕 `2_000_000` |
| 门控 | `CHECKPOINT_MIN_OVERALL_RATE` 0.45（逃逸）/ 0.65（追捕） |
| 采样 | 评测种子基址 `26210` |

---

## 10 · 如何自行核对本文

本文所有数值都标注了来源。常用核对方式：

```powershell
# 观测维度
Select-String -Path code3\pursuit_train.py -Pattern 'LOCAL_DIM|GLOBAL_DIM|TOTAL_OBS_DIM|LIDAR_RAYS'

# 奖励系数
Select-String -Path code3\train.py -Pattern '^\s*BLUE_[A-Z_]+\s*=|^\s*POST_HIT_[A-Z_]+\s*='

# 对手池配额
Select-String -Path code2\train.py -Pattern 'class StratifiedPolicySampler' -Context 0,45

# 课程表
Select-String -Path code2\train.py -Pattern 'class EscapeCurriculum' -Context 0,25
Select-String -Path code3\pursuit_train.py -Pattern 'class CurriculumManager' -Context 0,28
```

或者直接跑测试套件——`code2/test_train_rules.py`（49 项）与 `code3/test_lidar_env.py`（5 项）
把这些契约以断言的形式固化了下来，改动源码后先跑这两个套件。

---

## 相关文档

* [`README.md`](../README.md) —— 叙事主线与实测结果
* [`lineage.md`](lineage.md) —— 三代血缘、路径契约与 code4 依赖表
* [`reproduction.md`](reproduction.md) —— 逐步复现指南与实测记录
