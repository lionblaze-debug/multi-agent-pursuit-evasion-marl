# Lineage of the three archived generations

All three folders are successive rewrites of the same research codebase: a
multi-agent pursuit game (red pursuers chase one blue escaper) simulated in
MuJoCo and trained with MAPPO on top of Stable-Baselines3 PPO.

The mechanics behind each generation - observation layouts, the opponent-pool
quota algorithm, both curricula and the reward inventory - are documented in
[`design.md`](design.md).

## Dependency graph

```
  code/            code2/              code3/
  (v1, pursuer)    (v2, escaper)       (v3, lidar escaper + lidar pursuer)
      |                 |                     |
      |  train.py       |  train.py           |  transfer_checkpoint.py
      |  => code/model  |  => code2/model     |     reads code2/train.py
      |                 |                     |
      +---> code2/train.py  <-----------------+
             PURSUIT_MODEL_DIR = ../code/model

  code/test_matchup.py ----> imports the environment from code2/train.py
  code3/test_matchup.py ---> imports the environment from code3/train.py
```

## Generation table

| Folder | Role | Environment | Key entry points |
| --- | --- | --- | --- |
| `code` | v1, trains the **pursuer** | stage-35 curriculum, `MultiChaseMasterEnv` | `train.py`, `test_matchup.py`, `escape_policies.py`, `test_train_rules.py`, `test_aligned_env.py` |
| `code2` | v2, trains the **escaper** | `EscapeMasterEnv` + `EscapeCurriculum`, reads the pursuer from `code/model` | `train.py`, `test_train_rules.py` |
| `code3` | v3, 64-ray **lidar** observation layout | escaper `train.py` + pursuer `pursuit_train.py`, both aligned | `train.py`, `pursuit_train.py`, `transfer_checkpoint.py`, `test_matchup.py`, `test_lidar_env.py`, `escape_policies.py` |

> The generation folders contain only the core pipeline scripts. The diagnostic,
> viewer and superseded scripts that used to live here were removed; see
> "What was removed" in the README for the full list.

## What changed between generations

### `code` -> `code2`

* The escaper side was split out of the pursuer script into its own training
  loop (`code2/train.py`), with a dedicated curriculum (`EscapeCurriculum`) and
  a stratified opponent sampler that mixes the learned pursuer with fixed and
  rule pursuers.
* Reward shaping was reworked: dense escape rewards, open-direction guidance,
  pressure and post-hit bonuses, corner behaviour.
* Rule-based teacher policies were introduced, together with DAgger-style
  distillation of the teacher into the student policy. The teacher itself is
  part of `code2/train.py` (`--teacher-bc`, `--teacher-epochs`, ...); the
  standalone teacher evaluation scripts were diagnostic and have been removed.

### `code2` -> `code3`

* The observation layout changed to a **64-ray lidar** target representation.
  `code3/transfer_checkpoint.py` lifts a `code2` checkpoint into that layout so
  the v2 learning can be reused instead of retrained from scratch.
* `code3/pursuit_train.py` trains the pursuer against the *final* escape
  environment, so pursuer and escaper are co-adapted.
* `code3/test_lidar_env.py` pins the lidar tracking and one-touch capture
  contract that the rest of the code relies on.

## The path contract (why the folder names must not change)

The archived scripts resolve their neighbours relative to their own location:

```python
ROOT_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(ROOT_DIR)
PURSUIT_MODEL_DIR = os.path.join(PROJECT_DIR, "code", "model")
```

Consequences:

* `code`, `code2` and `code3` must remain **siblings** with these exact names.
* `code/model` must stay next to `code2` and `code3`, otherwise the escaper
  training scripts cannot find the pursuer checkpoint.
* The repository root is one level **above** the three folders -- that is what
  `PROJECT_DIR` means.

Because of this, the repository keeps the original `code/`, `code2/`, `code3/`
names and does not restructure them.

## Relationship to `code4`

`code4` is the successor of this work and lives in the parent project
directory. It resolves its own dependencies through `PROJECT_DIR` as well:

| `code4` file | Depends on |
| --- | --- |
| `code4/train.py` | `code/model` (pursuer checkpoints) |
| `code4/pursuit_train.py` | `code4/train.py` |
| `code4/test_matchup.py` | `code3/train.py`, `code3/model` |
| `code4/transfer_checkpoint.py` | `code2/train.py` (default `--source-train`) |
| `code4/compare_code2_paired.py` | `code/test_matchup.py` |

Those references point at the **original** folders in the parent directory, not
at this repository. That is why the three generations were copied rather than
moved: `code4` keeps working unchanged, and this repository stays a
byte-identical, self-contained archive.
