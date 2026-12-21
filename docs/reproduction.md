# Reproduction guide

This guide takes a fresh clone of `muti-chase-legacy` to the point where the
archived training and evaluation scripts run, and explains which knobs have to
stay fixed for the committed result files to be reproducible.

## 0. Prerequisites

* Windows x64 (the original checkpoints were produced on Windows).
* **Python 3.9** with the packages pinned in `requirements.txt`.
  The NumPy overlay is a `cp39` build and cannot be imported by Python 3.10+.
* Roughly 5 GB of free disk for checkpoints and experiment output.

```powershell
conda create -n chase python=3.9 -y     # or reuse an existing 3.9 environment
conda activate chase
pip install -r requirements.txt
```

> The original runs used a conda environment named `DQNFlappyBird`. That
> environment has since been recreated on Python 3.11 with newer package
> versions, so it no longer matches the archived code; a Python 3.9
> environment is what the overlay and the checkpoints need.

## 1. Build the NumPy compatibility overlay

The base environment ships NumPy 2.x, whose binary layout is incompatible with
the TensorFlow stack in the same environment, and the saved `VecNormalize`
statistics in `model/*.pkl` were pickled with NumPy 1.x. The original project
therefore shadowed NumPy with a 1.26.4 overlay placed on `PYTHONPATH`.

```powershell
.\setup_env.ps1
```

The overlay lands in `.venv_np_full/` at the repository root and is git-ignored.
It is a build artifact, not source: the script recreates it with

```powershell
python -m pip install --target .venv_np_full --no-deps numpy==1.26.4
```

## 2. Validate the environment

```powershell
python scripts\verify_env.py
```

The check reports the interpreter, the active NumPy, every third-party import,
the sibling-folder path contract and the recorded result files. It exits
non-zero if anything hard fails.

## 3. Run the unit tests

```powershell
.\scripts\run_tests.ps1              # all three generations
.\scripts\run_tests.ps1 -Generation code3
```

These are the contract tests that guard the environment semantics; they run in
seconds and need no checkpoint. Verified state of this archive:

| Generation | Suite | Result |
| --- | --- | --- |
| `code2` | `test_train_rules.py` | **PASS** - 49 tests |
| `code3` | `test_lidar_env.py` | **PASS** - 5 tests |
| `code` | `test_train_rules.py` | **FAIL** - 17 tests, 14 errors + 3 failures |

The v1 failure is **pre-existing in the archive**: `code/test_train_rules.py`
was written against a newer `train.py` than the one archived in `code/`. It
asserts on symbols such as `blue_hit_reward_multiplier`, `BLUE_DAMAGE_PER_HIT`,
`CLOSE_CONTACT_BLUE_HP`, `surround_open_reward` and `set_vec_env_curriculum`,
none of which the archived `code/train.py` defines. The identical failure list
appears when the same suite is run in the original source tree, so it is a
property of the archive rather than of this packaging. The archived code was
left untouched on purpose; v2 and v3 are the generations that still carry a
green test suite.

## 4. Import order matters (MuJoCo before PyTorch)

On Windows, importing `torch` **before** `mujoco` makes the MuJoCo DLL fail to
initialise:

```
OSError: [WinError 1114] DLL initialization routine failed.
```

PyTorch loads a conflicting OpenMP runtime, and MuJoCo then cannot initialise
its bundled plugins. Most archived scripts already import `mujoco` first, but a
few do not - `code/test_train_rules.py` imports `stable_baselines3` (and hence
torch) before the environment module.

`run.ps1` therefore launches every script through `scripts/_run.py`, which
imports `mujoco` first and then executes the target script with the same
semantics as `python <script>`. Scripts started directly with plain `python`
can hit the error above.

## 5. Reproduce the pipeline

```powershell
.\scripts\reproduce_pipeline.ps1              # print the plan
.\scripts\reproduce_pipeline.ps1 -Execute     # run it
```

The stages run strictly in order:

| Stage | Folder | Command | Produces |
| --- | --- | --- | --- |
| 1 | `code` | `python train.py` | pursuer checkpoints in `code/model` |
| 2 | `code2` | `python train.py` | escaper checkpoints in `code2/model` |
| 3 | `code3` | `python transfer_checkpoint.py` | code2 checkpoint re-shaped for the 64-ray lidar layout |
| 4 | `code3` | `python train.py` | lidar escaper checkpoints in `code3/model` |
| 5 | `code3` | `python pursuit_train.py` | lidar pursuer checkpoints in `code3/model` |
| 6 | `code`, `code2`, `code3` | `python test_matchup.py` | matchup JSON/CSV/PNG under `<generation>/graph/` |
| 7 | root | `python scripts\index_results.py` | `results/index.csv`, `results/index.md` |

Stage 2 and stage 4 both load the pursuer from `code/model`, so stage 1 has to
finish first. The full sequence takes hours on a single machine.

## 6. Determinism settings

The committed results were produced with these settings, and they should not be
changed when comparing against the stored numbers:

* `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `OPENBLAS_NUM_THREADS` /
  `NUMEXPR_NUM_THREADS` are all `1` (set by `run.ps1`).
* `NUM_SIMS = 8` simulated environments, each seeded from a base seed.
* Evaluation seed base `26210` (`EVAL_SEED_BASE` in `code/train.py`).
* `EVAL_EPISODES = 200` for the v1 trainer, `EVAL_FREQ_TIMESTEPS = 200_000`.
* `EVAL_FREQ` / `--eval-episodes` control the evaluation cadence of the v2 and
  v3 trainers.

Note that bitwise-identical results are not guaranteed across machines: the
GPU/thread scheduling of the PPO rollout influences the statistics even with
fixed seeds. The stored result files are the reference point.

## 7. Checkpoints

The `model/` folders hold roughly 444 MB of `.zip` (SB3 policy) and `.pkl`
(VecNormalize statistics) files. They are **not** tracked by git because they
are derived artifacts that the training stages regenerate.

* They are present in the working copy, so evaluation works immediately.
* On a fresh clone they are absent until stage 1-5 have run.
* `code3/experiment_snapshots/*/MODEL_SHA256.json` records the SHA-256 of the
  checkpoints used by the v10 experiments, for verification.

To evaluate without retraining, restore the three `model/` folders from a
local backup and re-run `python scripts\verify_env.py`.

## 8. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `OSError: [WinError 1114]` on `import mujoco` | torch was imported first | launch through `run.ps1` / `scripts/_run.py` |
| `Error importing numpy: you should not try to import numpy from its source directory` | the cp39 overlay was used with Python 3.10+ | use a Python 3.9 interpreter |
| `ModuleNotFoundError` / odd NumPy behaviour | the 1.26 overlay is missing or not on `PYTHONPATH` | run `setup_env.ps1`, launch through `run.ps1` |
| `AttributeError` while unpickling `*.pkl` | NumPy 2.x is active | same as above |
| `FileNotFoundError: .../code/model/...` | checkpoints were never trained or restored | run stage 1, or restore the folder |
| `ImportError: Cannot load escape environment` | `PROJECT_DIR` no longer points at the repository root | keep `code/`, `code2/`, `code3/` as direct children of the repository root |
| training is very slow | BLAS is using many threads | launch via `run.ps1`, which pins the thread counts |
| v1 suite reports `AttributeError` on escape symbols | archived `code/test_train_rules.py` is out of sync with archived `code/train.py` | pre-existing; see section 3 |
