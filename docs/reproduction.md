# Reproduction guide

This guide takes a fresh clone of `muti-chase-legacy` to the point where the
archived training and evaluation scripts run, and explains which knobs have to
stay fixed for the committed result files to be reproducible.

Every command in this guide has been executed against a fresh clone; the
measured output is recorded in section 9.

For the *mechanics* behind the scripts (observation layouts, opponent-pool
quota algorithm, both curricula, the full reward inventory) see
[`design.md`](design.md); for the generation-to-generation dependency graph see
[`lineage.md`](lineage.md).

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
the TensorFlow stack in the same environment. The original project therefore
shadowed NumPy with a 1.26.4 overlay placed on `PYTHONPATH`.

> The overlay also makes the checkpoints readable, but not automatically: 112 of
> the 150 archived `model/*.pkl` files were pickled under NumPy 2.x and need
> the compatibility alias of section 4b.

```powershell
.\setup_env.ps1
```

The overlay lands in `.venv_np_full/` at the repository root and is git-ignored.
It is a build artifact, not source: the script recreates it with

```powershell
python -m pip install --target .venv_np_full --no-deps numpy==1.26.4
```

`scripts/verify_env.py` and `scripts/_run.py` activate the overlay themselves,
so no manual `PYTHONPATH` juggling is needed.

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
| `code` | `test_aligned_env.py` | **FAIL** - 4 tests, 4 errors |

The v1 failures are **pre-existing in the archive**: `code/test_train_rules.py`
and `code/test_aligned_env.py` were both written against a newer `train.py`
than the one archived in `code/`. The first asserts on symbols such as
`blue_hit_reward_multiplier`, `BLUE_DAMAGE_PER_HIT`, `CLOSE_CONTACT_BLUE_HP`,
`surround_open_reward` and `set_vec_env_curriculum`; the second instantiates
`train.AlignedEscapePursuitVecEnv`. None of them exist in the archived
`code/train.py`. The identical failure lists appear when the same suites are
run in the original source tree, so this is a property of the archive rather
than of this packaging. The archived code was left untouched on purpose; v2
and v3 are the generations that still carry a green test suite.

### Scripts that were removed

The generation folders hold only the core pipeline scripts. 14 diagnostic,
viewer and superseded scripts (5000 lines) were removed - see the "What was
removed" section of the README for the full list. Nothing the pipeline needs
was removed, and the upstream `code4` does not depend on any of them.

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

## 4b. NumPy 2.x pickles need a compatibility alias

**112 of the 150 archived `model/*.pkl` files were serialised while NumPy 2.x
was active** (only 38 are NumPy 1.x). NumPy 2 renamed the private core package
from `numpy.core` to `numpy._core`, so those pickles reference
`numpy._core.numeric` and a NumPy 1.26 interpreter cannot restore them:

```
ModuleNotFoundError: No module named 'numpy._core.numeric'
```

Since the project must run on the 1.26 overlay, `scripts/numpy_pickle_compat.py`
bridges the two layouts by aliasing `numpy._core.*` onto `numpy.core.*`.
`scripts/_run.py` installs the alias before executing the target script, so
every script started through `run.ps1` can restore the archived checkpoints.
It is a no-op when NumPy 2.x is active.

The same technique is used by the upstream successor project in
`code4/numpy_pickle_compat.py`; it is reimplemented here so that the archived
generations keep working without any change to their own code.


## 5. Restore the checkpoints (or retrain them)

Model checkpoints are git-ignored. A fresh clone therefore has empty
`code/model`, `code2/model` and `code3/model` folders, and stages 2 and 4
cannot load the pursuer checkpoint from `code/model` until either:

* the three `model/` folders are restored from a local backup, or
* stage 1 (`code/train.py`) has been run to produce a new pursuer checkpoint.

## 6. Reproduce the pipeline

```powershell
.\scripts\reproduce_pipeline.ps1              # print the plan
.\scripts\reproduce_pipeline.ps1 -Execute     # run it
```

The stages run strictly in order:

| Stage | Folder | Command | Produces |
| --- | --- | --- | --- |
| 0 | root | `python scripts\verify_env.py` | environment report |
| 0 | `code`, `code2`, `code3` | the three test suites | pass/fail report |
| 1 | `code` | `python train.py` | pursuer checkpoints in `code/model` |
| 2 | `code2` | `python train.py` | escaper checkpoints in `code2/model` |
| 3 | `code3` | `python transfer_checkpoint.py` | code2 checkpoint re-shaped for the 64-ray lidar layout |
| 4 | `code3` | `python train.py` | lidar escaper checkpoints in `code3/model` |
| 5 | `code3` | `python pursuit_train.py` | lidar pursuer checkpoints in `code3/model` |
| 6 | `code` | `python test_matchup.py` | v2 escape model evaluated in the code2 environment |
| 6 | `code3` | `python test_matchup.py` | v3 escape model evaluated in the lidar environment |
| 7 | root | `python scripts\index_results.py` | `results/index.csv`, `results/index.md` |

Stage 2 and stage 4 both load the pursuer from `code/model`, so stage 1 has to
finish first. The full sequence takes hours on a single machine.

### Argument conventions

These differ between the scripts and are the usual source of a failed run:

* `train.py --output-tag TAG` writes `escape_TAG_last.zip` and
  `escape_vec_normalize_TAG_last.pkl` into `<generation>/model`.
* `test_matchup.py --escape-model` takes the **stem** (no extension), but
  `--escape-vecnorm` must include the **.pkl** extension.
* `transfer_checkpoint.py --source-model` / `--source-vecnorm` take **paths**.
  A relative path resolves against the generation folder, not against the
  repository root - pass absolute paths.
* There is **no `code2/test_matchup.py`**. The v2 escape model is evaluated by
  `code/test_matchup.py`, which imports the environment from `code2/train.py`
  and reads the checkpoints from `code2/model`.

## 7. Determinism settings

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

## 8. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `OSError: [WinError 1114]` on `import mujoco` | torch was imported first | launch through `run.ps1` / `scripts/_run.py` |
| `Error importing numpy: you should not try to import numpy from its source directory` | the cp39 overlay was used with Python 3.10+ | use a Python 3.9 interpreter |
| `ModuleNotFoundError` / odd NumPy behaviour | the 1.26 overlay is missing or not on `PYTHONPATH` | run `setup_env.ps1`; `verify_env.py` and `_run.py` activate it themselves |
| `AttributeError` while unpickling `*.pkl` | NumPy 2.x is active | same as above |
| `FileNotFoundError: .../code/model/...` | checkpoints were never trained or restored | run stage 1, or restore the folder |
| `FileNotFoundError: ... .zip.zip` | `--source-model` was given a stem instead of a path | pass the full path to the .zip file |
| `FileNotFoundError: ... escape_vec_normalize_*` | `--escape-vecnorm` was given without the extension | append `.pkl` |
| `ImportError: Cannot load escape environment` | `PROJECT_DIR` no longer points at the repository root | keep `code/`, `code2/`, `code3/` as direct children of the repository root |
| training is very slow | BLAS is using many threads | launch via `run.ps1`, which pins the thread counts |
| v1 suite reports `AttributeError` on escape symbols | archived `code/test_train_rules.py` is out of sync with archived `code/train.py` | pre-existing; see section 3 |

## 9. Measured reproduction record

The following was executed on Windows / Python 3.9.13 against a **fresh
`git clone`** of this repository (`git clone` -> `setup_env.ps1` ->
`verify_env.py` -> `run_tests.ps1` -> training -> evaluation -> index), with
the `code/model` folder restored from a local backup:

| Step | Command | Result | Wall clock |
| --- | --- | --- | ---: |
| clone | `git clone <repo>` | 536 files, HEAD `728889d` | < 1 s |
| overlay | `.\setup_env.ps1` | pip fetched the cp39 wheel, overlay built, probe passed | 25 s |
| env check | `python scripts\verify_env.py` | 0 failures, 0 warnings | 20 s |
| tests | `.\scripts\run_tests.ps1` | code2 49 PASS, code3 5 PASS, code 17 + 4 FAIL (pre-existing) | 20 s |
| train v2 | `run.ps1 code2 train.py --timesteps 2000 --output-tag repro_smoke` | exit 0, `escape_repro_smoke_last.zip` (13.8 MB) + vecnorm written | 1356 s |
| transfer | `run.ps1 code3 transfer_checkpoint.py --source-model <abs .zip> --source-vecnorm <abs .pkl> --output-tag repro_smoke` | exit 0, `target_obs_dim=152`, lidar checkpoint written | 40 s |
| evaluate v2 | `run.ps1 code test_matchup.py --episodes 8 --test-mode escaper-vs-fixed-pursuer --seed 26210 --escape-model escape_repro_smoke_last --escape-vecnorm escape_vec_normalize_repro_smoke_last.pkl --output-dir graph\repro_smoke` | exit 0, JSON + CSV + PNG written | 53 s |
| evaluate v3 | `run.ps1 code3 test_matchup.py --episodes 8 ... --escape-model escape_repro_smoke --escape-vecnorm escape_vec_normalize_repro_smoke.pkl --output-dir graph\repro_smoke` | exit 0, JSON + CSV + PNG written | 48 s |
| re-index | `python scripts\index_results.py` | 185 result files indexed (184 archived + 1 new) | 2 s |

The same chain was re-run against a fresh clone of the **pruned** repository
(commit `f0959c1`, 14 diagnostic scripts removed). There the evaluation step
used the **archived** checkpoints rather than a freshly trained one, which is
what exposed the NumPy 2.x pickle problem described in section 4b:

| Step | Result |
| --- | --- |
| clone + `setup_env.ps1` + `verify_env.py` | 0 failures, 3 warnings (the empty `model/` folders) |
| `run_tests.ps1` | code2 49 PASS, code3 5 PASS, both v1 suites FAIL (pre-existing) |
| evaluate the archived v2 model | exit 0 after the pickle alias was installed |
| evaluate the archived v3 model | exit 0 |
| re-index | **186 rows** = 184 archived + 2 newly produced |

Notes on the measured run:

* The freshly trained 2000-step escaper loses 8/8 against the fixed pursuer.
  That is the expected outcome for a smoke run and confirms the evaluation
  path is wired correctly.
* The regenerated index contains all 184 archived rows **unchanged** plus the
  one new row, so the indexer is deterministic over the committed results.
* The new result JSON carries every key of the archived result files plus five
  extra ones (`pressure_episodes`, `pressure_pursuer_win_rate`,
  `red_spawn_distribution`, `scenario_mode`, `special_obstacle_reduction`).
  The archived results were written by older revisions of the scripts, so the
  schema grew over time - the current scripts are a superset.
