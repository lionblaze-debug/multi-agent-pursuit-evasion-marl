#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Validate that this checkout can run the three archived generations.

Checks, in order:
  1. the Python interpreter version,
  2. that the NumPy 1.26 compatibility overlay is the active NumPy,
  3. that every third-party package imports,
  4. that the sibling-folder path contract the scripts rely on still holds,
  5. that the recorded experiment outputs are present.

The overlay is activated automatically (it is prepended to sys.path) so that
this script measures the environment the training code actually runs in,
not whatever the caller happened to have on PYTHONPATH.

Usage::

    python scripts/verify_env.py

Exit code is 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import importlib
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OVERLAY_DIR = os.path.join(REPO_ROOT, ".venv_np_full")

EXPECTED_NUMPY_PREFIX = "1.26"

# Import order matters on Windows: importing torch *before* mujoco makes the
# MuJoCo DLL fail to initialise (OSError: [WinError 1114]) because torch has
# already pulled in a conflicting OpenMP runtime. The archived scripts import
# mujoco first for exactly this reason -- do not reorder this tuple.
REQUIRED_PACKAGES = (
    "numpy",
    "mujoco",
    "torch",
    "stable_baselines3",
    "gymnasium",
    "matplotlib",
    "cv2",
    "pandas",
)

# Paths that the archived scripts resolve relative to their own folder or to
# PROJECT_DIR (the repository root). If any of these disappear the scripts
# fail at import or at checkpoint-load time.
PATH_CONTRACT = (
    ("code", "train.py"),
    ("code", "test_matchup.py"),
    ("code", "model"),
    ("code2", "train.py"),
    ("code2", "model"),
    ("code3", "train.py"),
    ("code3", "pursuit_train.py"),
    ("code3", "transfer_checkpoint.py"),
    ("code3", "model"),
)


def activate_overlay():
    """Put the local NumPy overlay at the front of sys.path.

    Returns the overlay path, or None when no overlay is present.
    """
    if not os.path.isdir(os.path.join(OVERLAY_DIR, "numpy")):
        return None
    if OVERLAY_DIR in sys.path:
        sys.path.remove(OVERLAY_DIR)
    sys.path.insert(0, OVERLAY_DIR)
    return OVERLAY_DIR


class Report:
    def __init__(self):
        self.failures = 0
        self.warnings = 0

    def ok(self, message):
        print("  [ OK ] " + message)

    def warn(self, message):
        self.warnings += 1
        print("  [WARN] " + message)

    def fail(self, message):
        self.failures += 1
        print("  [FAIL] " + message)


def check_interpreter(report):
    print("Interpreter")
    version = sys.version_info
    text = "{0}.{1}.{2}".format(version.major, version.minor, version.micro)
    if version[:2] >= (3, 9):
        report.ok("Python " + text)
    else:
        report.fail("Python " + text + " is older than the required 3.9")


def check_numpy(report, overlay):
    print("NumPy compatibility overlay")
    if overlay is None:
        report.fail(
            "no NumPy overlay at " + OVERLAY_DIR + " -- run setup_env.ps1"
        )
    else:
        report.ok("overlay found at " + overlay)

    try:
        import numpy
    except ImportError as error:
        report.fail("numpy is not importable: " + str(error))
        return

    report.ok("numpy " + numpy.__version__ + " from " + os.path.dirname(numpy.__file__))
    if numpy.__version__.startswith(EXPECTED_NUMPY_PREFIX):
        report.ok("numpy version is in the expected " + EXPECTED_NUMPY_PREFIX + ".x range")
    else:
        report.fail(
            "numpy " + numpy.__version__
            + " is active instead of the " + EXPECTED_NUMPY_PREFIX
            + ".x overlay; the saved VecNormalize .pkl statistics need NumPy 1.x."
            + " Use a Python 3.9 interpreter and run setup_env.ps1."
        )


def check_packages(report):
    print("Third-party packages")
    for name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(name)
        except Exception as error:  # noqa: BLE001 - report, do not crash
            report.fail("import " + name + " failed: " + str(error))
            continue
        version = getattr(module, "__version__", "unknown")
        report.ok(name + " " + str(version))


def check_path_contract(report):
    print("Sibling-folder path contract")
    for generation, relative in PATH_CONTRACT:
        target = os.path.join(REPO_ROOT, generation, relative)
        if not os.path.exists(target):
            message = "{0}/{1} is missing".format(generation, relative)
            if relative == "model":
                report.warn(
                    message
                    + " (checkpoints are git-ignored; retrain them or restore them to evaluate)",
                )
            else:
                report.fail(message)
            continue
        report.ok("{0}/{1}".format(generation, relative))


def check_graph_outputs(report):
    print("Recorded experiment outputs")
    for generation in ("code", "code2", "code3"):
        graph_dir = os.path.join(REPO_ROOT, generation, "graph")
        if not os.path.isdir(graph_dir):
            report.fail(generation + "/graph is missing")
            continue
        count = sum(
            len([name for name in names if name.lower().endswith(".json")])
            for _root, _dirs, names in os.walk(graph_dir)
        )
        report.ok("{0}/graph holds {1} result JSON files".format(generation, count))


def main():
    overlay = activate_overlay()

    print("muti-chase-legacy environment check")
    print("repository root: " + REPO_ROOT)
    print("")
    report = Report()
    check_interpreter(report)
    check_numpy(report, overlay)
    check_packages(report)
    check_path_contract(report)
    check_graph_outputs(report)
    print("")
    print("{0} failure(s), {1} warning(s)".format(report.failures, report.warnings))
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
