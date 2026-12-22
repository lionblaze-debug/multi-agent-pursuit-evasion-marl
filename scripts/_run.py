"""Launch a script with MuJoCo imported first.

On Windows, importing torch before mujoco makes the MuJoCo DLL fail to
initialise with "OSError: [WinError 1114] DLL initialization routine failed",
because torch pulls in a conflicting OpenMP runtime first. Most archived
scripts import mujoco before torch and are therefore unaffected, but a few
(for example code/test_train_rules.py, which imports stable_baselines3
before the environment module) are not.

This launcher imports mujoco first and then executes the target script with
exactly the same semantics as "python <script>":

  * the script directory is placed at the front of sys.path,
  * sys.argv[0] is the script,
  * the script runs as __main__.

Usage::

    python scripts/_run.py <script> [args...]
"""

import os
import runpy
import sys


def main(argv):
    if len(argv) < 2:
        print("usage: _run.py <script> [args...]", file=sys.stderr)
        return 2

    script = argv[1]
    extra = argv[2:]

    script_dir = os.path.dirname(os.path.abspath(script))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    # Activate the NumPy 1.26 compatibility overlay if it exists, so that the
    # script sees the same environment as run.ps1 gives it.
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    overlay = os.path.join(repo_root, ".venv_np_full")
    if os.path.isdir(os.path.join(overlay, "numpy")) and overlay not in sys.path:
        sys.path.insert(0, overlay)

    sys.argv = [script] + extra

    # Must happen before anything imports torch.
    import mujoco  # noqa: F401

    # Bridge NumPy 2.x pickles (112 of the 150 archived model/*.pkl files)
    # so they can be restored under the NumPy 1.26 overlay.
    try:
        from numpy_pickle_compat import install_numpy2_pickle_compat

        install_numpy2_pickle_compat()
    except ImportError:
        pass

    runpy.run_path(script, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
