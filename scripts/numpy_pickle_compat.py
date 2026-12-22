"""Compatibility aliases that let NumPy 2.x pickles load under NumPy 1.x.

Why this is needed
------------------
112 of the 150 archived ``model/*.pkl`` files (the VecNormalize statistics
beside every policy checkpoint) were serialised while NumPy 2.x was active.
NumPy 2 renamed the private core package from ``numpy.core`` to
``numpy._core``, so their pickles reference ``numpy._core.numeric`` and
cannot be restored by a NumPy 1.26 interpreter:

    ModuleNotFoundError: No module named 'numpy._core.numeric'

The project has to run on NumPy 1.26 (see setup_env.ps1), so the alias below
bridges the two layouts. It is a no-op when NumPy 2.x is already active,
because then the pickles load natively.

The technique is the same one the upstream successor project uses in
``code4/numpy_pickle_compat.py``; it is reimplemented here so that the
archived generations keep working without any change to their own code.
"""

import importlib
import sys


def install_numpy2_pickle_compat():
    """Expose the NumPy 2.x module paths through the NumPy 1.x core package."""
    if "numpy._core.numeric" in sys.modules:
        return

    try:
        core = importlib.import_module("numpy.core")
    except ImportError:
        # NumPy 2.x is active: nothing to bridge.
        return

    sys.modules.setdefault("numpy._core", core)

    for name, module in list(sys.modules.items()):
        prefix = "numpy.core."
        if name.startswith(prefix):
            sys.modules.setdefault("numpy._core." + name[len(prefix):], module)

    for submodule in (
        "numeric",
        "multiarray",
        "_multiarray_umath",
        "umath",
        "fromnumeric",
        "shape_base",
    ):
        try:
            module = importlib.import_module("numpy.core." + submodule)
        except ImportError:
            continue
        sys.modules.setdefault("numpy._core." + submodule, module)
