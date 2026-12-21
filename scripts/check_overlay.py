import sys

import numpy

print("numpy", numpy.__version__, "from", numpy.__file__)
if not numpy.__version__.startswith("1.26"):
    print("overlay not active", file=sys.stderr)
    sys.exit(1)
print("overlay OK")
