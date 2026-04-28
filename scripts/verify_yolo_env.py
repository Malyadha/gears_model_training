#!/usr/bin/env python3
"""Check NumPy, matplotlib, and ultralytics import (same stack as yolo train)."""
from __future__ import annotations

import sys


def main() -> int:
    try:
        import numpy as np  # noqa: F401
        import matplotlib  # noqa: F401
        from ultralytics import YOLO  # noqa: F401
    except ImportError as e:
        print("FAIL:", e, file=sys.stderr)
        return 1
    import numpy

    v = numpy.__version__
    print("OK: numpy", v, "matplotlib", "ultralytics import")
    if v.split(".", 1)[0] == "2":
        print("WARNING: numpy 2.x can break matplot/torch; use requirements.txt (numpy 1.26).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
