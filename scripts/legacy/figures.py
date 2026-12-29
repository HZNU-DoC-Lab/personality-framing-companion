"""Preserve the original artwork command and destination."""

from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from ipm.visualization.figures import main

    sys.argv[1:1] = ["--artwork", "--out", str(root / "build" / "Figures")]
    main()
