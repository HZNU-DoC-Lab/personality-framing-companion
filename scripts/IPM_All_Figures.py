"""v0.1.0 command adapter. Rendering lives in ipm.visualization.figures."""

import sys
from pathlib import Path

from ipm.visualization.figures import main as draw, ROOT


def main():
    if "--data" in sys.argv:
        i = sys.argv.index("--data") + 1
        if (
            i < len(sys.argv)
            and Path(sys.argv[i]).resolve() == ROOT / "Source_data"
            and not Path(sys.argv[i]).exists()
        ):
            del sys.argv[i - 1 : i + 1]
    if not any(arg == "--out" or arg.startswith("--out=") for arg in sys.argv):
        sys.argv.extend(
            [
                "--out",
                str(
                    ROOT / ("Manuscript_Figures" if "--artwork" in sys.argv else "Vector_Figures")
                ),
            ]
        )
    draw()


if __name__ == "__main__":
    main()
