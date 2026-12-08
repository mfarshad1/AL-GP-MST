"""Launch a chignolin benchmark replica from its campaign directory."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replica", type=int, choices=range(1, 5))
    args, controller_args = parser.parse_known_args()

    campaign = (
        Path(__file__).resolve().parent
        / "chignolin"
        / f"GAPS_FINAL_DELAUNAY_AL200_R{args.replica}"
    )
    controller = campaign / "run_array_controller.py"
    return subprocess.call(
        [sys.executable, str(controller), *controller_args],
        cwd=campaign,
    )


if __name__ == "__main__":
    sys.exit(main())
