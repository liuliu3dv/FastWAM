#!/usr/bin/env python3

import os
import subprocess
import sys


def main() -> int:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    bash_script = os.path.join(script_dir, "run.bash")

    if not os.path.isfile(bash_script):
        print(f"Missing bash script: {bash_script}", file=sys.stderr)
        return 1

    try:
        return subprocess.call(["bash", bash_script])
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
