"""Run every task of the task set with the baseline, the open loop and the closed loop (Study 2).

Start it with: python scripts/run_study.py --no-llm --reps 1

The runner itself is in src/ssm3/study.py. This file only puts src on the path, so it runs from a fresh clone.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssm3.study import main  # noqa: E402

if __name__ == "__main__":
    main()
