"""Preflight and guarded one-time final TEST evaluation.

Leave FINAL_EVALUATION_ENABLED false until the instructor/project owner explicitly
authorizes the one-time run and every preflight blocker has been resolved.
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cse480.final_evaluation import atomic_json, run_final_evaluation, run_preflight


FINAL_EVALUATION_ENABLED = False
REQUIRED_CONFIRMATION = "I_AUTHORIZE_THE_ONE_TIME_FINAL_TEST"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--confirm", default="", help="Second one-time safety confirmation")
    arguments = parser.parse_args()

    report = run_preflight(arguments.project_dir)
    report_path = arguments.project_dir / "results/final_preflight_report.json"
    atomic_json(report_path, report, overwrite=True)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        print("\nPREFLIGHT FAILED: resolve every error before authorization.")
        return 2
    if not FINAL_EVALUATION_ENABLED:
        print("\nPreflight passed. Final evaluation remains disabled (safe default).")
        return 0
    if arguments.confirm != REQUIRED_CONFIRMATION:
        print(f"\nEnabled, but confirmation is missing. Pass --confirm {REQUIRED_CONFIRMATION}")
        return 3
    destination = run_final_evaluation(arguments.project_dir, enabled=True)
    print(f"Final one-time evaluation completed: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
