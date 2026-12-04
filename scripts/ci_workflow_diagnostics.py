"""Dependency-free CLI used by the GitHub Actions diagnostic steps."""

import argparse
import json
import os
import sys
from pathlib import Path

from scripts.ci_workflow_checks import render_github_step_summary, resolve_workflow_exit_code


def _resolution_from_environment():
    eval_raw = os.environ.get("EVAL_EXIT", "").strip()
    gate_raw = os.environ.get("GATE_EXIT", "").strip()
    return resolve_workflow_exit_code(
        preflight_ok=os.environ.get("PREFLIGHT_OUTCOME") == "success",
        health_ok=os.environ.get("HEALTH_OUTCOME") == "success",
        eval_exit=int(eval_raw) if eval_raw.lstrip("-").isdigit() else None,
        post_verify_ok=os.environ.get("POST_OUTCOME") == "success",
        gate_exit=int(gate_raw) if gate_raw.lstrip("-").isdigit() else None,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("summary", "exit-code"))
    args = parser.parse_args(argv)
    resolution = _resolution_from_environment()
    if args.mode == "summary":
        summary_path = Path(os.environ["GITHUB_STEP_SUMMARY"])
        rendered = render_github_step_summary(
            resolution,
            candidate_path=Path(os.environ["CANDIDATE_JSON"]),
            regression_path=Path(os.environ["REGRESSION_JSON"]),
        )
        with summary_path.open("a", encoding="utf-8") as stream:
            stream.write(rendered)
        return 0
    print(json.dumps(resolution))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
