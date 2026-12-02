import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from app.evaluation.provenance import (
    ProvenanceValidationError,
    validate_dataset_file,
    validate_prompt_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PromptOps Prompt & Golden Dataset Validation CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--prompt",
        type=Path,
        action="append",
        dest="prompts",
        help="Path to prompt YAML file (may be specified multiple times). Defaults to prompt/v1.yaml.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/v2/github_issues.json"),
        help="Path to golden dataset JSON file.",
    )
    parser.add_argument(
        "--skip-dataset",
        action="store_true",
        help="Skip golden dataset validation and validate prompt file(s) only.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write validation summary JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    prompt_paths: List[Path] = args.prompts or [Path("prompt/v1.yaml")]

    report: Dict[str, Any] = {
        "valid": True,
        "prompts": [],
        "dataset": None,
        "errors": [],
    }

    print("=" * 75)
    print("PROMPTOPS PROMPT & DATASET VALIDATION")
    print("=" * 75)

    for p_path in prompt_paths:
        try:
            _, _, details = validate_prompt_file(p_path)
            report["prompts"].append(details)
            print(f"[PASS] Prompt: {details['path']}")
            print(f"       Version      : {details['version']}")
            print(f"       Model        : {details['model']} (temp={details['temperature']}, max_tokens={details['max_tokens']})")
            print(f"       Placeholders : {details['placeholders']}")
            print(f"       SHA-256      : {details['sha256']}")
        except ProvenanceValidationError as exc:
            report["valid"] = False
            report["errors"].append(str(exc))
            print(f"[FAIL] Prompt '{p_path}': {exc}", file=sys.stderr)

    if not args.skip_dataset:
        try:
            _, _, ds_details = validate_dataset_file(args.dataset)
            report["dataset"] = ds_details
            print(f"[PASS] Dataset: {ds_details['path']}")
            print(f"       Version      : {ds_details['version']}")
            print(f"       Cases        : {ds_details['expected_cases']}")
            print(f"       SHA-256      : {ds_details['sha256']}")
        except ProvenanceValidationError as exc:
            report["valid"] = False
            report["errors"].append(str(exc))
            print(f"[FAIL] Dataset '{args.dataset}': {exc}", file=sys.stderr)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Validation summary written to: {args.json_out}")

    print("=" * 75)
    if report["valid"]:
        print("VALIDATION RESULT: PASSED")
        return 0

    print("VALIDATION RESULT: FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
