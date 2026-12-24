"""Inspect one archived case without downloading a model or running repository code."""

import argparse
import json
from pathlib import Path

CASES = Path(__file__).resolve().parents[1] / "results/cases.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_id", nargs="?", help="Omit to list the three available task IDs")
    args = parser.parse_args()
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    if args.task_id is None:
        for key, case in cases.items():
            print(key, case["issue"])
        return
    if args.task_id not in cases:
        parser.error("Unknown ID. Run without arguments to list cases.")
    case = cases[args.task_id]
    print(case["issue"], case["repo"], sep="\n")
    for step, model in case["models"].items():
        print(f"\nStep {step}: inspections={model['inspections']} reward={model['score']:.4f}")
        print("Requested actions in the generated text")
        for action in model["requested_actions"]:
            print(" ", action["name"], json.dumps(action["arguments"], ensure_ascii=False))
        print("Observation groups (including the submit response when present)")
        for symbols in model["displayed_symbols"]:
            print(" ", ", ".join(symbols) or "(no source symbols)")
    print("Gold functions:", ", ".join(case["gold_functions"]))


if __name__ == "__main__":
    main()
