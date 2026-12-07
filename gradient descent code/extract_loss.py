"""Extract iteration numbers and normalized weight from optimizer reports."""

import argparse
import json
import math
from pathlib import Path


def extract_loss(json_path):
    with json_path.open("r", encoding="utf-8") as stream:
        report = json.load(stream)

    w_ref = float(report["W_ref"])
    if not math.isfinite(w_ref) or w_ref <= 0:
        raise ValueError("W_ref must be finite and positive.")

    lines = ["iteration\tloss_W_over_W_ref"]
    for record in report["history"]:
        # Skip termination records and error records without a weight.
        if "iteration" not in record or "W" not in record:
            continue

        iteration = int(record["iteration"])
        loss = float(record["W"]) / w_ref
        lines.append(f"{iteration}\t{loss:.16g}")

    if len(lines) == 1:
        raise ValueError("No iteration records containing W were found.")

    output_path = json_path.with_name(json_path.stem + "_loss.txt")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {len(lines) - 1} iterations to {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="Optimizer JSON reports")
    args = parser.parse_args()

    failures = 0
    for json_path in args.files:
        try:
            extract_loss(json_path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Could not process {json_path}: {exc}")
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())