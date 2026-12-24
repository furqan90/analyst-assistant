"""Ask the agent from the command line:  ask "What cyber risks does Microsoft disclose?" """
from __future__ import annotations

import argparse
import json
import sys

from . import tracing
from .agent import AnalystAgent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the analyst assistant a question.")
    parser.add_argument("question", nargs="+")
    parser.add_argument("--analyst", default="cli")
    parser.add_argument("--json", action="store_true", help="print the raw result")
    args = parser.parse_args(argv)

    tracing.init()
    try:
        result = AnalystAgent().ask(" ".join(args.question), analyst_id=args.analyst)
    finally:
        tracing.shutdown()
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(result["answer"], "\n")
    for src in result["sources"]:
        print(f"[{src['id']}] {src['company']} {src['form']} {src['filing_date']}, Item {src['item']}, "
              f"characters {src['char_start']}-{src['char_end']}: {src['url']}")
    for warning in result["warnings"]:
        print(f"Warning: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
