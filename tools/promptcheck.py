"""Run the extraction cases against a live kobold and print what it answered.

    uv run python -m tools.promptcheck --url http://127.0.0.1:5001
    uv run python -m tools.promptcheck --url http://127.0.0.1:5001 --record

--record saves the responses to tests/testdata/recordings.json, which tests/test_replay.py checks
the parsing code against.
"""

import argparse
import sys
from pathlib import Path

from grammory import KoboldError
from tools.llmcases import CASES, RECORDINGS_PATH, Recorder, save


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:5001", help="kobold URL")
    parser.add_argument(
        "--record", nargs="?", const=str(RECORDINGS_PATH), metavar="PATH",
        help=f"save the responses (default {RECORDINGS_PATH})",
    )
    args = parser.parse_args()

    kobold = Recorder(args.url)
    failed = 0
    for case in CASES:
        kobold.current_case = case.name
        try:
            facts, problem = case.run(kobold)
        except KoboldError as e:
            print(f"ERROR {case.name}: {e}")
            return 2
        status = "ok  " if not problem else "FAIL"
        print(f"{status} {case.name}: {facts}" + (f"\n     {problem}" if problem else ""))
        failed += bool(problem)

    if args.record:
        save(kobold.recordings, Path(args.record))
        print(f"saved {len(kobold.recordings)} recordings to {args.record}")
    print(f"{len(CASES) - failed}/{len(CASES)} cases look right")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
