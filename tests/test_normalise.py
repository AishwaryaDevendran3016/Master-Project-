"""Check stage 5 against tests/normalisation_cases.json.

    python tests/test_normalise.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from s5_normalise import normalise  # noqa: E402


def main():
    with open(os.path.join(HERE, "normalisation_cases.json"), encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    ok = 0
    for c in cases:
        got, note = normalise(c["raw"])
        good = got == c["expected"]
        ok += good
        print(f"{'OK ' if good else 'ERR'} {c['raw']!r:24} -> {got!r:18} expected {c['expected']!r:18} [{note}]")
    print(f"\nnormalisation accuracy: {ok}/{len(cases)} = {ok / len(cases):.3f}")
    sys.exit(0 if ok == len(cases) else 1)


if __name__ == "__main__":
    main()
