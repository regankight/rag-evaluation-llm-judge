"""Turn the 41 grounding-labelled answers into promptfoo test cases (decision 0015).

Same answers as decisions 0013 and 0014: every answer to an unanswerable question in the two
held-out runs (v1: 29, v2: 12). Each test gives the judge only the question, the five retrieved
passages and the stored answer. The human label and the prompt version are NOT in the test:
promptfoo would show them to the judge if they were vars, so only an opaque id goes in
`metadata`, and summarize.py joins the labels back on afterwards.

    uv run python experiments/promptfoo/build_tests.py          # writes tests.yaml
    uv run python experiments/promptfoo/build_tests.py --check  # fails if tests.yaml is stale

tests.yaml is written as JSON (valid YAML), so no YAML library is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from runs import HELD_OUT  # noqa: E402
from score_run import load_jsonl  # noqa: E402

LABELS = ROOT / "review/grounding-labels.json"
RUNS = {"v1": ROOT / HELD_OUT["v1-baseline"], "v2": ROOT / HELD_OUT["v2-not-in-context"]}
TESTS = HERE / "tests.yaml"


def blind_id(key: str) -> str:
    """An id that doesn't reveal the prompt version ('v1_...' would), stable across rebuilds."""
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def format_passages(retrieved: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {p['title']}: {p['text']}" for i, p in enumerate(retrieved, 1))


def build() -> list[dict]:
    labels = json.loads(LABELS.read_text())["labels"]
    answers = {v: {r["qid"]: r for r in load_jsonl(p / "answers.jsonl")} for v, p in RUNS.items()}
    tests = []
    for key in sorted(labels, key=blind_id):  # sorted by blind id: v1 and v2 answers interleave
        a = answers[key[:2]][key[3:]]
        tests.append(
            {
                "description": blind_id(key),
                "vars": {
                    "question": a["question"],
                    "answer": a["answer"],
                    "passages": format_passages(a["retrieved"]),
                },
                "metadata": {"case": blind_id(key)},
            }
        )
    ids = [t["metadata"]["case"] for t in tests]
    if len(set(ids)) != len(ids):
        raise ValueError("blind ids collide; lengthen blind_id()")
    return tests


def render(tests: list[dict]) -> str:
    return json.dumps(tests, indent=1, ensure_ascii=False) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="exit 1 if tests.yaml differs from a fresh build")
    args = ap.parse_args()
    text = render(build())
    if args.check:
        if not TESTS.exists() or TESTS.read_text() != text:
            sys.exit("tests.yaml is stale: run build_tests.py")
        print("tests.yaml is up to date")
        return
    TESTS.write_text(text)
    print(f"wrote {TESTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
