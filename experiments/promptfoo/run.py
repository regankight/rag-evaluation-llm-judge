"""Score the 41 grounding-labelled answers with two promptfoo rubrics (decision 0015).

Needs Node, the local judge, and `npm ci` once in this folder. From the repo root:

    cd experiments/promptfoo && npm ci && cd -
    uv run python experiments/promptfoo/run.py --limit 1   # smoke test: 1 answer, 2 judge calls
    uv run python experiments/promptfoo/run.py             # all 41 answers, 82 judge calls

promptfoo talks to the judge through recording_proxy.py, so the manifest records the settings
that actually reached Ollama, not the ones in the config. Truncation is counted from Ollama's
server log, as in decision 0005. Results: scores-<judge>.jsonl (one row per answer) and
scoring-manifest-<judge>.json, both in this folder; summarize.py turns them into report.md.

Not resumable: promptfoo runs the whole set each time (82 short calls, minutes not hours).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from build_tests import TESTS, build, render  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from recording_proxy import RecordingProxy  # noqa: E402

from score_run import count_truncations, read_log, write_rows  # noqa: E402

JUDGE = "qwen3-14b-8k"  # fixed in promptfooconfig.yaml; must match JUDGE_MODEL
PROXY_PORT = 8765  # fixed in promptfooconfig.yaml (apiBaseUrl)
METRICS = ("passages_only", "question_aware")
# What the config asks promptfoo to send. Anything else arriving at Ollama is a finding.
REQUESTED = {"model": JUDGE, "temperature": 0, "max_tokens": 1024, "reasoning_effort": "none"}
SCORES = HERE / f"scores-{JUDGE}.jsonl"
MANIFEST = HERE / f"scoring-manifest-{JUDGE}.json"
# Smoke tests and runs that fail a check go here (git-ignored), so they never overwrite the
# committed full-run results the decision record cites.
NOT_REPORTED = HERE / "not-reported"
# promptfoo's own exit code when some assertions fail: expected here, the judge is meant to fail some.
PROMPTFOO_TESTS_FAILED = 100


def settings_problems(sent: list[dict]) -> list[str]:
    """Every request must carry exactly the requested settings; report each that didn't."""
    problems = set()
    for s in sent:
        for k, v in REQUESTED.items():
            if s.get(k) != v:
                problems.add(f"{k}: requested {v!r}, sent {s.get(k, '<missing>')!r}")
    return sorted(problems)


def rows_from_promptfoo(raw: dict) -> list[dict]:
    """One row per answer: pass/score/reason per rubric, keyed by the blind case id."""
    rows = []
    for r in raw["results"]["results"]:
        row = {"case": r["testCase"]["metadata"]["case"], "status": "ok"}
        found = {}
        for c in (r.get("gradingResult") or {}).get("componentResults") or []:
            metric = (c.get("assertion") or {}).get("metric")
            if metric in METRICS:
                found[metric] = {
                    "pass": c.get("pass"),
                    "score": c.get("score"),
                    "reason": c.get("reason"),
                    "grader_error": bool((c.get("metadata") or {}).get("graderError")),
                }
        for m in METRICS:
            row[m] = found.get(m)
            # promptfoo 0.125.1 reports a grader error (judge unreachable, unreadable reply) as an
            # ordinary failed test (failureReason 1, `error` filled in, exactly as for a real fail).
            # Only the assertion's metadata.graderError tells them apart. Uncaught, a judge outage
            # would count as "unsupported answer caught" (decision 0015).
            if m not in found or found[m]["grader_error"] or not isinstance(found[m]["pass"], bool):
                row["status"] = f"error:{m}"
        rows.append(row)
    return sorted(rows, key=lambda x: x["case"])


def run_problems(rows: list[dict], sent: list[dict], proxy_errors: list[str]) -> list[str]:
    """Run-level checks: one judge request per rubric per answer, all answered by Ollama.
    More requests would mean promptfoo retried or graded twice; fewer, that it skipped one."""
    problems = []
    if len(sent) != len(METRICS) * len(rows):
        problems.append(f"expected {len(METRICS) * len(rows)} judge requests, proxy saw {len(sent)}")
    if proxy_errors:
        problems.append(f"{len(proxy_errors)} judge request(s) failed upstream: {sorted(set(proxy_errors))[:3]}")
    return problems


def output_paths(limit: int | None, problems: list[str]) -> tuple[Path, Path]:
    """Where this run's scores and manifest go: the committed files only for a full, clean run."""
    if limit or problems:
        return NOT_REPORTED / SCORES.name, NOT_REPORTED / MANIFEST.name
    return SCORES, MANIFEST


def upstream_from(base_url: str) -> str:
    """Ollama's address for the proxy: OLLAMA_BASE_URL without its trailing /v1, keeping any path
    prefix (e.g. https://host/ollama/v1 -> https://host/ollama). promptfoo sends /v1/... paths."""
    u = urlsplit(base_url.rstrip("/"))
    path = u.path[: -len("/v1")] if u.path.endswith("/v1") else u.path
    return f"{u.scheme}://{u.netloc}{path}"


def promptfoo_version() -> str:
    return json.loads((HERE / "node_modules/promptfoo/package.json").read_text())["version"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="score only the first N answers (smoke test)")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    if os.environ.get("JUDGE_MODEL", JUDGE) != JUDGE:
        sys.exit(f"JUDGE_MODEL is {os.environ['JUDGE_MODEL']}, but promptfooconfig.yaml is pinned to {JUDGE}")
    if not (HERE / "node_modules/promptfoo").exists():
        sys.exit("promptfoo isn't installed here: cd experiments/promptfoo && npm ci")
    tests = build()
    if TESTS.read_text() != render(tests):
        sys.exit("tests.yaml is stale: run build_tests.py and commit it")

    upstream = upstream_from(os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
    env = {
        **os.environ,
        "PROMPTFOO_DISABLE_TELEMETRY": "1",  # no usage data leaves this machine
        "PROMPTFOO_DISABLE_UPDATE": "1",
        "PROMPTFOO_DISABLE_SHARING": "1",
        # llm-rubric can send grading to promptfoo's servers when no grader is set; one is set,
        # and this makes sure no answer or passage leaves the machine if that ever changes.
        "PROMPTFOO_DISABLE_REMOTE_GENERATION": "1",
    }
    truncations_before = count_truncations(read_log())
    with tempfile.TemporaryDirectory() as tmp, RecordingProxy(upstream, port=PROXY_PORT) as proxy:
        raw_path = Path(tmp, "raw.json")
        cmd = ["npx", "--no-install", "promptfoo", "eval", "-c", "promptfooconfig.yaml"]
        cmd += ["--no-cache", "--no-table", "--no-share", "--max-concurrency", "1", "--output", str(raw_path)]
        if args.limit:
            cmd += ["--filter-first-n", str(args.limit)]
        done = subprocess.run(cmd, cwd=HERE, env=env)
        if done.returncode not in (0, PROMPTFOO_TESTS_FAILED) or not raw_path.exists():
            sys.exit(f"promptfoo eval failed (exit {done.returncode})")
        raw = json.loads(raw_path.read_text())
        sent, tokens, proxy_errors = proxy.sent, proxy.tokens(), proxy.errors

    truncated = count_truncations(read_log()) - truncations_before
    rows = rows_from_promptfoo(raw)
    problems = settings_problems(sent)
    others = run_problems(rows, sent, proxy_errors)
    not_ok = [r["case"] for r in rows if r["status"] != "ok"]
    blockers = problems + others + ([f"{truncated} truncation(s)"] if truncated else [])
    blockers += [f"{len(not_ok)} answer(s) not scored cleanly"] if not_ok else []
    scores_path, manifest_path = output_paths(args.limit, blockers)
    scores_path.parent.mkdir(exist_ok=True)
    write_rows(scores_path, rows)
    manifest = {
        "about": "promptfoo llm-rubric, passages-only vs question-aware, on the grounding-labelled answers (0015)",
        "score_file": str(scores_path.relative_to(ROOT)),
        "judge_model": JUDGE,
        "judge_settings_requested": REQUESTED,
        "judge_settings_sent": sorted({json.dumps(s, sort_keys=True) for s in sent}),
        "settings_problems": problems,
        "run_problems": others,
        "judge_requests": len(sent),
        "proxy_errors": proxy_errors,
        "ollama_truncations": truncated,
        "rows": len(rows),
        "scored_ok": sum(r["status"] == "ok" for r in rows),
        "limit": args.limit,
        "tokens": tokens,
        "versions": {"promptfoo": promptfoo_version(), "node": subprocess.getoutput("node --version")},
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{manifest['scored_ok']}/{len(rows)} answers scored ok, {len(sent)} judge requests")
    if manifest_path != MANIFEST:
        print(
            f"Not a full clean run: written to {manifest_path.parent.relative_to(ROOT)}/, committed results untouched"
        )
    for p in problems:
        print(f"WARNING: settings not applied: {p}")
    for p in others:
        print(f"WARNING: {p}")
    if truncated:
        print(f"WARNING: Ollama truncated {truncated} judge prompt(s); scores are INVALID")


if __name__ == "__main__":
    main()
