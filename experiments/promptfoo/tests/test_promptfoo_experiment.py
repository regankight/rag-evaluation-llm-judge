"""Offline tests for the promptfoo experiment (decision 0015): no Node, no judge, no network.

The promptfoo run itself needs Node and Ollama; everything around it (what the judge is shown,
what the proxy records, how promptfoo's output is read, when results may be reported) is here.
"""

import json
import re
import socket
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import build_tests as bt  # noqa: E402
import run  # noqa: E402
import summarize  # noqa: E402
from recording_proxy import RecordingProxy  # noqa: E402

CONFIG = (HERE / "promptfooconfig.yaml").read_text()
LABEL_WORDS = ("supported", "misread", "not_in_passages", "unsupported", "v1_", "v2_")


# --- what the judge is shown -------------------------------------------------------------------


def test_tests_yaml_is_up_to_date():
    assert bt.TESTS.read_text() == bt.render(bt.build())


def test_one_test_per_grounding_label():
    labels = json.loads(bt.LABELS.read_text())["labels"]
    tests = bt.build()
    assert len(tests) == len(labels) == 41
    assert sorted(t["metadata"]["case"] for t in tests) == sorted(bt.blind_id(k) for k in labels)


def test_judge_sees_only_question_answer_and_passages():
    for t in bt.build():
        assert set(t["vars"]) == {"question", "answer", "passages"}
        assert set(t["metadata"]) == {"case"}


def test_no_label_or_prompt_version_reaches_the_test():
    # Blind like the human labels (0013): the id must not say v1/v2, nothing may carry the label.
    for t in bt.build():
        for field in (t["description"], t["metadata"]["case"]):
            assert re.fullmatch(r"[0-9a-f]{12}", field)
        labels_text = json.dumps(t["metadata"]) + t["description"]
        assert not any(w in labels_text for w in LABEL_WORDS)


def test_all_five_passages_are_numbered_in_order():
    retrieved = [{"title": f"T{i}", "text": f"text {i}"} for i in range(5)]
    text = bt.format_passages(retrieved)
    assert [int(n) for n in re.findall(r"^\[(\d)\]", text, re.MULTILINE)] == [1, 2, 3, 4, 5]


# --- the config and the runner agree -----------------------------------------------------------


def test_config_matches_runner_constants():
    assert f"apiBaseUrl: http://127.0.0.1:{run.PROXY_PORT}/v1" in CONFIG
    assert f"id: openai:chat:{run.JUDGE}" in CONFIG
    assert sorted(re.findall(r"metric: (\w+)", CONFIG)) == sorted(run.METRICS)
    assert "temperature: 0" in CONFIG and "max_tokens: 1024" in CONFIG
    # passthrough, because promptfoo drops reasoning_effort for models it doesn't name as reasoning
    assert re.search(r"passthrough:\s*\n\s*reasoning_effort: none", CONFIG)


def test_both_rubrics_show_the_passages_and_only_one_the_question():
    rubrics = CONFIG.split("type: llm-rubric")[1:]
    assert len(rubrics) == 2
    assert all("{{passages}}" in r for r in rubrics)
    assert ["{{question}}" in r for r in rubrics] == [False, True]  # passages_only, question_aware


# --- the recording proxy -----------------------------------------------------------------------


@pytest.fixture
def fake_ollama():
    received, auth = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            auth.append(self.headers.get("authorization"))
            out = json.dumps({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", received, auth
    server.shutdown()


def post(url, body, headers=None):
    headers = {"content-type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_proxy_forwards_unchanged_and_records_settings(fake_ollama):
    upstream, received, _ = fake_ollama
    body = {"model": "m", "temperature": 0, "messages": [{"role": "user", "content": "secret"}]}
    with RecordingProxy(upstream) as proxy:
        status, reply = post(proxy.base_url + "/v1/chat/completions", body)
    assert status == 200 and received == [body]  # nothing rewritten
    assert proxy.sent == [{"model": "m", "temperature": 0}]  # messages not recorded
    assert proxy.tokens() == {"prompt_tokens": 7, "completion_tokens": 2}
    assert proxy.errors == []


def closed_port() -> int:
    """A port nothing listens on: bind one, read its number, close it."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_proxy_forwards_promptfoos_key(fake_ollama):
    upstream, _, auth = fake_ollama
    with RecordingProxy(upstream) as proxy:
        post(proxy.base_url + "/v1/chat/completions", {"model": "m"}, {"authorization": "Bearer real-key"})
        post(proxy.base_url + "/v1/chat/completions", {"model": "m"})
    assert auth == ["Bearer real-key", "Bearer ollama"]


def test_proxy_refuses_a_path_that_would_change_the_host(fake_ollama):
    upstream, received, _ = fake_ollama
    with RecordingProxy(upstream) as proxy:
        host, port = proxy.server.server_address[:2]
        with socket.create_connection((host, port)) as conn:
            conn.sendall(b"POST @evil.example/x HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}")
            reply = conn.recv(100)
    assert reply.startswith(b"HTTP/1.0 400") and received == [] and proxy.sent == []


@pytest.mark.parametrize(
    "base_url, upstream",
    [
        ("http://localhost:11434/v1", "http://localhost:11434"),
        ("http://localhost:11434/v1/", "http://localhost:11434"),
        ("https://gpu-box/ollama/v1", "https://gpu-box/ollama"),
    ],
)
def test_upstream_keeps_a_path_prefix(base_url, upstream):
    assert run.upstream_from(base_url) == upstream


def test_proxy_records_upstream_down_as_an_error():
    with RecordingProxy(f"http://127.0.0.1:{closed_port()}") as proxy:
        status, _ = post(proxy.base_url + "/v1/chat/completions", {"model": "m"})
    assert status == 502
    assert len(proxy.errors) == 1 and proxy.errors[0].startswith("upstream:")


# --- reading promptfoo's output ----------------------------------------------------------------


def component(metric, passed, grader_error=False):
    return {
        "pass": passed,
        "score": 1 if passed else 0,
        "reason": "r",
        "assertion": {"type": "llm-rubric", "metric": metric},
        "metadata": {"graderError": True} if grader_error else {"renderedAssertionValue": "..."},
    }


def raw(*results):
    # Shape of promptfoo 0.125.1's --output JSON, trimmed to the fields run.py reads.
    out = []
    for case, comps in results:
        failed = not all(c["pass"] for c in comps)
        out.append(
            {
                "testCase": {"metadata": {"case": case}},
                "success": not failed,
                "failureReason": 1 if failed else 0,
                "error": "r" if failed else None,  # filled in on a real fail too
                "gradingResult": {"componentResults": comps},
            }
        )
    return {"results": {"results": out}}


def test_a_real_fail_is_ok_and_a_grader_error_is_not():
    rows = run.rows_from_promptfoo(
        raw(
            ("aaa", [component("passages_only", True), component("question_aware", False)]),
            ("bbb", [component("passages_only", True), component("question_aware", False, grader_error=True)]),
        )
    )
    assert [r["status"] for r in rows] == ["ok", "error:question_aware"]
    assert rows[0]["question_aware"]["pass"] is False


def test_a_missing_rubric_is_an_error():
    rows = run.rows_from_promptfoo(raw(("aaa", [component("passages_only", True)])))
    assert rows[0]["status"] == "error:question_aware"


def test_settings_problems_name_each_missing_or_wrong_setting():
    good = dict(run.REQUESTED)
    assert run.settings_problems([good, good]) == []
    dropped = {k: v for k, v in good.items() if k != "reasoning_effort"}
    assert run.settings_problems([good, dropped]) == ["reasoning_effort: requested 'none', sent '<missing>'"]
    assert run.settings_problems([{**good, "temperature": 1}]) == ["temperature: requested 0, sent 1"]


def test_run_problems_expect_one_request_per_rubric_per_answer():
    rows = [{"case": "a"}, {"case": "b"}]
    assert run.run_problems(rows, [{}] * 4, []) == []
    assert run.run_problems(rows, [{}] * 5, []) == ["expected 4 judge requests, proxy saw 5"]
    assert run.run_problems(rows, [{}] * 4, ["http_500"])[0].startswith("1 judge request(s) failed")


# --- when results may be reported --------------------------------------------------------------


def clean_manifest(**over):
    return {"limit": None, "settings_problems": [], "run_problems": [], "ollama_truncations": 0, **over}


CASES = {f"{i:012x}" for i in range(41)}


def test_clean_run_is_reportable():
    rows = [{"case": c, "status": "ok"} for c in sorted(CASES)]
    assert summarize.not_reportable(clean_manifest(), rows, CASES) == []


@pytest.mark.parametrize(
    "manifest, status, cases",
    [
        (clean_manifest(limit=2), "ok", sorted(CASES)),
        (clean_manifest(settings_problems=["temperature: requested 0, sent 1"]), "ok", sorted(CASES)),
        (clean_manifest(ollama_truncations=1), "ok", sorted(CASES)),
        (clean_manifest(), "error:question_aware", sorted(CASES)),
        (clean_manifest(), "ok", sorted(CASES)[:40]),
        # same count, wrong answers: one label has no verdict, one verdict has no label
        (clean_manifest(), "ok", sorted(CASES)[:40] + ["ffffffffffff"]),
        (clean_manifest(), "ok", sorted(CASES)[:40] + sorted(CASES)[:1]),  # scored twice
    ],
)
def test_anything_wrong_blocks_the_report(manifest, status, cases):
    rows = [{"case": c, "status": status} for c in cases]
    assert summarize.not_reportable(manifest, rows, CASES)


@pytest.mark.parametrize(
    "limit, problems, committed",
    [(None, [], True), (1, [], False), (None, ["temperature: requested 0, sent 1"], False)],
)
def test_only_a_full_clean_run_writes_the_committed_files(limit, problems, committed):
    scores, manifest = run.output_paths(limit, problems)
    assert ((scores, manifest) == (run.SCORES, run.MANIFEST)) is committed
    if not committed:
        assert scores.parent == manifest.parent == run.NOT_REPORTED


def test_committed_report_matches_a_fresh_summary():
    manifest = json.loads(run.MANIFEST.read_text())
    assert summarize.REPORT.read_text() == summarize.report(summarize.analyze(summarize.joined()), manifest)


def test_analyze_counts_catches_and_pairs():
    def rec(group, p, q, ragas=True):
        return {"group": group, "ragas_faithful": ragas, "passages_only": p, "question_aware": q}

    records = [
        rec("unsupported", True, False),  # only question-aware catches it
        rec("unsupported", True, False),
        rec("unsupported", False, False, ragas=False),  # both catch it
        rec("unsupported", False, True),  # only passages-only
        rec("supported", True, True),
        rec("supported", True, False),  # question-aware's cost: a supported answer failed
    ]
    a = summarize.analyze(records)
    c = a["caught_unsupported"]
    assert (c["n"], c["ragas"], c["passages_only"], c["question_aware"]) == (4, 1, 2, 3)
    assert (c["only_question_aware"], c["only_passages_only"]) == (2, 1)
    assert a["supported"]["question_aware_passed"] == 1 and a["supported"]["passages_only_passed"] == 2
    vr = a["question_aware_vs_ragas"]
    assert (vr["only_question_aware"], vr["only_ragas"]) == (2, 0)
