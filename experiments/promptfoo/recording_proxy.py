"""A local pass-through proxy that records what promptfoo actually sends to the judge (decision 0015).

The main pipeline pins judge settings in its own HTTP transport (judge_clients.py, decision 0010).
promptfoo is a Node tool, so that transport can't sit inside it. Instead promptfoo talks to this
proxy, which forwards every request to Ollama unchanged and records the body (minus the messages)
and the token usage. Nothing is rewritten: the point is to see what promptfoo sends by itself.

Standard library only, so it runs in the main environment with no new dependency.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Fields that are content, not settings: not recorded (same rule as judge_clients.Recorder).
CONTENT_FIELDS = ("messages", "tools", "response_format")


class RecordingProxy:
    """Forwards POSTs to `upstream` (e.g. http://localhost:11434) and records them."""

    def __init__(self, upstream: str, host: str = "127.0.0.1", port: int = 0):
        self.upstream = upstream.rstrip("/")
        self.sent: list[dict] = []
        self.usage: list[dict] = []
        self.errors: list[str] = []
        self._lock = threading.Lock()
        self.server = ThreadingHTTPServer((host, port), self._handler())
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> RecordingProxy:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()

    def settings_sent(self) -> list[str]:
        with self._lock:
            return sorted({json.dumps(s, sort_keys=True) for s in self.sent})

    def tokens(self) -> dict:
        with self._lock:
            return {k: sum(u.get(k, 0) for u in self.usage) for k in ("prompt_tokens", "completion_tokens")}

    def _record(self, body: bytes, reply: bytes | None, error: str | None) -> None:
        with self._lock:
            try:
                sent = json.loads(body)
                self.sent.append({k: v for k, v in sent.items() if k not in CONTENT_FIELDS})
            except ValueError:
                self.sent.append({"unparseable_body": True})
            if error:
                self.errors.append(error)
            try:
                usage = json.loads(reply).get("usage") if reply else None
            except ValueError:
                usage = None
            if usage:
                self.usage.append({k: usage.get(k, 0) for k in ("prompt_tokens", "completion_tokens")})

    def _handler(self):
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 (http.server's naming)
                body = self.rfile.read(int(self.headers.get("content-length", 0)))
                if not self.path.startswith("/"):  # "@evil.com/x" would change the upstream host
                    self.send_error(400, "path must start with /")
                    return
                req = urllib.request.Request(
                    proxy.upstream + self.path,
                    data=body,
                    method="POST",
                    # promptfoo's own key goes through (an Ollama behind an auth proxy needs it)
                    headers={
                        "content-type": "application/json",
                        "authorization": self.headers.get("authorization", "Bearer ollama"),
                    },
                )
                try:
                    with urllib.request.urlopen(req, timeout=600) as r:
                        status, reply = r.status, r.read()
                    error = None
                except urllib.error.HTTPError as e:
                    status, reply, error = e.code, e.read(), f"http_{e.code}"
                except OSError as e:  # upstream down: tell promptfoo, and record it
                    status, reply, error = 502, json.dumps({"error": str(e)}).encode(), f"upstream:{e}"
                proxy._record(body, reply, error)
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *args):  # keep the run's output readable
                pass

        return Handler
