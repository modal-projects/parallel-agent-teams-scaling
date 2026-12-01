"""`comm.py list` cap (2026-09-19): the newest LIST_K_DEFAULT titles plus EVERY unread one.

A 100-agent forum writes thousands of posts in 12 h; the uncapped index flooded the context on every
call. Nothing unread is ever hidden, `--all` restores the whole index, `-k` / $FORUM_LIST_K set the
depth, and the cursor still advances to the newest id. Stdlib HTTP stub (tests/test_channel_server.py drives the real service).
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _load_comm():
    path = Path(__file__).resolve().parents[1] / "src/agentteams/sandbox_tools/comm.py"
    spec = importlib.util.spec_from_file_location("comm_list_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Stub(BaseHTTPRequestHandler):
    posts: list[dict] = []

    def do_GET(self):  # noqa: N802
        if "/forum/posts" in self.path:
            body = json.dumps({"ok": True, "posts": list(type(self).posts)}).encode()
            self.send_response(200)
        else:
            body = json.dumps({"ok": False, "error": "not found"}).encode()
            self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence
        pass


@contextlib.contextmanager
def _bus(comm, tmp: Path, n_posts: int):
    _Stub.posts = [{"id": f"p{i:05d}", "author": f"agent_{i % 7}", "ts": "2026-09-19T00:00:00Z",
                    "best_score": 1.0, "title": f"finding {i}"} for i in range(1, n_posts + 1)]
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["BUS_URL"] = f"http://127.0.0.1:{server.server_port}/testns"
    os.environ["AGENT_ID"] = "agent_0"
    os.environ.pop("FORUM_LIST_K", None)
    comm.CURSOR_FILE = tmp / ".comm_cursor"
    comm.ACTIVITY_LOG = tmp / "forum_activity.jsonl"
    try:
        yield server
    finally:
        server.shutdown()


def _list(comm, argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = comm.main(["list", *argv])
    lines = out.getvalue().splitlines()
    rows = [ln for ln in lines if ln.startswith("p")]
    footer = [ln for ln in lines if ln.startswith("[comm]")][-1]
    return rc, rows, footer


def test_first_list_shows_everything_because_everything_is_new():
    comm = _load_comm()
    with tempfile.TemporaryDirectory() as d, _bus(comm, Path(d), 250):
        rc, rows, footer = _list(comm, [])
        assert rc == 0 and len(rows) == 250 and all("NEW" in r for r in rows)
        assert "250 post(s), 250 new" in footer
        assert comm._read_cursor() == "p00250", "the cursor advances to the newest id"


def test_second_list_caps_at_the_newest_k_and_says_so():
    comm = _load_comm()
    with tempfile.TemporaryDirectory() as d, _bus(comm, Path(d), 250):
        _list(comm, [])
        rc, rows, footer = _list(comm, [])
        assert rc == 0 and len(rows) == comm.LIST_K_DEFAULT == 100
        assert rows[0].startswith("p00151") and rows[-1].startswith("p00250"), "the NEWEST 100, in order"
        assert not any("NEW" in r for r in rows)
        assert "100 of 250 post(s) shown" in footer and "150 older" in footer and "--all" in footer


def test_unread_posts_are_never_hidden_even_beyond_k():
    comm = _load_comm()
    with tempfile.TemporaryDirectory() as d, _bus(comm, Path(d), 50):
        _list(comm, [])                                   # cursor -> p00050
        _Stub.posts = _Stub.posts + [{"id": f"p{i:05d}", "author": "agent_3", "ts": "t", "best_score": None,
                                      "title": f"late {i}"} for i in range(51, 231)]   # 180 unread
        rc, rows, footer = _list(comm, ["-k", "10"])
        assert rc == 0
        assert sum("NEW" in r for r in rows) == 180, "every unread post is listed"
        assert len(rows) == 180, "the newest 10 are all unread, so nothing older is added"
        assert "180 new" in footer


def test_all_and_env_depth():
    comm = _load_comm()
    with tempfile.TemporaryDirectory() as d, _bus(comm, Path(d), 300):
        _list(comm, [])
        rc, rows, _ = _list(comm, ["--all"])
        assert rc == 0 and len(rows) == 300
        os.environ["FORUM_LIST_K"] = "25"
        rc, rows, footer = _list(comm, [])
        assert rc == 0 and len(rows) == 25 and "25 of 300" in footer
        rc, rows, _ = _list(comm, ["-k", "7"])
        assert rc == 0 and len(rows) == 7, "-k beats the env default"
        os.environ.pop("FORUM_LIST_K", None)
