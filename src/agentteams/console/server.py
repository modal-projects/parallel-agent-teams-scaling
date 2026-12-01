"""The console's web server: a small JSON API over console/data.py, and the page's files in web/.

It listens on 127.0.0.1 only and every route is a read, so there is no sign-in and nothing here can start,
stop or change a run. It uses the standard library's http.server: the console adds no dependency.

    GET /                       the page
    GET /api/runs               one card per run, and where the runs were read from
    GET /api/run?id=            one run: its units (teams, or the independent agents of a task) and members
    GET /api/forum?id=&team=    a team's posts, without bodies (&since=<post id> for the newer ones)
    GET /api/post?id=&team=&pid=    one post
    GET /api/agent?id=&trial=   one agent: submissions, forum activity, latest steps
"""

from __future__ import annotations

import hashlib
import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .data import Library, LocalFiles, VolumeFiles

WEB = Path(__file__).with_name("web")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}


def _stamp() -> str:
    """Changes when a page file changes, so a browser never keeps an old app.js after an upgrade."""
    h = hashlib.sha256()
    for p in sorted(WEB.iterdir()):
        h.update(p.read_bytes())
    return h.hexdigest()[:10]


def make_server(library: Library, port: int = 0) -> ThreadingHTTPServer:
    """The server, bound and ready for serve_forever(). port=0 takes any free port (tests)."""
    static = {p.name: p for p in WEB.iterdir() if p.suffix in TYPES and p.name != "index.html"}
    stamp = _stamp()

    class Handler(BaseHTTPRequestHandler):
        server_version = "agentteams-console"

        def log_message(self, *args) -> None:   # one line per request would bury the URL the command printed
            pass

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, doc, status: int = 200) -> None:
            self._send(status, json.dumps(doc).encode("utf-8"), "application/json")

        def do_GET(self) -> None:   # noqa: N802 — http.server's name
            # Another site's page cannot read this one (no CORS headers), but a DNS name pointed at
            # 127.0.0.1 would count as the same site: answer only to the names of this machine.
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host not in ("127.0.0.1", "localhost", "[::1]"):
                return self._json({"detail": "The console answers on 127.0.0.1 only."}, 403)
            url = urlsplit(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    page = (WEB / "index.html").read_text(encoding="utf-8").replace("{{v}}", stamp)
                    return self._send(200, page.encode("utf-8"), TYPES[".html"])
                if url.path.startswith("/static/"):
                    p = static.get(url.path[len("/static/"):])
                    return self._send(200, p.read_bytes(), TYPES[p.suffix]) if p else self._json({"detail": "Not found."}, 404)
                doc = self._api(url.path, q)
            except Exception as exc:  # noqa: BLE001 — the page shows the reason; the server keeps running
                return self._json({"detail": f"{type(exc).__name__}: {exc}"[:400]}, 500)
            return self._json({"detail": "Not found."}, 404) if doc is None else self._json(doc)

        do_HEAD = do_GET   # noqa: N815

        def _api(self, path: str, q: dict):
            lib = library
            if path == "/api/runs":
                runs = lib.runs()
                return {"runs": runs, "sources": [{"name": s.name, "where": s.where(),
                                                   "problem": lib.problems.get(s.name)} for s in lib.sources]}
            if path == "/api/run":
                return lib.run(q.get("id", ""))
            if path == "/api/forum":
                posts = lib.forum(q.get("id", ""), q.get("team", ""), q.get("since", ""))
                return None if posts is None else {"posts": posts}
            if path == "/api/post":
                return lib.post(q.get("id", ""), q.get("team", ""), q.get("pid", ""))
            if path == "/api/agent":
                return lib.agent(q.get("id", ""), q.get("trial", ""))
            return None

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def sources_for(store: str, results_dir: str | None) -> list:
    """Where to read runs from: ./results (or RESULTS_DIR), the Modal results Volume, or both."""
    out: list = []
    if store in ("local", "both"):
        out.append(LocalFiles(results_dir or os.environ.get("RESULTS_DIR", "./results")))
    if store in ("modal", "both"):
        try:
            out.append(VolumeFiles())
        except ImportError:
            if store == "modal":
                raise SystemExit("reading the Modal results Volume needs the modal extra: "
                                 "uv sync --extra modal (or pip install modal)") from None
            print("  modal is not installed: showing the runs under ./results only")
    return out


def main(args) -> int:
    """`agentteams console`."""
    library = Library(sources_for(args.store, args.results), group=args.group)
    try:
        server = make_server(library, args.port)
    except OSError as exc:
        raise SystemExit(f"could not listen on 127.0.0.1:{args.port} ({exc}); pick another port with --port") from None
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"console: {url}")
    print("  reading " + " and ".join(s.where() for s in library.sources) + " (read-only). Ctrl-C stops it.")
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0
