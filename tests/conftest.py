"""Shared fixtures.

`channel_service` serves the real channel service (services/channel_server.build_app) on a free
localhost port with its data in a temp dir, so the sandbox tools (comm.py, orch.py) and the host side
(channels.ChannelRef) talk to it over real HTTP. Nothing here reaches Modal or Docker.
"""

from __future__ import annotations

import socket
import threading
import time

import pytest

from agentteams.services import channel_server


@pytest.fixture
def channel_service(tmp_path, monkeypatch):
    """The base URL (http://127.0.0.1:<port>) of a live channel service. A team's namespace is the
    first path segment: `<base>/<namespace>/forum/...`."""
    uvicorn = pytest.importorskip("uvicorn")
    monkeypatch.setattr(channel_server, "DATA_DIR", tmp_path / "channel-data")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(channel_server.build_app(), log_level="warning", lifespan="on"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, name="channel-service",
                              daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("the channel service did not start")
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()
