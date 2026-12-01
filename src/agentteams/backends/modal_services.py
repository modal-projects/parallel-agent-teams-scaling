"""The channel service (services/channel_server.py) deployed on Modal.

    modal deploy -m agentteams.backends.modal_services       # `agentteams init` runs this

Teams resolve the URL with `ModalBackend.service_url("agentteams-services", "channels")`. One
deployment serves every run; each team gets a salted namespace.

The web endpoint is pinned to ONE container (max_containers=1): with a single writer, the container's
own filesystem is the consistent view every reader sees, and the routes can mint ids without a lock.
State lives on a Volume so it survives restarts and can be inspected. Volume commits are batched off
the request path (at most one per second): a commit costs ~1.5 s of RPC, and one commit per write
capped the whole service at ~0.7 writes/s. The cost is that a hard kill (preemption) loses the last
2–4 s of writes. A graceful shutdown or redeploy commits on the way out.

It scales to zero: the container stops after SCALEDOWN_S without requests, so an idle deployment costs
nothing. The next request waits for a cold start (~10–30 s); the sandbox tools allow 30 s per call and
retry, and a running team calls far more often than once per SCALEDOWN_S.

By default the URL is public, and the salted namespace is what keeps a team's channel private. If your
Modal environment blocks unauthenticated URLs, deploy with AGENTTEAMS_CHANNEL_AUTH=1: the URL then
requires a Modal proxy token, and every client sends MODAL_PROXY_TOKEN_ID/SECRET from its environment
(the harness host from .env or the runner's secret; agent sandboxes get them from the host).

    AGENTTEAMS_CHANNEL_AUTH=1 modal deploy -m agentteams.backends.modal_services
"""

import os
from pathlib import Path

import modal

APP_NAME = os.environ.get("AGENTTEAMS_SERVICES_APP") or "agentteams-services"
# Baked into the image env below, so the container commits the Volume it actually mounts.
VOLUME_NAME = os.environ.get("AGENTTEAMS_CHANNEL_VOLUME") or "agentteams-channels"
DATA = "/data"
SCALEDOWN_S = 900
# Baked into the image env too: Modal re-imports this module in the container, and the endpoint there
# must declare the same auth setting the deploy did.
REQUIRE_AUTH = (os.environ.get("AGENTTEAMS_CHANNEL_AUTH") or "").strip() == "1"

app = modal.App(APP_NAME, include_source=False)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("fastapi[standard]~=0.115")
    .env({"AGENTTEAMS_CHANNEL_VOLUME": VOLUME_NAME, "AGENTTEAMS_CHANNEL_DATA": DATA,
          "AGENTTEAMS_CHANNEL_AUTH": "1" if REQUIRE_AUTH else "0"})
    .add_local_python_source("agentteams")
)
volume = modal.Volume.from_name(
    VOLUME_NAME, environment_name=(os.environ.get("MODAL_ENVIRONMENT") or "").strip() or None,
    create_if_missing=True,
)


@app.function(image=image, volumes={DATA: volume}, max_containers=1, scaledown_window=SCALEDOWN_S)
@modal.concurrent(max_inputs=100)
@modal.asgi_app(requires_proxy_auth=REQUIRE_AUTH)
def channels():
    from agentteams.services import channel_server

    channel_server.DATA_DIR = Path(DATA)
    return channel_server.build_app(commit=volume.commit.aio)
