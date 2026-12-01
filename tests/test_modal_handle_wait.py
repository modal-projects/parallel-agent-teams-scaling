"""ModalHandle.wait() under a sandbox teardown (no cloud spend).

ModalHandle.wait() must NOT propagate the exception proc.poll() raises when the sandbox is torn down
mid-wait (a preemption). An uncaught raise there crashes the whole runner (it unwinds through
the team's ThreadPoolExecutor, killing every agent at once — the failure that ended a real 15 h run).
It must instead report exit 137 / not-timed-out so preemption-restart recovers it, while a transient
poll() hiccup with a live sandbox just keeps polling.
"""

from agentteams.backends import modal as modal_backend


class _RaisingProc:
    """poll() raises `raises` times (simulating modal NotFoundError after the sandbox is gone), then
    returns `then` on every subsequent call."""
    def __init__(self, raises: int, then=0):
        self._left = raises
        self._then = then

    def poll(self):
        if self._left > 0:
            self._left -= 1
            raise RuntimeError("NotFoundError: sandbox xyz not found")
        return self._then


class _Sb:
    def __init__(self, poll_value):
        self._v = poll_value          # None => alive; non-None => terminated

    def poll(self):
        return self._v


def _handle(proc, sb):
    return modal_backend.ModalHandle(sb=sb, modal=None, proc=proc)


def test_wait_preemption_midwait_reports_137_not_crash():
    h = _handle(_RaisingProc(raises=1), _Sb(poll_value=137))   # sandbox gone
    timed_out = h.wait(timeout_s=30)
    assert timed_out is False, "a preemption is not a timeout — caller must see an exit, not a hang"
    assert h.exit_code == 137, f"sandbox-gone mid-wait -> SIGKILL-style 137 so restart fires: {h.exit_code}"


def test_wait_transient_poll_error_keeps_polling(monkeypatch):
    monkeypatch.setattr(modal_backend.time, "sleep", lambda _s: None)   # don't actually sleep between retries
    # poll() raises once but the SANDBOX IS ALIVE (a transient hiccup) -> wait must keep polling,
    # then observe the real clean exit (0). It must NOT mistake the blip for a preemption.
    h = _handle(_RaisingProc(raises=1, then=0), _Sb(poll_value=None))
    timed_out = h.wait(timeout_s=30)
    assert timed_out is False and h.exit_code == 0, f"transient blip recovered: {h.exit_code}"


def test_wait_unreachable_sandbox_counts_as_gone():
    class _Unreachable:
        def poll(self):
            raise ConnectionError("cannot reach the sandbox")

    h = _handle(_RaisingProc(raises=1), _Unreachable())
    assert h.wait(timeout_s=30) is False and h.exit_code == 137
