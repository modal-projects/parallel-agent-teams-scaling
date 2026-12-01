"""Deliberately simple sequential KDA kernel. Optimize the recurrence/chunking.

This is a starting implementation, not a validated performance anchor. The GPU
judge is authoritative. Multiple custom kernel launches are allowed for KDA.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _scan(Q, Kp, Vp, G, Beta, O, T: tl.constexpr, H: tl.constexpr,
          K: tl.constexpr, V: tl.constexpr, SCALE: tl.constexpr,
          BK: tl.constexpr, BV: tl.constexpr):
    bh = tl.program_id(0)
    batch, head = bh // H, bh % H
    kk = tl.arange(0, BK)
    vv = tl.program_id(1) * BV + tl.arange(0, BV)
    state = tl.full((BK, BV), 0, tl.float32)
    for t in range(T):
        qoff = ((batch * T + t) * H + head) * K + kk
        voff = ((batch * T + t) * H + head) * V + vv
        q = tl.load(Q + qoff, kk < K, 0).to(tl.float32) * SCALE
        k = tl.load(Kp + qoff, kk < K, 0).to(tl.float32)
        g = tl.load(G + qoff, kk < K, 0)
        v = tl.load(Vp + voff, vv < V, 0).to(tl.float32)
        beta = tl.load(Beta + (batch * T + t) * H + head).to(tl.float32)
        state = state * tl.exp(g[:, None])
        delta = (v - tl.sum(k[:, None] * state, axis=0)) * beta
        state = state + k[:, None] * delta[None, :]
        out = tl.sum(q[:, None] * state, axis=0)
        tl.store(O + voff, out, vv < V)


class Model(torch.nn.Module):
    def __init__(self, B, T, H, K, V, chunk_size=64):
        super().__init__()
        self.B, self.T, self.H, self.K, self.V = B, T, H, K, V

    def forward(self, q, k, v, g, beta):
        out = torch.empty_like(v)
        _scan[(self.B * self.H, triton.cdiv(self.V, 32))](
            q, k, v, g, beta, out, self.T, self.H, self.K, self.V,
            self.K ** -.5, triton.next_power_of_2(self.K), 32)
        return out


def get_init_inputs():
    return [2, 1024, 8, 128, 128, 64]


def get_inputs():
    raise RuntimeError("Use /app/submit.sh; the judge supplies all inputs")
