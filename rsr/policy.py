"""Behaviour policies derived from SR(s, ., H) and schedules for their parameters."""
import math

import torch
import torch.nn.functional as F


def schedule(spec, step, total, warmup):
    """spec: number, or dict(start, end, frac=1.0, kind=linear|exp). Progress counts from warmup."""
    if not isinstance(spec, dict):
        return spec
    frac = spec.get("frac", 1.0)
    t = (step - warmup) / max(1.0, frac * (total - warmup))
    t = min(max(t, 0.0), 1.0)
    a, b = spec["start"], spec["end"]
    if spec.get("kind", "linear") == "exp":
        return a * (b / a) ** t
    return a + (b - a) * t


class Policy:
    def __init__(self, spec, total, warmup):
        self.spec, self.total, self.warmup = spec, total, warmup
        self.kind = spec.get("kind", "softmax")

    def _p(self, key, step, default=None):
        if key not in self.spec:
            return default
        return schedule(self.spec[key], step, self.total, self.warmup)

    def __call__(self, q, step):
        N, A = q.shape
        if self.kind == "softmax":
            beta = self._p("beta", step)
            a = torch.multinomial(F.softmax(q * (math.log(2) / beta), 1), 1).squeeze(1)
        elif self.kind == "greedy":
            a = q.argmax(1)
        else:
            raise ValueError(self.kind)
        eps = self._p("eps", step, 0.0)
        if eps > 0:
            rnd = torch.rand(N, device=q.device) < eps
            a = torch.where(rnd, torch.randint(0, A, (N,), device=q.device), a)
        return a

    def metrics(self, step):
        m = {}
        for k in ("beta", "eps"):
            v = self._p(k, step)
            if v is not None:
                m[f"policy/{k}"] = v
        return m


def make_policy(spec, total, warmup):
    return Policy(dict(spec), total, warmup)
