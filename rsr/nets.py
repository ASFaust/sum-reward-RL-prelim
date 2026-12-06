"""Encoders (obs -> embedding) and SR heads (embedding, action, horizon -> value).

Observations arrive as float (B, H, W, C) (pgx layout).
SR(s, a, h) = expected undiscounted sum of the next h rewards when taking a then
acting greedily w.r.t. SR(., ., h-1).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- encoders
class LinearEncoder(nn.Module):
    """The original: flatten -> Linear -> SiLU."""

    def __init__(self, obs_shape, dim, **_):
        super().__init__()
        self.fc = nn.Linear(int(np.prod(obs_shape)), dim)

    def forward(self, x):
        return F.silu(self.fc(x.flatten(1)))


class MLPEncoder(nn.Module):
    def __init__(self, obs_shape, dim, depth=2, **_):
        super().__init__()
        layers, d = [], int(np.prod(obs_shape))
        for _ in range(depth):
            layers += [nn.Linear(d, dim), nn.SiLU()]
            d = dim
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1))


class ConvEncoder(nn.Module):
    """MinAtar-paper style: one 3x3 conv (16 ch) then a linear layer."""

    def __init__(self, obs_shape, dim, channels=16, n_conv=1, padding=1, fc=True, **_):
        """fc=False, padding=0: exactly the MinAtar DQN torso (Young & Tian 2019: 16 3x3 convs, stride 1, no padding);
        the head's hidden layer (128 units, with the horizon feature concatenated) is then DQN's FC-128 layer.
        SiLU instead of ReLU (no dead units)."""
        super().__init__()
        H, W, C = obs_shape
        convs, c = [], C
        for _ in range(n_conv):
            convs += [nn.Conv2d(c, channels, 3, padding=padding), nn.SiLU()]
            c = channels
            H, W = H + 2 * padding - 2, W + 2 * padding - 2
        self.conv = nn.Sequential(*convs)
        self.fc = nn.Linear(c * H * W, dim) if fc else None
        self.out_dim = dim if fc else c * H * W

    def forward(self, x):
        x = self.conv(x.permute(0, 3, 1, 2)).flatten(1)
        return F.silu(self.fc(x)) if self.fc is not None else x


class SelfAttention(nn.Module):
    """Plain multi-head self-attention over the second-to-last axis (vmap friendly)."""

    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x):  # (..., T, d)
        *lead, T, d = x.shape
        q, k, v = self.qkv(x).reshape(*lead, T, 3, self.h, d // self.h).unbind(-3)
        q, k, v = (t.transpose(-2, -3) for t in (q, k, v))  # (..., h, T, dh)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // self.h), -1)
        y = (att @ v).transpose(-2, -3).reshape(*lead, T, d)
        return self.out(y)


class AxialBlock(nn.Module):
    """Attention along rows, then along columns, then an MLP. Pre-norm."""

    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.row = SelfAttention(d, heads)
        self.col = SelfAttention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def forward(self, x):  # (B, H, W, d)
        x = x + self.row(self.n1(x))  # attends over W within each row
        x = x + self.col(self.n2(x).transpose(-2, -3)).transpose(-2, -3)  # over H within each column
        return x + self.mlp(self.n3(x))


class AxialEncoder(nn.Module):
    """Cheap transformer over the 10x10 grid tokens: row-wise and column-wise attention."""

    def __init__(self, obs_shape, dim, tok_dim=32, heads=2, depth=1, **_):
        super().__init__()
        H, W, C = obs_shape
        self.inp = nn.Linear(C, tok_dim)
        self.pos = nn.Parameter(torch.randn(1, H, W, tok_dim) * 0.02)
        self.blocks = nn.ModuleList([AxialBlock(tok_dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(tok_dim)
        self.fc = nn.Linear(H * W * tok_dim, dim)

    def forward(self, x):
        x = self.inp(x) + self.pos
        for b in self.blocks:
            x = b(x)
        return F.silu(self.fc(self.norm(x).flatten(1)))


class NatureEncoder(nn.Module):
    """Nature-DQN torso (Mnih et al. 2015) for Atari: conv 32 8x8/4 -> 64 4x4/2 -> 64 3x3/1 on
    (C, 84, 84) uint8 frames scaled by 1/255; SiLU as in the MinAtar reference net. The head's hidden layer (embedding_dim=512, with the
    horizon feature concatenated) is DQN's FC-512 layer. Used only with encoder=nature; other encoders unchanged."""

    def __init__(self, obs_shape, dim, **_):
        super().__init__()
        C, H, W = obs_shape
        self.conv = nn.Sequential(nn.Conv2d(C, 32, 8, 4), nn.SiLU(), nn.Conv2d(32, 64, 4, 2), nn.SiLU(),
                                  nn.Conv2d(64, 64, 3, 1), nn.SiLU())
        h, w = (H - 8) // 4 + 1, (W - 8) // 4 + 1
        h, w = (h - 4) // 2 + 1, (w - 4) // 2 + 1
        self.out_dim = 64 * (h - 2) * (w - 2)

    def forward(self, x):
        return self.conv(x / 255.0).flatten(1)


ENCODERS = dict(linear=LinearEncoder, mlp=MLPEncoder, conv=ConvEncoder, axial=AxialEncoder, nature=NatureEncoder)


# ---------------------------------------------------------------- heads
def horizon_feature(h, max_history, kind="log"):
    """kind='log': log-scaled horizon in [0, 1] (the original's single feature).
    kind='fourier': [log feature, h/H, sin/cos(2^k * pi * log feature) for k < 8] (18 dims),
    so neighbouring horizons (h vs h-1) stay distinguishable at large h."""
    x = torch.log(h.float().clamp_min(1.0))[:, None] / math.log(max_history)
    if kind == "log":
        return x
    if kind in ("binary", "bingray"):  # +-1 digits of h; adjacent levels differ in >= 1 input
        hi = h.long().clamp_min(0)
        k = torch.arange(NBITS, device=h.device)
        bits = [((hi[:, None] >> k) & 1).float() * 2 - 1]
        if kind == "bingray":  # Gray code = the quarter-period partners of the binary square waves
            gr = hi ^ (hi >> 1)
            bits.append(((gr[:, None] >> k) & 1).float() * 2 - 1)
        return torch.cat([x] + bits, 1)
    lin = h.float()[:, None] / max_history
    fr = (2.0 ** torch.arange(8, device=h.device, dtype=torch.float32)) * math.pi
    return torch.cat([x, lin, torch.sin(x * fr), torch.cos(x * fr)], 1)


NBITS = 11  # horizons up to 2047
HFEAT_DIM = dict(log=1, fourier=18, binary=1 + NBITS, bingray=1 + 2 * NBITS)


class ActionInHead(nn.Module):
    """The original: concat(emb, onehot(a), hfeat) -> Linear -> SiLU -> Linear -> scalar."""

    def __init__(self, dim, num_actions, max_history, hidden=None, hfeat="log", **_):
        super().__init__()
        hidden = hidden or dim
        self.A, self.max_history, self.hfeat = num_actions, float(max_history), hfeat
        self.fc1 = nn.Linear(dim + num_actions + HFEAT_DIM[hfeat], hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, emb, actions, h):
        oh = (actions[:, None] == torch.arange(self.A, device=actions.device)).float()
        x = torch.cat([emb, oh, horizon_feature(h, self.max_history, self.hfeat)], 1)
        return self.fc2(F.silu(self.fc1(x))).squeeze(-1)

    def all_actions(self, emb, h):
        B = emb.shape[0]
        acts = torch.arange(self.A, device=emb.device).repeat(B)
        e = emb.repeat_interleave(self.A, 0)
        hh = h.repeat_interleave(self.A, 0)
        return self.forward(e, acts, hh).view(B, self.A)


class ActionOutHead(nn.Module):
    """DQN-style: concat(emb, hfeat) -> MLP -> A values. One pass for all actions.
    n_heads > 1: independent MLP heads on the shared embedding (for double / clipped-double
    targets); all_actions returns their mean."""

    def __init__(self, dim, num_actions, max_history, hidden=None, n_heads=1, hfeat="log", iso_h=None, **_):
        """iso_h: horizons h > iso_h use a separate MLP head on the *detached* embedding, so the
        long-horizon losses train only their own head and never the shared trunk (targets for iso_h + 1 come from the short head)."""
        super().__init__()
        self.iso_h = iso_h
        hidden = hidden or dim
        self.A, self.max_history, self.n, self.hfeat = num_actions, float(max_history), n_heads, hfeat
        din = dim + HFEAT_DIM[hfeat]
        bound1, bound2 = 1 / math.sqrt(din), 1 / math.sqrt(hidden)
        self.w1 = nn.Parameter(torch.empty(n_heads, din, hidden).uniform_(-bound1, bound1))
        self.b1 = nn.Parameter(torch.empty(n_heads, hidden).uniform_(-bound1, bound1))
        self.w2 = nn.Parameter(torch.empty(n_heads, hidden, num_actions).uniform_(-bound2, bound2))
        self.b2 = nn.Parameter(torch.empty(n_heads, num_actions).uniform_(-bound2, bound2))
        if iso_h is not None:
            self.w1L = nn.Parameter(torch.empty(n_heads, din, hidden).uniform_(-bound1, bound1))
            self.b1L = nn.Parameter(torch.empty(n_heads, hidden).uniform_(-bound1, bound1))
            self.w2L = nn.Parameter(torch.empty(n_heads, hidden, num_actions).uniform_(-bound2, bound2))
            self.b2L = nn.Parameter(torch.empty(n_heads, num_actions).uniform_(-bound2, bound2))

    def heads(self, emb, h):  # (B, n, A)
        hf = horizon_feature(h, self.max_history, self.hfeat)
        x = torch.cat([emb, hf], 1)
        z = F.silu(torch.einsum("bd,ndk->bnk", x, self.w1) + self.b1)
        out = torch.einsum("bnk,nka->bna", z, self.w2) + self.b2
        if self.iso_h is None:
            return out
        xL = torch.cat([emb.detach(), hf], 1)
        zL = F.silu(torch.einsum("bd,ndk->bnk", xL, self.w1L) + self.b1L)
        outL = torch.einsum("bnk,nka->bna", zL, self.w2L) + self.b2L
        return torch.where((h > self.iso_h)[:, None, None], outL, out)

    def all_actions(self, emb, h):
        return self.heads(emb, h).mean(1)

    def forward(self, emb, actions, h):
        return self.all_actions(emb, h).gather(1, actions[:, None]).squeeze(1)


HEADS = dict(action_in=ActionInHead, action_out=ActionOutHead)


class SRModel(nn.Module):
    def __init__(self, obs_shape, num_actions, max_history, encoder="linear", head="action_in",
                 dim=128, enc_kwargs=None, head_kwargs=None):
        super().__init__()
        self.encoder = ENCODERS[encoder](obs_shape, dim, **(enc_kwargs or {}))
        self.head = HEADS[head](getattr(self.encoder, "out_dim", dim), num_actions, max_history,
                                **dict({"hidden": dim}, **(head_kwargs or {})))
        self.num_actions = num_actions

    def forward(self, obs, mode="q", actions=None, h=None):
        """Single entry point so torch.func.functional_call can reach every computation.
        mode='q': (B, A) values at horizons h (B,).
        mode='train': (SR(s,a,1), SR(s,a,h)) for the given actions."""
        emb = self.encoder(obs)
        if mode == "q":
            return self.head.all_actions(emb, h)
        if mode == "qh":  # (B, n_heads, A)
            if isinstance(self.head, ActionOutHead):
                return self.head.heads(emb, h)
            return self.head.all_actions(emb, h)[:, None]
        # mode == "train": per-head predictions for the taken actions, each (B, n_heads)
        ones = torch.ones_like(h)
        if isinstance(self.head, ActionOutHead):
            idx = actions[:, None, None].expand(-1, self.head.n, 1)
            q1 = self.head.heads(emb, ones).gather(2, idx).squeeze(2)
            qh = self.head.heads(emb, h).gather(2, idx).squeeze(2)
            return q1, qh
        return self.head(emb, actions, ones)[:, None], self.head(emb, actions, h)[:, None]

    def q(self, obs, h):
        """(B, A) values for horizon(s) h (scalar or (B,))."""
        emb = self.encoder(obs)
        h = torch.as_tensor(h, device=obs.device, dtype=torch.float32).expand(obs.shape[0])
        return self.head.all_actions(emb, h)
